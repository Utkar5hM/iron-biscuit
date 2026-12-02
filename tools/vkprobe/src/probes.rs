//! Slice 1 verification probes: random-read/atomic throughput per memory kind, and batched sparse-bind timing.

use crate::Res;
use crate::ctx::{Buf, Ctx, Flags, RAND_OPS};
use crate::shared::{best, prev_pow2};
use crate::vk::Vk;
use ash::vk;
use std::time::Instant;

const MIB: u64 = 1 << 20;
#[cfg(windows)]
const GUEST_LIMIT: u64 = (1 << 40) - 1;

/// Random 4-byte reads and atomic adds per memory kind: ~8.4 M hashed accesses per dispatch over the whole region.
/// Atomics are verified on a 1 MiB buffer of the same kind (every add must be counted).
pub fn rand(vk: &Vk, pd: vk::PhysicalDevice, mib: u64) -> Res<()> {
    let ctx = Ctx::new(vk, pd)?;
    let size = prev_pow2(mib * MIB).max(MIB);
    let (dl, hv, hc, cached) = (Flags::DEVICE_LOCAL, Flags::HOST_VISIBLE, Flags::HOST_COHERENT, Flags::HOST_CACHED);
    println!("{} MiB per region, {RAND_OPS} hashed accesses per dispatch; G accesses/s, best of 5", size / MIB);
    println!("{:<26} {:<7} {:>10} {:>10}  check", "memory", "", "rand read", "atomic add");
    let one = |name: &str, b: &Buf, small: &Buf| -> Res<()> {
        let words = (b.size / 4) as u32;
        let rd = best(5, || ctx.run(|cb| ctx.dispatch(cb, b.addr, ctx.acc.addr, words, 2), |_| {}))?;
        let at = best(5, || ctx.run(|cb| ctx.dispatch(cb, b.addr, ctx.acc.addr, words, 3), |_| {}))?;
        let sw = (small.size / 4) as u32;
        let all = vk::PipelineStageFlags::ALL_COMMANDS;
        ctx.run(
            |cb| {
                // SAFETY: recording; the range is inside `small`.
                unsafe { ctx.dev.cmd_fill_buffer(cb, small.buf, 0, small.size, 0) };
                ctx.barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COMPUTE_SHADER, vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
                ctx.dispatch(cb, small.addr, ctx.acc.addr, sw, 3);
            },
            |cb| {
                ctx.barrier(cb, all, vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::TRANSFER_READ);
                let region = [vk::BufferCopy::default().size(small.size)];
                // SAFETY: recording; `rb` is at least `small.size` bytes.
                unsafe { ctx.dev.cmd_copy_buffer(cb, small.buf, ctx.rb.buf, &region) };
            },
        )?;
        // SAFETY: the copy completed (fenced in `run`); `rb` is mapped and coherent; `sw` words fit.
        let sum: u64 = unsafe { std::slice::from_raw_parts(ctx.rb.ptr.cast::<u32>(), sw as usize) }.iter().map(|w| u64::from(*w)).sum();
        let ok = if sum == RAND_OPS { "ok" } else { "ATOMIC COUNT WRONG" };
        println!("{name:<26} type {:<2} {:>10.2} {:>10.2}  {ok}", b.ty, RAND_OPS as f64 / rd, RAND_OPS as f64 / at);
        Ok(())
    };
    let kinds: [(&str, &[(Flags, Flags)]); 3] = [
        ("VRAM", &[(dl, hv)]),
        ("ReBAR (DL+HV)", &[(dl | hv | hc, Flags::empty()), (dl | hv, Flags::empty())]),
        ("system, cached", &[(hv | hc | cached, dl)]),
    ];
    for (name, prefs) in kinds {
        match (ctx.alloc(size, prefs)?, ctx.alloc(MIB, prefs)?) {
            (Some(b), Some(s)) => {
                one(name, &b, &s)?;
                ctx.free(b);
                ctx.free(s);
            }
            (b, s) => {
                println!("{name:<26} absent on this device");
                for x in [b, s].into_iter().flatten() {
                    ctx.free(x);
                }
            }
        }
    }
    #[cfg(windows)]
    {
        let big = crate::hostmem::Aliased::new(size as usize, GUEST_LIMIT)?;
        let little = crate::hostmem::Aliased::new(MIB as usize, GUEST_LIMIT)?;
        match (ctx.import(big.views[0], size), ctx.import(little.views[0], MIB)) {
            (Ok(b), Ok(s)) => {
                one("imported section view", &b, &s)?;
                ctx.free(b);
                ctx.free(s);
            }
            (Err(e), _) | (_, Err(e)) => println!("{:<26} {e}", "imported section view"),
        }
    }
    Ok(())
}

/// Batched sparse binds (D3 E2): time `vkQueueBindSparse` for batches of 64 KiB pages bound to a sparse buffer,
/// scattered (one bind range per page) and coalesced (runs of 16 pages), and the same batches unbound. CPU time is the
/// call; total includes waiting for the bind's fence. Target: under 1 ms per batch.
pub fn binds(vk: &Vk, pd: vk::PhysicalDevice) -> Res<()> {
    const PAGE: u64 = 64 * 1024;
    let ctx = Ctx::new(vk, pd)?;
    if !ctx.sparse {
        println!("BINDS RESULT: sparse binding is not available on this queue");
        return Ok(());
    }
    let window_pages: u64 = 16_384; // a 1 GiB window
    let mut flags = vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY;
    if ctx.aliased {
        flags |= vk::BufferCreateFlags::SPARSE_ALIASED;
    }
    let info = vk::BufferCreateInfo::default()
        .size(window_pages * PAGE)
        .usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS | vk::BufferUsageFlags::TRANSFER_SRC)
        .flags(flags);
    // SAFETY: valid create info; destroyed at the end.
    let window = unsafe { ctx.dev.create_buffer(&info, None)? };
    // SAFETY: live buffer.
    let req = unsafe { ctx.dev.get_buffer_memory_requirements(window) };
    let ty = crate::ctx::pick(
        &ctx.mem,
        req.memory_type_bits,
        &[(Flags::DEVICE_LOCAL, Flags::HOST_VISIBLE), (Flags::DEVICE_LOCAL, Flags::empty()), (Flags::empty(), Flags::empty())],
    )
    .ok_or("no memory type for the sparse window")?;
    let pool_pages = 8192u64; // 512 MiB of physical pages
    let alloc = vk::MemoryAllocateInfo::default().allocation_size(pool_pages * PAGE).memory_type_index(ty);
    // SAFETY: valid allocate info; freed at the end.
    let memory = unsafe { ctx.dev.allocate_memory(&alloc, None)? };
    // SAFETY: valid create info.
    let fence = unsafe { ctx.dev.create_fence(&vk::FenceCreateInfo::default(), None)? };
    println!("window {} MiB (type {ty}), physical pool {} MiB, alignment {} B", window_pages * PAGE / MIB, pool_pages * PAGE / MIB, req.alignment);
    println!("{:<24} {:>6} {:>10} {:>10} {:>10}", "batch", "pages", "cpu ms", "total ms", "ms/1k pg");

    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move |n: u64| {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        rng.wrapping_mul(0x2545_F491_4F6C_DD1D) % n
    };
    let submit = |binds: &[vk::SparseMemoryBind]| -> Res<(f64, f64)> {
        let bi = [vk::SparseBufferMemoryBindInfo::default().buffer(window).binds(binds)];
        let info = vk::BindSparseInfo::default().buffer_binds(&bi);
        let t = Instant::now();
        // SAFETY: the queue supports sparse binding; all objects are live; offsets are 64 KiB-aligned.
        unsafe { ctx.dev.queue_bind_sparse(ctx.queue, &[info], fence)? };
        let cpu = t.elapsed().as_secs_f64() * 1e3;
        // SAFETY: waiting on the bind's own fence, in a measurement tool.
        unsafe {
            ctx.dev.wait_for_fences(&[fence], true, u64::MAX)?;
            ctx.dev.reset_fences(&[fence])?;
        }
        Ok((cpu, t.elapsed().as_secs_f64() * 1e3))
    };
    let mut worst = 0f64;
    for (label, run) in [("scattered", 1u64), ("coalesced x16", 16u64)] {
        for pages in [64u64, 512, 4096] {
            // Distinct window pages in random order; runs of `run` consecutive pages share one bind range.
            let mut starts: Vec<u64> = Vec::new();
            let mut used = std::collections::HashSet::new();
            while (starts.len() as u64) * run < pages {
                let s = next(window_pages / run) * run;
                if used.insert(s) {
                    starts.push(s);
                }
            }
            let bind: Vec<vk::SparseMemoryBind> = starts
                .iter()
                .enumerate()
                .map(|(i, &s)| {
                    vk::SparseMemoryBind::default().resource_offset(s * PAGE).size(run * PAGE).memory(memory).memory_offset((i as u64 * run % pool_pages) * PAGE)
                })
                .collect();
            let unbind: Vec<vk::SparseMemoryBind> =
                starts.iter().map(|&s| vk::SparseMemoryBind::default().resource_offset(s * PAGE).size(run * PAGE)).collect();
            let (mut bc, mut bt, mut uc, mut ut) = (f64::MAX, f64::MAX, f64::MAX, f64::MAX);
            for _ in 0..5 {
                let (c, t) = submit(&bind)?;
                bc = bc.min(c);
                bt = bt.min(t);
                let (c, t) = submit(&unbind)?;
                uc = uc.min(c);
                ut = ut.min(t);
            }
            worst = worst.max(bt);
            for (what, c, t) in [("bind", bc, bt), ("unbind", uc, ut)] {
                println!("{:<24} {:>6} {:>10.3} {:>10.3} {:>10.3}", format!("{label} {what}"), pages, c, t, t * 1000.0 / pages as f64);
            }
        }
    }
    println!("BINDS RESULT: slowest bind batch to completion {worst:.3} ms (target < 1 ms at the guest's batch size; see ms/1k pg)");
    // SAFETY: all bind work completed (fenced above).
    unsafe {
        ctx.dev.device_wait_idle()?;
        ctx.dev.destroy_fence(fence, None);
        ctx.dev.destroy_buffer(window, None);
        ctx.dev.free_memory(memory, None);
    }
    Ok(())
}
