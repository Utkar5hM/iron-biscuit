//! E9 (section-view host import + aliasing), E10 (bandwidth per memory kind) and the ReBAR write-ring check.
//!
//! Option A of `docs/02-architecture-rfc.md` §5: a VRAM sparse window, a non-sparse device-local host-visible
//! write ring, and an imported shared region. Memory kinds are chosen by property flags only.

use crate::Res;
use crate::ctx::{ACC_SLOTS, Buf, Ctx, Flags, formula_xor};
use crate::vk::{Vk, address_class};
use ash::vk;
use std::time::Instant;

const MIB: u64 = 1 << 20;
/// Highest legal guest address for graphics memory.
const GUEST_LIMIT: u64 = (1 << 40) - 1;

/// Rounds `size` up to a multiple of `align` (a power of two, or 0 for none).
fn align_up(size: u64, align: u64) -> u64 {
    if align == 0 { size } else { size.div_ceil(align) * align }
}

/// Largest power of two not above `x` (x > 0).
pub(crate) fn prev_pow2(x: u64) -> u64 {
    1 << (63 - x.max(1).leading_zeros())
}

/// Best (lowest) of `n` timings.
pub(crate) fn best(n: usize, mut f: impl FnMut() -> Res<f64>) -> Res<f64> {
    let mut low = f64::MAX;
    for _ in 0..n {
        low = low.min(f()?);
    }
    Ok(low)
}

/// XOR-folds `words` u32 values at `ptr` into four lanes.
///
/// # Safety
/// `ptr` must point to `words * 4` readable bytes with no concurrent writer.
unsafe fn fold(ptr: *const u8, words: usize) -> [u32; 4] {
    // SAFETY: guaranteed by the caller.
    let s = unsafe { std::slice::from_raw_parts(ptr.cast::<u32>(), words) };
    let mut x = [0u32; 4];
    for (i, w) in s.iter().enumerate() {
        x[i & 3] ^= *w;
    }
    x
}

/// E9: can one physical page set, mapped at two guest-legal CPU addresses, be imported twice and stay coherent?
#[cfg(windows)]
pub fn e9(vk: &Vk, pd: vk::PhysicalDevice, mib: u64) -> Res<()> {
    use crate::hostmem::{Aliased, Plain};
    let ctx = Ctx::new(vk, pd)?;
    if ctx.min_import == 0 {
        println!("E9 RESULT: FAIL, VK_EXT_external_memory_host unsupported");
        return Ok(());
    }
    let size = align_up(mib * MIB, ctx.min_import.max(64 * 1024));
    println!("minImportedHostPointerAlignment {} B; region {} MiB", ctx.min_import, size / MIB);

    let plain = Plain::new(size as usize)?;
    match ctx.import(plain.0, size) {
        Ok(b) => {
            println!("control: VirtualAlloc memory imports (type {})", b.ty);
            ctx.free(b);
        }
        Err(e) => println!("control: VirtualAlloc import FAILED: {e}"),
    }
    drop(plain);

    let al = Aliased::new(size as usize, GUEST_LIMIT)?;
    let [v0, v1] = al.views;
    println!("section views at {v0:p} and {v1:p} ({}, {})", address_class(v0 as u64), address_class(v1 as u64));
    let words = (size / 4) as usize;
    // SAFETY: both views are `size` bytes, mapped read-write, with no GPU user yet.
    let cpu_alias = unsafe {
        let s = std::slice::from_raw_parts_mut(v0.cast::<u32>(), words);
        for (i, w) in s.iter_mut().enumerate() {
            *w = 0xA500_0000 ^ i as u32;
        }
        fold(v1, words) == fold(v0, words)
    };
    println!("CPU aliasing (write view 0, read view 1): {}", if cpu_alias { "ok" } else { "BROKEN" });

    let imports = [ctx.import(v0, size), ctx.import(v1, size)];
    for (i, r) in imports.iter().enumerate() {
        match r {
            Ok(b) => println!("import of view {i}: ok, type {} {:?}, device address 0x{:x}", b.ty, ctx.mem.memory_types[b.ty as usize].property_flags, b.addr),
            Err(e) => println!("import of view {i}: FAILED: {e}"),
        }
    }
    let [Ok(b0), Ok(b1)] = imports else {
        for b in imports.into_iter().flatten() {
            ctx.free(b);
        }
        println!("E9 RESULT: FAIL, a section view cannot be imported (shared region must use plain memory, no aliasing)");
        return Ok(());
    };
    let n = (size / 16) as u32;

    // 1. CPU wrote through view 0; the GPU reads through the import of view 1.
    // SAFETY: no GPU work touches the views yet.
    let want1 = unsafe { fold(v0, words) };
    ctx.run(|cb| ctx.dispatch(cb, b1.addr, ctx.acc.addr, n, 0), |cb| ctx.copy_slot(cb, 0))?;
    let t1 = ctx.fold_slot(0) == want1;
    println!("1. CPU write (view 0) -> GPU read (import 1): {}", if t1 { "ok" } else { "MISMATCH" });

    // 2. The GPU writes through import 0 and reads back through import 1 in one submission.
    let all = vk::PipelineStageFlags::COMPUTE_SHADER;
    ctx.run(
        |cb| {
            ctx.dispatch(cb, 0, b0.addr, n, 1);
            ctx.barrier(cb, all, all, vk::AccessFlags::SHADER_READ);
            ctx.dispatch(cb, b1.addr, ctx.acc.addr, n, 0);
        },
        |cb| ctx.copy_slot(cb, 0),
    )?;
    let t2 = ctx.fold_slot(0) == formula_xor(n);
    println!("2. GPU write (import 0) -> GPU read (import 1), same submission: {}", if t2 { "ok" } else { "MISMATCH" });

    // 3. The CPU reads the GPU's write through view 1.
    // SAFETY: the writing submission has completed (fenced in `run`, with a host-read barrier).
    let bad3 = unsafe {
        let s = std::slice::from_raw_parts(v1.cast::<u32>(), words);
        (0..n as usize)
            .filter(|&i| {
                let e = i as u32;
                s[4 * i] != e || s[4 * i + 1] != e ^ 0x5a5a_5a5a || s[4 * i + 2] != !e || s[4 * i + 3] != e.wrapping_mul(2_654_435_761)
            })
            .count()
    };
    println!("3. GPU write (import 0) -> CPU read (view 1): {bad3} mismatched elements");

    let legal = (v0 as u64) < GUEST_LIMIT && (v1 as u64) < GUEST_LIMIT;
    let pass = cpu_alias && t1 && t2 && bad3 == 0 && legal;
    println!("E9 RESULT: {} (aliased section views import and stay coherent; addresses below 2^40: {legal})", if pass { "PASS" } else { "FAIL" });
    ctx.free(b0);
    ctx.free(b1);
    drop(al);
    Ok(())
}

/// Measures one buffer: shader read/write, copy into VRAM, CPU write/read when mapped. Checks the read result.
fn bench(ctx: &Ctx, scratch: &Buf, name: &str, b: &Buf) -> Res<()> {
    let n = (b.size / 16) as u32;
    let gbs = |ns: f64| b.size as f64 / ns;
    let w = best(5, || ctx.run(|cb| ctx.dispatch(cb, 0, b.addr, n, 1), |_| {}))?;
    let r = best(5, || ctx.run(|cb| ctx.dispatch(cb, b.addr, ctx.acc.addr, n, 0), |cb| ctx.copy_slot(cb, 0)))?;
    let ok = ctx.fold_slot(0) == formula_xor(n);
    let region = [vk::BufferCopy::default().size(b.size)];
    // SAFETY: both buffers are at least `b.size` bytes and live.
    let c = best(5, || ctx.run(|cb| unsafe { ctx.dev.cmd_copy_buffer(cb, b.buf, scratch.buf, &region) }, |_| {}))?;
    let (mut cw, mut cr) = (String::from("-"), String::from("-"));
    if !b.ptr.is_null() {
        let wlen = b.size.min(64 * MIB) as usize;
        let rlen = b.size.min(16 * MIB) as usize;
        let src = vec![0x5Au8; wlen];
        let mut dst = vec![0u8; rlen];
        let mut tw = f64::MAX;
        let mut tr = f64::MAX;
        for _ in 0..3 {
            let t = Instant::now();
            // SAFETY: `b.ptr` maps at least `wlen` bytes; GPU work on `b` has completed.
            unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), b.ptr, wlen) };
            tw = tw.min(t.elapsed().as_nanos() as f64);
            let t = Instant::now();
            // SAFETY: as above, for `rlen` bytes.
            unsafe { std::ptr::copy_nonoverlapping(b.ptr.cast_const(), dst.as_mut_ptr(), rlen) };
            tr = tr.min(t.elapsed().as_nanos() as f64);
        }
        std::hint::black_box(&dst);
        cw = format!("{:.1}", wlen as f64 / tw);
        cr = format!("{:.2}", rlen as f64 / tr);
    }
    println!(
        "{name:<26} type {:<2} {:>8.1} {:>8.1} {:>8.1} {:>8} {:>8}  {}",
        b.ty, gbs(r), gbs(w), gbs(c), cw, cr, if ok { "ok" } else { "MISMATCH" }
    );
    Ok(())
}

/// E10: GB/s for each memory kind the device exposes, plus the imported section view on Windows.
pub fn e10(vk: &Vk, pd: vk::PhysicalDevice, mib: u64) -> Res<()> {
    let ctx = Ctx::new(vk, pd)?;
    let size = align_up(mib * MIB, ctx.min_import.max(64 * 1024));
    let (dl, hv, hc, cached) = (Flags::DEVICE_LOCAL, Flags::HOST_VISIBLE, Flags::HOST_COHERENT, Flags::HOST_CACHED);
    let scratch = ctx.alloc(size, &[(dl, hv), (dl, Flags::empty())])?.ok_or("no device-local type")?;
    println!("{} MiB per region; GB/s, best of 5 (CPU: best of 3)", size / MIB);
    println!("{:<26} {:<7} {:>8} {:>8} {:>8} {:>8} {:>8}  check", "memory", "", "GPU rd", "GPU wr", "copy>VR", "CPU wr", "CPU rd");
    let kinds: [(&str, &[(Flags, Flags)]); 4] = [
        ("VRAM", &[(dl, hv)]),
        ("ReBAR (DL+HV)", &[(dl | hv | hc, Flags::empty()), (dl | hv, Flags::empty())]),
        ("system, uncached", &[(hv | hc, dl | cached)]),
        ("system, cached", &[(hv | hc | cached, dl)]),
    ];
    for (name, prefs) in kinds {
        match ctx.alloc(size, prefs) {
            Ok(Some(b)) => {
                bench(&ctx, &scratch, name, &b)?;
                ctx.free(b);
            }
            Ok(None) => println!("{name:<26} absent on this device"),
            Err(e) => println!("{name:<26} {e}"),
        }
    }
    #[cfg(windows)]
    {
        let al = crate::hostmem::Aliased::new(size as usize, GUEST_LIMIT)?;
        match ctx.import(al.views[0], size) {
            Ok(b) => {
                bench(&ctx, &scratch, "imported section view", &b)?;
                ctx.free(b);
            }
            Err(e) => println!("{:<26} {e}", "imported section view"),
        }
        drop(al);
    }
    ctx.free(scratch);
    Ok(())
}

/// Heap sizes, and budgets when `VK_EXT_memory_budget` is supported.
fn heaps(vk: &Vk, pd: vk::PhysicalDevice) -> Res<(Vec<u64>, Option<Vec<u64>>)> {
    let has = vk.extensions(pd)?.iter().any(|e| e == "VK_EXT_memory_budget");
    let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let sizes = {
        let mut p = vk::PhysicalDeviceMemoryProperties2::default();
        if has {
            p = p.push_next(&mut budget);
        }
        // SAFETY: `pd` belongs to this instance; the chained struct outlives the call.
        unsafe { vk.instance.get_physical_device_memory_properties2(pd, &mut p) };
        p.memory_properties.memory_heaps_as_slice().iter().map(|h| h.size).collect::<Vec<_>>()
    };
    Ok((sizes.clone(), has.then(|| budget.heap_budget[..sizes.len()].to_vec())))
}

/// Ring check: size a non-sparse device-local host-visible ring from capabilities, then stream `frames` CPU-written
/// chunks through it with 4 frames in flight, each read by a shader through its device address and retired by a
/// timeline value.
pub fn ring(vk: &Vk, pd: vk::PhysicalDevice, chunk_mib: u64, frames: u64) -> Res<()> {
    let ctx = Ctx::new(vk, pd)?;
    let (sizes, budgets) = heaps(vk, pd)?;
    let dlhv = Flags::DEVICE_LOCAL | Flags::HOST_VISIBLE;
    let types = ctx.mem.memory_types_as_slice();
    let largest_dl = ctx.mem.memory_heaps_as_slice().iter().filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)).map(|h| h.size).max().unwrap_or(0);
    let Some(bar_heap) = types.iter().find(|t| t.property_flags.contains(dlhv)).map(|t| t.heap_index as usize) else {
        println!("RING RESULT: no device-local host-visible type; the ring falls back to system-memory staging");
        return Ok(());
    };
    let bar = sizes.get(bar_heap).copied().unwrap_or(0);
    let budget = budgets.as_ref().and_then(|b| b.get(bar_heap).copied()).unwrap_or(bar);
    let full = bar * 10 >= largest_dl * 9;
    let slab = if full { prev_pow2(budget / 16).clamp(256 * MIB, 1024 * MIB) } else { prev_pow2(bar / 2).min(1024 * MIB) };
    println!(
        "device-local host-visible heap {bar_heap}: {} MiB (budget {} MiB); largest device-local heap {} MiB -> {}",
        bar / MIB, budget / MIB, largest_dl / MIB, if full { "full ReBAR" } else { "small BAR window" }
    );
    println!("policy: ring slab = {} ({} MiB)", if full { "clamp(pow2 <= budget/16, 256 MiB, 1 GiB)" } else { "pow2 <= BAR/2" }, slab / MIB);

    let ring = ctx.alloc(slab, &[(dlhv | Flags::HOST_COHERENT, Flags::empty()), (dlhv, Flags::empty())])?.ok_or("ring type vanished")?;
    let coherent = types[ring.ty as usize].property_flags.contains(Flags::HOST_COHERENT);
    println!("ring: type {}, mapped at {:p} ({}), device address 0x{:x}, coherent {coherent}", ring.ty, ring.ptr, address_class(ring.ptr as u64), ring.addr);
    let chunk = (chunk_mib * MIB).min(slab);
    let chunks = slab / chunk;
    let words = (chunk / 4) as usize;

    let mut tinfo = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
    // SAFETY: valid create info; destroyed below.
    let sem = unsafe { ctx.dev.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut tinfo), None)? };
    let cb_info = vk::CommandBufferAllocateInfo::default().command_pool(ctx.pool).command_buffer_count(ACC_SLOTS as u32);
    // SAFETY: valid allocate info; freed with the pool.
    let cbs = unsafe { ctx.dev.allocate_command_buffers(&cb_info)? };
    let mut last_use = vec![0u64; chunks as usize];
    let mut slot_val = [0u64; ACC_SLOTS as usize];
    let mut slot_want = [[0u32; 4]; ACC_SLOTS as usize];
    let (mut blocked, mut bad, mut write_ns) = (0u64, 0u64, 0f64);
    let wait = |v: u64| -> Res<bool> {
        // SAFETY: `sem` is a live timeline semaphore.
        let now = unsafe { ctx.dev.get_semaphore_counter_value(sem)? };
        if now >= v {
            return Ok(false);
        }
        let (s, vals) = ([sem], [v]);
        // SAFETY: as above.
        unsafe { ctx.dev.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&s).values(&vals), u64::MAX)? };
        Ok(true)
    };
    let check = |slot: usize, want: [u32; 4], bad: &mut u64| {
        if ctx.fold_slot(slot as u64) != want {
            *bad += 1;
        }
    };

    for f in 1..=frames {
        let c = ((f - 1) % chunks) as usize;
        let s = ((f - 1) % ACC_SLOTS) as usize;
        if wait(last_use[c].max(slot_val[s]))? {
            blocked += 1;
        }
        if slot_val[s] > 0 {
            check(s, slot_want[s], &mut bad);
        }
        let seed = (f as u32).wrapping_mul(0x9E37_79B9);
        let mut want = [0u32; 4];
        let t = Instant::now();
        // SAFETY: chunk `c` lies inside the mapped ring and its last GPU reader has retired (waited above).
        let dst = unsafe { std::slice::from_raw_parts_mut(ring.ptr.add(c * chunk as usize).cast::<u32>(), words) };
        for (j, w) in dst.iter_mut().enumerate() {
            let v = seed ^ j as u32;
            *w = v;
            want[j & 3] ^= v;
        }
        write_ns += t.elapsed().as_nanos() as f64;
        if !coherent {
            let range = vk::MappedMemoryRange::default().memory(ring.mem).offset(c as u64 * chunk).size(chunk);
            // SAFETY: mapped memory; the chunk is MiB-aligned, so it meets nonCoherentAtomSize.
            unsafe { ctx.dev.flush_mapped_memory_ranges(&[range])? };
        }
        let cb = cbs[s];
        // SAFETY: the slot's previous submission has retired (waited above).
        unsafe {
            ctx.dev.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())?;
            ctx.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default())?;
        }
        let src = ring.addr + c as u64 * chunk;
        ctx.dispatch(cb, src, ctx.acc.addr + s as u64 * crate::ctx::ACC_SLOT, (chunk / 16) as u32, 0);
        ctx.copy_slot(cb, s as u64);
        let (one, sems, vals) = ([cb], [sem], [f]);
        let mut tl = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&vals);
        let submit = vk::SubmitInfo::default().command_buffers(&one).signal_semaphores(&sems).push_next(&mut tl);
        // SAFETY: recording ends; host writes before submission are visible to the device.
        unsafe {
            ctx.dev.end_command_buffer(cb)?;
            ctx.dev.queue_submit(ctx.queue, &[submit], vk::Fence::null())?;
        }
        last_use[c] = f;
        slot_val[s] = f;
        slot_want[s] = want;
    }
    wait(frames)?;
    for s in 0..ACC_SLOTS as usize {
        if slot_val[s] > 0 {
            check(s, slot_want[s], &mut bad);
        }
    }
    let gbs = (frames * chunk) as f64 / write_ns;
    println!("{frames} frames of {} MiB over {chunks} chunks, {ACC_SLOTS} in flight: {blocked} CPU waits blocked, {bad} frames mismatched", chunk / MIB);
    println!("CPU write into the ring (with pattern generation): {gbs:.1} GB/s");
    println!("RING RESULT: {}", if bad == 0 { "PASS (CPU writes read by the GPU through the ring's device address, retired by timeline value)" } else { "FAIL" });
    // SAFETY: all submissions have completed (waited on the final value).
    unsafe {
        ctx.dev.device_wait_idle()?;
        ctx.dev.destroy_semaphore(sem, None);
    }
    ctx.free(ring);
    Ok(())
}
