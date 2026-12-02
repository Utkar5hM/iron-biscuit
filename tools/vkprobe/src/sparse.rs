//! E1 (sparse buffer + device address + mapped device-local host-visible memory) and E4 (mapping addresses).
//!
//! E1 checks, with no shaders: (1) which memory types a sparse BDA buffer accepts; (2) that CPU writes to mapped
//! memory are read by the GPU through the sparse binding (a GPU copy into a readback buffer); (3) aliasing two
//! buffer pages onto one memory page; (4) that a CPU write made after binding is visible without any copy.
//! A shader-side device-address read is left for Slice 1 (it needs SPIR-V, which this probe does not carry).

use crate::Res;
use crate::vk::{Vk, address_class};
use ash::vk;

const PAGE: u64 = 64 * 1024;

/// Sparse features the device supports.
#[derive(Clone, Copy, Debug)]
struct Sparse {
    binding: bool,
    residency_buffer: bool,
    aliased: bool,
    bda: bool,
}

/// Creates a device with one queue; with `sparse`, the queue family must support sparse binding.
fn create_device(vk: &Vk, pd: vk::PhysicalDevice, sparse: bool) -> Res<(ash::Device, vk::Queue, u32, Sparse)> {
    let inst = &vk.instance;
    let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut feats = vk::PhysicalDeviceFeatures2::default().push_next(&mut f12);
    // SAFETY: `pd` belongs to this instance; the chained struct outlives the call.
    unsafe { inst.get_physical_device_features2(pd, &mut feats) };
    let f = feats.features;
    let caps = Sparse {
        binding: f.sparse_binding != 0,
        residency_buffer: f.sparse_residency_buffer != 0,
        aliased: f.sparse_residency_aliased != 0,
        bda: f12.buffer_device_address != 0,
    };
    // SAFETY: as above.
    let families = unsafe { inst.get_physical_device_queue_family_properties(pd) };
    let need = if sparse { vk::QueueFlags::SPARSE_BINDING } else { vk::QueueFlags::empty() };
    let usable = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER;
    let family = families
        .iter()
        .position(|q| q.queue_flags.contains(need) && q.queue_flags.intersects(usable))
        .ok_or("no queue family with the required flags")? as u32;

    let core = vk::PhysicalDeviceFeatures::default()
        .sparse_binding(sparse && caps.binding)
        .sparse_residency_buffer(sparse && caps.residency_buffer)
        .sparse_residency_aliased(sparse && caps.aliased);
    let mut en12 = vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(caps.bda);
    let mut en = vk::PhysicalDeviceFeatures2::default().features(core).push_next(&mut en12);
    let prio = [1.0f32];
    let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&prio)];
    let info = vk::DeviceCreateInfo::default().queue_create_infos(&queues).push_next(&mut en);
    // SAFETY: all create-info structs outlive the call; the device is destroyed by the caller.
    let device = unsafe { inst.create_device(pd, &info, None)? };
    // SAFETY: queue 0 of `family` was requested above.
    let queue = unsafe { device.get_device_queue(family, 0) };
    Ok((device, queue, family, caps))
}

/// Index of the first type in `bits` that has all of `want` (most specific preference first).
fn pick_type(mem: &vk::PhysicalDeviceMemoryProperties, bits: u32, prefs: &[vk::MemoryPropertyFlags]) -> Option<u32> {
    prefs.iter().find_map(|want| {
        mem.memory_types_as_slice()
            .iter()
            .enumerate()
            .find(|(i, t)| bits & (1 << i) != 0 && t.property_flags.contains(*want))
            .map(|(i, _)| i as u32)
    })
}

/// Fills `words` u32 values at `ptr` with `tag | index`.
///
/// # Safety
/// `ptr` must point to at least `words * 4` mapped, writable bytes that no GPU work is accessing.
unsafe fn fill(ptr: *mut u8, words: usize, tag: u32) {
    // SAFETY: guaranteed by the caller.
    let slice = unsafe { std::slice::from_raw_parts_mut(ptr.cast::<u32>(), words) };
    for (i, w) in slice.iter_mut().enumerate() {
        *w = tag | i as u32;
    }
}

/// Counts words at `ptr` that differ from `tag | index`.
///
/// # Safety
/// `ptr` must point to at least `words * 4` mapped bytes whose producing GPU work has completed.
unsafe fn mismatches(ptr: *const u8, words: usize, tag: u32) -> usize {
    // SAFETY: guaranteed by the caller.
    let slice = unsafe { std::slice::from_raw_parts(ptr.cast::<u32>(), words) };
    slice.iter().enumerate().filter(|(i, w)| **w != tag | *i as u32).count()
}

/// E1 experiment. Prints each step and a final RESULT line.
pub fn e1(vk: &Vk, pd: vk::PhysicalDevice) -> Res<()> {
    let (dev, queue, family, caps) = create_device(vk, pd, true)?;
    println!("E1 features: {caps:?}, queue family {family}");
    if !caps.binding || !caps.bda {
        println!("E1 RESULT: FAIL, sparseBinding or bufferDeviceAddress unsupported");
        // SAFETY: no child objects exist yet.
        unsafe { dev.destroy_device(None) };
        return Ok(());
    }
    // SAFETY: `pd` belongs to this instance.
    let mem = unsafe { vk.instance.get_physical_device_memory_properties(pd) };
    let mut flags = vk::BufferCreateFlags::SPARSE_BINDING;
    if caps.residency_buffer {
        flags |= vk::BufferCreateFlags::SPARSE_RESIDENCY;
    }
    if caps.aliased {
        flags |= vk::BufferCreateFlags::SPARSE_ALIASED;
    }
    let usage = vk::BufferUsageFlags::TRANSFER_SRC
        | vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    let make = |size| vk::BufferCreateInfo::default().size(size).usage(usage).flags(flags);
    // SAFETY: valid create info; destroyed below.
    let mut buf = unsafe { dev.create_buffer(&make(2 * PAGE), None)? };
    // SAFETY: `buf` is a live buffer of `dev`.
    let mut req = unsafe { dev.get_buffer_memory_requirements(buf) };
    let page = PAGE.max(req.alignment);
    if page != PAGE {
        // SAFETY: `buf` is unused; recreated with an alignment-sized page.
        unsafe { dev.destroy_buffer(buf, None) };
        // SAFETY: valid create info.
        buf = unsafe { dev.create_buffer(&make(2 * page), None)? };
        // SAFETY: live buffer.
        req = unsafe { dev.get_buffer_memory_requirements(buf) };
    }
    println!("sparse buffer: flags {flags:?}, alignment {} B, page used {page} B", req.alignment);
    for (i, t) in mem.memory_types_as_slice().iter().enumerate() {
        if req.memory_type_bits & (1 << i) != 0 {
            println!("  accepts type {i}: {:?}", t.property_flags);
        }
    }
    let dl_hv = vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE;
    let prefs = [dl_hv | vk::MemoryPropertyFlags::HOST_COHERENT, dl_hv];
    let Some(ty) = pick_type(&mem, req.memory_type_bits, &prefs) else {
        println!("E1 RESULT: NO device-local host-visible type is accepted by a sparse BDA buffer (M1 needs the fallback)");
        // SAFETY: nothing uses `buf`.
        unsafe { dev.destroy_buffer(buf, None) };
        // SAFETY: all children destroyed.
        unsafe { dev.destroy_device(None) };
        return Ok(());
    };
    let coherent = mem.memory_types[ty as usize].property_flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT);
    println!("using type {ty} (coherent: {coherent})");

    let mut alloc_flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    let alloc = vk::MemoryAllocateInfo::default().allocation_size(2 * page).memory_type_index(ty).push_next(&mut alloc_flags);
    // SAFETY: valid allocate info; freed below.
    let memory = unsafe { dev.allocate_memory(&alloc, None)? };
    // SAFETY: host-visible memory, mapped once, unmapped below.
    let ptr = unsafe { dev.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())? }.cast::<u8>();
    println!("E4 note: this mapping is at {ptr:p} ({})", address_class(ptr as u64));
    let words = (page / 4) as usize;
    let flush = |dev: &ash::Device| -> Res<()> {
        if !coherent {
            let range = vk::MappedMemoryRange::default().memory(memory).offset(0).size(vk::WHOLE_SIZE);
            // SAFETY: `memory` is mapped; WHOLE_SIZE satisfies the nonCoherentAtomSize rules.
            unsafe { dev.flush_mapped_memory_ranges(&[range])? };
        }
        Ok(())
    };
    // SAFETY: two pages are mapped and no GPU work exists yet.
    unsafe {
        fill(ptr, words, 0xA500_0000);
        fill(ptr.add(page as usize), words, 0x5A00_0000);
    }
    flush(&dev)?;

    let second = if caps.aliased { 0 } else { page };
    let binds = [
        vk::SparseMemoryBind::default().resource_offset(0).size(page).memory(memory).memory_offset(0),
        vk::SparseMemoryBind::default().resource_offset(page).size(page).memory(memory).memory_offset(second),
    ];
    let buffer_binds = [vk::SparseBufferMemoryBindInfo::default().buffer(buf).binds(&binds)];
    // SAFETY: valid create info; destroyed below.
    let sem = unsafe { dev.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)? };
    let sems = [sem];
    let bind = vk::BindSparseInfo::default().buffer_binds(&buffer_binds).signal_semaphores(&sems);
    // SAFETY: the queue supports sparse binding; all referenced objects are live.
    unsafe { dev.queue_bind_sparse(queue, &[bind], vk::Fence::null())? };
    // SAFETY: the buffer was created with SHADER_DEVICE_ADDRESS usage and BDA is enabled.
    let bda = unsafe { dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf)) };
    println!("bound 2 pages (second page {}); buffer device address 0x{bda:x}", if caps.aliased { "aliased onto the first" } else { "separate" });

    // Readback buffer in host-visible coherent memory.
    let rb_info = vk::BufferCreateInfo::default().size(2 * page).usage(vk::BufferUsageFlags::TRANSFER_DST);
    // SAFETY: valid create info.
    let rb = unsafe { dev.create_buffer(&rb_info, None)? };
    // SAFETY: live buffer.
    let rb_req = unsafe { dev.get_buffer_memory_requirements(rb) };
    let hv_hc = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let rb_ty = pick_type(&mem, rb_req.memory_type_bits, &[hv_hc | vk::MemoryPropertyFlags::HOST_CACHED, hv_hc])
        .ok_or("no host-coherent type for the readback buffer")?;
    let rb_alloc = vk::MemoryAllocateInfo::default().allocation_size(rb_req.size).memory_type_index(rb_ty);
    // SAFETY: valid allocate info.
    let rb_mem = unsafe { dev.allocate_memory(&rb_alloc, None)? };
    // SAFETY: fresh buffer and memory of matching requirements.
    unsafe { dev.bind_buffer_memory(rb, rb_mem, 0)? };
    // SAFETY: host-visible memory.
    let rb_ptr = unsafe { dev.map_memory(rb_mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())? }.cast::<u8>();

    let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(family);
    // SAFETY: valid create info.
    let pool = unsafe { dev.create_command_pool(&pool_info, None)? };
    let cb_info = vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1);
    // SAFETY: valid allocate info.
    let cb = *unsafe { dev.allocate_command_buffers(&cb_info)? }.first().ok_or("no command buffer")?;
    // SAFETY: `cb` is in the initial state; the copy regions lie inside both buffers.
    unsafe {
        dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default())?;
        dev.cmd_copy_buffer(cb, buf, rb, &[vk::BufferCopy::default().size(2 * page)]);
        dev.end_command_buffer(cb)?;
    }
    // SAFETY: valid create info.
    let fence = unsafe { dev.create_fence(&vk::FenceCreateInfo::default(), None)? };
    let cbs = [cb];
    let stages = [vk::PipelineStageFlags::TRANSFER];
    let first = vk::SubmitInfo::default().wait_semaphores(&sems).wait_dst_stage_mask(&stages).command_buffers(&cbs);
    // SAFETY: the submission waits on the bind's semaphore, so the copy sees the new binding.
    unsafe {
        dev.queue_submit(queue, &[first], fence)?;
        dev.wait_for_fences(&[fence], true, u64::MAX)?;
    }
    let tag1 = if caps.aliased { 0xA500_0000 } else { 0x5A00_0000 };
    // SAFETY: the copy has completed (fence waited) and the readback memory is coherent.
    let bad1 = unsafe { mismatches(rb_ptr, words, 0xA500_0000) + mismatches(rb_ptr.add(page as usize), words, tag1) };
    println!("step 1, GPU copy through the sparse binding: {} mismatched words", bad1);

    // SAFETY: the GPU work has completed; the CPU rewrites page 0 after binding, with no copy.
    unsafe { fill(ptr, words, 0xC300_0000) };
    flush(&dev)?;
    let again = vk::SubmitInfo::default().command_buffers(&cbs);
    // SAFETY: the fence is reset before reuse; the command buffer is not one-time-submit.
    unsafe {
        dev.reset_fences(&[fence])?;
        dev.queue_submit(queue, &[again], fence)?;
        dev.wait_for_fences(&[fence], true, u64::MAX)?;
    }
    let tag2 = if caps.aliased { 0xC300_0000 } else { 0x5A00_0000 };
    // SAFETY: as for step 1.
    let bad2 = unsafe { mismatches(rb_ptr, words, 0xC300_0000) + mismatches(rb_ptr.add(page as usize), words, tag2) };
    println!("step 2, CPU write after bind seen by the GPU: {} mismatched words", bad2);
    let verdict = if bad1 == 0 && bad2 == 0 { "PASS" } else { "FAIL" };
    println!("E1 RESULT: {verdict} (type {ty}, aliased {}, coherent {coherent})", caps.aliased);

    // SAFETY: all GPU work has completed; objects are destroyed children-first.
    unsafe {
        dev.device_wait_idle()?;
        dev.destroy_fence(fence, None);
        dev.destroy_command_pool(pool, None);
        dev.destroy_semaphore(sem, None);
        dev.destroy_buffer(rb, None);
        dev.free_memory(rb_mem, None);
        dev.destroy_buffer(buf, None);
        dev.free_memory(memory, None);
        dev.destroy_device(None);
    }
    Ok(())
}

/// E4 experiment: allocate and map `count` blocks of `mib` MiB from every host-visible type; print the addresses.
pub fn e4(vk: &Vk, pd: vk::PhysicalDevice, mib: u64, count: usize) -> Res<()> {
    let (dev, _queue, _family, _caps) = create_device(vk, pd, false)?;
    // SAFETY: `pd` belongs to this instance.
    let mem = unsafe { vk.instance.get_physical_device_memory_properties(pd) };
    for (i, t) in mem.memory_types_as_slice().iter().enumerate() {
        if !t.property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
            continue;
        }
        println!("type {i} {:?}:", t.property_flags);
        let mut live = Vec::new();
        for _ in 0..count {
            let info = vk::MemoryAllocateInfo::default().allocation_size(mib << 20).memory_type_index(i as u32);
            // SAFETY: valid allocate info; freed below.
            let memory = match unsafe { dev.allocate_memory(&info, None) } {
                Ok(m) => m,
                Err(err) => {
                    println!("  allocation of {mib} MiB failed: {err}");
                    break;
                }
            };
            // SAFETY: host-visible memory, mapped once.
            match unsafe { dev.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) } {
                Ok(p) => println!("  {mib} MiB mapped at {p:p} ({})", address_class(p as u64)),
                Err(err) => println!("  map failed: {err}"),
            }
            live.push(memory);
        }
        for memory in live {
            // SAFETY: no GPU work used this memory; freeing implicitly unmaps.
            unsafe { dev.free_memory(memory, None) };
        }
    }
    // SAFETY: all children destroyed.
    unsafe { dev.destroy_device(None) };
    Ok(())
}
