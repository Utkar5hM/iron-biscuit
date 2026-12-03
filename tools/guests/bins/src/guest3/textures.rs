//! Scenarios 4 to 6: textures streamed through storage (linear footprints or tiled surfaces) and then sampled on
//! DIRECT, every texel of every mip (of the first, middle and last depth slice of a 3D one).

use crate::d3d::{self, Obj};
use crate::draws::Recorder;
use crate::gpu::{Gpu, SAMPLED};
use crate::scenes::Io;
use crate::storage::{self as ds, Dest};
use crate::{Failed, data, ensure, hr, note};
use biscuit_guests::slice8::*;
use core::ptr::null_mut;

/// Visits every sampled plane of `t`: (mip, plane, extent, the depth slice of a 3D level).
fn each_plane(t: &Tex, mut f: impl FnMut(u32, u32, [u32; 2], Option<(u32, u32)>)) {
    for m in 0..t.mips {
        let size = [mip_dim(t.width, m), mip_dim(t.height, m)];
        let depth = mip_dim(t.depth, m);
        for k in 0..planes(t.depth) {
            f(m, k, size, (t.depth > 1).then(|| (plane_z(depth, k), depth)));
        }
    }
}

/// Samples every plane of the textures `pick` selects in one list; `each` is called with (texture, `tex_sub`, first
/// word, words).
fn sample(g: &mut Gpu, list: &[Tex], views: &[Obj; MAX_TEX], pick: impl Fn(&Tex) -> bool, mut each: impl FnMut(usize, u32, u32, u32)) -> Result<(), Failed> {
    let mut words = 0u32;
    for t in list.iter().filter(|t| pick(t)) {
        each_plane(t, |_, _, [w, h], _| words += w * h);
    }
    ensure!(u64::from(words) * 4 <= SAMPLED);
    if words == 0 {
        return Ok(());
    }
    // Descriptors are written before the list (no list is in flight): the recording span holds list calls only.
    for (i, _) in list.iter().enumerate().filter(|(_, t)| pick(t)) {
        g.views(i as u32, views[i]);
    }
    let (sampled, readback) = (g.sampled, g.readback);
    g.run(REC_DISPATCH, |g, l| {
        let (mut at, mut dispatches) = (0, 0);
        for (i, t) in list.iter().enumerate().filter(|(_, t)| pick(t)) {
            each_plane(t, |m, _, [w, h], slice| {
                g.sample(l, i as u32, [w, h], m, slice, at);
                at += w * h;
                dispatches += 1;
            });
        }
        d3d::copy_buffer(l, readback, 0, sampled, 0, u64::from(words) * 4);
        dispatches + 1
    })?;
    let mut at = 0;
    for (i, t) in list.iter().enumerate().filter(|(_, t)| pick(t)) {
        each_plane(t, |m, k, [w, h], _| {
            each(i, tex_sub(m, k), at, w * h);
            at += w * h;
        });
    }
    Ok(())
}

/// Streams the textures of `scenario` and hands the host what DIRECT samples from them.
pub fn stream(g: &mut Gpu, io: &mut Io, h: &Host3, scenario: u32, rec: &Recorder) -> Result<(), Failed> {
    ensure!(h.n_textures as usize <= MAX_TEX);
    // SAFETY: the host passes `n_textures` descriptions that live for the whole call.
    let list = unsafe { core::slice::from_raw_parts(h.textures, h.n_textures as usize) };
    let mine = |t: &Tex| t.scenario == scenario;
    let mut views: [Obj; MAX_TEX] = [null_mut(); MAX_TEX];
    for (i, t) in list.iter().enumerate().filter(|(_, t)| mine(t)) {
        let dimension = if t.depth > 1 { 4 } else { 3 };
        let desc = d3d::ResDesc { dimension, alignment: 0, width: u64::from(t.width), height: t.height, depth: t.depth as u16, mips: t.mips as u16, format: t.dxgi, samples: 1, quality: 0, layout: 0, flags: 0 };
        views[i] = g.committed(d3d::HEAP_DEFAULT, &desc)?;
    }
    // DIRECT owns these first (their content is not looked at): the lanes must take them over.
    sample(g, list, &views, |t| mine(t) && t.presample != 0, |_, _, _, _| {})?;

    let q = io.queue(g, 256)?;
    let mut tiled = null_mut();
    hr!(d3d::query(q, &ds::IID_BISCUIT_QUEUE, &mut tiled));
    g.keep(tiled)?;
    let streamed_from = crate::gpu::qpc();
    for (i, t) in list.iter().enumerate().filter(|(_, t)| mine(t)) {
        let dest = if t.kind == KIND_REGION { Dest::Region(views[i], 0, t.width, t.height) } else { Dest::Multi(views[i]) };
        let r = io.whole(g, &t.asset, dest)?;
        if t.kind == KIND_TILED {
            hr!(ds::enqueue_tiled(tiled, &r, &t.tile));
        } else {
            ds::enqueue(q, &r);
        }
        ds::enqueue_status(q, io.status, i as u32);
    }
    io.finish(g, q)?;
    for (i, _) in list.iter().enumerate().filter(|(_, t)| mine(t)) {
        ensure!(ds::is_complete(io.status, i as u32));
        note(N3_TEX_STATUS, i as u64, u64::from(ds::status_hr(io.status, i as u32) as u32));
    }
    let mapped = g.mapped;
    sample(g, list, &views, mine, |i, sub, at, n| data(D_TEX, i as u32, sub, mapped.wrapping_add(at as usize * 4), u64::from(n) * 4))?;
    if let (Some(from), Some(to)) = (streamed_from, crate::gpu::qpc()) {
        note(N3_STREAM_SAMPLE, u64::from(scenario), (to - from) as u64);
    }
    ds::close_queue(q);
    // Spec 21 R1: the 2D textures just streamed, drawn (their SRVs were written by the sampling above).
    let mut tables = [0u64; MAX_TEX];
    let mut n = 0;
    for (i, _) in list.iter().enumerate().filter(|(_, t)| mine(t) && t.depth == 1) {
        tables[n] = g.table(i as u32);
        n += 1;
    }
    rec.pass(g, &tables[..n])
}
