//! Heat conduction or elastic stress in a solid made of equal cubes (`streamwise/solid.py`): conjugate gradients on the GPU in 32 bits
//! (`solid.wgsl`), sped by multigrid, corrected from outside with residuals worked out in 64.
use std::{collections::HashMap, fs, path::Path, time::Instant};
use wgpu::util::DeviceExt;

fn words<const N: usize, T>(b: &[u8], f: fn([u8; N]) -> T) -> Vec<T> { b.chunks_exact(N).map(|c| f(c.try_into().unwrap())).collect() }

pub async fn run(dir: &Path, p: &HashMap<String, f64>, most: usize, tol: f64) -> Result<(), String> {
    let n = p["corners"] as usize;
    let levels = p["levels"] as usize;
    let count: Vec<usize> = (0..levels).map(|l| p[&format!("corners{l}")] as usize).collect();
    let load = |f: &str, want: usize| -> Result<Vec<u8>, String> {
        let b = fs::read(dir.join(f)).map_err(|e| format!("{f}: {e}"))?;
        if b.len() != want { return Err(format!("{f}: {} bytes, not {want}", b.len())); }
        Ok(b)
    };
    let (nb, ec, dg, mi) = (load("near0.bin", n * 108)?, load("cube0.bin", n * 32)?, load("hold0.bin", n * 16)?, load("inv0.bin", n * 16)?);
    let k = words(&load("k.bin", 24 * 24 * 8)?, f64::from_le_bytes);                         // row by row: corner, direction; corner, direction
    let f = words(&load("load.bin", n * 24)?, f64::from_le_bytes);
    let mut x = words(&load("x0.bin", n * 24)?, f64::from_le_bytes);
    let (vb, ve, vd, vm) = (words(&nb, u32::from_le_bytes), words(&ec, f32::from_le_bytes), words(&dg, f32::from_le_bytes), words(&mi, f32::from_le_bytes));

    let inst = wgpu::Instance::default();
    let ad = inst.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() })
        .await.map_err(|e| format!("no GPU: {e}"))?;
    let (dev, queue) = ad.request_device(&wgpu::DeviceDescriptor { required_limits: ad.limits(), ..Default::default() }).await.map_err(|e| e.to_string())?;
    let (g1, g2) = (n.div_ceil(256), n.div_ceil(256).div_ceil(256));
    if g2 > 256 { return Err("too many corners".into()); }
    let mut uni: Vec<u8> = vec![];
    for v in [n as u32, g1 as u32, g2 as u32, *count.get(1).unwrap_or(&0) as u32] { uni.extend(v.to_le_bytes()); }
    for a in 0..8 { for b in 0..8 { for c in 0..3 { for r in 0..4 { uni.extend((if r < 3 { k[(3 * a + r) * 24 + 3 * b + c] as f32 } else { 0.0 }).to_le_bytes()); } } } }
    use wgpu::BufferUsages as Bu;
    let st = Bu::STORAGE | Bu::COPY_SRC | Bu::COPY_DST;
    let put = |b: &[u8], u| dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: b, usage: u });
    let blank = |b: usize, u| dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: b as u64, usage: u, mapped_at_creation: false });
    let z = blank(n * 16, st);
    let no = |b: usize| blank(b, st);
    let bufs = [put(&uni, Bu::UNIFORM), put(&nb, st), put(&ec, st), put(&dg, st), put(&mi, st), blank(n * 16, st), blank(n * 16, st), blank(n * 16, st),
        blank(n * 16, st), blank((g1 + g2 + 1) * 4, st), blank(32, st),
        z.clone(), no(16), no(16), no(16), no(16)];
    drop((nb, ec, dg, mi));
    // every level's own: size, stiffness, links; load, answer, scratch
    let vecs: Vec<[wgpu::Buffer; 3]> = (0..levels).map(|l| if l == 0 { [bufs[6].clone(), z.clone(), no(n * 16)] } else { [0; 3].map(|_| no(count[l] * 16)) }).collect();
    let mut sets: Vec<Vec<wgpu::Buffer>> = vec![];
    for l in 0..levels {
        let m = count[l];
        let last = l + 1 == levels;
        let mut u = uni.clone();
        for (i, v) in [m as u32, 0, 0, if last { 0 } else { count[l + 1] as u32 }].iter().enumerate() { u[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes()); }
        let own = |f: &str, b: usize| -> Result<wgpu::Buffer, String> { Ok(put(&load(&format!("{f}{l}.bin"), m * b)?, st)) };
        let (nr, cu, ho, iv) = if l == 0 { (bufs[1].clone(), bufs[2].clone(), bufs[3].clone(), bufs[4].clone()) } else { (own("near", 108)?, own("cube", 32)?, own("hold", 16)?, own("inv", 16)?) };
        let (pa, ch, dc, rc) = if last { (no(16), no(16), no(16), no(16)) } else {
            (own("parents", 32)?, put(&load(&format!("children{l}.bin"), count[l + 1] * 108)?, st), vecs[l + 1][1].clone(), vecs[l + 1][0].clone()) };
        sets.push(vec![put(&u, Bu::UNIFORM), nr, cu, ho, iv, no(16), vecs[l][0].clone(), vecs[l][1].clone(), vecs[l][2].clone(), no(16), no(32), no(16), pa, ch, dc, rc]);
    }
    let sh = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(include_str!("solid.wgsl").into()) });
    let ent: Vec<_> = (0..16u32).map(|b| wgpu::BindGroupLayoutEntry { binding: b, visibility: wgpu::ShaderStages::COMPUTE, count: None,
        ty: wgpu::BindingType::Buffer { has_dynamic_offset: false, min_binding_size: None,
            ty: if b == 0 { wgpu::BufferBindingType::Uniform } else { wgpu::BufferBindingType::Storage { read_only: b < 5 || b == 12 || b == 13 } } } }).collect();
    let bl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &ent });
    let pl = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[&bl], push_constant_ranges: &[] });
    let bind = |bufs: &[wgpu::Buffer]| dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &bl,
        entries: &bufs.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect::<Vec<_>>() });
    let bg = bind(&bufs);
    let level: Vec<_> = sets.iter().map(|s| bind(s)).collect();
    let pipe = |name: &str, w: f64| dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(name), layout: Some(&pl), module: &sh,
        entry_point: Some(name), cache: None, compilation_options: wgpu::PipelineCompilationOptions { constants: &[(if name == "relax" || name == "begin" { "W" } else { "WHAT" }, w)], ..Default::default() } });
    let (apply, walk, turn) = (pipe("apply", 0.0), pipe("walk", 0.0), pipe("turn", 0.0));
    let dots = [0.0, 1.0, 2.0, 3.0].map(|w| pipe("dots", w));
    let number = [0.0, 1.0, 2.0].map(|w| pipe("number", w));
    let (down, up) = (pipe("down", 0.0), pipe("up", 0.0));
    // Chebyshev's steps for all that lives between top / span and top: 4 a side on the way, many at the bottom,
    // in Lebedev and Finogenov's order, or what one step swells the next would swell again
    let top = p["most"];
    let steps = |k: usize, span: f64| -> Vec<(wgpu::ComputePipeline, wgpu::ComputePipeline)> { {
        let mut order = vec![1usize];
        while order.len() < k { let m = 4 * order.len(); order = order.iter().flat_map(|&i| [i, m - i]).collect(); }
        order.into_iter().map(|i| {
        let w = 1.0 / (0.5 * top * (1.0 + 1.0 / span) + 0.5 * top * (1.0 - 1.0 / span) * (std::f64::consts::PI * i as f64 / (2 * k) as f64).cos());
        (pipe("begin", w), pipe("relax", w)) }).collect() } };
    let (some, many) = (steps(4, 12.0), steps(32, 300.0));
    let go = |ps: &mut wgpu::ComputePass, pi: &wgpu::ComputePipeline, g: usize| {
        ps.set_pipeline(pi);
        let g = g as u32;
        if g <= 65535 { ps.dispatch_workgroups(g, 1, 1) } else { ps.dispatch_workgroups(65535, g.div_ceil(65535), 1) }
    };
    let sum = |ps: &mut wgpu::ComputePass, what: usize, then: usize| {
        go(ps, &dots[what], g1); go(ps, &dots[2], g2); go(ps, &dots[3], 1); go(ps, &number[then], 1);
    };
    let tidy = |ps: &mut wgpu::ComputePass| {                                             // z = about A^-1 r, the same symmetric way each time
        let g = |l: usize| count[l].div_ceil(64);
        for l in 0..levels {
            ps.set_bind_group(0, &level[l], &[]);
            for (i, (b, r)) in (if l + 1 == levels { &many } else { &some }).iter().enumerate() {
                if i == 0 { go(ps, b, g(l)); } else { go(ps, &apply, g(l)); go(ps, r, g(l)); }
            }
            if l + 1 < levels { go(ps, &apply, g(l)); go(ps, &down, g(l + 1)); }
        }
        for l in (0..levels.saturating_sub(1)).rev() {
            ps.set_bind_group(0, &level[l], &[]);
            go(ps, &up, g(l));
            for (_, r) in &some { go(ps, &apply, g(l)); go(ps, r, g(l)); }
        }
        ps.set_bind_group(0, &bg, &[]);
    };
    let fetch = |b: &wgpu::Buffer, n: usize| -> Vec<f32> {
        let r = blank(n, Bu::MAP_READ | Bu::COPY_DST);
        let mut e = dev.create_command_encoder(&Default::default());
        e.copy_buffer_to_buffer(b, 0, &r, 0, n as u64);
        queue.submit([e.finish()]);
        r.slice(..).map_async(wgpu::MapMode::Read, |x| x.unwrap());
        dev.poll(wgpu::PollType::Wait).unwrap();
        let v = words(&r.slice(..).get_mapped_range(), f32::from_le_bytes);
        v
    };
    // what is left over, in 64 bits, at the corners free to move; and its size against the load's as the solver weighs them
    let left = |x: &[f64]| -> Vec<f64> {
        let mut r = vec![0f64; 3 * n];
        let part = n.div_ceil(6).max(1);
        std::thread::scope(|s| for (w, out) in r.chunks_mut(3 * part).enumerate() {
            let (vb, ve, vd, vm, k, f) = (&vb, &ve, &vd, &vm, &k, &f);
            s.spawn(move || for (j, o) in out.chunks_mut(3).enumerate() {
                let c = w * part + j;
                let mut y = [0f64; 3];
                for d in 0..3 { y[d] = vd[4 * c + d] as f64 * x[3 * c + d]; }
                for e in 0..8 {
                    let s = ve[8 * c + e] as f64;
                    if s == 0.0 { continue; }
                    let (a, at) = (7 - e, (e & 1) + 3 * ((e >> 1) & 1) + 9 * (e >> 2));
                    for b in 0..8 {
                        let m = vb[27 * c + at + (b & 1) + 3 * ((b >> 1) & 1) + 9 * (b >> 2)] as usize;
                        for d in 0..3 { for t in 0..3 { y[d] += s * k[(3 * a + d) * 24 + 3 * b + t] * x[3 * m + t]; } }
                    }
                }
                for d in 0..3 { o[d] = if vm[4 * c + d] > 0.0 { f[3 * c + d] - y[d] } else { 0.0 }; }
            });
        });
        r
    };
    let size = |r: &[f64]| (0..n).map(|c| (0..3).map(|d| r[3 * c + d].powi(2) * vm[4 * c + d] as f64).sum::<f64>()).sum::<f64>().sqrt();
    let given = |x: &[f64]| (0..n).any(|c| (0..3).any(|d| x[3 * c + d] != 0.0));
    let mut r = left(&x);
    // a start that is given is where the residual is measured from, unless the case says the load is (`by_load`): a warm start of the
    // same problem, a little changed, should stop where a cold one would, not be driven as far again
    let start = size(&if given(&x) && !p.contains_key("by_load") { r.clone() } else { f.clone() }).max(1e-300);
    let (clock, mut done, mut rel, mut round) = (Instant::now(), 0usize, size(&r) / start, 0);
    while rel > tol && done < most {
        let big = r.iter().fold(0f64, |m, v| m.max(v.abs()));
        let small: Vec<u8> = r.chunks_exact(3).flat_map(|v| [v[0], v[1], v[2], 0.0]).flat_map(|v| ((v / big) as f32).to_le_bytes()).collect();
        queue.write_buffer(&bufs[6], 0, &small);
        let mut e = dev.create_command_encoder(&Default::default());
        e.clear_buffer(&bufs[5], 0, None); e.clear_buffer(&bufs[7], 0, None); e.clear_buffer(&bufs[10], 0, None);
        { let mut ps = e.begin_compute_pass(&Default::default()); tidy(&mut ps); sum(&mut ps, 1, 2); go(&mut ps, &turn, n.div_ceil(64)); }
        queue.submit([e.finish()]);
        let first = fetch(&bufs[10], 32)[0] as f64;
        let aim = (0.3 * tol / rel).max(2e-5);                                               // 32 bits carry each round about this far
        let batch = (4_000_000 / n.max(1)).clamp(1, 10);
        let mut best = 1.0;
        loop {
            let mut e = dev.create_command_encoder(&Default::default());
            for _ in 0..batch {
                let mut ps = e.begin_compute_pass(&Default::default());
                ps.set_bind_group(0, &bg, &[]);
                go(&mut ps, &apply, n.div_ceil(64)); sum(&mut ps, 0, 0); go(&mut ps, &walk, n.div_ceil(64));
                tidy(&mut ps); sum(&mut ps, 1, 1); go(&mut ps, &turn, n.div_ceil(64));
            }
            queue.submit([e.finish()]);
            done += batch;
            let now = (fetch(&bufs[10], 32)[0] as f64 / first).sqrt();
            if std::env::var("STREAMWISE_TALK").is_ok() { eprintln!("  round {round} after {done}: {now:.2e} of {rel:.1e}, {:.1} s", clock.elapsed().as_secs_f64()); }
            if !now.is_finite() { return Err("the solve broke down: is any piece of the solid held by nothing?".into()); }
            best = f64::min(best, now);
            if now < aim || done >= most { break; }
        }
        let d = fetch(&bufs[5], n * 16);
        for c in 0..n { for j in 0..3 { x[3 * c + j] += big * d[4 * c + j] as f64; } }
        r = left(&x);
        let was = rel;
        rel = size(&r) / start;
        round += 1;
        if rel > 0.7 * was && rel > tol { return Err(format!("the solve stalled at {rel:.1e} of the load after {done} rounds")); }
    }
    fs::write(dir.join("x.bin"), x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).map_err(|e| e.to_string())?;
    println!("{n} corners, {done} iterations in {round} rounds, left {rel:.1e}, {:.1} s", clock.elapsed().as_secs_f64());
    if rel > tol { return Err(format!("not settled: {rel:.1e} of the load left after {done} iterations")); }
    Ok(())
}
