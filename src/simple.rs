//! Liquid (or slow gas), steady or in time, on the meshes of `streamwise/mesh3.py` by SIMPLE (`simple.wgsl` after `liquid.wgsl`), with one pressure solve
//! for the whole mesh each round (`amg.wgsl`). Steady: rounds until nothing moves. `timed` in the case: steps of one length for every cell, a few
//! rounds in each, END and SAVE in ms and CFL as in `main.rs`. The coarse meshes are gathered here from the links' own strengths, now and again.
use std::{collections::HashMap, fs, io::Write, path::Path, time::Instant};
use wgpu::util::DeviceExt;

const NONE: u32 = u32::MAX;

/// One level's mesh: links of each cell with their strengths, and the cells' own; who belongs to whom one level up.
struct Level { start: Vec<u32>, link: Vec<(u32, f32)>, diag: Vec<f32>, parent: Vec<u32>, children: Vec<[u32; 4]> }

/// Pairs along the strongest links: whom each cell joins, and how many there are.
fn pairs(l: &Level) -> (Vec<u32>, usize) {
    let n = l.diag.len();
    let (mut to, mut count) = (vec![NONE; n], 0u32);
    for i in 0..n {
        if to[i] != NONE { continue; }
        let row = &l.link[l.start[i] as usize..l.start[i + 1] as usize];
        let (mut best, mut own) = (NONE, 0f32);
        let top = row.iter().filter(|k| k.0 as usize != i).fold(0f32, |m, k| m.max(k.1));
        for &(j, s) in row { if j as usize != i && to[j as usize] == NONE && s > own { best = j; own = s; } }
        to[i] = count;
        if best != NONE && own >= 0.25 * top { to[best as usize] = count; }
        count += 1;
    }
    (to, count as usize)
}

fn gather(l: &Level, to: &[u32], n: usize) -> Level {
    let mut who = vec![[NONE; 4]; n];
    for (c, &a) in to.iter().enumerate() { let s = who[a as usize].iter_mut().find(|v| **v == NONE).unwrap(); *s = c as u32; }
    let (mut start, mut link, mut diag, mut at) = (vec![0u32], vec![], vec![0f32; n], vec![usize::MAX; n]);
    for a in 0..n {
        let first = link.len();
        let mut d = 0f64;
        for &c in who[a].iter().filter(|c| **c != NONE) {
            d += l.diag[c as usize] as f64;
            for &(j, s) in &l.link[l.start[c as usize] as usize..l.start[c as usize + 1] as usize] {
                let b = to[j as usize] as usize;
                if b == a { d -= s as f64; continue; }
                if at[b] == usize::MAX || at[b] < first { at[b] = link.len(); link.push((b as u32, 0f32)); }
                link[at[b]].1 += s;
            }
        }
        let out: f64 = link[first..].iter().map(|k| k.1 as f64).sum();
        diag[a] = d.max(out * (1.0 + 1e-6)).max(1e-30) as f32;
        start.push(link.len() as u32);
    }
    Level { start, link, diag, parent: vec![], children: who }
}

fn ladder(mut fine: Level) -> Vec<Level> {
    let mut all = vec![];
    loop {
        let n = fine.diag.len();
        if n <= 24 || all.len() >= 24 { break; }
        let (one, k) = pairs(&fine);
        let half = gather(&fine, &one, k);
        let (two, m) = pairs(&half);
        if m as f64 > 0.8 * n as f64 { break; }
        let to: Vec<u32> = one.iter().map(|&a| two[a as usize]).collect();
        let next = gather(&fine, &to, m);
        fine.parent = to;
        all.push(fine);
        fine = next;
    }
    all.push(fine);
    all
}

pub async fn run(dir: &Path, p: &HashMap<String, f64>, end: f64, tol: f64, ease: f64) -> Result<(), String> {
    let g = |k: &str| *p.get(k).unwrap_or_else(|| panic!("case.txt has no {k}"));
    let (timed, most) = (p.get("timed").is_some_and(|v| *v > 0.0), end as usize);
    let (nc, nf, nl, ne) = (g("cells") as usize, g("faces") as usize, g("links") as usize, g("edges") as usize);
    let inst = wgpu::Instance::default();
    let ad = inst.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() })
        .await.map_err(|e| format!("no GPU: {e}"))?;
    let (dev, queue) = ad.request_device(&wgpu::DeviceDescriptor { required_limits: ad.limits(), ..Default::default() }).await.map_err(|e| e.to_string())?;
    let mut uni: Vec<u8> = vec![];
    let o = |k: &str, d: f64| *p.get(k).unwrap_or(&d) as f32;
    for v in [nc as u32, nf as u32, ne as u32, g("turb") as u32] { uni.extend(v.to_le_bytes()); }
    for k in ["h0", "per_h", "last", "pa", "h_in", "h_far", "Tw", "fix_p", "k_in", "w_in", "k_far", "w_far", "force_x", "force_y", "force_z", "ks"] { uni.extend((g(k) as f32).to_le_bytes()); }
    let ease_at = uni.len() as u64;
    for v in [ease as f32, o("alike", 1.0), o("press", 0.7), o("keen", 0.0)] { uni.extend(v.to_le_bytes()); }
    for k in ["turn_x", "turn_y", "turn_z", "turn_a", "spin_x", "spin_y", "spin_z", "spin_w"] { uni.extend(o(k, 0.0).to_le_bytes()); }
    let time_at = uni.len() as u64;
    uni.extend([0u8; 16]);
    use wgpu::BufferUsages as Bu;
    let st = Bu::STORAGE | Bu::COPY_SRC | Bu::COPY_DST;
    let put = |b: &[u8], u| dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: b, usage: u });
    let raw = |f: &str, want: usize| -> Result<Vec<u8>, String> {
        let b = fs::read(dir.join(f)).map_err(|e| format!("{f}: {e}"))?;
        if b.len() != want { return Err(format!("{f}: {} bytes, not {want}", b.len())); }
        Ok(b)
    };
    let load = |f: &str, want: usize| -> Result<wgpu::Buffer, String> { Ok(put(&raw(f, want)?, st)) };
    let blank = |n: usize| dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: n.max(16) as u64, usage: st, mapped_at_creation: false });
    let start: Vec<u32> = raw("start.bin", (nc + 1) * 4)?.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    let (u0, w, fo, un, ax, bd, dp) = (load("u.bin", nc * 32)?, blank(nc * 32), blank(nf * 32), load("e.bin", nf * 4)?, blank(nl * 8), blank(nc * 8), blank(nc * 4));
    let ub = put(&uni, Bu::UNIFORM | Bu::COPY_DST);
    // in time: what each cell and face was one step back and two, and sums for the means over cells and edges
    let (cells, rims) = (nc * 64, (nc * 48, ne * 32));
    let (was_, stray_) = if timed { (blank(cells + rims.0 + rims.1), blank(nf * 8)) } else { (blank(16), blank(16)) };
    let bufs = [ub.clone(), load("cell.bin", nc * 8)?, load("start.bin", (nc + 1) * 4)?, load("link.bin", nl * 8)?, load("share.bin", nl * 16)?,
        load("pair.bin", nf * 16)?, load("face.bin", nf * 16)?, load("reach.bin", nf * 16)?, load("side.bin", nf * 16)?, u0.clone(), blank(nc * 32),
        w.clone(), blank(nc * 96), blank(nc * 8), blank(nc * 16), fo.clone(), blank(nf * 4), bd.clone(), blank(nc * 32), dp.clone(), un.clone(), load("up.bin", nc * 16)?,
        load("fluid.bin", (g("last") as usize + 1) * 32)?, blank(nf * 16), blank(nc * 32), blank(nc * 16), ax.clone(), was_.clone(), stray_.clone()];
    let layout = |n: u32, fixed: &dyn Fn(u32) -> bool| dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &(0..n).map(|b| wgpu::BindGroupLayoutEntry {
        binding: b, visibility: wgpu::ShaderStages::COMPUTE, count: None, ty: wgpu::BindingType::Buffer { has_dynamic_offset: false, min_binding_size: None,
            ty: if b == 0 { wgpu::BufferBindingType::Uniform } else { wgpu::BufferBindingType::Storage { read_only: fixed(b) } } } }).collect::<Vec<_>>() });
    let bind = |bl: &wgpu::BindGroupLayout, bufs: &[&wgpu::Buffer]| dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: bl,
        entries: &bufs.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect::<Vec<_>>() });
    let shader = |s: String| dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(s.into()) });
    let pipe = |sh: &wgpu::ShaderModule, bl: &wgpu::BindGroupLayout, name: &str, c: &[(&str, f64)]| {
        let pl = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[bl], push_constant_ranges: &[] });
        dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(name), layout: Some(&pl), module: sh, entry_point: Some(name), cache: None,
            compilation_options: wgpu::PipelineCompilationOptions { constants: c, ..Default::default() } })
    };
    let (sf, bf) = (shader(format!("{}{}", include_str!("liquid.wgsl"), include_str!("simple.wgsl"))), layout(29, &|b| b < 9 || b == 21 || b == 22));
    let f = |name: &str| pipe(&sf, &bf, name, &[("STAGE", 0.0)]);
    let [prim, grad, turb, faces, weigh, sweep, moved, guess, fill, mend, push] =
        ["prim", "grad", "turb", "faces", "weigh", "sweep", "move_", "guess", "fill", "mend", "push"].map(f);
    let (lean, skew, push_slant) = (f("lean"), f("skew"), pipe(&sf, &bf, "push", &[("STAGE", 1.0)]));
    let [add, past, stray] = ["add", "past", "stray"].map(f);
    let back = pipe(&sf, &bf, "sweep", &[("STAGE", 1.0)]);
    let flow = bind(&bf, &bufs.iter().collect::<Vec<_>>());
    let (sm, bm) = (shader(include_str!("amg.wgsl").into()), layout(15, &|b| matches!(b, 1 | 2 | 3 | 7 | 8)));
    let tune = |k: &str, d: f64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let a = |name: &str, c: &[(&str, f64)]| pipe(&sm, &bm, name, c);
    let (left, down, up, load_, apply, walk, turn, some) = (a("left", &[]), a("down", &[]), a("up", &[("W", tune("OVER", 1.0))]), a("load", &[]), a("apply", &[]), a("walk", &[]), a("turn", &[]), a("some", &[]));
    let dots = [0.0, 1.0, 2.0].map(|w| a("dots", &[("WHAT", w)]));
    let number = [0.0, 1.0, 2.0, 3.0].map(|w| a("number", &[("WHAT", w)]));
    let steps = |k: usize, span: f64| -> Vec<(wgpu::ComputePipeline, wgpu::ComputePipeline)> {
        let mut order = vec![1usize];
        while order.len() < k { let m = 4 * order.len(); order = order.iter().flat_map(|&i| [i, m - i]).collect(); }
        order.into_iter().map(|i| {
            let w = 1.0 / (1.0 + 1.0 / span + (1.0 - 1.0 / span) * (std::f64::consts::PI * i as f64 / (2 * k) as f64).cos());
            (a("begin", &[("W", w)]), a("relax", &[("W", w)])) }).collect()
    };
    let (few, many) = (steps(tune("SMOOTH", 2.0) as usize, tune("SPAN", 5.0)), steps(16, 60.0));

    let go = |ps: &mut wgpu::ComputePass, pi: &wgpu::ComputePipeline, n: usize| {
        ps.set_pipeline(pi);
        let g = n as u32;
        if g <= 65535 { ps.dispatch_workgroups(g, 1, 1) } else { ps.dispatch_workgroups(65535, g.div_ceil(65535), 1) }
    };
    let (cg, fg) = (nc.div_ceil(64), nf.div_ceil(64));
    let fetch = |b: &wgpu::Buffer, n: usize| -> Vec<u8> {
        let r = dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: n as u64, usage: Bu::MAP_READ | Bu::COPY_DST, mapped_at_creation: false });
        let mut e = dev.create_command_encoder(&Default::default());
        e.copy_buffer_to_buffer(b, 0, &r, 0, n as u64);
        queue.submit([e.finish()]);
        r.slice(..).map_async(wgpu::MapMode::Read, |x| x.unwrap());
        crate::wait(&dev);
        let v = r.slice(..).get_mapped_range().to_vec();
        v
    };
    let floats = |b: Vec<u8>| -> Vec<f32> { b.chunks_exact(4).map(|v| f32::from_le_bytes(v.try_into().unwrap())).collect() };
    // a mesh whose cells mostly lean needs the pressure solved again for what runs along their faces
    let slant = {
        let (n, d) = (floats(raw("face.bin", nf * 16)?), floats(raw("reach.bin", nf * 16)?));
        let off = n.chunks_exact(4).zip(d.chunks_exact(4)).skip(ne).filter(|(n, d)| {
            let (nd, dd) = (n[0] * d[0] + n[1] * d[1] + n[2] * d[2], d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            nd * nd < 0.75 * dd
        }).count();
        p.get("slant").map_or(if off * 20 > nf { 1 } else { 0 }, |v| *v as usize)
    };
    let words = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let (g1, g2) = (nc.div_ceil(256), nc.div_ceil(256).div_ceil(256));
    let num = blank(32);
    let sums = blank((g1 + g2 + 1) * 4);
    let climb = |quiet: bool| -> (Vec<wgpu::BindGroup>, Vec<usize>) {                      // the coarse meshes, from the links as they now are
        let link = fetch(&ax, nl * 8).chunks_exact(8).map(|b| (u32::from_le_bytes(b[..4].try_into().unwrap()), f32::from_le_bytes(b[4..].try_into().unwrap()))).collect();
        let diag = floats(fetch(&bd, nc * 8)).chunks_exact(2).map(|v| v[1]).collect();
        let all = ladder(Level { start: start.clone(), link, diag, parent: vec![], children: vec![] });
        let n: Vec<usize> = all.iter().map(|l| l.diag.len()).collect();
        if !quiet { eprintln!("  meshes {n:?}"); }
        let xb: Vec<[wgpu::Buffer; 3]> = n.iter().map(|&n| [0; 3].map(|_| blank(n * 4))).collect();
        let (dir_, last) = (blank(nc * 8), all.len() - 1);
        let sets = all.iter().enumerate().map(|(i, l)| {
            let u = put(&words(&[n[i] as u32, g1 as u32, g2 as u32, if i < last { n[i + 1] as u32 } else { 0 }]), Bu::UNIFORM);
            let (s, k, d) = if i == 0 { (bufs[2].clone(), ax.clone(), bd.clone()) } else {
                (put(&words(&l.start), st), put(&if l.link.is_empty() { vec![0; 8] } else { l.link.iter().flat_map(|v| [v.0, v.1.to_bits()]).flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>() }, st),
                 put(&l.diag.iter().flat_map(|v| [0u32, v.to_bits()]).flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(), st)) };
            let (pa, ch, bc, xc) = if i == last { (blank(16), blank(16), blank(16), blank(16)) } else {
                (put(&words(&l.parent), st), put(&words(all[i + 1].children.as_flattened()), st), xb[i + 1][0].clone(), xb[i + 1][1].clone()) };
            // only the finest level has the solver's own arrays, so that no array is bound twice
            let (q, z, s2, m2) = if i == 0 { (dir_.clone(), dp.clone(), sums.clone(), num.clone()) } else { (blank(16), blank(16), blank(16), blank(32)) };
            bind(&bm, &[&u, &s, &k, &d, &xb[i][0], &xb[i][1], &xb[i][2], &pa, &ch, &bc, &xc, &q, &z, &s2, &m2])
        }).collect();
        (sets, n)
    };
    let twice = tune("TWICE", 0.0) as usize;                                               // levels from which the coarser mesh is visited twice
    // the way through the meshes: down, up, and where asked down again from the levels between
    let cycle = |ps: &mut wgpu::ComputePass, sets: &[wgpu::BindGroup], n: &[usize]| {
        let (last, w) = (n.len() - 1, |l: usize| n[l].div_ceil(64));
        fn plan(l: usize, last: usize, twice: usize, out: &mut Vec<(usize, u8)>) {
            if l == last { out.push((l, 2)); return; }
            out.push((l, 0)); plan(l + 1, last, twice, out); out.push((l, 1));
            if twice > 0 && l > 0 && l <= twice { out.push((l, 3)); plan(l + 1, last, twice, out); out.push((l, 1)); }
        }
        let mut way = vec![]; plan(0, last, twice, &mut way);
        for (l, what) in way {
            ps.set_bind_group(0, &sets[l], &[]);
            match what {
                1 => { go(ps, &up, w(l)); for (_, r) in &few { go(ps, &left, w(l)); go(ps, r, w(l)); } }
                3 => {}
                _ => for (i, (b, r)) in (if what == 2 { &many } else { &few }).iter().enumerate() { if i == 0 { go(ps, b, w(l)); } else { go(ps, &left, w(l)); go(ps, r, w(l)); } }
            }
            if what == 0 || what == 3 { go(ps, &left, w(l)); go(ps, &down, w(l + 1)); }
        }
    };
    let sum = |ps: &mut wgpu::ComputePass, what: usize, then: usize| { go(ps, &dots[what], g1); go(ps, &some, g2); go(ps, &number[then], 1); };
    let even = |ps: &mut wgpu::ComputePass, sets: &[wgpu::BindGroup], n: &[usize], rounds: usize| {
        ps.set_bind_group(0, &sets[0], &[]);
        go(ps, &load_, cg); sum(ps, 2, 2);
        cycle(ps, sets, n); sum(ps, 1, 1); go(ps, &turn, cg);
        for i in 0..rounds {
            go(ps, &apply, cg); sum(ps, 0, 0); go(ps, &walk, cg);
            if i + 1 < rounds { cycle(ps, sets, n); sum(ps, 1, 1); go(ps, &turn, cg); }
        }
        sum(ps, 2, 3);
    };
    let sst = g("turb") > 0.0;
    let look = |ps: &mut wgpu::ComputePass| { go(ps, &prim, cg); go(ps, &grad, cg); if sst { go(ps, &turb, cg); } };
    let sweeps = *p.get("sweeps").unwrap_or(if timed { &2.0 } else { &4.0 }) as usize;
    let clock = Instant::now();
    let talk = std::env::var("STREAMWISE_TALK").is_ok();
    // mass flows to begin with: the faces' own speeds times density
    {
        let r = floats(fetch(&bufs[22], 32));
        let e: Vec<u8> = floats(fetch(&un, nf * 4)).iter().flat_map(|v| (v * r[1]).to_le_bytes()).collect();
        queue.write_buffer(&un, 0, &e);
    }
    let round = |sets: &mut Vec<wgpu::BindGroup>, n: &mut Vec<usize>, rebuild: bool, quiet: bool, inner: usize| {
        let mut e = dev.create_command_encoder(&Default::default());
        {
            let mut ps = e.begin_compute_pass(&Default::default());
            ps.set_bind_group(0, &flow, &[]);
            look(&mut ps); go(&mut ps, &faces, fg); go(&mut ps, &weigh, cg);
            for _ in 0..sweeps { go(&mut ps, &sweep, cg); go(&mut ps, &back, cg); }
            go(&mut ps, &moved, cg); go(&mut ps, &prim, cg); go(&mut ps, &guess, fg); go(&mut ps, &fill, cg);
        }
        if rebuild {
            queue.submit([e.finish()]);
            (*sets, *n) = climb(quiet);
            e = dev.create_command_encoder(&Default::default());
        }
        {
            let mut ps = e.begin_compute_pass(&Default::default());
            even(&mut ps, sets, n, inner);
            ps.set_bind_group(0, &flow, &[]);
            go(&mut ps, &mend, fg);
            for _ in 0..slant {
                go(&mut ps, &lean, cg); go(&mut ps, &push_slant, cg); go(&mut ps, &skew, fg); go(&mut ps, &fill, cg);
                even(&mut ps, sets, n, inner);
                ps.set_bind_group(0, &flow, &[]);
                go(&mut ps, &mend, fg);
            }
            if slant > 0 { go(&mut ps, &lean, cg); go(&mut ps, &push_slant, cg); } else { go(&mut ps, &push, cg); }
        }
        queue.submit([e.finish()]);
    };
    let (mut sets, mut n): (Vec<wgpu::BindGroup>, Vec<usize>) = (vec![], vec![]);
    let (every, mut inner) = (*p.get("every").unwrap_or(&20.0) as usize, *p.get("inner").unwrap_or(&8.0) as usize);
    if timed {
        // one step for every cell: as long as `cfl` lets the flow cross, but for the one part in a hundred of the volume that it crosses soonest
        let (end, save, cfl) = (end, tol, ease);
        let (carry, seed) = (dir.join("carry.bin"), p.get("carry").is_some_and(|v| *v > 0.0));
        let (vol, pair, area, m) = (floats(raw("cell.bin", nc * 8)?), raw("pair.bin", nf * 16)?, floats(raw("face.bin", nf * 16)?), floats(fetch(&un, nf * 4)));
        let word = |i: usize| u32::from_le_bytes(pair[4 * i..4 * i + 4].try_into().unwrap());
        let (mut out, mut all) = (vec![0f64; nc], 0f64);
        for e in (0..nf).filter(|e| matches!(word(4 * e + 2), 0 | 1 | 2 | 5)) {
            let q = (m[e] * area[4 * e + 3]).abs() as f64;
            all += q;
            for c in if word(4 * e + 2) == 0 { vec![4 * e, 4 * e + 1] } else { vec![4 * e] } { out[word(c) as usize] += 0.5 * q; }
        }
        let rho = floats(fetch(&bufs[22], 32))[1] as f64;
        let mut rate: Vec<(f64, f64)> = out.iter().zip(vol.chunks_exact(2)).map(|(q, v)| (q * v[0] as f64 / rho, 1.0 / v[0] as f64)).collect();
        rate.sort_by(|a, b| b.0.total_cmp(&a.0));
        let (mut left, whole) = (0f64, rate.iter().map(|r| r.1).sum::<f64>());
        let top = rate.iter().find(|r| { left += r.1; left > 0.01 * whole }).map_or(0.0, |r| r.0);
        let (mut t, mut steps, mut dt) = (0f64, 0usize, p.get("dt").copied().unwrap_or(cfl / top));
        if seed {                                                                          // carried on from where the last run stopped
            let b = fs::read(&carry).map_err(|e| format!("carry.bin: {e}"))?;
            if b.len() != 32 + nc * 32 + nf * 4 + cells + nf * 8 { return Err("carry.bin is another mesh's".into()); }
            let f = |i: usize| f64::from_le_bytes(b[8 * i..8 * i + 8].try_into().unwrap());
            (t, steps, dt, inner) = (f(0), f(1) as usize, f(2), f(3) as usize);
            let mut at = 32;
            for (x, k) in [(&u0, nc * 32), (&un, nf * 4), (&was_, cells), (&stray_, nf * 8)] { queue.write_buffer(x, 0, &b[at..at + k]); at += k; }
        }
        if !(dt.is_finite() && dt > 0.0) { return Err("nothing moves, so the step must be given: dt".into()); }
        let each = ((save / dt) - 1e-6).ceil().max(1.0) as usize;
        if !seed { dt = save / each as f64; } else if (each as f64 * dt / save - 1.0).abs() > 1e-6 { return Err("carried on, saves must be a whole number of steps apart".into()); }
        let rounds = *p.get("rounds").unwrap_or(&4.0) as usize;
        let mut log = fs::OpenOptions::new().create(true).append(true).open(dir.join("rounds.txt")).map_err(|e| e.to_string())?;
        let mut tell = |s: String| log.write_all(s.as_bytes()).map_err(|e| e.to_string());
        tell(format!("time {t}\n"))?;
        queue.write_buffer(&ub, ease_at, &(o("hold", 1.0)).to_le_bytes());
        queue.write_buffer(&ub, ease_at + 8, &(o("press", 1.0)).to_le_bytes());
        // the fields as they stand, their true flows through the faces, then what is asked
        let close = |sum: bool| {
            let mut e = dev.create_command_encoder(&Default::default());
            { let mut ps = e.begin_compute_pass(&Default::default()); ps.set_bind_group(0, &flow, &[]); look(&mut ps); go(&mut ps, &faces, fg);
              if sum { go(&mut ps, &add, nc.max(ne).div_ceil(64)); } go(&mut ps, &past, cg); go(&mut ps, &stray, fg); }
            queue.submit([e.finish()]);
        };
        if !seed { close(false); }
        let first = steps;
        let (mut off, mut fixed) = ([0f64; 2], inner);
        for _ in 0..((end - t) / save - 1e-6).ceil().max(1.0) as usize {
            for _ in 0..each {
                let v = if steps == 0 { [1.0 / dt, 0.0] } else { [1.5 / dt, -0.5 / dt] };     // the first step knows only one before it
                queue.write_buffer(&ub, time_at, &v.iter().flat_map(|x| (*x as f32).to_le_bytes()).collect::<Vec<u8>>());
                let k = steps - first;
                for r in 0..rounds { round(&mut sets, &mut n, r == 0 && (k < 2 || k % 100 == 0), !talk || k > 0, fixed); }
                close(true);
                let c = floats(fetch(&num, 32)).iter().map(|v| *v as f64).collect::<Vec<_>>();
                if !c[3].is_finite() || !c[4].is_finite() { tell(format!("broke {steps}\n"))?; return Err(format!("the solution broke down at {t:.6} ms, step {steps}")); }
                for i in 0..2 { off[i] = off[i].max(c[3 + i] / all.max(1e-30)); }
                // the last round's solve is to leave a hundredth to a thirtieth of the mass it found astray
                if !p.contains_key("inner") {
                    let drop = (c[4] / c[3].max(1e-30)).max(1e-9);
                    if c[4] < 1e-6 * all { fixed = (fixed - fixed / 6 - 1).max(3); }          // down to round-off: more would only stir it
                    else if drop > 0.03 { fixed = (fixed + fixed / 3 + 1).min(60); } else if drop < 0.01 { fixed = (fixed - fixed / 6 - 1).max(3); }
                }
                steps += 1; t += dt;
            }
            let mut out = fetch(&w, nc * 32);
            if floats(out.clone()).iter().any(|v| !v.is_finite()) { tell(format!("broke {steps}\n"))?; return Err(format!("the solution broke down before {t:.6} ms, step {steps}")); }
            let e = fetch(&fo, ne.max(1) * 32);
            let sums = floats(fetch(&was_, cells + rims.0 + rims.1)[cells..].to_vec()).iter().flat_map(|v| (v / each as f32).to_le_bytes()).collect::<Vec<u8>>();
            let (mean, rim) = sums.split_at(rims.0);
            out.extend(mean.chunks_exact(48).flat_map(|c| &c[..32]));
            out.extend(&e[..ne * 32]);
            out.extend(rim);
            out.extend(mean.chunks_exact(48).flat_map(|c| &c[32..]));
            fs::write(dir.join(format!("out_{:012}.bin", (t * 1e6).round() as u64)), out).map_err(|e| e.to_string())?;
            let mut e = dev.create_command_encoder(&Default::default());
            e.clear_buffer(&was_, cells as u64, None);
            queue.submit([e.finish()]);
            tell(format!("time {t}\n"))?;
            if talk { eprintln!("  {t:.4} ms, {steps} steps: mass astray {:.1e} before the last round's solve, {:.1e} after, in {fixed}; {:.1} s", off[0], off[1], clock.elapsed().as_secs_f64()); }
        }
        let mut b: Vec<u8> = [t, steps as f64, dt, fixed as f64].iter().flat_map(|v| v.to_le_bytes()).collect();
        for (x, k) in [(&u0, nc * 32), (&un, nf * 4), (&was_, cells), (&stray_, nf * 8)] { b.extend(fetch(x, k)); }
        fs::write(&carry, b).map_err(|e| e.to_string())?;
        tell("stopped\n".into())?;
        println!("{t:.6} ms after {steps} steps of {dt:.4e} ms, {rounds} rounds in each, {:.1} s: mass astray at worst {:.1e} of all that crosses the cells before a step's last solve, {:.1e} after", clock.elapsed().as_secs_f64(), off[0], off[1]);
        return Ok(());
    }
    let mut was = floats(fetch(&u0, nc * 32));
    let heavy = 0.5 * floats(raw("fluid.bin", (g("last") as usize + 1) * 32)?)[1] as f64;                // half a density
    let (mut done, mut quiet, mut note) = (0usize, 0, String::new());
    // read by streamwise/watch.py as it grows; runs that carry on in the same folder add to it
    let mut log = fs::OpenOptions::new().create(true).append(true).open(dir.join("rounds.txt")).map_err(|e| e.to_string())?;
    let mut tell = |s: String| log.write_all(s.as_bytes()).map_err(|e| e.to_string());
    tell(format!("run {tol:e} {ease}\n"))?;
    // a flow that never settles is averaged over saves: one every `snap` rounds once `snap_from` are done
    let (snap, snap_from) = (*p.get("snap").unwrap_or(&0.0) as usize, *p.get("snap_from").unwrap_or(&0.0) as usize);
    let keep = |done: usize| -> Result<(), String> {
        let mut e = dev.create_command_encoder(&Default::default());
        { let mut ps = e.begin_compute_pass(&Default::default()); ps.set_bind_group(0, &flow, &[]); look(&mut ps); go(&mut ps, &faces, fg); }
        queue.submit([e.finish()]);
        let state = fetch(&w, nc * 32);
        let mut out = state.clone();
        out.extend(state);
        out.extend(fetch(&fo, ne * 32));
        fs::write(dir.join(format!("out_{done:012}.bin")), out).map_err(|e| e.to_string())
    };
    while done < most {
        let rebuild = matches!(done, 0 | 5 | 20 | 60) || done % 200 == 0;
        let batch = if done < 5 { 5 } else if done < 20 { 15 } else { (every - done % every).min(4_000_000 / nc.max(1) + 1) }.min(most - done);
        // starts gently: the first rounds still carry the start's own errors
        queue.write_buffer(&ub, ease_at, &((ease * (0.6 + 0.4 * (done as f64 / 40.0).min(1.0))) as f32).to_le_bytes());
        for i in 0..batch { round(&mut sets, &mut n, i == 0 && rebuild, !talk || done > 0, inner); }
        crate::wait(&dev);
        done += batch;
        // as many steps of the pressure's solve as bring the mass left over down ten- to thirtyfold
        let c = floats(fetch(&num, 32));
        if !p.contains_key("inner") {
            let drop = (c[4] / c[3].max(1e-30)).max(1e-9);
            if drop > 0.1 { inner = (inner + inner / 3 + 1).min(60); } else if drop < 0.03 { inner = (inner - inner / 6 - 1).max(4); }
        }
        if done % every == 0 || done >= most {
            let now = floats(fetch(&u0, nc * 32));
            if now.iter().any(|v| !v.is_finite()) { tell(format!("broke {done}\n"))?; return Err(format!("the solution broke down by round {done}")); }
            // how far speed, pressure and heat moved in these rounds, against their own spread
            let mut s = [[0f64; 2]; 3];
            let mean = |i: usize| now.iter().skip(i).step_by(8).map(|v| *v as f64).sum::<f64>() / nc as f64;
            let (mp, mh) = (mean(0), mean(4));
            for (a, b) in now.chunks_exact(8).zip(was.chunks_exact(8)) {
                for j in 1..4 { s[0][0] += ((a[j] - b[j]) as f64).powi(2); s[0][1] += (a[j] as f64).powi(2); }
                s[1][0] += ((a[0] - b[0]) as f64).powi(2); s[1][1] += (a[0] as f64 - mp).powi(2);
                s[2][0] += ((a[4] - b[4]) as f64).powi(2); s[2][1] += (a[4] as f64 - mh).powi(2);
            }
            s[1][1] += (heavy * s[0][1]).powi(2) / nc as f64;              // where pressure is all but even, against what the speed is worth
            let r = s.map(|v| if v[1] > 1e-30 { (v[0] / v[1]).sqrt() } else { 0.0 });
            note = format!("speed {:.1e} pressure {:.1e} heat {:.1e} moved in {every} rounds; mass left {:.1e} of {:.1e} in {inner}", r[0], r[1], r[2], c[4], c[3]);
            tell(format!("{done} {:e} {:e} {:e} {:.1}\n", r[0], r[1], r[2], clock.elapsed().as_secs_f64()))?;
            if talk { eprintln!("  {done}: {note}, {:.1} s", clock.elapsed().as_secs_f64()); }
            quiet = if r.iter().all(|v| *v < tol) { quiet + 1 } else { 0 };
            was = now;
            if snap > 0 && done >= snap_from && done % snap == 0 && done < most && quiet < 2 { keep(done)?; }
            if quiet >= 2 { break; }
        }
    }
    keep(done)?;
    let end = if quiet >= 2 { "settled" } else { "stopped" };
    tell(format!("{end}\n"))?;
    println!("{end} after {done} rounds, {:.1} s: {note}", clock.elapsed().as_secs_f64());
    Ok(())
}
