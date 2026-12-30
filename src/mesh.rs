//! The same flow on a mesh of polygons (`streamwise/mesh.py`), run by `mesh.wgsl`. With `steady` in the case, END and SAVE count steps.
use std::{collections::HashMap, fs, io::Write, path::Path, time::Instant};
use wgpu::util::DeviceExt;

const BATCH: u32 = 20;

pub async fn run(dir: &Path, p: &HashMap<String, f64>, end: f64, save: f64, cfl: f64) -> Result<(), String> {
    let g = |k: &str| *p.get(k).unwrap_or_else(|| panic!("case.txt has no {k}"));
    let (nc, nf, nl) = (g("cells") as u64, g("faces") as u64, g("links") as u64);
    let steady = g("steady") > 0.0;
    let inst = wgpu::Instance::default();
    let ad = inst.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() })
        .await.map_err(|e| format!("no GPU: {e}"))?;
    let (dev, queue) = ad.request_device(&wgpu::DeviceDescriptor { required_limits: ad.limits(), ..Default::default() }).await.map_err(|e| e.to_string())?;

    let mut uni: Vec<u8> = vec![];
    for v in [nc as u32, nf as u32, g("viscous") as u32, g("turb") as u32] { uni.extend(v.to_le_bytes()); }
    for k in ["g", "R", "As", "Ts", "Pr", "pa", "Ta", "Tw", "k_in", "w_in", "k_far", "w_far", "fix_r", "fix_u", "fix_v", "fix_p"] { uni.extend((g(k) as f32).to_le_bytes()); }
    let dt_at = uni.len() as u64;
    for v in [0f32, cfl as f32, g("hush") as f32] { uni.extend(v.to_le_bytes()); }
    uni.extend((steady as u32).to_le_bytes());
    use wgpu::BufferUsages as Bu;
    let st = Bu::STORAGE | Bu::COPY_SRC | Bu::COPY_DST;
    let ub = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: &uni, usage: Bu::UNIFORM | Bu::COPY_DST });
    let load = |f: &str, want: u64| -> Result<wgpu::Buffer, String> {
        let b = fs::read(dir.join(f)).map_err(|e| format!("{f}: {e}"))?;
        if b.len() as u64 != want { return Err(format!("{f}: {} bytes, not {want}", b.len())); }
        Ok(dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: &b, usage: st }))
    };
    let blank = |n: u64, u| dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: n, usage: u, mapped_at_creation: false });
    let c = |b: u64| blank(nc * b, st);
    let (w, k, mean, top) = (c(16), c(8), c(16), blank(4, st));
    let (fo, fk) = (blank(nf * 16, st), blank(nf * 16, st));
    let bufs = [ub.clone(), load("cell.bin", nc * 16)?, load("start.bin", (nc + 1) * 4)?, load("link.bin", nl * 8)?, load("share.bin", nl * 8)?,
        load("pair.bin", nf * 16)?, load("face.bin", nf * 16)?, load("reach.bin", nf * 16)?, load("u.bin", nc * 16)?, c(16), load("k.bin", nc * 8)?, c(8),
        w.clone(), k.clone(), c(16), c(16), c(16), c(8), c(16), fo.clone(), fk.clone(), c(4), mean.clone(), top.clone(), load("e.bin", nf * 4)?];

    let sh = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(include_str!("mesh.wgsl").into()) });
    let ent: Vec<_> = (0..bufs.len() as u32).map(|b| wgpu::BindGroupLayoutEntry {
        binding: b, visibility: wgpu::ShaderStages::COMPUTE, count: None,
        ty: wgpu::BindingType::Buffer { has_dynamic_offset: false, min_binding_size: None,
            ty: if b == 0 { wgpu::BufferBindingType::Uniform } else { wgpu::BufferBindingType::Storage { read_only: b < 8 } } } }).collect();
    let bl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &ent });
    let pl = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[&bl], push_constant_ranges: &[] });
    let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &bl,
        entries: &bufs.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect::<Vec<_>>() });
    let pipe = |name: &str, stage: f64| dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(name), layout: Some(&pl), module: &sh,
        entry_point: Some(name), cache: None, compilation_options: wgpu::PipelineCompilationOptions { constants: &[("STAGE", stage)], ..Default::default() } });
    let (prim, step) = ([pipe("prim", 0.0), pipe("prim", 1.0)], [pipe("step", 0.0), pipe("step", 1.0)]);
    let (grad, turb, flux, rate, add) = (pipe("grad", 0.0), pipe("turb", 0.0), pipe("flux", 0.0), pipe("rate", 0.0), pipe("add", 0.0));
    let sst = g("turb") > 0.0;

    let fetch = |b: &wgpu::Buffer, n: u64| -> Vec<u8> {
        let r = blank(n, Bu::MAP_READ | Bu::COPY_DST);
        let mut e = dev.create_command_encoder(&Default::default());
        e.copy_buffer_to_buffer(b, 0, &r, 0, n);
        queue.submit([e.finish()]);
        r.slice(..).map_async(wgpu::MapMode::Read, |x| x.unwrap());
        crate::wait(&dev);
        let v = r.slice(..).get_mapped_range().to_vec();
        v
    };
    let go = |ps: &mut wgpu::ComputePass, pi: &wgpu::ComputePipeline, n: u64| {
        ps.set_pipeline(pi);
        ps.dispatch_workgroups((n as u32).div_ceil(64), 1, 1);
    };
    let sweep = |ps: &mut wgpu::ComputePass, z: usize| {
        go(ps, &prim[z], nc);
        go(ps, &grad, nc);
        if sst { go(ps, &turb, nc); }
        go(ps, &flux, nf);
    };

    let (mut t, mut steps, mut sums) = (g("t0"), 0u64, 0u32);
    let (mut next, clock) = (t + save, Instant::now());
    let mut log = fs::OpenOptions::new().create(true).append(true).open(dir.join("log.txt")).map_err(|e| e.to_string())?;
    while t < end - 1e-9 {
        let ease = ((steps + 20) as f64 / g("ease").max(20.0)).min(1.0);
        let left = next.min(end) - t;
        let (n, dt);
        if steady {
            n = (left.round() as u32).clamp(1, BATCH);
            dt = 1.0;
            queue.write_buffer(&ub, dt_at + 4, &((cfl * ease) as f32).to_le_bytes());
        } else {
            queue.write_buffer(&top, 0, &0u32.to_le_bytes());
            let mut e = dev.create_command_encoder(&Default::default());
            { let mut ps = e.begin_compute_pass(&Default::default()); ps.set_bind_group(0, &bg, &[]); sweep(&mut ps, 0); go(&mut ps, &rate, nc); }
            queue.submit([e.finish()]);
            let s = u32::from_le_bytes(fetch(&top, 4).try_into().unwrap());
            if s >= 999_999_999 || s == 0 { return Err(format!("the solution broke down at {t:.6} ms, step {steps}")); }
            let d = cfl * ease / s as f64;
            n = ((left / d).ceil() as u32).clamp(1, BATCH);
            dt = if n < BATCH { left / n as f64 } else { d };
            queue.write_buffer(&ub, dt_at, &(dt as f32).to_le_bytes());
        }
        let mut e = dev.create_command_encoder(&Default::default());
        {
            let mut ps = e.begin_compute_pass(&Default::default());
            ps.set_bind_group(0, &bg, &[]);
            for m in 0..n {
                for z in 0..2 {
                    sweep(&mut ps, z);
                    if z == 0 && m % 5 == 0 { go(&mut ps, &add, nc); sums += 1; }
                    go(&mut ps, &step[z], nc);
                }
            }
        }
        queue.submit([e.finish()]);
        if steady && steps % 200 == 0 { crate::wait(&dev); }          // never far ahead of the GPU
        t += dt * n as f64;
        steps += n as u64;
        if t >= next - 1e-9 || t >= end - 1e-9 {
            let mut e = dev.create_command_encoder(&Default::default());
            { let mut ps = e.begin_compute_pass(&Default::default()); ps.set_bind_group(0, &bg, &[]); sweep(&mut ps, 0); }
            queue.submit([e.finish()]);
            let now = fetch(&w, nc * 16);
            if now.chunks_exact(4).any(|v| !f32::from_le_bytes(v.try_into().unwrap()).is_finite()) { return Err(format!("the solution broke down before {t:.6}, step {steps}")); }
            let mut f = fs::File::create(dir.join(format!("out_{:012}.bin", (t * 1e6).round() as u64))).map_err(|e| e.to_string())?;
            f.write_all(&now).unwrap();
            f.write_all(&fetch(&k, nc * 8)).unwrap();
            let mut m = fetch(&mean, nc * 16);
            for v in m.chunks_exact_mut(4) { let x = f32::from_le_bytes(v.try_into().unwrap()) / sums as f32; v.copy_from_slice(&x.to_le_bytes()); }
            f.write_all(&m).unwrap();
            f.write_all(&fetch(&fo, nf * 16)).unwrap();
            f.write_all(&fetch(&fk, nf * 16)).unwrap();
            let mut e = dev.create_command_encoder(&Default::default());
            e.clear_buffer(&mean, 0, None);
            queue.submit([e.finish()]);
            sums = 0;
            next += save;
            writeln!(log, "t {t:.6} steps {steps} wall {:.1} s", clock.elapsed().as_secs_f64()).unwrap();
        }
    }
    println!("cells {nc} steps {steps} wall {:.1} s", clock.elapsed().as_secs_f64());
    Ok(())
}
