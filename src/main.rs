//! March a gas flow on the GPU: `streamwise CASE END_MS SAVE_MS [CFL]`. CASE holds `case.txt` (name value lines) and the raw f32
//! arrays `streamwise/case.py` writes; every SAVE_MS it writes `out_<ns>.bin`: rho u v p, k omega, the mean of rho u v p, Z Yc,
//! and gamma e0 T R.
use std::{collections::HashMap, fs, io::Write, path::Path, time::Instant};
use wgpu::util::DeviceExt;

mod mesh;
mod mesh3;
mod simple;
mod solid;

const BATCH: u32 = 20; // steps handed to the GPU at a time: short enough that the screen stays smooth
const ADD_EVERY: u32 = 5;

/// Waits for all the work sent to the GPU. One wait ends after 60 s, which another program drawing on the same GPU can outlast, so it asks again for up to an hour.
pub fn wait(dev: &wgpu::Device) {
    for _ in 0..60 {
        match dev.poll(wgpu::PollType::Wait) {
            Ok(_) => return,
            Err(wgpu::PollError::Timeout) => eprintln!("still waiting for the GPU"),
            Err(e) => panic!("{e:?}"),
        }
    }
    panic!("the GPU gave no answer for an hour");
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        eprintln!("streamwise CASE END_MS SAVE_MS [CFL]");
        std::process::exit(2);
    }
    let end: f64 = a[2].parse().unwrap();
    let save: f64 = a[3].parse().unwrap();
    let cfl: f64 = a.get(4).map_or(0.4, |v| v.parse().unwrap());
    if let Err(e) = pollster::block_on(run(Path::new(&a[1]), end, save, cfl)) {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

async fn run(dir: &Path, end: f64, save: f64, cfl: f64) -> Result<(), String> {
    let p: HashMap<String, f64> = fs::read_to_string(dir.join("case.txt")).map_err(|e| e.to_string())?
        .lines().filter_map(|l| l.split_once(' ').map(|(k, v)| (k.to_string(), v.trim().parse().unwrap()))).collect();
    let g = |k: &str| *p.get(k).unwrap_or_else(|| panic!("case.txt has no {k}"));
    if p.contains_key("corners") { return solid::run(dir, &p, end as usize, save).await; }
    if p.contains_key("liquid") { return simple::run(dir, &p, end as usize, save, cfl).await; }
    if p.contains_key("edges") { return mesh3::run(dir, &p, end, save, cfl).await; }
    if p.contains_key("faces") { return mesh::run(dir, &p, end, save, cfl).await; }
    let (nx, nr) = (g("nx") as u32, g("nr") as u32);
    let cells = nx as u64 * nr as u64;

    let inst = wgpu::Instance::default();
    let ad = inst.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() })
        .await.map_err(|e| format!("no GPU: {e}"))?;
    let lim = ad.limits();
    let (dev, queue) = ad.request_device(&wgpu::DeviceDescriptor { required_limits: lim, ..Default::default() }).await.map_err(|e| e.to_string())?;
    println!("gpu {} cells {} x {} = {}", ad.get_info().name, nx, nr, cells);

    let mut uni: Vec<u8> = vec![];
    for k in ["nx", "nr", "viscous", "turb"] { uni.extend((g(k) as u32).to_le_bytes()); }
    for k in ["g", "R", "As", "Ts", "Pr", "pa", "Ta", "Tw", "m_in", "T_in", "k_in", "w_in", "k_far", "w_far"] { uni.extend((g(k) as f32).to_le_bytes()); }
    uni.extend((g("left_fixed") as u32).to_le_bytes());
    let dt_at = uni.len() as u64;
    uni.extend(0f32.to_le_bytes());
    for k in ["fix_r", "fix_u", "fix_v", "fix_p"] { uni.extend((g(k) as f32).to_le_bytes()); }
    for k in ["chem", "nz", "nc", "ne", "nd"] { uni.extend((g(k) as u32).to_le_bytes()); }
    for k in ["lr0", "dlr", "elo0", "elo1"] { uni.extend((g(k) as f32).to_le_bytes()); }
    uni.extend((g("react") as u32).to_le_bytes());
    for k in ["ehi0", "ehi1"] { uni.extend((g(k) as f32).to_le_bytes()); }
    let g = |k: &str| if k.starts_with("pad") { 0.0 } else { g(k) };
    for k in ["gin_g", "gin_e", "gin_T", "gin_R", "gfar_g", "gfar_e", "gfar_T", "gfar_R", "sin_z", "sin_y", "sfar_z", "sfar_y", "hush", "cold", "stag", "pad0"] { uni.extend((g(k) as f32).to_le_bytes()); }
    use wgpu::BufferUsages as Bu;
    let st = Bu::STORAGE | Bu::COPY_SRC | Bu::COPY_DST;
    let ub = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: &uni, usage: Bu::UNIFORM | Bu::COPY_DST });
    let read = |f: &str, want: u64| -> Result<Vec<u8>, String> {
        let b = fs::read(dir.join(f)).map_err(|e| format!("{f}: {e}"))?;
        if b.len() as u64 != want { return Err(format!("{f}: {} bytes, not {want}", b.len())); }
        Ok(b)
    };
    let load = |f: &str, want: u64| -> Result<wgpu::Buffer, String> {
        Ok(dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: &read(f, want)?, usage: st }))
    };
    let blank = |n: u64, u| dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: n, usage: u, mapped_at_creation: false });
    let (u0, k0) = (load("u.bin", cells * 16)?, load("k.bin", cells * 8)?);
    let (w, k, mean, top) = (blank(cells * 16, st), blank(cells * 8, st), blank(cells * 16, st), blank(4, st));
    let made = blank(cells * 8, st);
    let gs = load("g.bin", cells * 16)?;
    let chem = if g("chem") > 0.0 {
        let n = |k| g(k) as u64;
        load("chem.bin", 4 * (n("nz") + n("nz") * n("nd") * n("ne") * (2 + 4 * n("nc"))))?
    } else { blank(16, st) };
    let bufs = [ub.clone(), load("x.bin", nx as u64 * 8)?, load("y.bin", nr as u64 * 8)?, load("a.bin", cells * 16)?, load("b.bin", cells * 16)?,
        load("c.bin", cells * 16)?, u0, blank(cells * 16, st), k0, blank(cells * 8, st), w.clone(), k.clone(), blank(cells * 16, st), mean.clone(), top.clone(),
        load("s.bin", cells * 8)?, blank(cells * 8, st), made.clone(), gs.clone(), chem, blank(cells * 8, st), load("e.bin", 4 * (2 * nr as u64 + nx as u64))?];

    let sh = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(include_str!("step.wgsl").into()) });
    let ent: Vec<_> = (0..bufs.len() as u32).map(|b| wgpu::BindGroupLayoutEntry {
        binding: b, visibility: wgpu::ShaderStages::COMPUTE, count: None,
        ty: wgpu::BindingType::Buffer { has_dynamic_offset: false, min_binding_size: None,
            ty: if b == 0 { wgpu::BufferBindingType::Uniform } else { wgpu::BufferBindingType::Storage { read_only: b < 6 || b == 19 } } } }).collect();
    let bl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &ent });
    let pl = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[&bl], push_constant_ranges: &[] });
    let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &bl,
        entries: &bufs.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect::<Vec<_>>() });
    let pipe = |name: &str, stage: f64| dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(name), layout: Some(&pl), module: &sh,
        entry_point: Some(name), cache: None, compilation_options: wgpu::PipelineCompilationOptions { constants: &[("STAGE", stage)], ..Default::default() } });
    let (prim, step) = ([pipe("prim", 0.0), pipe("prim", 1.0)], [pipe("step", 0.0), pipe("step", 1.0)]);
    let (turb, rate, add) = (pipe("turb", 0.0), pipe("rate", 0.0), pipe("add", 0.0));
    let viscous = g("viscous") > 0.0;

    let fetch = |b: &wgpu::Buffer, n: u64| -> Vec<u8> {
        let r = blank(n, Bu::MAP_READ | Bu::COPY_DST);
        let mut e = dev.create_command_encoder(&Default::default());
        e.copy_buffer_to_buffer(b, 0, &r, 0, n);
        queue.submit([e.finish()]);
        r.slice(..).map_async(wgpu::MapMode::Read, |x| x.unwrap());
        wait(&dev);
        let v = r.slice(..).get_mapped_range().to_vec();
        v
    };
    let go = |ps: &mut wgpu::ComputePass, pi: &wgpu::ComputePipeline| {
        ps.set_pipeline(pi);
        ps.dispatch_workgroups(nx.div_ceil(16), nr.div_ceil(8), 1);
    };

    let (mut t, mut steps, mut sums) = (g("t0"), 0u64, 0u32);
    let (mut next, clock) = (t + save, Instant::now());
    let mut log = fs::OpenOptions::new().create(true).append(true).open(dir.join("log.txt")).map_err(|e| e.to_string())?;
    while t < end - 1e-9 {
        // the step the fastest cell allows now
        queue.write_buffer(&top, 0, &0u32.to_le_bytes());
        let mut e = dev.create_command_encoder(&Default::default());
        {
            let mut ps = e.begin_compute_pass(&Default::default());
            ps.set_bind_group(0, &bg, &[]);
            go(&mut ps, &prim[0]);
            if viscous { go(&mut ps, &turb); }
            go(&mut ps, &rate);
        }
        queue.submit([e.finish()]);
        let s = u32::from_le_bytes(fetch(&top, 4).try_into().unwrap());
        if s >= 999_999_999 || s == 0 { return Err(format!("the solution broke down at {t:.6} ms, step {steps}")); }
        let ease = ((steps + 20) as f64 / 400.0).min(1.0); // a sudden start is taken gently
        let left = next.min(end) - t;
        let mut dt = cfl * ease / s as f64;
        let n = ((left / dt).ceil() as u32).clamp(1, BATCH);
        if n < BATCH { dt = left / n as f64; }
        queue.write_buffer(&ub, dt_at, &(dt as f32).to_le_bytes());
        let mut e = dev.create_command_encoder(&Default::default());
        {
            let mut ps = e.begin_compute_pass(&Default::default());
            ps.set_bind_group(0, &bg, &[]);
            for m in 0..n {
                for z in 0..2 {
                    go(&mut ps, &prim[z]);
                    if z == 0 && m % ADD_EVERY == 0 { go(&mut ps, &add); sums += 1; }
                    if viscous { go(&mut ps, &turb); }
                    go(&mut ps, &step[z]);
                }
            }
        }
        queue.submit([e.finish()]);
        t += dt * n as f64;
        steps += n as u64;
        if t >= next - 1e-9 || t >= end - 1e-9 {
            let mut e = dev.create_command_encoder(&Default::default());
            { let mut ps = e.begin_compute_pass(&Default::default()); ps.set_bind_group(0, &bg, &[]); go(&mut ps, &prim[0]); }
            queue.submit([e.finish()]);
            let mut f = fs::File::create(dir.join(format!("out_{:010}.bin", (t * 1e6).round() as u64))).map_err(|e| e.to_string())?;
            f.write_all(&fetch(&w, cells * 16)).unwrap();
            f.write_all(&fetch(&k, cells * 8)).unwrap();
            let mut m = fetch(&mean, cells * 16);
            for v in m.chunks_exact_mut(4) { let x = f32::from_le_bytes(v.try_into().unwrap()) / sums as f32; v.copy_from_slice(&x.to_le_bytes()); }
            f.write_all(&m).unwrap();
            f.write_all(&fetch(&made, cells * 8)).unwrap();
            f.write_all(&fetch(&gs, cells * 16)).unwrap();
            let mut e = dev.create_command_encoder(&Default::default());
            e.clear_buffer(&mean, 0, None);
            queue.submit([e.finish()]);
            sums = 0;
            next += save;
            let l = format!("t {t:.6} ms steps {steps} dt {:.4e} s wall {:.1} s", dt * 1e-3, clock.elapsed().as_secs_f64());
            println!("{l}");
            writeln!(log, "{l}").unwrap();
        }
    }
    Ok(())
}
