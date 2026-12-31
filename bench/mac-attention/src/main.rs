//! Step 7 of `docs/plans/apple_gpu.md` on GitHub's Macs: a prompt chunk's attention over an 8-bit cache read in place, held to
//! 64-bit arithmetic, and how long each way of doing it takes.
#[cfg(not(target_os = "macos"))]
fn main() {}

#[cfg(target_os = "macos")]
fn main() {
    let wrong = mac::all();
    println!("{wrong} wrong");
    std::process::exit((wrong > 0) as i32);
}

#[cfg(target_os = "macos")]
mod mac {
    use objc2::rc::{autoreleasepool, Retained};
    use objc2::runtime::ProtocolObject;
    use objc2_foundation::NSString;
    use objc2_metal::*;
    use std::ffi::c_void;
    use std::ptr::NonNull;
    use std::time::{Duration, Instant};

    type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
    const PAGE: usize = 16384;
    const NEVER: f32 = -1e30;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Sizes {
        key_head: u64,
        value_head: u64,
        heads: u32,
        rows: u32,
        a_group: u32,
        row_bytes: u32,
        scale: f32,
        cap: f32,
    }

    fn numbers(seed: u64) -> impl FnMut() -> f32 {
        let mut s = seed;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0
        }
    }

    /// `attn_rows::quantize_q8_row`.
    fn q8(x: &[f32], out: &mut [u8]) {
        let d = x.len();
        for (b, block) in x.chunks(32).enumerate() {
            let most = block.iter().fold(0f32, |m, v| m.max(v.abs()));
            let s = half::f16::from_f32(most / 127.0).max(half::f16::MIN_POSITIVE);
            for (i, v) in block.iter().enumerate() {
                out[32 * b + i] = (v / s.to_f32()).round_ties_even().clamp(-127.0, 127.0) as i8 as u8;
            }
            out[d + 2 * b..d + 2 * b + 2].copy_from_slice(&s.to_le_bytes());
        }
    }
    fn value(row: &[u8], x: usize, d: usize) -> f64 {
        let s = d + 2 * (x / 32);
        row[x] as i8 as f64 * half::f16::from_le_bytes([row[s], row[s + 1]]).to_f64()
    }

    /// A chunk's question: the cache holds `room` rows a head, the keys are `from..from + keys` of them.
    struct Asked {
        heads: usize,
        groups: usize,
        d: usize,
        rows: usize,
        keys: usize,
        room: usize,
        from: usize,
        cap: f32,
        q: Vec<f32>,
        k: Vec<u8>,
        v: Vec<u8>,
        seen: Vec<(usize, usize)>,
        sinks: Vec<f32>,
    }

    impl Asked {
        /// Scores as a model's: most small, a few keys far above the rest, and more of them the later the key where `rising`.
        fn new(heads: usize, groups: usize, d: usize, rows: usize, keys: usize, from: usize, rising: bool, cap: f32, sink: bool) -> Self {
            let mut r = numbers((heads * d + rows * 31 + keys * 7 + 1) as u64);
            let room = from + keys + 300;
            let rb = d + d / 16;
            let mut plane = |grow: bool| {
                let mut out = vec![0x7fu8; groups * room * rb];
                let mut x = vec![0f32; d];
                for g in 0..groups {
                    for p in 0..from + keys {
                        let size = match grow {
                            true if rising => 1.0 + 40.0 * p as f32 / keys as f32,
                            true if p % 97 == 5 => 12.0,
                            _ => 1.0,
                        };
                        x.iter_mut().for_each(|x| *x = r() * size);
                        let at = (g * room + p) * rb;
                        q8(&x, &mut out[at..at + rb]);
                    }
                }
                out
            };
            let (k, v) = (plane(true), plane(false));
            let q = (0..heads * rows * d).map(|_| r() * 2.0).collect();
            // Causal: the last row sees every key. One row sees none, one starts late, as in a window.
            let mut seen: Vec<_> = (0..rows).map(|i| (0, (keys - rows.min(keys) + i + 1).min(keys))).collect();
            if rows > 9 {
                seen[3] = (0, 0);
                seen[9] = (keys / 3, seen[9].1.max(keys / 3 + 1));
            }
            let sinks = (0..heads).map(|h| if sink { h as f32 * 0.5 } else { NEVER }).collect();
            Self { heads, groups, d, rows, keys, room, from, cap, q, k, v, seen, sinks }
        }
        fn scale(&self) -> f32 {
            1.0 / (self.d as f32).sqrt()
        }
        fn row_bytes(&self) -> usize {
            self.d + self.d / 16
        }
        /// Row `i` of head `h` in 64-bit arithmetic.
        fn exact(&self, h: usize, i: usize) -> Vec<f64> {
            let (d, rb) = (self.d, self.row_bytes());
            let q = &self.q[(h * self.rows + i) * d..][..d];
            let row = |plane: &'_ [u8], j: usize| -> Vec<f64> {
                let at = ((h / (self.heads / self.groups)) * self.room + self.from + j) * rb;
                (0..d).map(|x| value(&plane[at..at + rb], x, d)).collect()
            };
            let (a, b) = self.seen[i];
            let s: Vec<f64> = (a..b)
                .map(|j| {
                    let s = row(&self.k, j).iter().zip(q).map(|(k, q)| k * *q as f64).sum::<f64>() * self.scale() as f64;
                    if self.cap > 0.0 { self.cap as f64 * (s / self.cap as f64).tanh() } else { s }
                })
                .collect();
            let mut out = vec![0f64; d];
            if s.is_empty() {
                return out;
            }
            let sink = self.sinks[h];
            let mut top = s.iter().copied().fold(f64::MIN, f64::max);
            if sink > NEVER { top = top.max(sink as f64); }
            let mut whole = if sink > NEVER { (sink as f64 - top).exp() } else { 0.0 };
            for (j, s) in s.iter().enumerate() {
                let p = (s - top).exp();
                whole += p;
                for (o, v) in out.iter_mut().zip(row(&self.v, a + j)) {
                    *o += p * v;
                }
            }
            out.iter_mut().for_each(|o| *o /= whole);
            out
        }
    }

    struct Chip {
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        kept: std::cell::RefCell<Vec<Buffer>>,
    }

    impl Chip {
        fn library(&self, tile: &str, held: bool) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>, String> {
            let source = format!("#define TILE {tile}\n#define QUERIES_HELD {}\n{}", held as u8, include_str!("attention.metal"));
            self.device
                .newLibraryWithSource_options_error(&NSString::from_str(&source), Some(&MTLCompileOptions::new()))
                .map_err(|e| e.localizedDescription().to_string())
        }
        fn kernel(&self, library: &ProtocolObject<dyn MTLLibrary>, d: usize) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, String> {
            let name = format!("attention_{d}");
            let f = library.newFunctionWithName(&NSString::from_str(&name)).ok_or("no function")?;
            self.device.newComputePipelineStateWithFunction_error(&f).map_err(|e| e.localizedDescription().to_string())
        }
        fn keep(&self, which: usize, bytes: usize) -> Buffer {
            let mut kept = self.kept.borrow_mut();
            while kept.len() <= which {
                kept.push(self.device.newBufferWithLength_options(PAGE, MTLResourceOptions::StorageModeShared).unwrap());
            }
            if kept[which].length() < bytes {
                kept[which] = self.device.newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared).unwrap();
            }
            kept[which].clone()
        }
        fn put<T: Copy>(&self, which: usize, x: &[T]) -> Buffer {
            let b = self.keep(which, std::mem::size_of_val(x));
            unsafe { std::ptr::copy_nonoverlapping(x.as_ptr(), b.contents().as_ptr().cast(), x.len()) };
            b
        }
        /// The pages `x` lies in, and where in them it starts.
        fn in_place(&self, x: &[u8]) -> (Buffer, usize) {
            let at = x.as_ptr() as usize;
            let from = at % PAGE;
            let b = unsafe {
                self.device.newBufferWithBytesNoCopy_length_options_deallocator(
                    NonNull::new((at - from) as *mut c_void).unwrap(),
                    (from + x.len()).next_multiple_of(PAGE),
                    MTLResourceOptions::StorageModeShared,
                    None,
                )
            };
            (b.expect("pages"), from)
        }

        /// The answer, the whole time, the wait and the binding of the cache.
        fn attention(&self, kernel: &ProtocolObject<dyn MTLComputePipelineState>, a: &Asked, simds: usize, tile_bytes: usize, copied: bool, out: &mut [f32]) -> Result<[f64; 3], String> {
            let began = Instant::now();
            autoreleasepool(|_| {
                let (a_tile, d, rb) = (8 * simds, a.d, a.row_bytes());
                let rows = a.rows.next_multiple_of(a_tile);
                let q = self.keep(0, a.heads * rows * d * 4);
                for h in 0..a.heads {
                    unsafe {
                        let to = (q.contents().as_ptr() as *mut f32).add(h * rows * d);
                        std::ptr::copy_nonoverlapping(a.q[h * a.rows * d..].as_ptr(), to, a.rows * d);
                    }
                }
                let mut seen = vec![[0u32; 2]; rows];
                for (s, (x, y)) in seen.iter_mut().zip(&a.seen) {
                    *s = [*x as u32, *y as u32];
                }
                let (seen, sinks) = (self.put(1, &seen), self.put(2, &a.sinks));
                let answer = self.keep(3, a.heads * rows * d * 4);
                let bind = Instant::now();
                let first = a.from * rb;
                let ((k, k_at), (v, v_at)) = if copied {
                    ((self.put(4, &a.k), 0), (self.put(5, &a.v), 0))
                } else {
                    (self.in_place(&a.k), self.in_place(&a.v))
                };
                let bound = bind.elapsed();
                let sizes = Sizes {
                    key_head: (a.room * rb) as u64, value_head: (a.room * rb) as u64, heads: a.heads as u32, rows: rows as u32,
                    a_group: (a.heads / a.groups) as u32, row_bytes: rb as u32, scale: a.scale(), cap: a.cap,
                };
                let commands = self.queue.commandBuffer().ok_or("no command buffer")?;
                let encoder = commands.computeCommandEncoder().ok_or("no encoder")?;
                encoder.setComputePipelineState(kernel);
                unsafe {
                    encoder.setBytes_length_atIndex(NonNull::from(&sizes).cast(), std::mem::size_of::<Sizes>(), 0);
                    encoder.setBuffer_offset_atIndex(Some(&k), k_at + first, 1);
                    encoder.setBuffer_offset_atIndex(Some(&v), v_at + first, 2);
                    encoder.setBuffer_offset_atIndex(Some(&q), 0, 3);
                    encoder.setBuffer_offset_atIndex(Some(&seen), 0, 4);
                    encoder.setBuffer_offset_atIndex(Some(&sinks), 0, 5);
                    encoder.setBuffer_offset_atIndex(Some(&answer), 0, 6);
                    encoder.setThreadgroupMemoryLength_atIndex(32 * d * tile_bytes, 0);
                    encoder.setThreadgroupMemoryLength_atIndex(simds * (8 * 32 + 64) * 4, 1);
                }
                encoder.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize { width: rows / a_tile, height: a.heads, depth: 1 },
                    MTLSize { width: 32 * simds, height: 1, depth: 1 },
                );
                encoder.endEncoding();
                let sent = Instant::now();
                commands.commit();
                loop {
                    match commands.status() {
                        MTLCommandBufferStatus::Completed => break,
                        MTLCommandBufferStatus::Error => return Err(commands.error().map_or("no reason".into(), |e| e.localizedDescription().to_string())),
                        _ if sent.elapsed() > Duration::from_secs(20) => return Err("20 s".into()),
                        _ => std::thread::sleep(Duration::from_micros(20)),
                    }
                }
                let waited = sent.elapsed();
                for h in 0..a.heads {
                    unsafe {
                        let from = (answer.contents().as_ptr() as *const f32).add(h * rows * d);
                        std::ptr::copy_nonoverlapping(from, out[h * a.rows * d..].as_mut_ptr(), a.rows * d);
                    }
                }
                Ok([began.elapsed(), waited, bound].map(|t| t.as_secs_f64() * 1e3))
            })
        }
    }

    pub fn all() -> usize {
        let device = MTLCreateSystemDefaultDevice().expect("no Metal device");
        println!("device {}, threadgroup memory {}", device.name(), device.maxThreadgroupMemoryLength());
        let queue = device.newCommandQueue().unwrap();
        let chip = Chip { device, queue, kept: Default::default() };
        let mut wrong = 0;
        let mut ways = Vec::new();
        for (tile, bytes) in [("half", 2), ("float", 4)] {
            for held in [true, false] {
                match chip.library(tile, held) {
                    Ok(l) => ways.push((format!("{tile}{}", if held { ", queries held" } else { "" }), bytes, l)),
                    Err(e) => {
                        wrong += 1;
                        println!("DOES NOT COMPILE {tile} {held}: {e}");
                    }
                }
            }
        }
        // heads, groups, d, rows, keys, from, rising, cap, sink
        let asked = [
            (24, 8, 128, 512, 512, 0, false, 0.0, false),
            (24, 8, 128, 512, 2048, 0, false, 0.0, false),
            (24, 8, 128, 512, 8192, 0, false, 0.0, false),
            (24, 8, 128, 333, 5003, 77, true, 0.0, false),
            (28, 4, 128, 512, 4096, 0, false, 0.0, false),
            (32, 32, 96, 512, 4096, 0, false, 0.0, false),
            (8, 4, 256, 512, 4096, 0, false, 50.0, false),
            (16, 4, 256, 65, 1000, 3, true, 0.0, false),
            (64, 8, 64, 512, 4096, 0, false, 0.0, true),
            (4, 2, 64, 33, 31, 0, false, 0.0, false),
        ];
        for (heads, groups, d, rows, keys, from, rising, cap, sink) in asked {
            let a = Asked::new(heads, groups, d, rows, keys, from, rising, cap, sink);
            let macs = 2 * heads * d * a.seen.iter().map(|(x, y)| y - x).sum::<usize>();
            println!("== {heads} heads over {groups}, {d} wide, {rows} rows, {keys} keys from {from}{}{}{}: {:.2} G", if rising { ", rising" } else { "" }, if cap > 0.0 { ", capped" } else { "" }, if sink { ", sinks" } else { "" }, macs as f64 / 1e9);
            let mut out = vec![9f32; heads * rows * d];
            let places: Vec<(usize, usize)> = (0..24).map(|s| (s * 7 % heads, match s { 0 => rows - 1, 1 => 0, 2 => 3 % rows, 3 => 9 % rows, _ => s * 7919 % rows })).collect();
            let exact: Vec<Vec<f64>> = places.iter().map(|&(h, i)| a.exact(h, i)).collect();
            for (name, bytes, library) in &ways {
                if 32 * d * bytes + 8 * 320 * 4 > 32768 {
                    continue;
                }
                let kernel = match chip.kernel(library, d) {
                    Ok(k) => k,
                    Err(e) => {
                        println!("  {name}: NO KERNEL {e}");
                        wrong += 1;
                        continue;
                    }
                };
                for (simds, copied) in [(4, false), (8, false), (4, true)] {
                    if 32 * simds > kernel.maxTotalThreadsPerThreadgroup() {
                        println!("  {name}, {simds} simdgroups: only {} threads", kernel.maxTotalThreadsPerThreadgroup());
                        continue;
                    }
                    let mut least = [f64::MAX; 3];
                    let began = Instant::now();
                    out.fill(9.0);
                    let mut failed = None;
                    for i in 0..60 {
                        match chip.attention(&kernel, &a, simds, *bytes, copied, &mut out) {
                            Ok(t) => (0..3).for_each(|i| least[i] = least[i].min(t[i])),
                            Err(e) => failed = Some(e),
                        }
                        if failed.is_some() || (i >= 3 && began.elapsed() > Duration::from_millis(600)) {
                            break;
                        }
                    }
                    let mut far = 0f64;
                    for (&(h, i), want) in places.iter().zip(&exact) {
                        let got = &out[(h * rows + i) * d..][..d];
                        let size = want.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-9);
                        let off = got.iter().zip(want).map(|(g, w)| (*g as f64 - w).powi(2)).sum::<f64>().sqrt();
                        let off = if a.seen[i].0 == a.seen[i].1 { off } else { off / size };
                        far = if off.is_finite() { far.max(off) } else { f64::INFINITY };
                    }
                    let odd = out.iter().filter(|v| !v.is_finite()).count();
                    println!("  {name}, {simds} simdgroups{}: {:8.2} ms (waited {:8.2}, bound {:6.3}), {:6.0} G a second, off {far:.1e}{}{}", if copied { ", cache copied" } else { "" }, least[0], least[1], least[2], macs as f64 / 1e6 / least[1], if odd > 0 { format!(", {odd} NOT NUMBERS") } else { String::new() }, failed.map_or(String::new(), |e| format!(", FAILED {e}")));
                    wrong += (!(far < 5e-3) || odd > 0) as usize;
                }
            }
        }
        wrong
    }
}
