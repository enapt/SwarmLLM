//! An Apple chip's graphics as a multiplier: the device, its queue, our layouts'
//! kernels (`product.metal`) and a wait that ends. Every command's status and
//! error are read here; whether an answer is RIGHT is asked in `mod.rs`.

use super::attention::{Asked, Attends};
use super::{Fault, Multiplier, Shape, READ};
use crate::inference::attn_rows;
use candle_core::quantized::{GgmlDType, QTensor};
use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLGPUFamily, MTLLibrary, MTLResourceOptions, MTLSize,
};
use rayon::prelude::*;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::time::{Duration, Instant};

pub(super) type Device = Retained<ProtocolObject<dyn MTLDevice>>;
type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
type Kernel = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

/// An Apple Silicon Mac's page.
const PAGE: usize = 16 * 1024;

/// `product.metal`'s `Shape`.
#[repr(C)]
struct Sizes {
    outputs: u32,
    inputs: u32,
    rows: u32,
    pad: u32,
}

/// Threads of a threadgroup, in every kernel here: four simdgroups.
const THREADS: usize = 128;

/// `attention.metal`'s `Sizes`.
#[repr(C)]
struct AttentionSizes {
    key_head: u64,
    value_head: u64,
    heads: u32,
    rows: u32,
    a_group: u32,
    row_bytes: u32,
    scale: f32,
    cap: f32,
}

/// The widths of head `attention.metal` has a kernel for.
const HEADS: [usize; 4] = [64, 96, 128, 256];
/// Simdgroups of a threadgroup there, eight query rows each, and the most keys of a tile.
const SIMDGROUPS: usize = THREADS / 32;
const KEYS: usize = 32;
/// Numbers in a tile of keys: `KEYS` of them, half as many where they are wider than 128.
const fn a_tile_of(d: usize) -> usize {
    d * if d > 128 { KEYS / 2 } else { KEYS }
}
/// `attention.metal`'s score nobody sees.
const NEVER: f32 = -1e30;
/// Bytes of a number in a tile of keys (floats; one of values, halves, takes its place after it).
const TILE_BYTES: usize = 4;

/// A weight's own memory as the graphics read it: the pages it lies in, and where
/// in the first of them it starts (llama.cpp's `ggml_metal_buffer_map`). Read
/// only; dropped before that memory is (`repack::Repacked::beside`).
pub(crate) struct Laid {
    pages: Buffer,
    from: usize,
    kernel: Kernel,
    /// A row's weights in one of its blocks: a row's length is a multiple of it.
    wide: usize,
}
// SAFETY: Metal's buffers and pipelines may be used from any thread (Apple,
// "Metal Programming Guide": only encoders and command buffers may not); this one
// is only ever read.
unsafe impl Send for Laid {}
unsafe impl Sync for Laid {}

pub(crate) struct Metal {
    device: Device,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    /// The product's for each type of weight, [`READ`]'s.
    products: Vec<(GgmlDType, Kernel)>,
    /// A prompt's attention, for each width of head there is a kernel for.
    attention: Vec<(usize, Kernel)>,
    /// The rows' buffer, then an answer's for each weight of a command, kept from
    /// one product to the next.
    kept: Vec<Buffer>,
}
// SAFETY: as `Laid`; the queue is documented to be shared between threads, and
// one product at a time is made (`&mut self`).
unsafe impl Send for Metal {}

/// This Mac's graphics, where they have the matrix instructions. `any` takes a
/// device without asking its family: GitHub's virtual Macs call themselves Apple5
/// and have them all the same. Nothing is asked of the chip yet.
pub(super) fn device(any: bool) -> Result<Device, Fault> {
    autoreleasepool(|_| {
        let device =
            MTLCreateSystemDefaultDevice().ok_or_else(|| Fault::None("no Metal device".into()))?;
        if !any && !device.supportsFamily(MTLGPUFamily::Apple7) {
            let older = format!("{} is older than the M1's", device.name());
            return Err(Fault::None(older));
        }
        Ok(device)
    })
}

pub(super) fn name_of(device: &Device) -> String {
    device.name().to_string()
}

impl Metal {
    /// The kernels made ready: macOS compiles them, some tenths of a second.
    pub(super) fn on(device: Device) -> Result<Self, Fault> {
        autoreleasepool(|_| {
            let queue = device
                .newCommandQueue()
                .ok_or_else(|| Fault::Refused("no command queue".into()))?;
            let compiled = |source: &str| {
                device
                    .newLibraryWithSource_options_error(
                        &NSString::from_str(source),
                        Some(&MTLCompileOptions::new()),
                    )
                    .map_err(|e| {
                        Fault::Refused(format!(
                            "the kernels do not compile: {}",
                            e.localizedDescription()
                        ))
                    })
            };
            let library = compiled(include_str!("product.metal"))?;
            let attention = compiled(include_str!("attention.metal"))?;
            let kernel = |library: &ProtocolObject<dyn MTLLibrary>, name: &str| {
                let function = library
                    .newFunctionWithName(&NSString::from_str(name))
                    .ok_or_else(|| Fault::Refused(format!("no kernel {name}")))?;
                let kernel = device
                    .newComputePipelineStateWithFunction_error(&function)
                    .map_err(|e| Fault::Refused(format!("{name}: {}", e.localizedDescription())))?;
                // A kernel that fills the registers is given fewer threads than its tiles are cut for.
                let (most, wide) = (
                    kernel.maxTotalThreadsPerThreadgroup(),
                    kernel.threadExecutionWidth(),
                );
                if most < THREADS || wide != 32 {
                    return Err(Fault::Refused(format!(
                        "{name} runs on {most} threads, {wide} at a time"
                    )));
                }
                Ok(kernel)
            };
            // A type this chip or its system refuses the kernel of stays the
            // processor's; where it refuses them all, its first word is told.
            let (mut products, mut refused) = (Vec::with_capacity(READ.len()), None);
            for (dtype, name) in READ {
                match kernel(&library, name) {
                    Ok(made) => products.push((dtype, made)),
                    Err(fault) => {
                        tracing::warn!(%name, ?fault, "a Mac's graphics have no such kernel");
                        refused = refused.or(Some(fault));
                    }
                }
            }
            if let Some(fault) = refused.filter(|_| products.is_empty()) {
                return Err(fault);
            }
            // A width this chip has no room for stays the processor's.
            let attention = HEADS
                .iter()
                .filter_map(|&d| Some((d, kernel(&attention, &format!("attention_{d}")).ok()?)))
                .collect();
            Ok(Self {
                device,
                queue,
                products,
                attention,
                kept: Vec::new(),
            })
        })
    }

    /// Buffer `which` of [`Self::kept`], at least `bytes` long.
    fn keep(&mut self, which: usize, bytes: usize) -> Result<(), Fault> {
        if self.kept.get(which).is_some_and(|b| b.length() >= bytes) {
            return Ok(());
        }
        let made = self
            .device
            .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| Fault::Refused(format!("no buffer of {bytes} bytes")))?;
        if which < self.kept.len() {
            self.kept[which] = made;
        } else {
            self.kept.push(made);
        }
        Ok(())
    }
}

impl Multiplier for Metal {
    type Weight = Laid;

    fn reads(&self, dtype: GgmlDType) -> bool {
        self.products.iter().any(|(read, _)| *read == dtype)
    }

    fn weight(&self, q: &QTensor) -> Result<Laid, Fault> {
        let four = q
            .four_rows()
            .ok_or_else(|| Fault::Refused("a weight in the file's layout".into()))?;
        let kernel = self.products.iter().find(|(read, _)| *read == four.dtype);
        let (_, kernel) =
            kernel.ok_or_else(|| Fault::Refused(format!("no kernel reads {:?}", four.dtype)))?;
        let at = four.bytes.as_ptr() as usize;
        let from = at % PAGE;
        let bytes = (from + four.bytes.len()).next_multiple_of(PAGE);
        let first = NonNull::new((at - from) as *mut c_void)
            .ok_or_else(|| Fault::Refused("an empty weight".into()))?;
        // SAFETY: whole pages, each holding a part of the weight, so they stay
        // mapped as long as it lives, and it outlives this buffer
        // (`repack::Repacked` drops what is beside it first). The kernels only
        // read, and only the weight's own bytes.
        let pages = autoreleasepool(|_| unsafe {
            self.device
                .newBufferWithBytesNoCopy_length_options_deallocator(
                    first,
                    bytes,
                    MTLResourceOptions::StorageModeShared,
                    None,
                )
        });
        let pages = pages
            .ok_or_else(|| Fault::Refused(format!("no buffer over a weight of {bytes} bytes")))?;
        Ok(Laid {
            pages,
            from,
            kernel: kernel.clone(),
            wide: four.dtype.block_size(),
        })
    }

    fn multiply(
        &mut self,
        asked: &[(&Laid, Shape)],
        lhs: &[f32],
        limit: Duration,
        meanwhile: &mut dyn FnMut(),
    ) -> Result<(Vec<&[f32]>, Duration), Fault> {
        self.keep(0, std::mem::size_of_val(lhs))?;
        for (i, (weight, shape)) in asked.iter().enumerate() {
            if lhs.len() != shape.rows * shape.inputs
                || shape.inputs % weight.wide != 0
                || shape.outputs % 4 != 0
            {
                return Err(Fault::Refused(format!(
                    "{shape:?} of {} numbers",
                    lhs.len()
                )));
            }
            self.keep(
                i + 1,
                shape.rows * shape.outputs * std::mem::size_of::<f32>(),
            )?;
        }
        // SAFETY: the buffer is at least that long and shared, any bytes are floats, and
        // no command of ours runs: each was waited for, or was the last ever made.
        let to = unsafe {
            std::slice::from_raw_parts_mut(self.kept[0].contents().as_ptr() as *mut f32, lhs.len())
        };
        // On every core: a feed-forward's way down brings 19 MB for 512 rows.
        const A_PIECE: usize = 64 * 1024;
        to.par_chunks_mut(A_PIECE)
            .zip(lhs.par_chunks(A_PIECE))
            .for_each(|(to, from)| to.copy_from_slice(from));
        let took = autoreleasepool(|_| {
            let refused = |what: &str| Fault::Refused(what.to_string());
            let commands = self
                .queue
                .commandBuffer()
                .ok_or_else(|| refused("no command buffer"))?;
            let encoder = commands
                .computeCommandEncoder()
                .ok_or_else(|| refused("no encoder"))?;
            for ((weight, shape), answer) in asked.iter().zip(&self.kept[1..]) {
                let narrow =
                    |n: usize| u32::try_from(n).map_err(|_| refused("a size past 32 bits"));
                let sizes = Sizes {
                    outputs: narrow(shape.outputs)?,
                    inputs: narrow(shape.inputs)?,
                    rows: narrow(shape.rows)?,
                    pad: 0,
                };
                encoder.setComputePipelineState(&weight.kernel);
                // SAFETY: `sizes` is copied by the call; a command buffer keeps
                // the buffers bound to it until it ends.
                unsafe {
                    encoder.setBytes_length_atIndex(
                        NonNull::from(&sizes).cast(),
                        std::mem::size_of::<Sizes>(),
                        0,
                    );
                    encoder.setBuffer_offset_atIndex(Some(&weight.pages), weight.from, 1);
                    encoder.setBuffer_offset_atIndex(Some(&self.kept[0]), 0, 2);
                    encoder.setBuffer_offset_atIndex(Some(answer), 0, 3);
                    // A tile of the weight (64 x 32) and one of the rows (32 x 32).
                    encoder.setThreadgroupMemoryLength_atIndex(
                        (64 + 32) * 32 * std::mem::size_of::<f32>(),
                        0,
                    );
                }
                encoder.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize {
                        width: shape.rows.div_ceil(32),
                        height: shape.outputs.div_ceil(64),
                        depth: 1,
                    },
                    MTLSize {
                        width: 128,
                        height: 1,
                        depth: 1,
                    },
                );
            }
            encoder.endEncoding();
            to_its_end(&commands, limit, meanwhile)
        })?;
        let answers = asked
            .iter()
            .zip(&self.kept[1..])
            // SAFETY: the command ended, so nothing writes the buffer until the
            // next product, which the borrow of `self` keeps off; it is at least
            // that long, and any bytes are floats.
            .map(|((_, shape), answer)| unsafe {
                std::slice::from_raw_parts(
                    answer.contents().as_ptr() as *const f32,
                    shape.rows * shape.outputs,
                )
            })
            .collect();
        Ok((answers, took))
    }
}

/// macOS's own version: 15, and the whole of it, `15.6.1`.
pub(super) fn system_version() -> (u16, String) {
    let v = objc2_foundation::NSProcessInfo::processInfo().operatingSystemVersion();
    (
        u16::try_from(v.majorVersion).unwrap_or(0),
        format!("{}.{}.{}", v.majorVersion, v.minorVersion, v.patchVersion),
    )
}

/// How long after every core came free a command's end may still be told.
const TOLD_LATE: Duration = Duration::from_micros(300);

/// Send `commands`, do what is to be done `meanwhile`, and wait until they ended, or
/// longer than `limit` after that. How long the chip took: to the end of the wait, or where they
/// had ended before it, by the chip's own clock. Their end is told late where every core is at work
/// `meanwhile`, so an end told as soon as that is over was before it too.
fn to_its_end(
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
    limit: Duration,
    meanwhile: &mut dyn FnMut(),
) -> Result<Duration, Fault> {
    let began = Instant::now();
    commands.commit();
    meanwhile();
    let ended_before = commands.status() == MTLCommandBufferStatus::Completed;
    let waiting = Instant::now();
    loop {
        match commands.status() {
            MTLCommandBufferStatus::Completed
                if ended_before
                    || (waiting.duration_since(began) > TOLD_LATE
                        && waiting.elapsed() < TOLD_LATE) =>
            {
                let seconds = commands.GPUEndTime() - commands.GPUStartTime();
                return Ok(Duration::try_from_secs_f64(seconds).unwrap_or_default());
            }
            MTLCommandBufferStatus::Completed => return Ok(began.elapsed()),
            MTLCommandBufferStatus::Error => {
                let why = commands
                    .error()
                    .map(|e| e.localizedDescription().to_string());
                return Err(Fault::Failed(
                    why.unwrap_or_else(|| "no reason given".into()),
                ));
            }
            _ if waiting.elapsed() > limit => return Err(Fault::TooLong(limit)),
            _ if waiting.elapsed() < Duration::from_micros(100) => std::hint::spin_loop(),
            _ => std::thread::sleep(Duration::from_micros(20)),
        }
    }
}

impl Attends for Metal {
    fn attends(&self, d: usize) -> bool {
        self.attention.iter().any(|(wide, _)| *wide == d)
    }

    fn attend(&mut self, asked: &Asked<'_>, limit: Duration) -> Result<Vec<&[f32]>, Fault> {
        let Asked { heads, rows, d, .. } = *asked;
        let refused = |what: &str| Fault::Refused(what.to_string());
        let kernel = self.attention.iter().find(|(wide, _)| *wide == d);
        let kernel = kernel.ok_or_else(|| refused("no kernel for this width of head"))?;
        let kernel = kernel.1.clone();
        // Whole threadgroups of rows: those past the last see no key.
        let a_tile = 8 * SIMDGROUPS;
        let padded = rows.next_multiple_of(a_tile);
        let numbers = heads * padded * d;
        let narrow = |n: usize| u32::try_from(n).map_err(|_| refused("a size past 32 bits"));
        let mut seen = vec![[0u32; 2]; padded];
        for (to, s) in seen.iter_mut().zip(asked.seen) {
            *to = [narrow(s.start)?, narrow(s.end)?];
        }
        let sinks: Vec<f32> = match asked.sinks {
            Some(s) => s.iter().map(|s| s.max(NEVER)).collect(),
            None => vec![NEVER; heads],
        };
        self.keep(0, numbers * std::mem::size_of::<f32>())?;
        self.keep(1, numbers * std::mem::size_of::<f32>())?;
        self.keep(2, std::mem::size_of_val(&seen[..]))?;
        self.keep(3, std::mem::size_of_val(&sinks[..]))?;
        // The keys and values too: read where they are they came 5% later (GitHub's virtual M1, 512 rows of 2,048 to 8,192
        // keys, 2026-12-31), and a command that did not end would read a cache that is gone.
        let head_bytes = asked.keys * attn_rows::q8_row_len(d);
        for (which, (from, apart)) in [(asked.k, asked.k_head), (asked.v, asked.v_head)]
            .into_iter()
            .enumerate()
        {
            self.keep(4 + which, heads / asked.a_group * head_bytes)?;
            // SAFETY: as below.
            let to = unsafe {
                std::slice::from_raw_parts_mut(
                    self.kept[4 + which].contents().as_ptr() as *mut u8,
                    heads / asked.a_group * head_bytes,
                )
            };
            to.par_chunks_mut(head_bytes)
                .enumerate()
                .for_each(|(head, to)| to.copy_from_slice(&from[head * apart..][..head_bytes]));
        }
        // SAFETY: each buffer is at least that long and shared, and no command of ours runs (see `multiply`).
        unsafe {
            let (q, out) = (
                self.kept[0].contents().as_ptr() as *mut f32,
                self.kept[1].contents().as_ptr() as *mut f32,
            );
            for (head, from) in asked.q.chunks_exact(rows * d).enumerate() {
                std::ptr::copy_nonoverlapping(from.as_ptr(), q.add(head * padded * d), from.len());
            }
            for row in 0..heads * padded {
                *out.add(row * d + row % d) = f32::NAN;
            }
            let to = self.kept[2].contents().as_ptr().cast();
            std::ptr::copy_nonoverlapping(seen.as_ptr(), to, seen.len());
            let to = self.kept[3].contents().as_ptr().cast();
            std::ptr::copy_nonoverlapping(sinks.as_ptr(), to, sinks.len());
        }
        let sizes = AttentionSizes {
            key_head: head_bytes as u64,
            value_head: head_bytes as u64,
            heads: narrow(heads)?,
            rows: narrow(padded)?,
            a_group: narrow(asked.a_group)?,
            row_bytes: narrow(attn_rows::q8_row_len(d))?,
            scale: asked.scale,
            cap: asked.cap.unwrap_or(0.0),
        };
        autoreleasepool(|_| {
            let commands = self
                .queue
                .commandBuffer()
                .ok_or_else(|| refused("no command buffer"))?;
            let encoder = commands
                .computeCommandEncoder()
                .ok_or_else(|| refused("no encoder"))?;
            encoder.setComputePipelineState(&kernel);
            // SAFETY: `sizes` is copied by the call; a command buffer keeps the buffers bound to it until it ends.
            unsafe {
                encoder.setBytes_length_atIndex(
                    NonNull::from(&sizes).cast(),
                    std::mem::size_of::<AttentionSizes>(),
                    0,
                );
                encoder.setBuffer_offset_atIndex(Some(&self.kept[4]), 0, 1);
                encoder.setBuffer_offset_atIndex(Some(&self.kept[5]), 0, 2);
                encoder.setBuffer_offset_atIndex(Some(&self.kept[0]), 0, 3);
                encoder.setBuffer_offset_atIndex(Some(&self.kept[2]), 0, 4);
                encoder.setBuffer_offset_atIndex(Some(&self.kept[3]), 0, 5);
                encoder.setBuffer_offset_atIndex(Some(&self.kept[1]), 0, 6);
                // A tile of keys or values, then each simdgroup's scores and an 8 x 8 diagonal.
                encoder.setThreadgroupMemoryLength_atIndex(a_tile_of(d) * TILE_BYTES, 0);
                encoder.setThreadgroupMemoryLength_atIndex(
                    SIMDGROUPS * (8 * KEYS + 64) * std::mem::size_of::<f32>(),
                    1,
                );
            }
            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: padded / a_tile,
                    height: heads,
                    depth: 1,
                },
                MTLSize {
                    width: THREADS,
                    height: 1,
                    depth: 1,
                },
            );
            encoder.endEncoding();
            to_its_end(&commands, limit, &mut || {})
        })?;
        // SAFETY: the command ended, so nothing writes the buffer until the next answer, which the borrow of `self`
        // keeps off; it is at least that long, and any bytes are floats.
        let all = unsafe {
            std::slice::from_raw_parts(self.kept[1].contents().as_ptr() as *const f32, numbers)
        };
        Ok(all
            .chunks_exact(padded * d)
            .map(|head| &head[..rows * d])
            .collect())
    }
}
