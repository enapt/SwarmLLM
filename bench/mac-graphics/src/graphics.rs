//! An Apple chip's graphics as a matrix multiplier for a prompt's rows: the device, its queue, and a wait that ends.
//!
//! Metal fails without saying so (candle #4105, #3705): every command buffer's status and error are read here, a wait
//! has a limit, and the caller compares outputs with the processor's (`docs/plans/apple_gpu.md` § 3).

use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue, MTLCompileOptions,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice, MTLGPUFamily,
    MTLLibrary, MTLResourceOptions, MTLSize,
};
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::time::{Duration, Instant};

/// Why the graphics did not answer. Each is a reason to do the product on the processor.
#[derive(Debug)]
pub enum Fault {
    /// No device, or one without the matrix instructions (Apple7 and later).
    None(String),
    /// Metal refused to make something: a buffer, a kernel.
    Refused(String),
    /// A command buffer ended in an error.
    Failed(String),
    /// It had not ended after this long.
    TooLong(Duration),
}

type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
type Kernel = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Shape {
    pub outputs: u32,
    pub inputs: u32,
    pub rows: u32,
    pub pad: u32,
}

/// A weight the graphics read where the processor keeps it. Borrows that memory: it must outlive this.
pub struct Weight<'a> {
    buffer: Buffer,
    _memory: std::marker::PhantomData<&'a [u8]>,
}

/// What a product took: on the graphics' own clock, and from the asker's side with both copies.
#[derive(Debug, Clone, Copy, Default)]
pub struct Took {
    pub whole: Duration,
    pub waited: Duration,
}

pub struct Graphics {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    exact: Retained<ProtocolObject<dyn MTLLibrary>>,
    fast: Retained<ProtocolObject<dyn MTLLibrary>>,
    kernels: RefCell<HashMap<&'static str, Kernel>>,
    /// The activation's and the answer's buffers, kept from one product to the next.
    kept: RefCell<[Option<Buffer>; 2]>,
}

pub const PAGE: usize = 16384;

impl Graphics {
    /// `any` takes a device without the family check (GitHub's virtual Macs call themselves Apple5).
    pub fn new(any: bool) -> Result<Self, Fault> {
        autoreleasepool(|_| {
            let device = MTLCreateSystemDefaultDevice().ok_or_else(|| Fault::None("no Metal device".into()))?;
            if !any && !device.supportsFamily(MTLGPUFamily::Apple7) {
                return Err(Fault::None(format!("{} is older than Apple7", device.name())));
            }
            let queue = device.newCommandQueue().ok_or_else(|| Fault::Refused("no command queue".into()))?;
            let library = |fast: bool| {
                let options = MTLCompileOptions::new();
                #[allow(deprecated)] // `mathMode` is macOS 15's
                options.setFastMathEnabled(fast);
                let source = NSString::from_str(include_str!("product.metal"));
                device
                    .newLibraryWithSource_options_error(&source, Some(&options))
                    .map_err(|e| Fault::Refused(format!("the kernels do not compile: {}", e.localizedDescription())))
            };
            let (exact, fast) = (library(false)?, library(true)?);
            Ok(Self {
                device,
                queue,
                exact,
                fast,
                kernels: Default::default(),
                kept: Default::default(),
            })
        })
    }

    pub fn name(&self) -> String {
        self.device.name().to_string()
    }

    fn kernel(&self, name: &'static str, exact: bool) -> Result<Kernel, Fault> {
        if let Some(k) = self.kernels.borrow().get(name) {
            return Ok(k.clone());
        }
        let library = if exact { &self.exact } else { &self.fast };
        let function = library
            .newFunctionWithName(&NSString::from_str(name))
            .ok_or_else(|| Fault::Refused(format!("no kernel {name}")))?;
        let k = self
            .device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|e| Fault::Refused(format!("{name}: {}", e.localizedDescription())))?;
        self.kernels.borrow_mut().insert(name, k.clone());
        Ok(k)
    }

    /// `memory`, page-aligned and whole pages long, as the graphics' own without a copy.
    pub fn weight<'a>(&self, memory: &'a [u8]) -> Result<Weight<'a>, Fault> {
        let at = memory.as_ptr();
        if at as usize % PAGE != 0 || memory.len() % PAGE != 0 || memory.is_empty() {
            return Err(Fault::Refused("a weight off the page".into()));
        }
        // SAFETY: page-aligned, whole pages, alive for 'a, only read by the kernels.
        let buffer = unsafe {
            self.device.newBufferWithBytesNoCopy_length_options_deallocator(
                NonNull::new_unchecked(at as *mut c_void),
                memory.len(),
                MTLResourceOptions::StorageModeShared,
                None,
            )
        };
        buffer
            .map(|buffer| Weight { buffer, _memory: std::marker::PhantomData })
            .ok_or_else(|| Fault::Refused(format!("no buffer over {} bytes", memory.len())))
    }

    fn kept(&self, which: usize, bytes: usize) -> Result<Buffer, Fault> {
        let mut kept = self.kept.borrow_mut();
        if let Some(b) = kept[which].as_ref().filter(|b| b.length() >= bytes) {
            return Ok(b.clone());
        }
        let made = self
            .device
            .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| Fault::Refused(format!("no buffer of {bytes} bytes")))?;
        kept[which] = Some(made.clone());
        Ok(made)
    }

    /// One dispatch, committed and waited for.
    fn run(
        &self,
        kernel: &Kernel,
        shape: Shape,
        buffers: &[&Buffer],
        held: usize,
        groups: Option<MTLSize>,
        threads: MTLSize,
        limit: Duration,
    ) -> Result<Duration, Fault> {
        let refused = |what: &str| Fault::Refused(what.to_string());
        let commands = self.queue.commandBuffer().ok_or_else(|| refused("no command buffer"))?;
        let encoder = commands.computeCommandEncoder().ok_or_else(|| refused("no encoder"))?;
        encoder.setComputePipelineState(kernel);
        // SAFETY: `shape` is copied by the call; the buffers are alive until the wait below ends, or are leaked to the
        // command buffer (which retains what it uses) where it does not.
        unsafe {
            encoder.setBytes_length_atIndex(NonNull::from(&shape).cast(), std::mem::size_of::<Shape>(), 0);
            for (i, b) in buffers.iter().enumerate() {
                encoder.setBuffer_offset_atIndex(Some(b), 0, i + 1);
            }
            if held > 0 {
                encoder.setThreadgroupMemoryLength_atIndex(held, 0);
            }
        }
        match groups {
            Some(groups) => encoder.dispatchThreadgroups_threadsPerThreadgroup(groups, threads),
            None => {
                let width = MTLSize { width: kernel.threadExecutionWidth().min(threads.width), height: 1, depth: 1 };
                encoder.dispatchThreads_threadsPerThreadgroup(threads, width)
            }
        }
        encoder.endEncoding();
        let began = Instant::now();
        commands.commit();
        loop {
            match commands.status() {
                MTLCommandBufferStatus::Completed => return Ok(began.elapsed()),
                MTLCommandBufferStatus::Error => {
                    let why = commands.error().map(|e| e.localizedDescription().to_string());
                    return Err(Fault::Failed(why.unwrap_or_else(|| "no reason given".into())));
                }
                _ if began.elapsed() > limit => return Err(Fault::TooLong(began.elapsed())),
                _ if began.elapsed() < Duration::from_micros(100) => std::hint::spin_loop(),
                _ => std::thread::sleep(Duration::from_micros(20)),
            }
        }
    }

    /// Every weight as f32, `[outputs, inputs]`, without fast arithmetic: what the processor's `to_float` says.
    pub fn unpack(&self, name: &'static str, w: &Weight, shape: Shape, out: &mut [f32]) -> Result<(), Fault> {
        assert_eq!(out.len(), shape.outputs as usize * shape.inputs as usize);
        autoreleasepool(|_| {
            let kernel = self.kernel(name, true)?;
            let bytes = std::mem::size_of_val(out);
            let there = self.kept(1, bytes)?;
            let threads = MTLSize { width: shape.inputs as usize / 16, height: shape.outputs as usize, depth: 1 };
            self.run(&kernel, shape, &[&w.buffer, &there], 0, None, threads, Duration::from_secs(5))?;
            // SAFETY: the buffer holds `bytes` at least and nothing writes it any more.
            unsafe { std::ptr::copy_nonoverlapping(there.contents().as_ptr() as *const f32, out.as_mut_ptr(), out.len()) };
            Ok(())
        })
    }

    /// `lhs` (`[rows, inputs]`) times the weight, into `out` (`[rows, outputs]`).
    pub fn product(&self, name: &'static str, w: &Weight, shape: Shape, lhs: &[f32], out: &mut [f32], limit: Duration) -> Result<Took, Fault> {
        let (n, k, m) = (shape.outputs as usize, shape.inputs as usize, shape.rows as usize);
        assert!(lhs.len() == m * k && out.len() == m * n && k % 256 == 0 && n % 4 == 0);
        let began = Instant::now();
        autoreleasepool(|_| {
            let kernel = self.kernel(name, false)?;
            let (x, y) = (self.kept(0, std::mem::size_of_val(lhs))?, self.kept(1, std::mem::size_of_val(out))?);
            // SAFETY: each buffer is at least that long, shared, and no command of ours runs.
            unsafe { std::ptr::copy_nonoverlapping(lhs.as_ptr(), x.contents().as_ptr() as *mut f32, lhs.len()) };
            let groups = MTLSize { width: m.div_ceil(32), height: n.div_ceil(64), depth: 1 };
            let threads = MTLSize { width: 128, height: 1, depth: 1 };
            // The weight's tile (64 x 32), as floats at most, and the rows' (32 x 32).
            let held = (64 + 32) * 32 * 4;
            let waited = self.run(&kernel, shape, &[&w.buffer, &x, &y], held, Some(groups), threads, limit)?;
            unsafe { std::ptr::copy_nonoverlapping(y.contents().as_ptr() as *const f32, out.as_mut_ptr(), out.len()) };
            Ok(Took { whole: began.elapsed(), waited })
        })
    }
}
