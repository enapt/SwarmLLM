//! Vision Language Model (VLM) support for multimodal inference.
//!
//! This module provides:
//! - Image preprocessing: resize, normalize, convert to candle tensors
//! - Vision encoder (ViT-style): patch embedding, transformer blocks, projection
//! - Multimodal projection: map vision features into the LLM embedding space
//! - Projectors, chosen by the file's `clip.projector_type`: LLaVA's MLP
//!   (`mlp`, CLIP ViT) and Gemma 3's (`gemma3`, SigLIP + 4×4 pool + RMS norm +
//!   linear); any other kind is refused by name
//!
//! The vision encoder can run as a separate shard — the node encoding an
//! image sends its rows beside the prompt, and the first segment puts them
//! where the prompt marks the image ([`MEDIA_MARKER`], [`splice_image_rows`]).

use candle_core::{Device, IndexOp, Tensor};
use candle_nn::{Linear, Module};

use super::vision_rows;
use crate::error::SwarmError;
use crate::types::{ImageData, VisionConfig};

// ── Image Preprocessing ──

// Default CLIP normalization constants (ImageNet). These are the canonical
// published values from OpenAI's CLIP repo; the extra precision (>7 sig figs)
// exceeds f32's range and clippy flags it, but truncating would silently drift
// from upstream — the allow is the documented exception.
#[allow(clippy::excessive_precision)]
const CLIP_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
#[allow(clippy::excessive_precision)]
const CLIP_STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

/// How an image is made the encoder's square, read off the projector the way
/// llama.cpp's `mtmd_image_preprocessor_fixed_size` does: scaled to fit inside
/// the square, keeping its shape, and centred on `pad` — `PAD_CEIL`, so the
/// scaled sides are rounded UP and the offsets are integer halves of what is
/// left. Neither family stretches a picture.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Preprocess {
    /// The side of the square the encoder reads.
    pub size: u32,
    /// Per-channel mean and spread (`clip.vision.image_mean` / `image_std`).
    pub mean: [f32; 3],
    pub std: [f32; 3],
    /// The colour around a picture that is not square: LLaVA's `expand2square`
    /// fills with the mean (llama.cpp's `{122, 116, 104}` for CLIP's), Gemma 3
    /// with black.
    pub pad: [u8; 3],
    pub resample: Resample,
}

/// The filter a picture is resized with — both antialiased when shrinking, as
/// Pillow's are (llama.cpp's `resize_pillow`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resample {
    /// Gemma 3 (`RESIZE_ALGO_BILINEAR`).
    Bilinear,
    /// LLaVA (llama.cpp's default, `RESIZE_ALGO_BICUBIC`): Pillow's bicubic is
    /// Keys' cubic at a = -0.5, which is Catmull-Rom.
    Bicubic,
}

impl Resample {
    fn filter(self) -> image::imageops::FilterType {
        match self {
            Self::Bilinear => image::imageops::FilterType::Triangle,
            Self::Bicubic => image::imageops::FilterType::CatmullRom,
        }
    }
}

/// LLaVA's padding colour: the mean as bytes, truncated — LLaVA's
/// `expand2square(image, tuple(int(x * 255) for x in image_mean))`.
fn mean_as_bytes(mean: [f32; 3]) -> [u8; 3] {
    mean.map(|m| (m * 255.0).clamp(0.0, 255.0) as u8)
}

/// The scaled size and offset of an image letterboxed into a `size` square —
/// llama.cpp's `img_tool::resize` with `PAD_CEIL`.
fn letterbox_geometry(width: u32, height: u32, size: u32) -> (u32, u32, u32, u32) {
    let scale = (size as f32 / width as f32).min(size as f32 / height as f32);
    let w = ((width as f32 * scale).ceil() as u32).clamp(1, size);
    let h = ((height as f32 * scale).ceil() as u32).clamp(1, size);
    (w, h, (size - w) / 2, (size - h) / 2)
}

/// The most pixels a reader is handed. Every reader scales a picture down to
/// under a megapixel first, so a larger one only costs memory.
pub(crate) const MAX_IMAGE_PIXELS: u64 = 4096 * 4096;

/// The most pixels taken from this computer's own user: a phone's 50-megapixel
/// photo, scaled down to [`MAX_IMAGE_PIXELS`] once decoded.
pub(crate) const MOST_PIXELS_FROM_THE_OWNER: u64 = 64 * 1024 * 1024;

/// A picture file's pixels, the right way up. The one decoder for a picture
/// from outside, through the API or from another computer.
///
/// Its size is read off the header and held to `most_pixels` BEFORE a pixel is
/// decoded: a PNG of 100 KB can say it is 22,600 pixels square, and took over a
/// gigabyte to be told it is too large (pre-release review, 2026-12-24). A
/// camera stores a portrait photo lying on its side with a mark saying so
/// (EXIF `Orientation`); HuggingFace's `load_image` turns it
/// (`ImageOps.exif_transpose`), and unturned its text is read sideways.
pub(crate) fn decode_picture(file: &[u8], most_pixels: u64) -> Result<ImageData, String> {
    use image::ImageDecoder;
    // 16-bit RGBA, the widest a PNG holds, and the decoder's own buffers.
    let most_bytes = (most_pixels * 8).min(512 * 1024 * 1024) + 16 * 1024 * 1024;
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(most_bytes);
    let mut reader = image::ImageReader::new(std::io::Cursor::new(file))
        .with_guessed_format()
        .map_err(|e| e.to_string())?;
    reader.limits(limits);
    let mut decoder = reader.into_decoder().map_err(|e| e.to_string())?;
    let (width, height) = decoder.dimensions();
    let pixels = u64::from(width) * u64::from(height);
    if pixels == 0 || pixels > most_pixels {
        return Err(format!(
            "the picture is {width} x {height} pixels, and at most {} million are taken",
            most_pixels / 1_000_000
        ));
    }
    let turned = decoder
        .orientation()
        .unwrap_or(image::metadata::Orientation::NoTransforms);
    let picture = image::DynamicImage::from_decoder(decoder).map_err(|e| e.to_string())?;
    // Eight bits a colour first: turning makes a second copy.
    let mut picture = image::DynamicImage::ImageRgb8(picture.into_rgb8());
    picture.apply_orientation(turned);
    let mut rgb = picture.into_rgb8();
    if pixels > MAX_IMAGE_PIXELS {
        let scale = (MAX_IMAGE_PIXELS as f64 / pixels as f64).sqrt();
        let side = |n: u32| ((f64::from(n) * scale) as u32).max(1);
        let (width, height) = (side(rgb.width()), side(rgb.height()));
        if u64::from(width) * u64::from(height) > MAX_IMAGE_PIXELS {
            return Err(format!(
                "the picture is too narrow to read: {width} x {height}"
            ));
        }
        rgb = image::imageops::thumbnail(&rgb, width, height);
    }
    let (width, height) = rgb.dimensions();
    Ok(ImageData {
        rgb_bytes: rgb.into_raw(),
        width,
        height,
        rows: None,
    })
}

/// The most bytes of a picture sent to another computer: a JSON message is
/// refused past 4 MB, and writes a byte as 3.6 characters.
const MOST_JPEG_BYTES: usize = 1_000_000;

/// A picture as another computer is sent it to read: a JPEG no larger than the
/// readers can use (the largest looks at 896 pixels a side; half as much again
/// is kept for its own scaling) and always within [`MOST_JPEG_BYTES`]. A photo
/// went out whole, never left past about a megabyte, and its sender waited two
/// minutes for each computer it had asked (security review, 2026-12-24).
pub(crate) fn jpeg_for_the_wire(picture: &ImageData) -> Result<Vec<u8>, SwarmError> {
    let unreadable = |e: String| SwarmError::Inference(format!("JPEG encode: {e}"));
    let whole = image::RgbImage::from_raw(picture.width, picture.height, picture.rgb_bytes.clone())
        .ok_or_else(|| unreadable("the pixels do not fill the picture's size".into()))?;
    let mut jpeg = Vec::new();
    // A photo fits at the first; the rest are for noise.
    for (most_side, quality) in [(1344, 92), (1344, 75), (896, 75), (896, 40)] {
        let longest = whole.width().max(whole.height());
        let scaled = if longest > most_side {
            let side = |n: u32| (u64::from(n) * u64::from(most_side) / u64::from(longest)).max(1);
            let (width, height) = (side(whole.width()) as u32, side(whole.height()) as u32);
            std::borrow::Cow::Owned(image::imageops::resize(
                &whole,
                width,
                height,
                image::imageops::FilterType::Triangle,
            ))
        } else {
            std::borrow::Cow::Borrowed(&whole)
        };
        jpeg.clear();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, quality)
            .encode_image(scaled.as_ref())
            .map_err(|e| unreadable(e.to_string()))?;
        if jpeg.len() <= MOST_JPEG_BYTES {
            return Ok(jpeg);
        }
    }
    Err(unreadable(format!(
        "still {} bytes at its smallest",
        jpeg.len()
    )))
}

/// Preprocess an image for the vision encoder.
///
/// 1. Letterbox into `pre.size x pre.size` on `pre.pad`, resized with
///    `pre.resample`
/// 2. Convert to f32 [0, 1]
/// 3. Normalize with the projector's mean/std
/// 4. Return tensor of shape (3, H, W)
fn preprocess_image(
    image: &ImageData,
    pre: &Preprocess,
    device: &Device,
) -> Result<Tensor, SwarmError> {
    let img_buf = pixels_of(image)?;
    let size = pre.size;
    let resized = {
        let (w, h, x0, y0) = letterbox_geometry(image.width, image.height, size);
        let scaled = image::imageops::resize(&img_buf, w, h, pre.resample.filter());
        let mut canvas = image::ImageBuffer::from_pixel(size, size, image::Rgb(pre.pad));
        image::imageops::replace(&mut canvas, &scaled, x0 as i64, y0 as i64);
        canvas
    };

    let (w, h) = (resized.width() as usize, resized.height() as usize);

    // Convert to CHW float tensor, normalize
    let mut data = vec![0f32; 3 * h * w];
    for y in 0..h {
        for x in 0..w {
            let pixel = resized.get_pixel(x as u32, y as u32);
            for c in 0..3 {
                let val = pixel[c] as f32 / 255.0;
                let normalized = (val - pre.mean[c]) / pre.std[c];
                data[c * h * w + y * w + x] = normalized;
            }
        }
    }

    Tensor::from_vec(data, &[3, h, w], device)
        .map_err(|e| SwarmError::Inference(format!("Image tensor creation failed: {e}")))
}

/// A picture's pixels, held to a size that cannot exhaust memory as floats.
fn pixels_of(image: &ImageData) -> Result<image::RgbImage, SwarmError> {
    let pixel_count = image.width as u64 * image.height as u64;
    if pixel_count > MAX_IMAGE_PIXELS || pixel_count == 0 {
        return Err(SwarmError::Inference(format!(
            "Image dimensions {}x{} exceed maximum {} pixels",
            image.width, image.height, MAX_IMAGE_PIXELS
        )));
    }
    image::RgbImage::from_raw(image.width, image.height, image.rgb_bytes.clone())
        .ok_or_else(|| SwarmError::Inference("Invalid image dimensions".into()))
}

/// Preprocess a batch of images into a single (B, 3, H, W) tensor.
pub fn preprocess_images(
    images: &[ImageData],
    pre: &Preprocess,
    device: &Device,
) -> Result<Tensor, SwarmError> {
    if images.is_empty() {
        return Err(SwarmError::Inference("No images to preprocess".into()));
    }

    let tensors: Vec<Tensor> = images
        .iter()
        .map(|img| preprocess_image(img, pre, device))
        .collect::<Result<Vec<_>, _>>()?;

    // Stack into batch: each is (3, H, W) → (B, 3, H, W)
    Tensor::stack(&tensors, 0)
        .map_err(|e| SwarmError::Inference(format!("Image batch stacking failed: {e}")))
}

// ── Vision Encoder (ViT) ──

/// Patch embedding: converts image patches into a sequence of embeddings.
///
/// Input: (B, 3, H, W) image tensor
/// Output: (B, num_patches + 1, hidden_dim) with a `[CLS]` token (CLIP), or
/// (B, num_patches, hidden_dim) without one (SigLIP, Gemma 3's encoder)
pub struct PatchEmbedding {
    /// Conv2D projection: (hidden_dim, 3, patch_size, patch_size)
    proj_weight: Tensor,
    proj_bias: Tensor,
    /// `[CLS]` token embedding: (1, 1, hidden_dim) — `v.class_embd`, which a
    /// SigLIP encoder does not have.
    cls_token: Option<Tensor>,
    /// Positional embeddings: (1, num_patches (+ 1), hidden_dim)
    position_embedding: Tensor,
    patch_size: usize,
}

impl PatchEmbedding {
    pub fn new(
        proj_weight: Tensor,
        proj_bias: Tensor,
        cls_token: Option<Tensor>,
        position_embedding: Tensor,
        patch_size: usize,
    ) -> Self {
        Self {
            proj_weight,
            proj_bias,
            cls_token,
            position_embedding,
            patch_size,
        }
    }

    /// Forward: (B, 3, H, W) → (B, num_patches (+ 1), hidden_dim)
    pub fn forward(&self, x: &Tensor) -> Result<Tensor, SwarmError> {
        let (b, _c, h, w) = x
            .dims4()
            .map_err(|e| SwarmError::Inference(e.to_string()))?;
        let ps = self.patch_size;
        let num_patches_h = h / ps;
        let num_patches_w = w / ps;
        let num_patches = num_patches_h * num_patches_w;
        let hidden_dim = self
            .proj_weight
            .dim(0)
            .map_err(|e| SwarmError::Inference(e.to_string()))?;

        // Extract patches and project: manual unfold + matmul
        // Reshape image into patches: (B, 3, nH, ps, nW, ps)
        // → transpose → (B, nH*nW, 3*ps*ps) → matmul with weight
        let x_reshaped = x
            .reshape(&[b, 3, num_patches_h, ps, num_patches_w, ps])
            .map_err(|e| SwarmError::Inference(format!("Patch reshape: {e}")))?;

        // Permute to (B, nH, nW, 3, ps, ps) then flatten patches
        let x_perm = x_reshaped
            .permute([0, 2, 4, 1, 3, 5])
            .map_err(|e| SwarmError::Inference(format!("Patch permute: {e}")))?;

        let patch_dim = 3 * ps * ps;
        let patches = x_perm
            .reshape(&[b, num_patches, patch_dim])
            .map_err(|e| SwarmError::Inference(format!("Patch flatten: {e}")))?;

        // Project: (B, num_patches, patch_dim) @ (patch_dim, hidden_dim) → (B, num_patches, hidden_dim)
        let weight_t = self
            .proj_weight
            .reshape(&[hidden_dim, patch_dim])
            .map_err(|e| SwarmError::Inference(format!("Weight reshape: {e}")))?
            .t()
            .map_err(|e| SwarmError::Inference(format!("Weight transpose: {e}")))?;

        let projected = patches
            .broadcast_matmul(&weight_t)
            .map_err(|e| SwarmError::Inference(format!("Patch projection: {e}")))?;

        let projected = projected
            .broadcast_add(&self.proj_bias)
            .map_err(|e| SwarmError::Inference(format!("Patch bias: {e}")))?;

        // Prepend CLS token, where the encoder has one
        let sequence = match &self.cls_token {
            Some(cls) => {
                let cls_expanded = cls
                    .broadcast_as(&[b, 1, hidden_dim])
                    .map_err(|e| SwarmError::Inference(format!("CLS broadcast: {e}")))?;
                Tensor::cat(&[&cls_expanded, &projected], 1)
                    .map_err(|e| SwarmError::Inference(format!("CLS concat: {e}")))?
            }
            None => projected,
        };
        let positions = num_patches + usize::from(self.cls_token.is_some());

        // Add positional embeddings
        let pos_embed = if self.position_embedding.dim(1).unwrap_or(0) == positions {
            self.position_embedding.clone()
        } else {
            // Interpolate position embeddings if needed (image size mismatch)
            self.position_embedding
                .i((.., ..positions, ..))
                .map_err(|e| SwarmError::Inference(format!("Pos embed slice: {e}")))?
        };

        sequence
            .broadcast_add(&pos_embed)
            .map_err(|e| SwarmError::Inference(format!("Pos embed add: {e}")))
    }
}

/// The activation of an encoder's feed-forward, read off the file the way
/// llama.cpp does (`clip.cpp`, `KEY_USE_GELU` / `KEY_USE_SILU`) by
/// [`EncoderActivation::from_keys`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncoderActivation {
    /// The exact, erf form — no file names it; the default of a block built
    /// in code.
    GeluErf,
    /// `clip.use_gelu = true`: `ggml_gelu`, the TANH approximation (Gemma 3's
    /// SigLIP, HF's `gelu_pytorch_tanh`).
    GeluTanh,
    /// Neither key set: `x · sigmoid(1.702 x)` — CLIP's `quick_gelu`, LLaVA's
    /// encoder (#310: it ran the erf form here before).
    GeluQuick,
    /// `clip.use_silu = true`.
    Silu,
}

impl EncoderActivation {
    /// llama.cpp's reading: `use_gelu` → tanh GELU, `use_silu` → SiLU, neither
    /// → quick GELU, both → refused.
    pub fn from_keys(use_gelu: bool, use_silu: bool) -> Result<Self, SwarmError> {
        match (use_gelu, use_silu) {
            (true, true) => Err(SwarmError::Validation(
                "This model's image reader sets both clip.use_gelu and clip.use_silu; \
                 it cannot use both."
                    .into(),
            )),
            (true, false) => Ok(Self::GeluTanh),
            (false, true) => Ok(Self::Silu),
            (false, false) => Ok(Self::GeluQuick),
        }
    }

    /// The same on a slice, for [`vision_rows`]; `None` for the form no file
    /// names, which has no vector kernel.
    fn on_rows(self) -> Option<vision_rows::Activation> {
        match self {
            Self::GeluErf => None,
            Self::GeluTanh => Some(vision_rows::gelu_tanh),
            Self::GeluQuick => Some(vision_rows::gelu_quick),
            Self::Silu => Some(vision_rows::silu),
        }
    }

    fn apply(self, x: &Tensor) -> candle_core::Result<Tensor> {
        match self {
            Self::GeluErf => x.gelu_erf(),
            Self::GeluTanh => x.gelu(),
            Self::GeluQuick => x * candle_nn::ops::sigmoid(&(x * 1.702)?)?,
            Self::Silu => x.silu(),
        }
    }
}

/// `SWARMLLM_PICTURE_READ=composed` reads a picture through candle's own ops,
/// one core each: the A/B of [`vision_rows`] inside one binary.
fn read_as_composed() -> bool {
    static COMPOSED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *COMPOSED.get_or_init(|| std::env::var("SWARMLLM_PICTURE_READ").as_deref() == Ok("composed"))
}

/// A single ViT transformer block: LayerNorm → Attention → LayerNorm → MLP.
pub struct VisionTransformerBlock {
    ln1: candle_nn::LayerNorm,
    attn_qkv: Linear,
    attn_proj: Linear,
    ln2: candle_nn::LayerNorm,
    mlp_fc1: Linear,
    mlp_fc2: Linear,
    num_heads: usize,
    head_dim: usize,
    activation: EncoderActivation,
}

impl VisionTransformerBlock {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ln1: candle_nn::LayerNorm,
        attn_qkv: Linear,
        attn_proj: Linear,
        ln2: candle_nn::LayerNorm,
        mlp_fc1: Linear,
        mlp_fc2: Linear,
        num_heads: usize,
        hidden_dim: usize,
    ) -> Self {
        Self {
            ln1,
            attn_qkv,
            attn_proj,
            ln2,
            mlp_fc1,
            mlp_fc2,
            num_heads,
            head_dim: hidden_dim / num_heads,
            activation: EncoderActivation::GeluErf,
        }
    }

    /// The same block with the feed-forward's activation set (see
    /// [`EncoderActivation`]).
    pub fn with_activation(mut self, activation: EncoderActivation) -> Self {
        self.activation = activation;
        self
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor, SwarmError> {
        if !read_as_composed() {
            let read = self
                .forward_on_every_core(x)
                .map_err(|e| SwarmError::Inference(format!("vit_block: {e}")))?;
            if let Some(read) = read {
                return Ok(read);
            }
        }
        self.forward_composed(x)
    }

    /// The block with each pass between its products on every core
    /// ([`vision_rows`]). `None` where that is not its case: a card, another
    /// dtype, an activation no file names.
    fn forward_on_every_core(&self, x: &Tensor) -> candle_core::Result<Option<Tensor>> {
        let Some(act) = self.activation.on_rows() else {
            return Ok(None);
        };
        if !vision_rows::reads(x) {
            return Ok(None);
        }
        let (images, patches, hidden) = x.dims3()?;
        let h = self.ln1.forward(x)?;
        let qkv = vision_rows::product(&h, self.attn_qkv.weight())?;
        let [q, k, v] =
            vision_rows::biased_heads(&qkv, self.attn_qkv.bias(), images, self.num_heads)?;
        let Some(attended) = self.attend_tiled(&q, &k, &v)? else {
            return Ok(None);
        };
        let attended = attended
            .transpose(1, 2)?
            .reshape((images * patches, hidden))?;
        let attended = vision_rows::product(&attended, self.attn_proj.weight())?;
        let h = vision_rows::biased_onto(&attended, self.attn_proj.bias(), x)?;

        let ff = self.ln2.forward(&h)?;
        let ff = vision_rows::product(&ff, self.mlp_fc1.weight())?;
        let ff = vision_rows::biased_and_activated(&ff, self.mlp_fc1.bias(), act)?;
        let ff = vision_rows::product(&ff, self.mlp_fc2.weight())?;
        vision_rows::biased_onto(&ff, self.mlp_fc2.bias(), &h).map(Some)
    }

    /// Scaled dot-product attention without a mask (a ViT sees every patch).
    /// On the processor it is the prompt pass's key-tiled kernel, which never
    /// writes the score matrix: Gemma 3's 4,096 patches × 16 heads would be a
    /// 1 GB matrix per block, made three times over (scores, scaled, softmax).
    /// `None` on any other device.
    fn attend_tiled(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
    ) -> candle_core::Result<Option<Tensor>> {
        attend_tiled(q, k, v, self.scale())
    }

    fn scale(&self) -> f32 {
        1.0 / (self.head_dim as f32).sqrt()
    }

    /// The block through candle's own ops.
    fn forward_composed(&self, x: &Tensor) -> Result<Tensor, SwarmError> {
        let map_err = |msg: &'static str| {
            move |e: candle_core::Error| SwarmError::Inference(format!("{msg}: {e}"))
        };

        // Self-attention with pre-norm
        let residual = x;
        let h = self.ln1.forward(x).map_err(map_err("vit_ln1"))?;

        let (b, seq_len, _hidden) = h.dims3().map_err(map_err("vit_dims"))?;

        // QKV projection: (B, S, H) → (B, S, 3*H)
        let qkv = self.attn_qkv.forward(&h).map_err(map_err("vit_qkv"))?;

        // Split into Q, K, V: each (B, S, H) → (B, num_heads, S, head_dim)
        let hidden_dim = self.num_heads * self.head_dim;
        let q = qkv
            .narrow(2, 0, hidden_dim)
            .map_err(map_err("vit_q"))?
            .reshape(&[b, seq_len, self.num_heads, self.head_dim])
            .map_err(map_err("vit_q_reshape"))?
            .transpose(1, 2)
            .map_err(map_err("vit_q_transpose"))?
            .contiguous()
            .map_err(map_err("vit_q_contiguous"))?;
        let k = qkv
            .narrow(2, hidden_dim, hidden_dim)
            .map_err(map_err("vit_k"))?
            .reshape(&[b, seq_len, self.num_heads, self.head_dim])
            .map_err(map_err("vit_k_reshape"))?
            .transpose(1, 2)
            .map_err(map_err("vit_k_transpose"))?
            .contiguous()
            .map_err(map_err("vit_k_contiguous"))?;
        let v = qkv
            .narrow(2, 2 * hidden_dim, hidden_dim)
            .map_err(map_err("vit_v"))?
            .reshape(&[b, seq_len, self.num_heads, self.head_dim])
            .map_err(map_err("vit_v_reshape"))?
            .transpose(1, 2)
            .map_err(map_err("vit_v_transpose"))?
            .contiguous()
            .map_err(map_err("vit_v_contiguous"))?;

        let tiled = self
            .attend_tiled(&q, &k, &v)
            .map_err(map_err("vit_attn_tiled"))?;
        let attn_output = match tiled {
            Some(out) => out,
            None => {
                attend_in_slices(&q, &k, &v, self.scale()).map_err(map_err("vit_attn_slices"))?
            }
        };

        // Reshape back: (B, num_heads, S, head_dim) → (B, S, hidden_dim)
        let attn_output = attn_output
            .transpose(1, 2)
            .map_err(map_err("vit_attn_transpose"))?
            .contiguous()
            .map_err(map_err("vit_attn_contiguous"))?
            .reshape(&[b, seq_len, hidden_dim])
            .map_err(map_err("vit_attn_reshape"))?;

        // Output projection
        let attn_output = self
            .attn_proj
            .forward(&attn_output)
            .map_err(map_err("vit_attn_proj"))?;

        // Residual connection
        let h = (attn_output + residual).map_err(map_err("vit_residual1"))?;

        // MLP with pre-norm
        let residual = &h;
        let ff_in = self.ln2.forward(&h).map_err(map_err("vit_ln2"))?;
        let ff = self.mlp_fc1.forward(&ff_in).map_err(map_err("vit_fc1"))?;
        let ff = self.activation.apply(&ff).map_err(map_err("vit_act"))?;
        let ff = self.mlp_fc2.forward(&ff).map_err(map_err("vit_fc2"))?;

        (ff + residual).map_err(map_err("vit_residual2"))
    }
}

fn attend_tiled(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
) -> candle_core::Result<Option<Tensor>> {
    crate::inference::prefill_attn::gqa_prefill_attention_cpu(q, k, v, None, scale, None, 0, None)
}

/// The same attention through candle's own ops, some of the patches asking
/// at a time: Gemma 3's whole score matrix is 512 MB as f16, made again for
/// the softmax, on a card that holds the model beside it. The scale goes in
/// before the product (f16 ends at 65,504) and the softmax is taken in f32,
/// since a sum of 4,096 small f16 values stops growing.
fn attend_in_slices(q: &Tensor, k: &Tensor, v: &Tensor, scale: f32) -> candle_core::Result<Tensor> {
    const PATCHES_ASKING: usize = 256;
    let q = (q * f64::from(scale))?;
    let k = k.transpose(2, 3)?.contiguous()?;
    let patches = q.dim(2)?;
    let slices = (0..patches)
        .step_by(PATCHES_ASKING)
        .map(|at| {
            let asking = q.narrow(2, at, PATCHES_ASKING.min(patches - at))?;
            let scores = asking
                .contiguous()?
                .matmul(&k)?
                .to_dtype(candle_core::DType::F32)?;
            candle_nn::ops::softmax_last_dim(&scores)?
                .to_dtype(v.dtype())?
                .matmul(v)
        })
        .collect::<candle_core::Result<Vec<_>>>()?;
    Tensor::cat(&slices, 2)
}

/// Every patch attending to every other, `[b, heads, patches, head]`: the
/// processor's tiled kernel, or some of the patches at a time on a card.
pub(crate) fn attend(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
) -> candle_core::Result<Tensor> {
    match attend_tiled(q, k, v, scale)? {
        Some(out) => Ok(out),
        None => attend_in_slices(q, k, v, scale),
    }
}

/// Told how far a picture's read is, layers done of how many, and says whether it goes on: `false` ends it there
/// ([`NOT_WANTED`]).
pub type LayersRead<'a> = &'a dyn Fn(u32, u32) -> bool;

/// Why a read ended that nobody waits for any more (#746).
pub(crate) const NOT_WANTED: &str = "the picture is not wanted any more";

/// Complete Vision Transformer (ViT) encoder.
///
/// Converts images to a sequence of vision embeddings that can be projected
/// into the LLM's embedding space for multimodal inference.
pub struct VisionEncoder {
    patch_embed: PatchEmbedding,
    /// The blocks that run — every one the file holds, or as many as its
    /// `feature_layer` names (see [`encoder_depth`]).
    blocks: Vec<VisionTransformerBlock>,
    /// `v.post_ln`, where the file has one. LLaVA's has none — it reads a
    /// hidden state from INSIDE the encoder — and none means no norm: it was a
    /// weight-1, bias-0 LayerNorm here, which still normalises (#310).
    final_ln: Option<candle_nn::LayerNorm>,
    /// Optional pre-layernorm applied after patch embedding, before transformer blocks.
    pub pre_ln: Option<candle_nn::LayerNorm>,
    config: VisionConfig,
}

impl VisionEncoder {
    pub fn new(
        patch_embed: PatchEmbedding,
        blocks: Vec<VisionTransformerBlock>,
        final_ln: Option<candle_nn::LayerNorm>,
        config: VisionConfig,
    ) -> Self {
        Self {
            patch_embed,
            blocks,
            final_ln,
            pre_ln: None,
            config,
        }
    }

    /// Encode images into vision feature embeddings: one row per PATCH.
    ///
    /// Input: (B, 3, H, W) preprocessed image tensor
    /// Output: (B, num_patches, vision_hidden_size). A `[CLS]` row takes part
    /// in attention and is then dropped — LLaVA's `select_feature = 'patch'`,
    /// llama.cpp's `get_rows` from 1 — so a LLaVA picture is 576 rows, not 577
    /// (#310).
    ///
    /// `moved` is told after every block: how many are done, of how many.
    pub fn forward(&self, images: &Tensor, moved: LayersRead<'_>) -> Result<Tensor, SwarmError> {
        let mut x = self.patch_embed.forward(images)?;

        // Apply pre-layernorm if present (CLIP models have this)
        if let Some(ref pre_ln) = self.pre_ln {
            x = pre_ln
                .forward(&x)
                .map_err(|e| SwarmError::Inference(format!("Vision pre_ln: {e}")))?;
        }

        for (i, block) in self.blocks.iter().enumerate() {
            x = block
                .forward(&x)
                .map_err(|e| SwarmError::Inference(format!("Vision encoder block {i}: {e}")))?;
            if !moved(i as u32 + 1, self.blocks.len() as u32) {
                return Err(SwarmError::Inference(NOT_WANTED.into()));
            }
        }

        if let Some(final_ln) = &self.final_ln {
            x = final_ln
                .forward(&x)
                .map_err(|e| SwarmError::Inference(format!("Vision encoder final_ln: {e}")))?;
        }

        if self.patch_embed.cls_token.is_none() {
            return Ok(x);
        }
        let rows = x
            .dim(1)
            .map_err(|e| SwarmError::Inference(format!("Vision encoder rows: {e}")))?;
        x.narrow(1, 1, rows - 1)
            .map_err(|e| SwarmError::Inference(format!("Vision encoder CLS drop: {e}")))
    }

    pub fn config(&self) -> &VisionConfig {
        &self.config
    }

    /// Rows [`Self::forward`] gives per image: one per patch.
    pub fn num_vision_tokens(&self) -> usize {
        self.patches_per_side().pow(2)
    }

    /// The transformer blocks this encoder runs.
    pub fn depth(&self) -> usize {
        self.blocks.len()
    }

    /// Patches along one side of the square.
    pub fn patches_per_side(&self) -> usize {
        (self.config.image_size / self.config.patch_size) as usize
    }
}

// ── Multimodal Projection ──

/// LLaVA's projector (`clip.projector_type` `mlp`): a 2-layer MLP
/// (vision_hidden → projection_dim → llm_hidden_dim). Gemma 3's is
/// [`Gemma3Projection`]; every other projector type is refused at load.
pub struct MultimodalProjection {
    proj1: Linear,
    proj2: Linear,
    llm_hidden_dim: usize,
}

impl MultimodalProjection {
    pub fn new(proj1: Linear, proj2: Linear, llm_hidden_dim: usize) -> Self {
        Self {
            proj1,
            proj2,
            llm_hidden_dim,
        }
    }

    /// Project vision features into LLM embedding space.
    ///
    /// Input: (B, num_vision_tokens, vision_hidden_size)
    /// Output: (B, num_vision_tokens, llm_hidden_dim)
    pub fn forward(&self, vision_features: &Tensor) -> Result<Tensor, SwarmError> {
        let h = self
            .proj1
            .forward(vision_features)
            .map_err(|e| SwarmError::Inference(format!("mm_proj1: {e}")))?;
        let h = h
            .gelu_erf()
            .map_err(|e| SwarmError::Inference(format!("mm_gelu: {e}")))?;
        self.proj2
            .forward(&h)
            .map_err(|e| SwarmError::Inference(format!("mm_proj2: {e}")))
    }

    /// LLM hidden dimension this projection targets.
    pub fn llm_hidden_dim(&self) -> usize {
        self.llm_hidden_dim
    }
}

/// Gemma 3's projection (`clip.projector_type = gemma3`, llama.cpp's
/// `PROJECTOR_TYPE_GEMMA3` in `models/siglip.cpp`): the encoder's 64×64 patch
/// grid averaged over 4×4 squares to 16×16 = 256 tokens, RMS-normed with
/// `mm.soft_emb_norm` (stored as the scale itself, 1 + w), then multiplied by
/// `mm.input_projection` into the language model's width. No bias, no scale.
pub struct Gemma3Projection {
    /// `mm.soft_emb_norm.weight`: (vision_hidden,)
    soft_emb_norm: Tensor,
    /// `mm.input_projection.weight` in candle order: (vision_hidden, llm_hidden),
    /// so the projection is `x @ W` (GGUF `ne = [llm_hidden, vision_hidden]`).
    input_projection: Tensor,
    /// The side of the averaged square (`clip.vision.projector.scale_factor`,
    /// 4 for every Gemma 3).
    pool: usize,
    eps: f64,
}

impl Gemma3Projection {
    pub fn new(soft_emb_norm: Tensor, input_projection: Tensor, pool: usize, eps: f64) -> Self {
        Self {
            soft_emb_norm,
            input_projection,
            pool,
            eps,
        }
    }

    /// (B, side², vision_hidden) → (B, (side / pool)², llm_hidden). Patches are
    /// row-major, so patch `y * side + x` is row y, column x of the grid, and
    /// each output token is the mean of one pool × pool square.
    pub fn forward(&self, features: &Tensor, side: usize) -> Result<Tensor, SwarmError> {
        let map_err = |msg: &'static str| {
            move |e: candle_core::Error| SwarmError::Inference(format!("{msg}: {e}"))
        };
        let (b, n, hidden) = features.dims3().map_err(map_err("gemma3_proj_dims"))?;
        if n != side * side || !side.is_multiple_of(self.pool) {
            return Err(SwarmError::Inference(format!(
                "Gemma 3 projection: {n} patches do not make a {side}-wide grid that pools by {}",
                self.pool
            )));
        }
        let out_side = side / self.pool;
        let pooled = features
            .reshape(&[b, out_side, self.pool, out_side, self.pool, hidden])
            .map_err(map_err("gemma3_pool_reshape"))?
            .mean(4)
            .map_err(map_err("gemma3_pool_x"))?
            .mean(2)
            .map_err(map_err("gemma3_pool_y"))?
            .reshape(&[b, out_side * out_side, hidden])
            .map_err(map_err("gemma3_pool_flatten"))?;
        let normed = candle_nn::ops::rms_norm(&pooled, &self.soft_emb_norm, self.eps as f32)
            .map_err(map_err("gemma3_soft_emb_norm"))?;
        normed
            .broadcast_matmul(&self.input_projection)
            .map_err(map_err("gemma3_input_projection"))
    }

    pub fn llm_hidden_dim(&self) -> usize {
        self.input_projection.dims().last().copied().unwrap_or(0)
    }

    /// Tokens one image becomes.
    pub fn tokens_per_image(&self, patches_per_side: usize) -> usize {
        (patches_per_side / self.pool).pow(2)
    }
}

/// How an encoder's features reach the language model — chosen ONCE, from the
/// file's `clip.projector_type`, by [`load_from_mmproj_gguf`].
pub enum Projector {
    /// LLaVA's 2-layer MLP (`mlp`, the default of a file that names none).
    Llava(MultimodalProjection),
    /// Gemma 3's pool + RMS norm + linear (`gemma3`).
    Gemma3(Gemma3Projection),
}

impl Projector {
    /// LLM hidden dimension this projection targets.
    pub fn llm_hidden_dim(&self) -> usize {
        match self {
            Self::Llava(p) => p.llm_hidden_dim(),
            Self::Gemma3(p) => p.llm_hidden_dim(),
        }
    }
}

// ── VLM Pipeline Integration ──

/// Holds a loaded vision encoder + projection, ready for inference.
/// Stored in SharedState for reuse across requests.
pub struct VisionModule {
    reader: Reader,
    pub device: Device,
}

enum Reader {
    /// LLaVA's and Gemma 3's: every picture is made the encoder's square.
    Square(SquareReader),
    Gemma4(super::vision_gemma4::Gemma4Reader),
}

/// An encoder of square pictures and its projection.
pub struct SquareReader {
    pub encoder: VisionEncoder,
    pub projection: Projector,
    /// How an image is made the encoder's square.
    pub preprocess: Preprocess,
}

impl SquareReader {
    /// Number of tokens one image becomes in the prompt.
    /// CLIP ViT-L/14 @ 336px (LLaVA): (336/14)^2 = 576; Gemma 3: 256.
    pub fn num_image_tokens(&self) -> usize {
        match &self.projection {
            Projector::Llava(_) => self.encoder.num_vision_tokens(),
            Projector::Gemma3(p) => p.tokens_per_image(self.encoder.patches_per_side()),
        }
    }

    /// The pictures' rows, `(B, rows, llm_hidden)`.
    fn read(
        &self,
        images: &[ImageData],
        device: &Device,
        moved: LayersRead<'_>,
    ) -> Result<Tensor, SwarmError> {
        let pixel_values = preprocess_images(images, &self.preprocess, device)?;

        // (B, 3, H, W) → (B, num_patches, vision_hidden)
        let vision_features = pixel_values
            .to_dtype(self.encoder.patch_embed.proj_weight.dtype())
            .map_err(|e| SwarmError::Inference(format!("Image tensor dtype: {e}")))
            .and_then(|pixels| self.encoder.forward(&pixels, moved))?
            .to_device(&Device::Cpu)
            .and_then(|rows| rows.to_dtype(candle_core::DType::F32))
            .map_err(|e| SwarmError::Inference(format!("Vision rows: {e}")))?;

        // (B, num_patches, vision_hidden) → (B, num_tokens, llm_hidden)
        match &self.projection {
            Projector::Llava(p) => p.forward(&vision_features),
            Projector::Gemma3(p) => p.forward(&vision_features, self.encoder.patches_per_side()),
        }
    }
}

impl VisionModule {
    /// The reader of square pictures this is, if it is one (LLaVA's, Gemma 3's).
    pub fn square(&self) -> Option<&SquareReader> {
        match &self.reader {
            Reader::Square(reader) => Some(reader),
            Reader::Gemma4(_) => None,
        }
    }

    /// Process images from a multimodal request and produce LLM-space embeddings.
    ///
    /// Returns a tensor of shape (total_image_tokens, llm_hidden_dim) ready to be
    /// concatenated with the text token embeddings in the split model's forward pass.
    ///
    /// `moved` is REQUIRED: a picture takes a processor many seconds, and whoever
    /// waits for it — a person here, a computer far away — is told how far it is
    /// ([`LayersRead`], #725).
    pub fn encode_images(
        &self,
        images: &[ImageData],
        moved: LayersRead<'_>,
    ) -> Result<Tensor, SwarmError> {
        if images.is_empty() {
            return Err(SwarmError::Inference("No images to encode".into()));
        }

        let start = std::time::Instant::now();
        let result = match &self.reader {
            // Flatten batch: (B, num_tokens, llm_hidden) → (B * num_tokens, llm_hidden)
            Reader::Square(reader) => reader
                .read(images, &self.device, moved)?
                .flatten(0, 1)
                .map_err(|e| SwarmError::Inference(format!("Vision output reshape: {e}")))?,
            // Each at its own size, so each takes its own number of rows.
            Reader::Gemma4(reader) => {
                let rows = images
                    .iter()
                    .map(|image| {
                        let pixels = pixels_of(image)?;
                        reader
                            .read(&pixels, moved)
                            .and_then(|rows| rows.to_device(&Device::Cpu))
                            .map_err(|e| SwarmError::Inference(format!("Vision rows: {e}")))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Tensor::cat(&rows, 0)
                    .map_err(|e| SwarmError::Inference(format!("Vision rows together: {e}")))?
            }
        };

        tracing::debug!(
            image_count = images.len(),
            row_count = result.dims()[0],
            elapsed_ms = start.elapsed().as_millis() as u64,
            "DIAG: encode_images complete"
        );

        Ok(result)
    }
}

// ── Where an image sits in the prompt ──
//
// An image travels from the API edge to the first segment as a MARKER in the
// prompt's text, where the caller put it (llama.cpp's server and `mtmd` do the
// same, with the same string), and becomes one [`IMAGE_TOKEN_ID`] per image
// when the prompt is tokenized. The first segment replaces each with that
// image's rows. Before #115 (2) nothing put a marker in a prompt at all, so
// every image was PREPENDED — ahead of the BOS and the system turn — and the
// coordinator counted LLaVA's `<image>` text as one position.

/// The text that stands for one image in a rendered prompt — llama.cpp's
/// `mtmd_default_marker()`. Inserted only for a message that carries images,
/// so a request without one tokenizes this string as the text it is.
pub const MEDIA_MARKER: &str = "<__media__>";

/// The id a [`MEDIA_MARKER`] becomes in a tokenized prompt: no vocabulary has
/// it, so the first segment finds it unambiguously.
pub const IMAGE_TOKEN_ID: i64 = -1;

/// One part of a message's content, in the order the caller gave them.
pub enum ContentPiece<'a> {
    Text(&'a str),
    Image,
}

/// A message's text with a [`MEDIA_MARKER`] where each image was — llama.cpp's
/// rule (`common/chat.cpp`, `concat_content_parts`): text parts are joined by a
/// newline, and no newline goes before or after an image. Every API surface
/// builds a message's content through this, so an image sits in the same
/// place whichever one it came in by.
pub fn join_content<'a>(pieces: impl IntoIterator<Item = ContentPiece<'a>>) -> String {
    let mut text = String::new();
    let mut last_was_image = false;
    for piece in pieces {
        match piece {
            ContentPiece::Text(t) => {
                if !last_was_image && !text.is_empty() {
                    text.push('\n');
                }
                text.push_str(t);
                last_was_image = false;
            }
            ContentPiece::Image => {
                text.push_str(MEDIA_MARKER);
                last_was_image = true;
            }
        }
    }
    text
}

/// A rendered prompt with each image's marker wrapped the way the model's
/// family was trained to see an image — llama.cpp's `img_beg` / `img_end`
/// (`mtmd.cpp`): Gemma 3 reads `<start_of_image>` … `<end_of_image>`, both
/// CONTROL tokens its tokenizer matches whole, Gemma 4 `<|image>` … `<image|>`;
/// LLaVA reads the bare image.
///
/// Called where every path's prompt is built
/// (`PipelineExecutor::build_prompt_with_header`), so the coordinator's count
/// of positions and the first segment's tokens describe the same prompt.
pub fn wrap_images_for_family(prompt: String, architecture: Option<&str>) -> String {
    match architecture {
        Some("gemma3") if prompt.contains(MEDIA_MARKER) => prompt.replace(
            MEDIA_MARKER,
            &format!("<start_of_image>{MEDIA_MARKER}<end_of_image>"),
        ),
        Some("gemma4") if prompt.contains(MEDIA_MARKER) => {
            prompt.replace(MEDIA_MARKER, &format!("<|image>{MEDIA_MARKER}<image|>"))
        }
        _ => prompt,
    }
}

/// A prompt carrying images, tokenized: the text between markers as the
/// tokenizer reads it, one [`IMAGE_TOKEN_ID`] per marker. Only the opening
/// piece may get a BOS (`SplitTokenizer::encode`); the rest continue it —
/// llama.cpp's `mtmd_tokenize`, which tokenizes each piece on its own with
/// `add_special` only for the first.
///
/// The ONE tokenization of an image prompt: the first segment's worker builds
/// its input from it and the coordinator counts the prompt's positions from it
/// ([`positions_with_images`]), so the two cannot disagree.
pub fn encode_prompt_with_images(
    tokenizer: &crate::inference::split::SplitTokenizer,
    prompt: &str,
) -> Vec<i64> {
    let mut ids = Vec::new();
    for (i, piece) in prompt.split(MEDIA_MARKER).enumerate() {
        if i == 0 {
            ids.extend(tokenizer.encode(piece));
        } else {
            ids.push(IMAGE_TOKEN_ID);
            if !piece.is_empty() {
                ids.extend(tokenizer.encode_continuation(piece));
            }
        }
    }
    ids
}

/// How many positions a tokenized image prompt occupies once each marker is
/// replaced by its image's rows: `image_rows` is every image's together, as
/// the vision payload's header states it ([`wire_rows`]).
pub fn positions_with_images(ids: &[i64], image_rows: usize) -> usize {
    let markers = ids.iter().filter(|&&id| id == IMAGE_TOKEN_ID).count();
    ids.len() - markers + image_rows
}

/// Whether a family reads each picture's rows both ways — every row of a
/// picture attending to every other row of it, the text around it still in
/// order. llama.cpp's `mtmd_decode_use_non_causal`: Gemma 3's projector
/// (`LLAMA_NON_CAUSAL_TYPE_ALL`: every layer, the sliding window still
/// applied); Gemma 4's, in its windowed layers only
/// ([`ModelArch::reads_a_picture_both_ways_in_windowed_layers_only`]), and not
/// in the E2B and E4B, the ones with `per_layer_inputs`. LLaVA reads them in
/// order. The ONE answer, asked where a prompt's spans are computed
/// ([`image_spans`]).
///
/// [`ModelArch::reads_a_picture_both_ways_in_windowed_layers_only`]: crate::inference::model_arch::ModelArch::reads_a_picture_both_ways_in_windowed_layers_only
pub fn rows_attend_both_ways(architecture: &str, per_layer_inputs: bool) -> bool {
    match architecture {
        "gemma3" => true,
        "gemma4" => !per_layer_inputs,
        _ => false,
    }
}

/// How many rows the pictures of one prompt take: together, and each where the
/// payload says so. Gemma 3's and LLaVA's all take the same, Gemma 4's as many
/// as their shape needs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowsOfEach {
    pub together: usize,
    /// Empty: evenly divided.
    each: Vec<usize>,
}

impl RowsOfEach {
    /// So many rows, divided evenly.
    pub fn evenly(together: usize) -> Self {
        let each = Vec::new();
        Self { together, each }
    }

    /// What a payload states ([`wire_payload`], [`joined_payloads`]); `None` for
    /// one too short to have a header. What each takes counts only where it
    /// comes to what they take together.
    pub fn stated(payload: &[u8]) -> Option<Self> {
        let (together, _) = wire_shape(payload)?;
        let each = rows_named_at_the_end(payload)
            .filter(|each| each.iter().sum::<usize>() == together)
            .unwrap_or_default();
        Some(Self { together, each })
    }

    /// The rows of each of `markers` pictures; `None` where these are not theirs.
    fn between(&self, markers: usize) -> Option<Vec<usize>> {
        if !self.each.is_empty() {
            return (self.each.len() == markers).then(|| self.each.clone());
        }
        (markers > 0 && self.together.is_multiple_of(markers))
            .then(|| vec![self.together / markers; markers])
    }
}

/// The most picture spans one prompt may carry. The vision payload is capped
/// at 50 MB, about 40 of Gemma 3's pictures; a list longer than this is not
/// a prompt this node built.
pub const MAX_IMAGE_SPANS: usize = 256;

/// The positions each picture's rows take in a prompt tokenized with its
/// markers ([`encode_prompt_with_images`]), counted from position 0, `rows`
/// split between the markers as [`splice_image_rows`] splits them. Empty when
/// there is no marker or the rows are not theirs — the splice refuses that
/// prompt.
pub fn image_spans(ids: &[i64], rows: &RowsOfEach) -> Vec<std::ops::Range<usize>> {
    let markers = ids.iter().filter(|&&id| id == IMAGE_TOKEN_ID).count();
    let Some(each) = rows.between(markers) else {
        return Vec::new();
    };
    let mut each = each.into_iter();
    let mut spans = Vec::with_capacity(markers);
    let mut position = 0usize;
    for &id in ids {
        if id == IMAGE_TOKEN_ID {
            let rows = each.next().unwrap_or(0);
            spans.push(position..position + rows);
            position += rows;
        } else {
            position += 1;
        }
    }
    spans
}

/// Spans a segment may apply: ascending, disjoint, none empty, no more than
/// [`MAX_IMAGE_SPANS`]. They arrive from the coordinator, so a segment checks
/// them before it builds a mask from them.
pub fn spans_are_well_formed(spans: &[std::ops::Range<usize>]) -> bool {
    spans.len() <= MAX_IMAGE_SPANS
        && spans.iter().all(|s| s.start < s.end)
        && spans.windows(2).all(|w| w[0].end <= w[1].start)
}

/// A tokenized prompt's embeddings with each image's rows where its marker is.
///
/// `embed_text` embeds one run of ordinary ids as `(1, n, hidden)`, scaled as
/// the model scales a token's embedding (Gemma's `sqrt(hidden)`); an image's
/// rows are NOT scaled — llama.cpp's Gemma 3 graph scales `ubatch.token` input
/// only. `vision` is `(rows, hidden)`, every image's rows in order, `each`
/// saying which are whose.
///
/// The ONE splice, for the first segment (`SplitModel::forward_multimodal`)
/// and a prompt embedded on this node (`LocalEmbedder::embed_prompt`). A
/// prompt with no marker is refused: the old fallback prepended the image,
/// and a count that does not divide means the payload is not this prompt's.
pub fn splice_image_rows(
    ids: &[i64],
    vision: &Tensor,
    each: &RowsOfEach,
    mut embed_text: impl FnMut(&[i64]) -> Result<Tensor, SwarmError>,
) -> Result<Tensor, SwarmError> {
    let map_err = |msg: &'static str| {
        move |e: candle_core::Error| SwarmError::Inference(format!("{msg}: {e}"))
    };
    let markers = ids.iter().filter(|&&id| id == IMAGE_TOKEN_ID).count();
    let (rows, hidden) = vision.dims2().map_err(map_err("vision_dims"))?;
    let Some(each) = each.between(markers).filter(|_| each.together == rows) else {
        return Err(SwarmError::Validation(format!(
            "the prompt marks {markers} place(s) for an image, and the image data \
             has {rows} rows, which do not divide between them"
        )));
    };
    let mut first_row = 0;
    let mut parts: Vec<Tensor> = Vec::with_capacity(2 * markers + 1);
    // Where the text's embeddings live, which the image rows are moved to.
    let mut text_home: Option<(Device, candle_core::DType)> = None;
    for (i, run) in ids.split(|&id| id == IMAGE_TOKEN_ID).enumerate() {
        if i > 0 {
            let rows = each[i - 1];
            parts.push(
                vision
                    .narrow(0, first_row, rows)
                    .and_then(|t| t.reshape(&[1, rows, hidden]))
                    .map_err(map_err("vision_rows"))?,
            );
            first_row += rows;
        }
        if !run.is_empty() {
            let text = embed_text(run)?;
            text_home.get_or_insert_with(|| (text.device().clone(), text.dtype()));
            parts.push(text);
        }
    }
    let parts = match text_home {
        Some((device, dtype)) => parts
            .into_iter()
            .map(|t| t.to_device(&device).and_then(|t| t.to_dtype(dtype)))
            .collect::<candle_core::Result<Vec<_>>>()
            .map_err(map_err("vision_text_device"))?,
        None => parts,
    };
    let merged = Tensor::cat(&parts, 1).map_err(map_err("vision_text_cat"))?;
    tracing::info!(
        markers,
        rows_per_image = ?each,
        hidden,
        positions = merged.dim(1).unwrap_or(0),
        "DIAG: splice_image_rows"
    );
    Ok(merged)
}

// ── The vision payload on the wire ──
//
// 8-byte header (rows u32 LE + hidden u32 LE), then zstd of the rows as f16
// ([`wire_payload`] over [`rows_for_the_wire`]), read here. A computer that
// reads a picture for another answers with the zstd alone and the two figures
// beside it (`VisionEncodeResponse`): the ASKER puts the header on. Until
// 2026-12-23 nobody did, so a picture read elsewhere always failed as
// unreadable (#709).

/// A picture's rows as they cross a wire: how many, how wide, and the zstd of
/// their f16 values.
pub fn rows_for_the_wire(rows: &Tensor) -> Result<(u32, u32, Vec<u8>), SwarmError> {
    let (count, hidden) = rows
        .dims2()
        .map_err(|e| SwarmError::Inference(format!("image rows shape: {e}")))?;
    let halves: Vec<half::f16> = rows
        .to_dtype(candle_core::DType::F16)
        .and_then(|t| t.flatten_all())
        .and_then(|t| t.to_vec1())
        .map_err(|e| SwarmError::Inference(format!("image rows as f16: {e}")))?;
    let raw: Vec<u8> = halves.iter().flat_map(|f| f.to_le_bytes()).collect();
    let zstd = zstd::encode_all(std::io::Cursor::new(&raw), 3)
        .map_err(|e| SwarmError::Inference(format!("zstd compress: {e}")))?;
    Ok((count as u32, hidden as u32, zstd))
}

/// The payload every segment reads ([`decode_wire_embeddings`]).
pub fn wire_payload(rows: u32, hidden: u32, zstd: &[u8]) -> Vec<u8> {
    let mut payload = Vec::with_capacity(8 + zstd.len());
    payload.extend_from_slice(&rows.to_le_bytes());
    payload.extend_from_slice(&hidden.to_le_bytes());
    payload.extend_from_slice(zstd);
    payload
}

/// The first four bytes of a zstd frame its readers skip (RFC 8878 § 3.1.2).
const SKIPPED_FRAME: [u8; 4] = 0x184D_2A5Cu32.to_le_bytes();

/// What each picture's rows number, as the end of a payload whose pictures take
/// different numbers of them: a frame every reader of the rows skips, holding
/// the numbers and, last, how many there are.
fn name_rows_at_the_end(payload: &mut Vec<u8>, each: &[usize]) {
    payload.extend_from_slice(&SKIPPED_FRAME);
    payload.extend_from_slice(&(4 * (each.len() as u32 + 1)).to_le_bytes());
    for rows in each {
        payload.extend_from_slice(&(*rows as u32).to_le_bytes());
    }
    payload.extend_from_slice(&(each.len() as u32).to_le_bytes());
}

/// [`name_rows_at_the_end`], read back; `None` where a payload ends otherwise.
fn rows_named_at_the_end(payload: &[u8]) -> Option<Vec<usize>> {
    let (rest, count) = payload.split_last_chunk::<4>()?;
    let count = u32::from_le_bytes(*count) as usize;
    if count == 0 || count > MAX_IMAGE_SPANS {
        return None;
    }
    let (rest, each) = rest.split_at_checked(rest.len().checked_sub(4 * count)?)?;
    let (rest, length) = rest.split_last_chunk::<4>()?;
    let (_, magic) = rest.split_last_chunk::<4>()?;
    (*magic == SKIPPED_FRAME && u32::from_le_bytes(*length) as usize == 4 * (count + 1)).then(
        || {
            let each = each.as_chunks::<4>().0.iter();
            each.map(|n| u32::from_le_bytes(*n) as usize).collect()
        },
    )
}

/// Several pictures' payloads as one, in their order: what the prompt's
/// markers count on.
pub fn joined_payloads(payloads: &[std::sync::Arc<Vec<u8>>]) -> Result<Vec<u8>, SwarmError> {
    if let [one] = payloads {
        return Ok(one.to_vec());
    }
    let rows = payloads
        .iter()
        .map(|p| decode_wire_embeddings(p))
        .collect::<Result<Vec<_>, _>>()?;
    let each: Vec<usize> = rows.iter().map(|r| r.dims()[0]).collect();
    let rows = Tensor::cat(&rows, 0)
        .map_err(|e| SwarmError::Inference(format!("pictures' rows together: {e}")))?;
    let (count, hidden, zstd) = rows_for_the_wire(&rows)?;
    let mut payload = wire_payload(count, hidden, &zstd);
    if each.windows(2).any(|w| w[0] != w[1]) {
        name_rows_at_the_end(&mut payload, &each);
    }
    Ok(payload)
}

/// The rows a vision payload's header states and how wide they are, read
/// without unpacking any; `None` for a payload too short to have one.
pub fn wire_shape(payload: &[u8]) -> Option<(usize, usize)> {
    let word = |at: usize| {
        Some(u32::from_le_bytes(
            payload.get(at..at + 4)?.try_into().ok()?,
        ))
    };
    Some((word(0)? as usize, word(4)? as usize))
}

/// The rows a vision payload's header states.
pub fn wire_rows(payload: &[u8]) -> Option<usize> {
    wire_shape(payload).map(|(rows, _)| rows)
}

/// Larger than any encoder's output for a few images (Gemma 3: 256 × 2560
/// × 2 bytes = 1.3 MB an image), small enough that a peer cannot make a
/// worker allocate without bound.
pub(crate) const MAX_VISION_EMBEDDING_BYTES: usize = 50 * 1024 * 1024;

/// Decode a vision payload into a `(rows, hidden)` f32 tensor on the processor.
///
/// A payload that cannot be read is the request's failure, never an image
/// quietly dropped: the old reader logged and went on without it, and the
/// model then answered about a picture it never saw.
pub fn decode_wire_embeddings(payload: &[u8]) -> Result<Tensor, SwarmError> {
    let bad = |why: String| SwarmError::Validation(format!("unreadable image data: {why}"));
    let Some((rows, hidden)) = wire_shape(payload) else {
        return Err(bad(format!(
            "{} bytes, shorter than its header",
            payload.len()
        )));
    };
    // What the header states is what is unpacked, so it is held to the cap
    // first. checked_mul: a header near u32::MAX must not wrap past it on a
    // 32-bit platform.
    let stated = rows
        .checked_mul(hidden)
        .and_then(|values| values.checked_mul(2))
        .filter(|&bytes| bytes > 0 && bytes <= MAX_VISION_EMBEDDING_BYTES);
    let Some(stated) = stated else {
        return Err(bad(format!("header says {rows} x {hidden}")));
    };
    let mut raw = Vec::new();
    {
        use std::io::Read;
        let decoder = zstd::stream::read::Decoder::new(std::io::Cursor::new(&payload[8..]))
            .map_err(|e| bad(format!("zstd: {e}")))?;
        // One byte past it, so a payload that inflates to more is caught
        // without inflating all of it.
        decoder
            .take(stated as u64 + 1)
            .read_to_end(&mut raw)
            .map_err(|e| bad(format!("zstd: {e}")))?;
    }
    if raw.len() != stated {
        return Err(bad(format!(
            "header says {rows} x {hidden}, payload holds {} values{}",
            raw.len() / 2,
            if raw.len() > stated { " or more" } else { "" }
        )));
    }
    let values: Vec<f32> = raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| half::f16::from_le_bytes(*b).to_f32())
        .collect();
    // SEC: a non-finite row would poison the request's KV cache for every
    // later step — the same rule as `spec_logits` and AllReduce sums.
    if values.iter().any(|v| !v.is_finite()) {
        return Err(SwarmError::Validation(
            "Vision embeddings contain non-finite values".into(),
        ));
    }
    Tensor::from_vec(values, &[rows, hidden], &Device::Cpu)
        .map_err(|e| SwarmError::Inference(format!("vision tensor: {e}")))
}

/// Check if a list of chat messages contains any images.
pub fn has_images(messages: &[crate::types::ChatMessage]) -> bool {
    messages.iter().any(|m| !m.images.is_empty())
}

/// Collect all images from chat messages in order.
pub fn collect_images(messages: &[crate::types::ChatMessage]) -> Vec<&ImageData> {
    messages.iter().flat_map(|m| m.images.iter()).collect()
}

// ── mmproj GGUF Loading ──

/// Decide whether an mmproj GGUF uses the legacy *inverted* CLIP FFN naming.
///
/// GGUF CLIP exports disagree on this. LLaVA-1.5-era conversions store the
/// expansion (applied first, before GELU) as `ffn_down` and the contraction as
/// `ffn_up` — the inverse of the text-model convention used everywhere else in
/// this codebase. Newer exports name them correctly. Guessing wrong is not
/// silent: the first matmul fails on a dimension mismatch.
///
/// So decide from the shape, mirroring llama.cpp's `is_ffn_swapped` check in
/// `tools/mtmd/clip.cpp` — the expansion is whichever weight *consumes*
/// `hidden_size` inputs. `dims` is candle order (`[out, in]`); candle reverses
/// GGUF's `ne` on read, so this is llama.cpp's `ff_down_w->ne[0] == n_embd`
/// spelled the other way round.
///
/// A square FFN (`n_ff == hidden_size`) is genuinely undecidable from shape
/// alone. That returns `true`, preserving the legacy reading — the only
/// convention any mmproj this code has been exercised against actually uses.
/// No CLIP-family vision tower does this in practice; they are all 4×.
fn clip_ffn_is_swapped(ffn_down_dims: &[usize], hidden_size: usize) -> bool {
    ffn_down_dims.len() == 2 && ffn_down_dims[1] == hidden_size
}

/// Load a VisionModule from a LLaVA-style mmproj GGUF file.
///
/// The mmproj GGUF contains the CLIP ViT encoder weights and multimodal projection
/// weights. Tensor names follow the llama.cpp convention:
///
/// - `v.patch_embd.weight` — patch embedding conv projection
/// - `v.class_embd` — CLS token
/// - `v.position_embd.weight` — positional embeddings
/// - `v.blk.N.attn_q.weight/bias`, `v.blk.N.attn_k.weight/bias`, `v.blk.N.attn_v.weight/bias`
/// - `v.blk.N.attn_out.weight/bias` — attention output projection
/// - `v.blk.N.ln1.weight/bias`, `v.blk.N.ln2.weight/bias` — layer norms
/// - `v.blk.N.ffn_down.weight/bias`, `v.blk.N.ffn_up.weight/bias` — MLP
/// - `v.post_ln.weight/bias` — post layer norm
/// - `mm.0.weight/bias`, `mm.2.weight/bias` — multimodal projection (2-layer MLP with GELU)
///
/// The two MLP tensors are resolved by shape rather than by name — see
/// [`clip_ffn_is_swapped`].
pub fn load_from_mmproj_gguf(
    path: &std::path::Path,
    device: &Device,
) -> Result<VisionModule, SwarmError> {
    use candle_core::{quantized::GgmlDType, DType};

    // Buffered: the header walk is thousands of tiny reads and each one is a
    // syscall on a bare `File` (see `split::read_gguf_header`). The reader is
    // kept because the tensor loads below read through it too.
    let file = std::fs::File::open(path)
        .map_err(|e| SwarmError::Inference(format!("Failed to open mmproj GGUF: {e}")))?;
    let mut file = std::io::BufReader::new(file);

    let ct = candle_core::quantized::gguf_file::Content::read(&mut file)
        .map_err(|e| SwarmError::Inference(format!("Failed to parse mmproj GGUF: {e}")))?;

    // Extract vision config from GGUF metadata
    let get_u32 = |key: &str| -> Result<u32, SwarmError> {
        ct.metadata
            .get(key)
            .and_then(|v| v.to_u32().ok())
            .ok_or_else(|| SwarmError::Inference(format!("Missing metadata: {key}")))
    };

    let image_size = get_u32("clip.vision.image_size")?;
    let patch_size = get_u32("clip.vision.patch_size")?;
    let hidden_size = get_u32("clip.vision.embedding_length")? as usize;
    let num_heads = get_u32("clip.vision.attention.head_count")? as usize;
    let num_layers = get_u32("clip.vision.block_count")? as usize;

    // The projector decides everything after the encoder (llama.cpp's
    // `clip.projector_type`; a file that names none is LLaVA's `mlp`). One is
    // read here and nowhere else — an unknown kind is refused by name rather
    // than loaded as LLaVA, which is what every file was before (#115 (2)).
    let projector_type = projector_type_named(&ct.metadata);
    let Some(kind) = projector_kind(&projector_type) else {
        return Err(SwarmError::Validation(format!(
            "This model's image reader (projector type '{projector_type}') is not supported yet. \
             Supported: mlp (LLaVA), gemma3, gemma4v, gemma4uv."
        )));
    };
    // Layer norm epsilon from metadata (default 1e-5)
    let ln_eps = ct
        .metadata
        .get("clip.vision.attention.layer_norm_epsilon")
        .and_then(|v| v.to_f32().ok())
        .map(|v| v as f64)
        .unwrap_or(1e-5);
    // The encoder: on a card as the file holds it (f16), half the memory of the
    // processor's f32 and what its products are fast in.
    let dtype = if device.is_cpu() {
        DType::F32
    } else {
        DType::F16
    };
    let mut read = |name: &str, device: &Device, dtype: DType| -> Result<Tensor, SwarmError> {
        ct.tensor(&mut file, name, &Device::Cpu)
            .and_then(|held| match (held.dtype(), dtype) {
                // As the file holds it, in one copy.
                (GgmlDType::F16, DType::F16) => {
                    Tensor::from_raw_buffer(&held.data()?, DType::F16, held.shape().dims(), device)
                }
                _ => held
                    .dequantize(&Device::Cpu)?
                    .to_dtype(dtype)?
                    .to_device(device),
            })
            .map_err(|e| SwarmError::Inference(format!("{name}: {e}")))
    };

    let kind = match kind {
        ProjectorKind::Square(kind) => kind,
        ProjectorKind::Gemma4 { unified } => {
            let parts = super::vision_gemma4::Parts {
                hidden: hidden_size,
                heads: num_heads,
                blocks: num_layers,
                patch: patch_size as usize,
                pool: get_u32("clip.vision.projector.scale_factor")
                    .ok()
                    .map(|n| n as usize),
                eps: ln_eps,
                tensor: &mut |name, as_f32| {
                    read(name, device, if as_f32 { DType::F32 } else { dtype })
                },
                has: &|name| ct.tensor_infos.contains_key(name),
            };
            let reader = super::vision_gemma4::Gemma4Reader::load(parts, unified)?;
            tracing::info!(
                projector_type = %projector_type,
                blocks = reader.depth(),
                llm_hidden_dim = reader.width(),
                "Loaded a Gemma 4 image reader"
            );
            return Ok(VisionModule {
                reader: Reader::Gemma4(reader),
                device: device.clone(),
            });
        }
    };

    if patch_size == 0 || !image_size.is_multiple_of(patch_size) || num_heads == 0 {
        return Err(SwarmError::Inference(format!(
            "mmproj geometry is not usable: image {image_size}, patch {patch_size}, heads {num_heads}"
        )));
    }

    let dim0_of = |name: &str| ct.tensor_infos.get(name).map(|t| t.shape.dims()[0]);
    let dims_of = |name: &str| ct.tensor_infos.get(name).map(|t| t.shape.dims().to_vec());
    let (projection_dim, llm_hidden_dim) = match kind {
        // mm.0's output width; the language model's width is mm.2's output.
        SquareKind::Llava => (
            dim0_of("mm.0.weight").unwrap_or(hidden_size),
            dim0_of("mm.2.weight").ok_or_else(|| {
                SwarmError::Inference(
                    "Missing mm.2.weight — cannot determine LLM hidden dim".into(),
                )
            })?,
        ),
        // candle order (vision_hidden, llm_hidden): the projection is x @ W.
        SquareKind::Gemma3 => match dims_of("mm.input_projection.weight").as_deref() {
            Some([vision, llm]) if *vision == hidden_size => (*llm, *llm),
            other => {
                return Err(SwarmError::Inference(format!(
                    "Gemma 3 mmproj: mm.input_projection.weight is {other:?}, \
                     expected [{hidden_size}, <language model width>]"
                )))
            }
        },
    };

    // Per-channel mean and spread: the file's own (SigLIP's are 0.5), CLIP's
    // published values where a file states none.
    let channel_triple = |key: &str| -> Option<[f32; 3]> {
        let v = ct.metadata.get(key)?.to_vec().ok()?;
        match v.as_slice() {
            [a, b, c] => Some([a.to_f32().ok()?, b.to_f32().ok()?, c.to_f32().ok()?]),
            _ => None,
        }
    };
    let mean = channel_triple("clip.vision.image_mean").unwrap_or(CLIP_MEAN);
    let preprocess = Preprocess {
        size: image_size,
        mean,
        std: channel_triple("clip.vision.image_std").unwrap_or(CLIP_STD),
        // llama.cpp's `clip.cpp` per projector: LLaVA pads with the mean and
        // resizes bicubic (the default), Gemma 3 pads black and resizes
        // bilinear. LLaVA was stretched and resized bilinear here (#310).
        pad: match kind {
            SquareKind::Llava => mean_as_bytes(mean),
            SquareKind::Gemma3 => [0, 0, 0],
        },
        resample: match kind {
            SquareKind::Llava => Resample::Bicubic,
            SquareKind::Gemma3 => Resample::Bilinear,
        },
    };
    let flag = |key: &str| {
        ct.metadata
            .get(key)
            .and_then(|v| v.to_bool().ok())
            .unwrap_or(false)
    };
    let activation = EncoderActivation::from_keys(flag("clip.use_gelu"), flag("clip.use_silu"))?;
    let feature_layers: Option<Vec<i64>> =
        ct.metadata
            .get("clip.vision.feature_layer")
            .map(|v| match v.to_vec() {
                Ok(items) => items.iter().filter_map(gguf_int).collect(),
                Err(_) => gguf_int(v).into_iter().collect(),
            });
    let depth_rule = match std::env::var("SWARMLLM_LLAVA_DEPTH").as_deref() {
        Ok("llama-cpp") => DepthRule::LlamaCpp,
        _ => DepthRule::Llava,
    };
    let depth = encoder_depth(kind, num_layers, feature_layers.as_deref(), depth_rule)?;

    let config = VisionConfig {
        image_size,
        patch_size,
        vision_hidden_size: hidden_size as u32,
        vision_num_layers: depth as u32,
        vision_num_heads: num_heads as u32,
        projection_dim: projection_dim as u32,
    };

    tracing::info!(
        projector_type = %projector_type,
        image_size,
        patch_size,
        hidden_size,
        num_heads,
        num_layers,
        depth,
        ?activation,
        projection_dim,
        llm_hidden_dim,
        "Loading mmproj vision encoder"
    );

    macro_rules! load {
        ($name:expr) => {
            read($name, device, dtype)?
        };
    }
    // What follows the encoder is one small product over the finished rows, and
    // is done on the processor wherever the encoder runs.
    macro_rules! load_here {
        ($name:expr) => {
            read($name, &Device::Cpu, DType::F32)?
        };
    }
    macro_rules! load_opt {
        ($name:expr) => {{
            if ct.tensor_infos.contains_key($name) {
                Some(load!($name))
            } else {
                None
            }
        }};
    }

    // ── Patch embedding ──
    // GGUF stores conv2d weight as [kH, kW, C_in, C_out] but PatchEmbedding
    // expects (hidden_dim, patch_dim) where patch_dim = 3 * ps * ps.
    // We need to reshape [14, 14, 3, 1024] → (1024, 14*14*3) = (hidden, patch_dim)
    let patch_proj_raw = load!("v.patch_embd.weight");
    let patch_proj_weight = {
        let dims = patch_proj_raw.dims().to_vec();
        let total_elements: usize = dims.iter().product();
        let ps = patch_size as usize;
        let patch_dim = 3 * ps * ps;
        tracing::info!(
            ?dims,
            total_elements,
            hidden_size,
            patch_dim,
            "patch_embd.weight raw shape"
        );

        // The weight is a conv2d kernel. Regardless of how many dims candle gives us,
        // we need to reshape to (hidden_size, patch_dim) for our manual patch projection.
        // GGUF stores [kH, kW, C_in, C_out] which may be loaded as 2D [kH, kW*C_in*C_out]
        // or 4D. Either way, total elements = hidden_size * patch_dim.
        if total_elements != hidden_size * patch_dim {
            return Err(SwarmError::Inference(format!(
                "patch_embd size mismatch: {total_elements} vs {}",
                hidden_size * patch_dim
            )));
        }
        patch_proj_raw
            .reshape(&[hidden_size, patch_dim])
            .map_err(|e| SwarmError::Inference(format!("patch_embd reshape: {e}")))?
    };
    let patch_proj_bias = load_opt!("v.patch_embd.bias")
        .unwrap_or_else(|| Tensor::zeros(&[hidden_size], dtype, device).unwrap());
    // CLIP prepends a class token; SigLIP (Gemma 3's encoder) has none.
    let cls_token = match load_opt!("v.class_embd") {
        Some(t) => Some(
            t.reshape(&[1, 1, hidden_size])
                .map_err(|e| SwarmError::Inference(format!("cls_reshape: {e}")))?,
        ),
        None => None,
    };

    // Position embedding: GGUF shape [hidden, num_pos] → need (1, num_pos, hidden)
    let position_embedding_raw = load!("v.position_embd.weight");
    let pos_dims = position_embedding_raw.dims().to_vec();
    tracing::debug!(?pos_dims, "position_embd.weight raw shape");
    let position_embedding = if pos_dims.len() == 2 && pos_dims[0] == hidden_size {
        // Shape is (hidden, num_pos) — transpose to (num_pos, hidden)
        let transposed = position_embedding_raw
            .t()
            .and_then(|t| t.contiguous())
            .map_err(|e| SwarmError::Inference(format!("pos_transpose: {e}")))?;
        let num_pos = transposed
            .dim(0)
            .map_err(|e| SwarmError::Inference(format!("pos_dim0: {e}")))?;
        transposed
            .reshape(&[1, num_pos, hidden_size])
            .map_err(|e| SwarmError::Inference(format!("pos_reshape: {e}")))?
    } else {
        let num_pos = position_embedding_raw
            .dim(0)
            .map_err(|e| SwarmError::Inference(format!("pos_dim0: {e}")))?;
        position_embedding_raw
            .reshape(&[1, num_pos, hidden_size])
            .map_err(|e| SwarmError::Inference(format!("pos_reshape: {e}")))?
    };

    let patch_embed = PatchEmbedding::new(
        patch_proj_weight,
        patch_proj_bias,
        cls_token,
        position_embedding,
        patch_size as usize,
    );

    // ── Pre layer norm (optional, applied before transformer blocks) ──
    let pre_ln = if ct.tensor_infos.contains_key("v.pre_ln.weight") {
        let w = load!("v.pre_ln.weight");
        let b = load!("v.pre_ln.bias");
        Some(candle_nn::LayerNorm::new(w, b, ln_eps))
    } else {
        None
    };

    // ── Transformer blocks ──
    // Resolve the FFN naming convention once — every block shares it.
    let ffn_swapped = ct
        .tensor_infos
        .get("v.blk.0.ffn_down.weight")
        .map(|t| clip_ffn_is_swapped(t.shape.dims(), hidden_size))
        .unwrap_or(true);
    let (fc1_name, fc2_name) = if ffn_swapped {
        tracing::debug!("mmproj uses legacy inverted CLIP FFN naming (ffn_down is the expansion)");
        ("ffn_down", "ffn_up")
    } else {
        ("ffn_up", "ffn_down")
    };

    // Only the blocks that run are loaded.
    let mut blocks = Vec::with_capacity(depth);
    for i in 0..depth {
        // Layer norms
        let ln1_w = load!(&format!("v.blk.{i}.ln1.weight"));
        let ln1_b = load!(&format!("v.blk.{i}.ln1.bias"));
        let ln1 = candle_nn::LayerNorm::new(ln1_w, ln1_b, ln_eps);

        let ln2_w = load!(&format!("v.blk.{i}.ln2.weight"));
        let ln2_b = load!(&format!("v.blk.{i}.ln2.bias"));
        let ln2 = candle_nn::LayerNorm::new(ln2_w, ln2_b, ln_eps);

        // Attention — mmproj has separate Q/K/V, we concat into fused QKV
        let q_w = load!(&format!("v.blk.{i}.attn_q.weight"));
        let k_w = load!(&format!("v.blk.{i}.attn_k.weight"));
        let v_w = load!(&format!("v.blk.{i}.attn_v.weight"));
        let qkv_weight = Tensor::cat(&[&q_w, &k_w, &v_w], 0)
            .map_err(|e| SwarmError::Inference(format!("qkv_weight_cat: {e}")))?;

        let qkv_bias = if ct
            .tensor_infos
            .contains_key(&format!("v.blk.{i}.attn_q.bias"))
        {
            let q_b = load!(&format!("v.blk.{i}.attn_q.bias"));
            let k_b = load!(&format!("v.blk.{i}.attn_k.bias"));
            let v_b = load!(&format!("v.blk.{i}.attn_v.bias"));
            Some(
                Tensor::cat(&[&q_b, &k_b, &v_b], 0)
                    .map_err(|e| SwarmError::Inference(format!("qkv_bias_cat: {e}")))?,
            )
        } else {
            None
        };

        let attn_qkv = Linear::new(qkv_weight, qkv_bias);

        // Attention output projection
        let attn_out_w = load!(&format!("v.blk.{i}.attn_out.weight"));
        let attn_out_b = load_opt!(&format!("v.blk.{i}.attn_out.bias"));
        let attn_proj = Linear::new(attn_out_w, attn_out_b);

        // MLP — `fc1_name` is the expansion, applied before GELU. Which GGUF
        // tensor that is depends on the export convention; see
        // `clip_ffn_is_swapped`.
        let fc1_w = load!(&format!("v.blk.{i}.{fc1_name}.weight"));
        let fc1_b = load_opt!(&format!("v.blk.{i}.{fc1_name}.bias"));
        let mlp_fc1 = Linear::new(fc1_w, fc1_b);

        let fc2_w = load!(&format!("v.blk.{i}.{fc2_name}.weight"));
        let fc2_b = load_opt!(&format!("v.blk.{i}.{fc2_name}.bias"));
        let mlp_fc2 = Linear::new(fc2_w, fc2_b);

        blocks.push(
            VisionTransformerBlock::new(
                ln1,
                attn_qkv,
                attn_proj,
                ln2,
                mlp_fc1,
                mlp_fc2,
                num_heads,
                hidden_size,
            )
            .with_activation(activation),
        );
    }

    // ── Post layer norm, where the file has one (LLaVA's does not) ──
    let final_ln = if ct.tensor_infos.contains_key("v.post_ln.weight") {
        let post_ln_w = load!("v.post_ln.weight");
        let post_ln_b = load!("v.post_ln.bias");
        Some(candle_nn::LayerNorm::new(post_ln_w, post_ln_b, ln_eps))
    } else {
        None
    };

    tracing::info!(num_blocks = blocks.len(), "Vision encoder blocks loaded");

    let mut encoder = VisionEncoder::new(patch_embed, blocks, final_ln, config);
    encoder.pre_ln = pre_ln;

    let projection = match kind {
        // ── LLaVA: 2-layer MLP, mm.0 → GELU → mm.2 ──
        SquareKind::Llava => {
            let mut bias = |name: &str| -> Result<Option<Tensor>, SwarmError> {
                Ok(match ct.tensor_infos.contains_key(name) {
                    true => Some(load_here!(name)),
                    false => None,
                })
            };
            let (mm0_b, mm2_b) = (bias("mm.0.bias")?, bias("mm.2.bias")?);
            let mm0_w = load_here!("mm.0.weight");
            let mm2_w = load_here!("mm.2.weight");
            let proj1 = Linear::new(mm0_w, mm0_b);
            let proj2 = Linear::new(mm2_w, mm2_b);
            Projector::Llava(MultimodalProjection::new(proj1, proj2, llm_hidden_dim))
        }
        // ── Gemma 3: 4×4 average pool, RMS norm, linear ──
        SquareKind::Gemma3 => {
            let pool = ct
                .metadata
                .get("clip.vision.projector.scale_factor")
                .and_then(|v| v.to_u32().ok())
                .unwrap_or(4) as usize;
            let side = (image_size / patch_size) as usize;
            if pool == 0 || !side.is_multiple_of(pool) {
                return Err(SwarmError::Inference(format!(
                    "Gemma 3 mmproj: a {side}-patch side does not pool by {pool}"
                )));
            }
            Projector::Gemma3(Gemma3Projection::new(
                load_here!("mm.soft_emb_norm.weight"),
                load_here!("mm.input_projection.weight"),
                pool,
                ln_eps,
            ))
        }
    };

    tracing::info!(llm_hidden_dim, "VisionModule loaded from mmproj GGUF");

    Ok(VisionModule {
        reader: Reader::Square(SquareReader {
            encoder,
            projection,
            preprocess,
        }),
        device: device.clone(),
    })
}

/// The projector kinds [`load_from_mmproj_gguf`] builds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProjectorKind {
    Square(SquareKind),
    /// `gemma4v`, or — `unified` — the 12B's `gemma4uv`.
    Gemma4 {
        unified: bool,
    },
}

/// The kinds that make every picture a square ([`SquareReader`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SquareKind {
    Llava,
    Gemma3,
}

/// The projector type a vision encoder's header names: `clip.projector_type`,
/// or the key for one kind of input, which a file made for pictures AND sound
/// has instead (llama.cpp's `clip.cpp` reads both). A file naming none is
/// LLaVA's `mlp`: every Gemma 4 reader was taken for one, fetched and offered
/// (#744).
pub fn projector_type_named(
    metadata: &std::collections::HashMap<String, candle_core::quantized::gguf_file::Value>,
) -> String {
    ["clip.", "clip.vision.", "clip.audio."]
        .iter()
        .find_map(|of| metadata.get(&format!("{of}projector_type")))
        .and_then(|v| v.to_string().ok())
        .cloned()
        .unwrap_or_else(|| "mlp".to_string())
}

/// Is the image reader at `path` one this build loads? A computer says it
/// holds a model's reader only for one it can run: announced whatever its
/// kind, it was asked for every picture and answered none (#709).
pub fn file_is_a_reader_this_build_loads(path: &std::path::Path) -> bool {
    let read = std::fs::File::open(path).ok().and_then(|f| {
        candle_core::quantized::gguf_file::Content::read(&mut std::io::BufReader::new(f)).ok()
    });
    read.is_some_and(|ct| reads_projector_type(&projector_type_named(&ct.metadata)))
}

fn projector_kind(projector_type: &str) -> Option<ProjectorKind> {
    match projector_type {
        "mlp" => Some(ProjectorKind::Square(SquareKind::Llava)),
        "gemma3" => Some(ProjectorKind::Square(SquareKind::Gemma3)),
        "gemma4v" => Some(ProjectorKind::Gemma4 { unified: false }),
        "gemma4uv" => Some(ProjectorKind::Gemma4 { unified: true }),
        _ => None,
    }
}

/// Does this build read a vision encoder of this projector type? The one
/// answer: [`load_from_mmproj_gguf`] builds by it, and the origin fetch asks it
/// before downloading a file it could never load (#422).
pub fn reads_projector_type(projector_type: &str) -> bool {
    projector_kind(projector_type).is_some()
}

/// A GGUF integer of any width, as llama.cpp's `get_arr_int` reads one.
fn gguf_int(v: &candle_core::quantized::gguf_file::Value) -> Option<i64> {
    v.to_i32()
        .map(i64::from)
        .or_else(|_| v.to_u32().map(i64::from))
        .or_else(|_| v.to_i64())
        .or_else(|_| v.to_u64().map(|u| u as i64))
        .ok()
}

/// Whose reading of a LLaVA encoder's depth [`encoder_depth`] follows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DepthRule {
    /// LLaVA's own: the hidden state after 23 of CLIP's 24 blocks.
    Llava,
    /// llama.cpp's, one block fewer on a file without `feature_layer` —
    /// `SWARMLLM_LLAVA_DEPTH=llama-cpp`, to compare the rest of the reader with
    /// llama.cpp's on equal terms (`examples/image_rows_probe.rs`).
    LlamaCpp,
}

/// How many of a file's encoder blocks run (#310).
///
/// LLaVA 1.5 reads CLIP's hidden state after 23 of its 24 blocks
/// (`mm_vision_select_layer = -2`), and llama.cpp's converter keeps exactly
/// those 23: it pops the last block and writes `block_count` 23
/// (`tools/mtmd/legacy-models/convert_image_encoder_to_gguf.py`). So every
/// block the file holds runs. A newer conversion names the hidden state it
/// reads as `clip.vision.feature_layer`, counted in blocks (0 is the
/// embeddings), and keeps that many; it is honoured when it is one layer, and
/// several — granite's stacked features — are refused. llama.cpp's LLaVA graph
/// (`models/llava.cpp`) runs `n_layer - 1` blocks of a file WITHOUT the key:
/// on the 23-block files LLaVA 1.5 ships as, one block short of LLaVA's own
/// reading. `DepthRule::LlamaCpp` runs that, for comparison. Gemma 3's SigLIP
/// runs every block (llama.cpp's `build_vit`).
fn encoder_depth(
    kind: SquareKind,
    block_count: usize,
    feature_layers: Option<&[i64]>,
    rule: DepthRule,
) -> Result<usize, SwarmError> {
    if kind != SquareKind::Llava {
        return Ok(block_count);
    }
    match feature_layers {
        None | Some([]) => Ok(match rule {
            DepthRule::Llava => block_count,
            DepthRule::LlamaCpp => block_count.saturating_sub(1),
        }),
        Some(&[layer]) if layer >= 0 && layer as usize <= block_count => Ok(layer as usize),
        Some(&[layer]) => Err(SwarmError::Validation(format!(
            "This model's image reader names feature layer {layer}, but holds {block_count} \
             encoder layers."
        ))),
        Some(layers) => Err(SwarmError::Validation(format!(
            "This model's image reader stacks the features of {} encoder layers \
             (clip.vision.feature_layer {layers:?}); that is not supported yet.",
            layers.len()
        ))),
    }
}

// ── Tests ──

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use candle_core::DType;

    /// **A picture's size is read before the picture is**: a file of a few
    /// kilobytes can say it is 20 million pixels. This computer's own user may
    /// send a phone's photo that large, and it is scaled down.
    #[test]
    fn a_pictures_size_is_judged_before_it_is_decoded() {
        let mut file = std::io::Cursor::new(Vec::new());
        let blank = image::GrayImage::new(4_200, 4_800);
        blank.write_to(&mut file, image::ImageFormat::Png).unwrap();
        let file = file.into_inner();
        assert!(file.len() < 200_000, "{} bytes", file.len());
        let refused = decode_picture(&file, MAX_IMAGE_PIXELS).unwrap_err();
        assert!(refused.contains("4200 x 4800"), "{refused}");
        // Cut after its header, so there is nothing to decode: still refused for its size.
        let refused = decode_picture(&file[..64], MAX_IMAGE_PIXELS).unwrap_err();
        assert!(refused.contains("4200 x 4800"), "{refused}");
        let taken = decode_picture(&file, MOST_PIXELS_FROM_THE_OWNER).unwrap();
        assert!(u64::from(taken.width) * u64::from(taken.height) <= MAX_IMAGE_PIXELS);
        assert_eq!(taken.rgb_bytes.len() as u32, taken.width * taken.height * 3);
        assert!(taken.width > 3_700 && taken.height > taken.width);
    }

    /// **Any picture taken here can be sent to another computer**: pixels that no
    /// JPEG makes smaller, at the largest size taken, still fit its message.
    #[test]
    fn any_picture_fits_the_message_that_sends_it() {
        let mut noise = blake3::Hasher::new().finalize_xof();
        let (width, height) = (3000u32, 2000u32);
        let mut rgb_bytes = vec![0; (width * height * 3) as usize];
        noise.fill(&mut rgb_bytes);
        let jpeg = jpeg_for_the_wire(&ImageData {
            rgb_bytes,
            width,
            height,
            rows: None,
        })
        .unwrap();
        assert!(jpeg.len() <= MOST_JPEG_BYTES, "{} bytes", jpeg.len());
        let sent = decode_picture(&jpeg, MAX_IMAGE_PIXELS).unwrap();
        assert!(sent.width.max(sent.height) >= 896, "{}", sent.width);

        // A picture no larger than a reader looks at goes as it is.
        let small = ImageData {
            rgb_bytes: vec![200; 640 * 480 * 3],
            width: 640,
            height: 480,
            rows: None,
        };
        let sent = decode_picture(&jpeg_for_the_wire(&small).unwrap(), MAX_IMAGE_PIXELS).unwrap();
        assert_eq!((sent.width, sent.height), (640, 480));
    }

    /// **A photo taken upright is read upright**: a camera stores it on its side
    /// and says so in the file (EXIF orientation 6: turn a quarter clockwise).
    #[test]
    fn a_photo_is_turned_the_right_way_up() {
        use image::ImageEncoder;
        // The left half white, the right half black.
        let stored =
            image::RgbImage::from_fn(32, 16, |x, _| image::Rgb([if x < 16 { 255 } else { 0 }; 3]));
        let mark = |orientation: u8| {
            let mut exif = b"II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0".to_vec();
            exif.extend([orientation, 0, 0, 0, 0, 0, 0, 0]);
            exif
        };
        let read = |orientation| {
            let mut file = Vec::new();
            let mut jpeg = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut file, 95);
            jpeg.set_exif_metadata(mark(orientation)).unwrap();
            jpeg.write_image(&stored, 32, 16, image::ExtendedColorType::Rgb8)
                .unwrap();
            decode_picture(&file, MAX_IMAGE_PIXELS).unwrap()
        };
        let plain = read(1);
        assert_eq!((plain.width, plain.height), (32, 16));
        let turned = read(6);
        assert_eq!((turned.width, turned.height), (16, 32));
        // What was on the left is on top.
        assert!(turned.rgb_bytes[0] > 200, "top: {}", turned.rgb_bytes[0]);
        assert!(*turned.rgb_bytes.last().unwrap() < 50, "bottom is dark");
    }

    // ── CLIP FFN naming convention ──
    //
    // Shapes are candle order (`[out, in]`); candle reverses GGUF's `ne` on
    // read. The legacy values below are the real ones from
    // `llava-v1.5-7b-mmproj-f16.gguf` (CLIP ViT-L/14-336: hidden 1024,
    // n_ff 4096), whose GGUF stores `ffn_down` with `ne = [1024, 4096]`.

    #[test]
    fn legacy_llava_mmproj_is_detected_as_swapped() {
        // ffn_down consumes 1024 and emits 4096 — it is really the expansion.
        assert!(clip_ffn_is_swapped(&[4096, 1024], 1024));
    }

    #[test]
    fn correctly_named_mmproj_is_not_swapped() {
        // ffn_down consumes 4096 and emits 1024 — a genuine contraction.
        assert!(!clip_ffn_is_swapped(&[1024, 4096], 1024));
    }

    #[test]
    fn square_ffn_keeps_the_legacy_reading() {
        // Undecidable from shape alone; documented to preserve legacy behaviour.
        assert!(clip_ffn_is_swapped(&[1024, 1024], 1024));
    }

    #[test]
    fn non_2d_ffn_shape_is_not_swapped() {
        assert!(!clip_ffn_is_swapped(&[1024], 1024));
        assert!(!clip_ffn_is_swapped(&[], 1024));
    }

    /// LLaVA's square: CLIP's mean and spread, padded with the mean, bicubic.
    fn llava_square(size: u32) -> Preprocess {
        Preprocess {
            size,
            mean: CLIP_MEAN,
            std: CLIP_STD,
            pad: mean_as_bytes(CLIP_MEAN),
            resample: Resample::Bicubic,
        }
    }

    #[test]
    fn preprocess_image_creates_correct_shape() {
        let img = ImageData {
            rgb_bytes: vec![128u8; 3 * 64 * 64],
            width: 64,
            height: 64,
            rows: None,
        };
        let device = Device::Cpu;
        let tensor = preprocess_image(&img, &llava_square(224), &device).unwrap();
        assert_eq!(tensor.dims(), &[3, 224, 224]);
    }

    #[test]
    fn preprocess_image_normalizes_values() {
        // All-white image (255, 255, 255)
        let img = ImageData {
            rgb_bytes: vec![255u8; 3 * 16 * 16],
            width: 16,
            height: 16,
            rows: None,
        };
        let device = Device::Cpu;
        let tensor = preprocess_image(&img, &llava_square(16), &device).unwrap();

        // After normalization: (1.0 - mean) / std
        // Channel 0: (1.0 - 0.48145466) / 0.26862954 ≈ 1.93
        let data: Vec<f32> = tensor.flatten_all().unwrap().to_vec1().unwrap();
        let first_pixel = data[0];
        assert!(
            (first_pixel - 1.93).abs() < 0.1,
            "Expected ~1.93, got {first_pixel}"
        );
    }

    #[test]
    fn preprocess_batch_creates_correct_shape() {
        let images = vec![
            ImageData {
                rgb_bytes: vec![128u8; 3 * 32 * 32],
                width: 32,
                height: 32,
                rows: None,
            },
            ImageData {
                rgb_bytes: vec![64u8; 3 * 48 * 48],
                width: 48,
                height: 48,
                rows: None,
            },
        ];
        let device = Device::Cpu;
        let batch = preprocess_images(&images, &llava_square(224), &device).unwrap();
        assert_eq!(batch.dims(), &[2, 3, 224, 224]);
    }

    #[test]
    fn preprocess_empty_batch_errors() {
        let device = Device::Cpu;
        let result = preprocess_images(&[], &llava_square(224), &device);
        assert!(result.is_err());
    }

    /// A picture another computer read reaches the model as the one read here
    /// does. The answer carries its zstd and its two figures apart, and the
    /// asker forwarded the zstd alone: its magic number was read as a row
    /// count, so every picture read elsewhere failed (#709).
    #[test]
    fn a_picture_read_on_another_computer_is_readable_by_the_model() {
        let rows = Tensor::from_vec(
            (0..12).map(|v| v as f32 * 0.5).collect::<Vec<f32>>(),
            &[4, 3],
            &Device::Cpu,
        )
        .unwrap();
        let (count, hidden, zstd) = rows_for_the_wire(&rows).unwrap();
        assert!(
            decode_wire_embeddings(&zstd).is_err(),
            "the answer alone has no header to read"
        );
        let payload = wire_payload(count, hidden, &zstd);
        assert_eq!(wire_rows(&payload), Some(4));
        let read = decode_wire_embeddings(&payload).unwrap();
        assert_eq!(
            read.to_vec2::<f32>().unwrap(),
            rows.to_vec2::<f32>().unwrap()
        );
    }

    #[test]
    fn has_images_detects_correctly() {
        use crate::types::{ChatMessage, Role};

        let text_only = vec![ChatMessage {
            role: Role::User,
            content: "Hello".into(),
            images: vec![],
            tool: Default::default(),
        }];
        assert!(!has_images(&text_only));

        let with_image = vec![ChatMessage {
            role: Role::User,
            content: "What's in this image?".into(),
            images: vec![ImageData {
                rgb_bytes: vec![0u8; 3 * 4 * 4],
                width: 4,
                height: 4,
                rows: None,
            }],
            tool: Default::default(),
        }];
        assert!(has_images(&with_image));
    }

    #[test]
    fn collect_images_gathers_all() {
        use crate::types::{ChatMessage, Role};

        let messages = vec![
            ChatMessage {
                role: Role::User,
                content: "First".into(),
                images: vec![ImageData {
                    rgb_bytes: vec![1u8; 48],
                    width: 4,
                    height: 4,
                    rows: None,
                }],
                tool: Default::default(),
            },
            ChatMessage {
                role: Role::User,
                content: "Second".into(),
                images: vec![
                    ImageData {
                        rgb_bytes: vec![2u8; 48],
                        width: 4,
                        height: 4,
                        rows: None,
                    },
                    ImageData {
                        rgb_bytes: vec![3u8; 48],
                        width: 4,
                        height: 4,
                        rows: None,
                    },
                ],
                tool: Default::default(),
            },
        ];
        let collected = collect_images(&messages);
        assert_eq!(collected.len(), 3);
    }

    #[test]
    fn vision_config_defaults() {
        let config = VisionConfig {
            image_size: 336,
            patch_size: 14,
            vision_hidden_size: 1024,
            vision_num_layers: 24,
            vision_num_heads: 16,
            projection_dim: 4096,
        };
        assert_eq!(config.image_size, 336);
        assert_eq!((config.image_size / config.patch_size).pow(2), 576); // 576 patches
    }

    #[test]
    fn patch_embedding_construction() {
        // Verify PatchEmbedding accepts correct weight shapes
        let device = Device::Cpu;
        let patch_size = 4;
        let hidden_dim = 16;
        let num_patches = 4; // (8/4)^2 = 4
        let patch_dim = 3 * patch_size * patch_size; // 48

        let proj_weight = Tensor::ones(&[hidden_dim, patch_dim], DType::F32, &device).unwrap();
        let proj_bias = Tensor::zeros(&[hidden_dim], DType::F32, &device).unwrap();
        let cls_token = Tensor::zeros(&[1, 1, hidden_dim], DType::F32, &device).unwrap();
        let pos_embed =
            Tensor::zeros(&[1, num_patches + 1, hidden_dim], DType::F32, &device).unwrap();

        let _patch_embed = PatchEmbedding::new(
            proj_weight,
            proj_bias,
            Some(cls_token),
            pos_embed,
            patch_size,
        );
        // Construction succeeds — forward requires specific candle matmul broadcasting
        // which is validated with real model weights in E2E testing
    }

    #[test]
    fn vision_transformer_block_forward() {
        use candle_nn::VarMap;
        let device = Device::Cpu;
        let hidden_dim = 32;
        let num_heads = 4;
        let vm = VarMap::new();
        let vb = candle_nn::VarBuilder::from_varmap(&vm, DType::F32, &device);

        let ln1 = candle_nn::layer_norm(hidden_dim, 1e-5, vb.pp("ln1")).unwrap();
        let attn_qkv = candle_nn::linear(hidden_dim, 3 * hidden_dim, vb.pp("qkv")).unwrap();
        let attn_proj = candle_nn::linear(hidden_dim, hidden_dim, vb.pp("proj")).unwrap();
        let ln2 = candle_nn::layer_norm(hidden_dim, 1e-5, vb.pp("ln2")).unwrap();
        let fc1 = candle_nn::linear(hidden_dim, 4 * hidden_dim, vb.pp("fc1")).unwrap();
        let fc2 = candle_nn::linear(4 * hidden_dim, hidden_dim, vb.pp("fc2")).unwrap();

        let block = VisionTransformerBlock::new(
            ln1, attn_qkv, attn_proj, ln2, fc1, fc2, num_heads, hidden_dim,
        );

        // (1, 5, 32) → (1, 5, 32) — shape preserved
        let x = Tensor::randn(0f32, 0.1, &[1, 5, hidden_dim], &device).unwrap();
        let out = block.forward(&x).unwrap();
        assert_eq!(out.dims(), x.dims());
    }

    #[test]
    fn multimodal_projection_forward() {
        use candle_nn::VarMap;
        let device = Device::Cpu;
        let vision_hidden = 64;
        let proj_dim = 32;
        let llm_hidden = 16;
        let vm = VarMap::new();
        let vb = candle_nn::VarBuilder::from_varmap(&vm, DType::F32, &device);

        let proj1 = candle_nn::linear(vision_hidden, proj_dim, vb.pp("p1")).unwrap();
        let proj2 = candle_nn::linear(proj_dim, llm_hidden, vb.pp("p2")).unwrap();
        let mm = MultimodalProjection::new(proj1, proj2, llm_hidden);

        // (1, 5, 64) → (1, 5, 16) — projects to LLM space
        let features = Tensor::randn(0f32, 0.1, &[1, 5, vision_hidden], &device).unwrap();
        let out = mm.forward(&features).unwrap();
        assert_eq!(out.dims(), &[1, 5, llm_hidden]);
        assert_eq!(mm.llm_hidden_dim(), llm_hidden);
    }

    #[test]
    fn vision_encoder_num_tokens() {
        use candle_nn::VarMap;
        let device = Device::Cpu;
        let patch_size = 4;
        let image_size = 8;
        let hidden_dim = 16;
        let num_heads = 2;
        let num_patches = (image_size / patch_size) * (image_size / patch_size); // 4
        let patch_dim = 3 * patch_size * patch_size;

        let proj_weight = Tensor::zeros(&[hidden_dim, patch_dim], DType::F32, &device).unwrap();
        let proj_bias = Tensor::zeros(&[hidden_dim], DType::F32, &device).unwrap();
        let cls_token = Tensor::zeros(&[1, 1, hidden_dim], DType::F32, &device).unwrap();
        let pos_embed =
            Tensor::zeros(&[1, num_patches + 1, hidden_dim], DType::F32, &device).unwrap();
        let patch_embed = PatchEmbedding::new(
            proj_weight,
            proj_bias,
            Some(cls_token),
            pos_embed,
            patch_size,
        );

        let vm = VarMap::new();
        let vb = candle_nn::VarBuilder::from_varmap(&vm, DType::F32, &device);
        let ln1 = candle_nn::layer_norm(hidden_dim, 1e-5, vb.pp("ln1")).unwrap();
        let qkv = candle_nn::linear(hidden_dim, 3 * hidden_dim, vb.pp("qkv")).unwrap();
        let proj = candle_nn::linear(hidden_dim, hidden_dim, vb.pp("proj")).unwrap();
        let ln2 = candle_nn::layer_norm(hidden_dim, 1e-5, vb.pp("ln2")).unwrap();
        let fc1 = candle_nn::linear(hidden_dim, 4 * hidden_dim, vb.pp("fc1")).unwrap();
        let fc2 = candle_nn::linear(4 * hidden_dim, hidden_dim, vb.pp("fc2")).unwrap();
        let block =
            VisionTransformerBlock::new(ln1, qkv, proj, ln2, fc1, fc2, num_heads, hidden_dim);

        let final_ln = Some(candle_nn::layer_norm(hidden_dim, 1e-5, vb.pp("fln")).unwrap());

        let config = VisionConfig {
            image_size: image_size as u32,
            patch_size: patch_size as u32,
            vision_hidden_size: hidden_dim as u32,
            vision_num_layers: 1,
            vision_num_heads: num_heads as u32,
            projection_dim: hidden_dim as u32,
        };

        let encoder = VisionEncoder::new(patch_embed, vec![block], final_ln, config);
        // One row per patch: the CLS row is attention's alone (#310).
        assert_eq!(encoder.num_vision_tokens(), num_patches);
        assert_eq!(encoder.config().image_size, image_size as u32);
        let images = Tensor::zeros(&[1, 3, image_size, image_size], DType::F32, &device).unwrap();
        assert_eq!(
            encoder.forward(&images, &|_, _| true).unwrap().dims(),
            &[1, num_patches, hidden_dim]
        );
    }

    #[test]
    fn preprocess_gradient_pattern_image() {
        // Synthetic gradient image — verify preprocessing handles non-uniform content
        let size = 32;
        let mut rgb = Vec::with_capacity(3 * size * size);
        for y in 0..size {
            for x in 0..size {
                rgb.push(((x * 255) / size) as u8);
                rgb.push(((y * 255) / size) as u8);
                rgb.push((((x + y) * 127) / size) as u8);
            }
        }
        let img = ImageData {
            rgb_bytes: rgb,
            width: size as u32,
            height: size as u32,
            rows: None,
        };
        let device = Device::Cpu;
        let tensor = preprocess_image(&img, &llava_square(16), &device).unwrap();
        assert_eq!(tensor.dims(), &[3, 16, 16]);

        // Verify channel statistics differ (gradient creates variation)
        let flat: Vec<f32> = tensor.flatten_all().unwrap().to_vec1().unwrap();
        let ch0: Vec<f32> = flat[..256].to_vec();
        let ch1: Vec<f32> = flat[256..512].to_vec();
        let mean0: f32 = ch0.iter().sum::<f32>() / ch0.len() as f32;
        let mean1: f32 = ch1.iter().sum::<f32>() / ch1.len() as f32;
        // Channels should have different means due to different gradient patterns
        assert!((mean0 - mean1).abs() > 0.01, "Channels should differ");
    }

    // ── Where an image sits in the prompt (#115 (2)) ──

    /// llama.cpp's joining rule: text parts on their own lines, an image's
    /// marker against its neighbours with no newline either side.
    #[test]
    fn content_is_joined_with_a_marker_where_each_image_was() {
        use ContentPiece::{Image, Text};
        assert_eq!(join_content([Text("a"), Text("b")]), "a\nb");
        assert_eq!(
            join_content([Image, Text("Describe it.")]),
            "<__media__>Describe it."
        );
        assert_eq!(
            join_content([Text("Compare"), Image, Image, Text("please")]),
            "Compare<__media__><__media__>please"
        );
        assert_eq!(join_content([Text("Look:"), Image]), "Look:<__media__>");
    }

    #[test]
    fn gemma3_frames_each_image_and_other_families_do_not() {
        let prompt = || "x<__media__>y".to_string();
        assert_eq!(
            wrap_images_for_family(prompt(), Some("gemma3")),
            "x<start_of_image><__media__><end_of_image>y"
        );
        assert_eq!(wrap_images_for_family(prompt(), Some("llama")), prompt());
        assert_eq!(wrap_images_for_family(prompt(), None), prompt());
    }

    /// A tiny SentencePiece vocabulary with Gemma 3's image frame as CONTROL
    /// tokens: `<bos>` 1, `<start_of_image>` 3, `<end_of_image>` 4, `a` 5, `b` 6.
    fn image_vocab() -> crate::inference::split::SplitTokenizer {
        let toks: Vec<String> = [
            "<unk>",
            "<bos>",
            "<eos>",
            "<start_of_image>",
            "<end_of_image>",
            "a",
            "b",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let scores = vec![0.0; toks.len()];
        let mut types = vec![1i32; toks.len()];
        for t in types.iter_mut().take(5) {
            *t = 3;
        }
        crate::inference::split::SplitTokenizer::from_sentencepiece(
            &toks,
            &scores,
            false,
            true,
            Some(1),
            &types,
        )
    }

    /// One BOS for the whole prompt, one -1 per marker, the frame matched
    /// whole on both sides of it.
    #[test]
    fn an_image_prompt_is_tokenized_with_one_id_per_marker_and_one_bos() {
        let tok = image_vocab();
        let framed = wrap_images_for_family("<bos>a<__media__>b".into(), Some("gemma3"));
        assert_eq!(
            encode_prompt_with_images(&tok, &framed),
            vec![1, 5, 3, IMAGE_TOKEN_ID, 4, 6]
        );
        // The BOS the tokenizer adds goes on the first piece only.
        assert_eq!(
            encode_prompt_with_images(&tok, "a<__media__>b<__media__>"),
            vec![1, 5, IMAGE_TOKEN_ID, 6, IMAGE_TOKEN_ID]
        );
    }

    #[test]
    fn an_image_prompts_positions_count_each_marker_as_its_rows() {
        let ids = [1, 5, IMAGE_TOKEN_ID, 6, IMAGE_TOKEN_ID];
        assert_eq!(positions_with_images(&ids, 512), 3 + 512);
        assert_eq!(positions_with_images(&[1, 5, 6], 0), 3);
    }

    /// Each image's rows land at its own marker, in order, and the text is
    /// embedded run by run around them.
    #[test]
    fn image_rows_are_spliced_at_their_markers() {
        let device = Device::Cpu;
        // Two images of two rows each: rows 10, 11 then 20, 21.
        let vision = Tensor::new(&[[10f32], [11.], [20.], [21.]], &device).unwrap();
        let ids = [1i64, 2, IMAGE_TOKEN_ID, 3, IMAGE_TOKEN_ID, 4];
        let mut runs = Vec::new();
        let merged = splice_image_rows(&ids, &vision, &RowsOfEach::evenly(4), |run| {
            runs.push(run.to_vec());
            // "Embed" an id as itself, scaled, so the text is told apart.
            let vals: Vec<f32> = run.iter().map(|&i| i as f32 * 100.0).collect();
            Ok(Tensor::from_vec(vals, &[1, run.len(), 1], &device).unwrap())
        })
        .unwrap();
        assert_eq!(runs, vec![vec![1, 2], vec![3], vec![4]]);
        let flat: Vec<f32> = merged.flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(flat, vec![100., 200., 10., 11., 300., 20., 21., 400.]);
        assert_eq!(merged.dims(), &[1, positions_with_images(&ids, 4), 1]);
    }

    /// The old fallback PREPENDED an image to a prompt that marked no place
    /// for it. Refused now — and so is a row count the markers do not divide.
    #[test]
    fn an_image_with_no_marked_place_is_refused_not_prepended() {
        let device = Device::Cpu;
        let vision = Tensor::zeros(&[3, 1], DType::F32, &device).unwrap();
        let embed =
            |run: &[i64]| Ok(Tensor::zeros(&[1, run.len(), 1], DType::F32, &Device::Cpu).unwrap());
        let three = RowsOfEach::evenly(3);
        assert!(splice_image_rows(&[1, 2, 3], &vision, &three, embed).is_err());
        let two_places = [1, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID];
        assert!(splice_image_rows(&two_places, &vision, &three, embed).is_err());
        // Counts of another payload's rows.
        let four = RowsOfEach::evenly(4);
        assert!(splice_image_rows(&two_places, &vision, &four, embed).is_err());
    }

    /// llama.cpp's PAD_CEIL letterbox, computed in f32 as it is there: the
    /// 1200×600 test image becomes 896×448 at (0, 224).
    #[test]
    fn letterbox_geometry_matches_llama_cpp() {
        assert_eq!(letterbox_geometry(1200, 600, 896), (896, 448, 0, 224));
        assert_eq!(letterbox_geometry(600, 1200, 896), (448, 896, 224, 0));
        assert_eq!(letterbox_geometry(896, 896, 896), (896, 896, 0, 0));
        // A 3-pixel-wide sliver keeps at least one column.
        let (w, h, _, _) = letterbox_geometry(3, 5000, 896);
        assert!(w >= 1 && h == 896);
    }

    #[test]
    fn a_letterboxed_image_is_centred_on_black() {
        let img = ImageData {
            rgb_bytes: vec![255u8; 3 * 8 * 4],
            width: 8,
            height: 4,
            rows: None,
        };
        for (pad, resample) in [
            ([0u8, 0, 0], Resample::Bilinear),
            (mean_as_bytes(CLIP_MEAN), Resample::Bicubic),
        ] {
            let pre = Preprocess {
                size: 8,
                mean: [0.0; 3],
                std: [1.0; 3],
                pad,
                resample,
            };
            let t = preprocess_image(&img, &pre, &Device::Cpu).unwrap();
            // 8×4 into 8×8: rows 2..6 white, the bands above and below `pad`.
            for c in 0..3 {
                let rows: Vec<Vec<f32>> = t.i(c).unwrap().to_vec2().unwrap();
                for (y, row) in rows.iter().enumerate() {
                    let expect = if (2..6).contains(&y) {
                        1.0
                    } else {
                        pad[c] as f32 / 255.0
                    };
                    assert!(
                        row.iter().all(|&v| (v - expect).abs() < 1e-6),
                        "pad {pad:?} channel {c} row {y}: {row:?}"
                    );
                }
            }
        }
    }

    /// LLaVA pads with its mean as llama.cpp does: `{122, 116, 104}` for CLIP's.
    #[test]
    fn llava_pads_with_the_mean_llama_cpp_names() {
        assert_eq!(mean_as_bytes(CLIP_MEAN), [122, 116, 104]);
    }

    // ── An mmproj's keys, read as llama.cpp reads them (#310) ──

    /// A tiny LLaVA-shaped mmproj: an 8-pixel square of 4-pixel patches (four
    /// patches and a CLS), width 4, three blocks, the legacy FFN naming, no
    /// `v.post_ln` unless asked — written to a file the loader opens.
    /// A reader of a kind this build does not load is never taken for LLaVA's,
    /// whichever key its file names the kind under.
    #[test]
    fn a_gemma_4_reader_is_not_taken_for_llavas() {
        use candle_core::quantized::gguf_file::Value;
        let named = |keys: &[(&str, &str)]| {
            let keys = keys.iter();
            projector_type_named(
                &keys
                    .map(|(k, v)| (k.to_string(), Value::String(v.to_string())))
                    .collect(),
            )
        };
        assert_eq!(named(&[("clip.projector_type", "gemma3")]), "gemma3");
        assert_eq!(named(&[("general.architecture", "clip")]), "mlp");
        // ggml-org/gemma-4-E4B-it-GGUF, read 2026-12-23.
        let gemma4 = named(&[
            ("clip.audio.projector_type", "gemma4a"),
            ("clip.vision.projector_type", "gemma4v"),
        ]);
        assert_eq!(gemma4, "gemma4v");
        assert!(reads_projector_type(&gemma4));
        let sound = named(&[("clip.audio.projector_type", "ultravox")]);
        assert!(!reads_projector_type(&sound));
    }

    pub(crate) fn tiny_llava_mmproj(
        meta: &[(&str, candle_core::quantized::gguf_file::Value)],
        post_ln: bool,
    ) -> tempfile::NamedTempFile {
        use candle_core::quantized::{gguf_file, GgmlDType, QTensor};
        let device = Device::Cpu;
        let (hidden, ff, blocks, llm) = (4usize, 8usize, 3usize, 6usize);
        let mut seed = 0u32;
        let mut t = |shape: &[usize]| {
            let n: usize = shape.iter().product();
            let vals: Vec<f32> = (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                    ((seed >> 16) % 200) as f32 / 1000.0 - 0.1
                })
                .collect();
            QTensor::quantize(
                &Tensor::from_vec(vals, shape, &device).unwrap(),
                GgmlDType::F32,
            )
            .unwrap()
        };
        let mut tensors: Vec<(String, QTensor)> = vec![
            ("v.patch_embd.weight".into(), t(&[hidden, 3, 4, 4])),
            ("v.class_embd".into(), t(&[hidden])),
            ("v.position_embd.weight".into(), t(&[5, hidden])),
            ("v.pre_ln.weight".into(), t(&[hidden])),
            ("v.pre_ln.bias".into(), t(&[hidden])),
            ("mm.0.weight".into(), t(&[llm, hidden])),
            ("mm.0.bias".into(), t(&[llm])),
            ("mm.2.weight".into(), t(&[llm, llm])),
            ("mm.2.bias".into(), t(&[llm])),
        ];
        if post_ln {
            tensors.push(("v.post_ln.weight".into(), t(&[hidden])));
            tensors.push(("v.post_ln.bias".into(), t(&[hidden])));
        }
        for i in 0..blocks {
            for (name, shape) in [
                ("ln1.weight", vec![hidden]),
                ("ln1.bias", vec![hidden]),
                ("ln2.weight", vec![hidden]),
                ("ln2.bias", vec![hidden]),
                ("attn_q.weight", vec![hidden, hidden]),
                ("attn_k.weight", vec![hidden, hidden]),
                ("attn_v.weight", vec![hidden, hidden]),
                ("attn_out.weight", vec![hidden, hidden]),
                // The legacy naming: ffn_down is the expansion.
                ("ffn_down.weight", vec![ff, hidden]),
                ("ffn_up.weight", vec![hidden, ff]),
            ] {
                tensors.push((format!("v.blk.{i}.{name}"), t(&shape)));
            }
        }
        use gguf_file::Value;
        let mut metadata: Vec<(&str, Value)> = vec![
            ("clip.vision.image_size", Value::U32(8)),
            ("clip.vision.patch_size", Value::U32(4)),
            ("clip.vision.embedding_length", Value::U32(hidden as u32)),
            ("clip.vision.attention.head_count", Value::U32(1)),
            ("clip.vision.block_count", Value::U32(blocks as u32)),
            ("clip.vision.attention.layer_norm_epsilon", Value::F32(1e-5)),
        ];
        metadata.extend(meta.iter().cloned());
        let meta_refs: Vec<(&str, &Value)> = metadata.iter().map(|(k, v)| (*k, v)).collect();
        let tensor_refs: Vec<(&str, &QTensor)> =
            tensors.iter().map(|(k, v)| (k.as_str(), v)).collect();
        let mut file = tempfile::NamedTempFile::new().unwrap();
        gguf_file::write(file.as_file_mut(), &meta_refs, &tensor_refs).unwrap();
        file
    }

    /// A block's passes on every core are the block candle's ops compute, for
    /// each activation a file names, two pictures at once and rows that do not
    /// fill a task.
    #[test]
    fn a_block_read_on_every_core_is_the_composed_block() {
        let (images, patches, hidden, ff, heads) = (2usize, 37usize, 32usize, 72usize, 4usize);
        let dev = Device::Cpu;
        let mut seed = 7u32;
        let mut t = |shape: &[usize], size: f32| {
            let n: usize = shape.iter().product();
            let vals: Vec<f32> = (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                    (((seed >> 16) % 2000) as f32 / 1000.0 - 1.0) * size
                })
                .collect();
            Tensor::from_vec(vals, shape, &dev).unwrap()
        };
        let mut linear =
            |out: usize, width: usize| Linear::new(t(&[out, width], 0.4), Some(t(&[out], 0.5)));
        let (qkv, proj) = (linear(3 * hidden, hidden), linear(hidden, hidden));
        let (fc1, fc2) = (linear(ff, hidden), linear(hidden, ff));
        let mut norm = || candle_nn::LayerNorm::new(t(&[hidden], 1.5), t(&[hidden], 0.5), 1e-6);
        let mut block =
            VisionTransformerBlock::new(norm(), qkv, proj, norm(), fc1, fc2, heads, hidden);
        let x = t(&[images, patches, hidden], 3.0);
        for act in [
            EncoderActivation::GeluTanh,
            EncoderActivation::GeluQuick,
            EncoderActivation::Silu,
        ] {
            block = block.with_activation(act);
            let ours = block.forward_on_every_core(&x).unwrap();
            let ours = ours.expect("the processor's rows are read on every core");
            let composed = block.forward_composed(&x).unwrap();
            assert_eq!(ours.dims(), composed.dims());
            let apart = (&ours - &composed).unwrap().abs().unwrap();
            let apart: f32 = apart.max_all().unwrap().to_scalar().unwrap();
            let size: f32 = composed
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_scalar()
                .unwrap();
            assert!(apart < size * 2e-6, "{act:?}: {apart} of {size}");
        }
        // The form no file names has no kernel here, and is still computed.
        block = block.with_activation(EncoderActivation::GeluErf);
        assert!(block.forward_on_every_core(&x).unwrap().is_none());
        assert_eq!(block.forward(&x).unwrap().dims(), x.dims());
    }

    /// LLaVA's file names no activation, no feature layer and no post-norm:
    /// quick GELU, every block it holds, no norm after them, one row per patch,
    /// and a picture padded with the mean and resized bicubic. Before #310 it
    /// ran the erf GELU, a weight-1 norm, 577 rows and a bilinear stretch.
    #[test]
    fn a_llava_mmproj_is_read_as_llava_reads_it() {
        use candle_core::quantized::gguf_file::Value;
        let file = tiny_llava_mmproj(&[("clip.use_gelu", Value::Bool(false))], false);
        let module = load_from_mmproj_gguf(file.path(), &Device::Cpu).unwrap();
        assert_eq!(module.square().unwrap().encoder.depth(), 3);
        assert!(module
            .square()
            .unwrap()
            .encoder
            .blocks
            .iter()
            .all(|b| b.activation == EncoderActivation::GeluQuick));
        assert!(module.square().unwrap().encoder.final_ln.is_none());
        assert_eq!(module.square().unwrap().preprocess.pad, [122, 116, 104]);
        assert_eq!(
            module.square().unwrap().preprocess.resample,
            Resample::Bicubic
        );
        assert_eq!(module.square().unwrap().num_image_tokens(), 4);
        let image = ImageData {
            rgb_bytes: (0..3 * 12 * 6).map(|i| (i * 7 % 256) as u8).collect(),
            width: 12,
            height: 6,
            rows: None,
        };
        let told = std::cell::RefCell::new(Vec::new());
        let rows = module
            .encode_images(std::slice::from_ref(&image), &|done, total| {
                told.borrow_mut().push((done, total));
                true
            })
            .unwrap();
        assert_eq!(rows.dims(), &[4, 6]);
        assert_eq!(told.into_inner(), [(1, 3), (2, 3), (3, 3)], "every layer");
    }

    /// The encoder on a card, in f16 and a slice of the patches at a time, gives
    /// the processor's rows, and its rows come back on the processor in f32.
    ///
    /// ⚠ Gated, so no default build compiles it — run
    /// `cargo test --features candle-cuda --lib a_picture_read_on_a_card -- --nocapture`
    /// and look for the SKIPPED line before believing a pass.
    #[cfg(feature = "candle-cuda")]
    #[test]
    fn a_picture_read_on_a_card_is_the_picture_the_processor_reads() {
        let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
        let card = match Device::new_cuda(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("SKIPPED a picture read on a card: no CUDA device ({e})");
                return;
            }
        };
        let file = tiny_llava_mmproj(&[], true);
        let picture = ImageData {
            rgb_bytes: (0..3 * 12 * 6).map(|i| (i * 7 % 256) as u8).collect(),
            width: 12,
            height: 6,
            rows: None,
        };
        let read_on = |device: &Device| {
            load_from_mmproj_gguf(file.path(), device)
                .and_then(|reader| {
                    reader.encode_images(std::slice::from_ref(&picture), &|_, _| true)
                })
                .unwrap()
        };
        let (there, here) = (read_on(&card), read_on(&Device::Cpu));
        assert!(there.device().is_cpu() && there.dtype() == here.dtype());
        let most = |t: &Tensor| -> f32 { t.abs().unwrap().max_all().unwrap().to_scalar().unwrap() };
        let (apart, size) = (most(&(&there - &here).unwrap()), most(&here));
        assert!(apart < size * 0.01, "{apart} of {size}");
    }

    /// Pictures read one at a time and put together are the rows of all read at
    /// once, in their order.
    #[test]
    fn pictures_read_one_at_a_time_are_the_rows_of_all() {
        let file = tiny_llava_mmproj(&[], false);
        let module = load_from_mmproj_gguf(file.path(), &Device::Cpu).unwrap();
        let picture = |shade: u8| ImageData {
            rgb_bytes: (0..3 * 12 * 6).map(|i| (i as u8) ^ shade).collect(),
            width: 12,
            height: 6,
            rows: None,
        };
        let both = [picture(3), picture(200)];
        let payload_of = |pictures: &[ImageData]| {
            let rows = module.encode_images(pictures, &|_, _| true).unwrap();
            let (count, hidden, zstd) = rows_for_the_wire(&rows).unwrap();
            std::sync::Arc::new(wire_payload(count, hidden, &zstd))
        };
        let each = [payload_of(&both[..1]), payload_of(&both[1..])];
        let joined = decode_wire_embeddings(&joined_payloads(&each).unwrap()).unwrap();
        let at_once = decode_wire_embeddings(&payload_of(&both)).unwrap();
        assert_eq!(joined.dims(), [8, 6]);
        let apart: f32 = (joined - at_once)
            .and_then(|d| d.abs()?.max_all()?.to_scalar())
            .unwrap();
        assert!(apart < 1e-3, "{apart}");
        assert_eq!(joined_payloads(&each[..1]).unwrap(), *each[0]);
    }

    /// Two pictures of different shapes take different numbers of Gemma 4's rows:
    /// the payload says how many each, every reader still unpacks it, and the
    /// rows go where each one's marker is.
    #[test]
    fn pictures_of_different_sizes_keep_their_own_rows() {
        let payload_of = |rows: &[f32]| {
            let rows = Tensor::from_slice(rows, (rows.len(), 1), &Device::Cpu).unwrap();
            let (count, hidden, zstd) = rows_for_the_wire(&rows).unwrap();
            std::sync::Arc::new(wire_payload(count, hidden, &zstd))
        };
        let each = [payload_of(&[10., 11., 12.]), payload_of(&[20.])];
        let joined = joined_payloads(&each).unwrap();
        let rows = decode_wire_embeddings(&joined).unwrap();
        assert_eq!(rows.dims(), [4, 1]);
        let stated = RowsOfEach::stated(&joined).unwrap();
        assert_eq!(stated.between(2), Some(vec![3, 1]));
        assert_eq!(stated.between(1), None);

        let ids = [1i64, IMAGE_TOKEN_ID, 2, IMAGE_TOKEN_ID];
        assert_eq!(image_spans(&ids, &stated), [1..4, 5..6]);
        let merged = splice_image_rows(&ids, &rows, &stated, |run| {
            let vals: Vec<f32> = run.iter().map(|&i| i as f32).collect();
            Ok(Tensor::from_vec(vals, &[1, run.len(), 1], &Device::Cpu).unwrap())
        });
        let merged: Vec<f32> = merged.unwrap().flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(merged, [1., 10., 11., 12., 2., 20.]);

        // Alike, they are as every release before joined them.
        let alike = joined_payloads(&[each[1].clone(), each[1].clone()]).unwrap();
        assert_eq!(rows_named_at_the_end(&alike), None);
        assert_eq!(RowsOfEach::stated(&alike), Some(RowsOfEach::evenly(2)));
        // Numbers that do not come to the rows are nobody's.
        let mut wrong = each[0].to_vec();
        name_rows_at_the_end(&mut wrong, &[3, 1]);
        assert_eq!(RowsOfEach::stated(&wrong), Some(RowsOfEach::evenly(3)));
    }

    /// The keys llama.cpp reads, when a file sets them: `use_gelu` is the tanh
    /// GELU, a post-norm is applied, a single `feature_layer` is how many
    /// blocks run and several are refused.
    #[test]
    fn an_mmproj_s_activation_depth_and_post_norm_come_from_its_keys() {
        use candle_core::quantized::gguf_file::Value;
        let file = tiny_llava_mmproj(
            &[
                ("clip.use_gelu", Value::Bool(true)),
                (
                    "clip.vision.feature_layer",
                    Value::Array(vec![Value::I32(2)]),
                ),
            ],
            true,
        );
        let module = load_from_mmproj_gguf(file.path(), &Device::Cpu).unwrap();
        assert_eq!(module.square().unwrap().encoder.depth(), 2);
        assert_eq!(
            module.square().unwrap().encoder.config().vision_num_layers,
            2
        );
        assert!(module
            .square()
            .unwrap()
            .encoder
            .blocks
            .iter()
            .all(|b| b.activation == EncoderActivation::GeluTanh));
        assert!(module.square().unwrap().encoder.final_ln.is_some());

        let stacked = tiny_llava_mmproj(
            &[(
                "clip.vision.feature_layer",
                Value::Array(vec![Value::I32(1), Value::I32(3)]),
            )],
            false,
        );
        assert!(matches!(
            load_from_mmproj_gguf(stacked.path(), &Device::Cpu),
            Err(SwarmError::Validation(_))
        ));
        let both = tiny_llava_mmproj(
            &[
                ("clip.use_gelu", Value::Bool(true)),
                ("clip.use_silu", Value::Bool(true)),
            ],
            false,
        );
        assert!(matches!(
            load_from_mmproj_gguf(both.path(), &Device::Cpu),
            Err(SwarmError::Validation(_))
        ));
    }

    #[test]
    fn a_llava_encoder_runs_every_block_its_file_holds() {
        use DepthRule::{LlamaCpp, Llava};
        use SquareKind as K;
        assert_eq!(encoder_depth(K::Llava, 23, None, Llava).unwrap(), 23);
        assert_eq!(encoder_depth(K::Llava, 23, None, LlamaCpp).unwrap(), 22);
        assert_eq!(encoder_depth(K::Llava, 23, Some(&[]), Llava).unwrap(), 23);
        for rule in [Llava, LlamaCpp] {
            assert_eq!(encoder_depth(K::Llava, 24, Some(&[23]), rule).unwrap(), 23);
            assert!(encoder_depth(K::Llava, 23, Some(&[24]), rule).is_err());
            assert!(encoder_depth(K::Llava, 23, Some(&[-1]), rule).is_err());
            assert!(encoder_depth(K::Llava, 24, Some(&[3, 7]), rule).is_err());
            assert_eq!(encoder_depth(K::Gemma3, 27, None, rule).unwrap(), 27);
        }
    }

    /// CLIP's quick GELU, `x · sigmoid(1.702 x)` — not the erf form.
    #[test]
    fn quick_gelu_is_clips() {
        let x = Tensor::new(&[-2.0f32, -0.5, 0.0, 1.0, 3.0], &Device::Cpu).unwrap();
        let got: Vec<f32> = EncoderActivation::GeluQuick
            .apply(&x)
            .unwrap()
            .to_vec1()
            .unwrap();
        for (v, g) in [-2.0f32, -0.5, 0.0, 1.0, 3.0].iter().zip(&got) {
            let want = v / (1.0 + (-1.702 * v).exp());
            assert!((g - want).abs() < 1e-6, "{v}: {g} vs {want}");
        }
        // The erf GELU of 1 is 0.8413; quick GELU's is 0.8458.
        assert!((got[3] - 0.8458).abs() < 1e-3, "{}", got[3]);
        assert_eq!(
            EncoderActivation::from_keys(false, false).unwrap(),
            EncoderActivation::GeluQuick
        );
        assert_eq!(
            EncoderActivation::from_keys(false, true).unwrap(),
            EncoderActivation::Silu
        );
    }

    /// Gemma 3's pool: token t is the mean of one pool×pool square of the
    /// row-major patch grid, then RMS-normed and projected.
    #[test]
    fn gemma3_pools_squares_of_the_patch_grid() {
        let device = Device::Cpu;
        // A 4×4 grid of two-channel patches, so the RMS norm is not trivial:
        // patch p carries (p, 1).
        let vals: Vec<f32> = (0..16).flat_map(|p| [p as f32, 1.0]).collect();
        let features = Tensor::from_vec(vals, &[1, 16, 2], &device).unwrap();
        let proj = Gemma3Projection::new(
            Tensor::ones(&[2], DType::F32, &device).unwrap(),
            Tensor::eye(2, DType::F32, &device).unwrap(),
            2,
            1e-6,
        );
        let out = proj.forward(&features, 4).unwrap();
        assert_eq!(out.dims(), &[1, 4, 2]);
        assert_eq!(proj.tokens_per_image(4), 4);
        // Token 0 = mean of patches 0, 1, 4, 5 = 2.5; token 3 = mean of
        // 10, 11, 14, 15 = 12.5 — each against a second channel of 1.
        let got: Vec<Vec<f32>> = out.i(0).unwrap().to_vec2().unwrap();
        let rms = |a: f32| ((a * a + 1.0) / 2.0 + 1e-6).sqrt();
        for (t, mean) in [(0usize, 2.5f32), (1, 4.5), (2, 10.5), (3, 12.5)] {
            assert!(
                (got[t][0] - mean / rms(mean)).abs() < 1e-4,
                "token {t}: {:?}",
                got[t]
            );
            assert!(
                (got[t][1] - 1.0 / rms(mean)).abs() < 1e-4,
                "token {t}: {:?}",
                got[t]
            );
        }
    }

    /// The wire payload round-trips, and one that does not describe its rows
    /// is refused rather than dropped.
    #[test]
    fn a_vision_payload_round_trips_and_a_bad_one_is_refused() {
        let encode = |rows: u32, hidden: u32, vals: &[f32]| {
            let raw: Vec<u8> = vals
                .iter()
                .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
                .collect();
            let mut out = rows.to_le_bytes().to_vec();
            out.extend(hidden.to_le_bytes());
            out.extend(zstd::encode_all(std::io::Cursor::new(raw), 1).unwrap());
            out
        };
        let good = encode(2, 3, &[1., 2., 3., 4., 5., 6.]);
        assert_eq!(wire_rows(&good), Some(2));
        let t = decode_wire_embeddings(&good).unwrap();
        assert_eq!(
            t.to_vec2::<f32>().unwrap(),
            vec![vec![1., 2., 3.], vec![4., 5., 6.]]
        );

        assert!(decode_wire_embeddings(&encode(3, 3, &[1., 2., 3., 4., 5., 6.])).is_err());
        assert!(decode_wire_embeddings(&encode(1, 1, &[f32::NAN])).is_err());
        assert!(decode_wire_embeddings(&good[..6]).is_err());
        assert_eq!(wire_rows(&good[..3]), None);
    }
}
