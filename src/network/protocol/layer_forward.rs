use crate::error::SwarmError;
use crate::types::{LayerForward, ModelId, TensorFormat};

use super::{MAX_ACTIVATION_SIZE, TENSOR_TAG_FORWARD};

pub fn encode_layer_forward(forward: &LayerForward) -> Result<Vec<u8>, SwarmError> {
    let data_len = forward.activations.len();
    let model_id_bytes = forward.model_id.0.as_bytes();
    if model_id_bytes.len() > u16::MAX as usize {
        return Err(SwarmError::Network(format!(
            "Model ID too long: {} bytes (max {})",
            model_id_bytes.len(),
            u16::MAX
        )));
    }
    // Header: tag(1) + uuid(16) + seq(4) + index_pos(4) + fmt(1) + data_len(4) = 30
    // Trailer: marker(1) + layer_start(4) + layer_end(4) + model_id_len(2) + model_id(N)
    let trailer_len = 1 + 4 + 4 + 2 + model_id_bytes.len();
    let total = 1 + 29 + data_len + trailer_len;
    let mut buf = Vec::with_capacity(total);

    // Message type tag
    buf.push(TENSOR_TAG_FORWARD);
    // UUID (16 bytes)
    buf.extend_from_slice(forward.request_id.as_bytes());
    // sequence_num (4 bytes LE)
    buf.extend_from_slice(&forward.sequence_num.to_le_bytes());
    // index_pos (4 bytes LE)
    buf.extend_from_slice(&forward.index_pos.to_le_bytes());
    // format tag (1 byte)
    let fmt_tag: u8 = match forward.format {
        TensorFormat::FP16 => 0,
        TensorFormat::FP32 => 1,
        TensorFormat::INT8 => 2,
    };
    buf.push(fmt_tag);
    // data length (4 bytes LE) — guard against >4GiB payloads
    if data_len > u32::MAX as usize {
        return Err(SwarmError::Network(
            "Activation payload exceeds 4GiB wire format limit".into(),
        ));
    }
    buf.extend_from_slice(&(data_len as u32).to_le_bytes());
    // activation data
    buf.extend_from_slice(&forward.activations);

    // Required trailer: layer_range + model_id
    let (layer_start, layer_end) = forward.layer_range;
    buf.push(0x01); // marker byte
    buf.extend_from_slice(&layer_start.to_le_bytes());
    buf.extend_from_slice(&layer_end.to_le_bytes());
    // model_id: 2-byte length prefix + UTF-8 string
    buf.extend_from_slice(&(model_id_bytes.len() as u16).to_le_bytes());
    buf.extend_from_slice(model_id_bytes);

    // Optional: tp_meta trailer (marker 0x02 + tp_rank(1) + tp_size(1) + single_layer(4) + phase(1))
    if let Some(ref tp) = forward.tp_meta {
        buf.push(0x02);
        buf.push(tp.tp_rank);
        buf.push(tp.tp_size);
        buf.extend_from_slice(&tp.single_layer.to_le_bytes());
        let phase_byte: u8 = match tp.phase {
            crate::types::TpPhase::Full => 0,
            crate::types::TpPhase::AttnOnly => 1,
            crate::types::TpPhase::FfnOnly => 2,
            crate::types::TpPhase::EmbedOnly => 3,
        };
        buf.push(phase_byte);
        buf.push(if forward.pre_embedded { 1 } else { 0 });
    }

    // Optional: speculative trailer (marker 0x03 + flags(1) + num_drafts(2 LE) + drafts*4)
    //
    // Emitted when EITHER `draft_tokens` is non-empty OR `spec_logits_requested`
    // is set. Gating on `draft_tokens.is_empty()` alone silently dropped
    // `spec_logits_requested = true` from the wire for the DSD verify path
    // (`build_spec_verify_forward` deliberately leaves `draft_tokens` empty
    // because the IDs are already encoded in `activations`). Decoders ignore
    // unknown trailers, so emitting an empty-drafts trailer for older peers
    // is a no-op extension.
    if !forward.draft_tokens.is_empty() || forward.spec_logits_requested {
        if forward.draft_tokens.len() > u16::MAX as usize {
            return Err(SwarmError::Network(format!(
                "draft_tokens too long: {} > {}",
                forward.draft_tokens.len(),
                u16::MAX
            )));
        }
        buf.push(0x03);
        let flags = spec_trailer_flags(forward);
        buf.push(flags);
        buf.extend_from_slice(&(forward.draft_tokens.len() as u16).to_le_bytes());
        for t in &forward.draft_tokens {
            buf.extend_from_slice(&t.to_le_bytes());
        }
    }

    // Optional: KV truncation trailer (marker 0x04 + target_len(4 LE)). Used
    // by the speculative coordinator after partial acceptance to discard the
    // trailing γ-k stale draft entries written in the previous round.
    if let Some(target_len) = forward.truncate_kv_to {
        buf.push(0x04);
        buf.extend_from_slice(&target_len.to_le_bytes());
    }

    // Optional: chunk-meta trailer (marker 0x05 + chunk_idx(4 LE) +
    // total_chunks(4 LE)) — Tier 4K STREAM-chunked activation send.
    if let Some(cm) = forward.chunk_meta {
        buf.push(0x05);
        buf.extend_from_slice(&cm.chunk_idx.to_le_bytes());
        buf.extend_from_slice(&cm.total_chunks.to_le_bytes());
    }

    // Optional: next-hop trailer (0x06) and reply-to trailer (0x07) — direct
    // peer chaining. One writer for the plaintext frame, the encrypted frame
    // and the AAD, so the three cannot disagree about these bytes.
    append_chain_trailers(&mut buf, forward);
    append_generated_ids_trailer(&mut buf, forward);
    append_pre_embedded_trailer(&mut buf, forward);
    append_sampling_trailer(&mut buf, forward);
    append_coupling_trailer(&mut buf, forward);
    append_stream_trailer(&mut buf, forward);
    append_prompt_cache_trailer(&mut buf, forward);
    append_prompt_span_trailer(&mut buf, forward);
    append_image_spans_trailer(&mut buf, forward);
    append_draft_tree_trailer(&mut buf, forward);
    append_draft_tree_flow_trailer(&mut buf, forward);
    append_stream_lookahead_trailer(&mut buf, forward);
    append_stream_branch_trailer(&mut buf, forward);
    block_rows_wanted_fit(forward)?;
    append_block_rows_wanted_trailer(&mut buf, forward);
    append_flow_walk_trailer(&mut buf, forward);
    append_sampling_extras_trailer(&mut buf, forward);
    append_fresh_slice_trailer(&mut buf, forward);
    append_prompt_opening_trailer(&mut buf, forward);

    Ok(buf)
}

/// `0x03` flags bit 0: return one logit vector per verified position.
pub(crate) const SPEC_FLAG_LOGITS: u8 = 0x01;
/// `0x03` flags bit 1: walk the drafts at the sampler and return token ids
/// (`features::SPEC_WALK_AT_TAIL`). An older peer reads only bit 0.
pub(crate) const SPEC_FLAG_WALK_AT_TAIL: u8 = 0x02;
/// `0x03` flags bit 2: the requester takes rows answered "not drawn"
/// (`LayerForward::rows_may_skip`, #510). Written only to a peer advertising
/// `features::FLOW_LIVE_ROWS`: an older one rebuilds the AAD from the bits it
/// reads and would fail the seal.
pub(crate) const SPEC_FLAG_ROWS_MAY_SKIP: u8 = 0x04;

/// The `0x03` trailer's flags byte — the ONE writer, for the plaintext frame,
/// the encrypted frame and the AAD alike. A receiver rebuilds the AAD from the
/// flags it parsed, so a bit written in one place and not another fails the
/// seal as if the key were wrong.
pub(crate) fn spec_trailer_flags(forward: &LayerForward) -> u8 {
    let mut flags = 0;
    if forward.spec_logits_requested {
        flags |= SPEC_FLAG_LOGITS;
    }
    if forward.spec_walk_at_tail {
        flags |= SPEC_FLAG_WALK_AT_TAIL;
    }
    if forward.rows_may_skip {
        flags |= SPEC_FLAG_ROWS_MAY_SKIP;
    }
    flags
}

/// Write the sampling trailer: `0x0A | temperature f32 | top_p f32 | top_k u32 |
/// frequency_penalty f32 | presence_penalty f32 | flags u8 | top_logprobs u8`,
/// every number little-endian — 23 bytes.
///
/// **What it fixes.** `LayerForward.sampling` was in-process only, so a REMOTE
/// segment that samples used the worker's defaults — temperature 0.7, top-p
/// 0.9, top-k 40, no penalties — whatever the caller asked. Measured
/// 2026-09-25 on a two-node split of llama-3.2-3b: three greedy requests came
/// back as three different replies, choosing tokens llama.cpp ranks 3rd by up
/// to 2 logits (`docs/FUTURE_WORK.md` #106). It also left the `0x08` trailer's
/// penalties inert: the history arrived, the penalty VALUES did not.
///
/// Emitted whenever the forward carries `sampling`, which the coordinator sets
/// only for a peer advertising `features::FORWARD_SAMPLING` — an older peer
/// rebuilds the seal's AAD from the trailers it parsed, so an unknown one would
/// fail every encrypted forward. `stop` and `max_tokens` are the coordinator's
/// to apply and are not sent. Flags: bit 0 = `logprobs`.
pub(crate) fn append_sampling_trailer(buf: &mut Vec<u8>, forward: &LayerForward) {
    let Some(s) = forward.sampling.as_ref() else {
        return;
    };
    buf.push(0x0A);
    buf.extend_from_slice(&s.temperature.to_le_bytes());
    buf.extend_from_slice(&s.top_p.to_le_bytes());
    buf.extend_from_slice(&s.top_k.to_le_bytes());
    buf.extend_from_slice(&s.frequency_penalty.to_le_bytes());
    buf.extend_from_slice(&s.presence_penalty.to_le_bytes());
    buf.push(u8::from(s.logprobs));
    buf.push(s.top_logprobs.min(u8::MAX as u32) as u8);
}

/// Length of the sampling trailer, marker included.
const SAMPLING_TRAILER_LEN: usize = 23;

/// Read the sampling trailer (`0x0A`) at `cursor`, if present — RAW.
///
/// These numbers come from a peer, so every decoder must run them through
/// `crate::api::clamp_peer_sampling` (gotcha #96) — but only AFTER it has
/// rebuilt the seal's AAD from them: clamping first would make any value
/// outside the clamp's range rebuild different bytes and fail the seal, which
/// reads as a key problem rather than a bad number. The two decoders in
/// `protocol` are the only callers. Absent means the sender predates it or had
/// no request context, and the worker keeps its defaults.
pub(crate) fn read_sampling_trailer(
    data: &[u8],
    cursor: &mut usize,
) -> Option<crate::types::SamplingParams> {
    if data.len() < *cursor + SAMPLING_TRAILER_LEN || data[*cursor] != 0x0A {
        return None;
    }
    let at = *cursor + 1;
    let f32_at = |o: usize| f32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]);
    let u32_at = |o: usize| u32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]);
    let params = crate::types::SamplingParams {
        temperature: f32_at(at),
        top_p: f32_at(at + 4),
        top_k: u32_at(at + 8),
        frequency_penalty: f32_at(at + 12),
        presence_penalty: f32_at(at + 16),
        logprobs: data[at + 20] & 0x01 != 0,
        top_logprobs: u32::from(data[at + 21]),
        ..Default::default()
    };
    *cursor += SAMPLING_TRAILER_LEN;
    Some(params)
}

/// Write the coupling trailer: `0x0B | seed u64 LE` — 9 bytes, the request's
/// shared noise seed (`LayerForward::coupling_seed`, `inference::coupled_noise`).
/// Written after the sampling trailer, by the ONE function the plaintext frame,
/// the encrypted frame and the AAD all call. Emitted only when the forward
/// carries a seed, which the coordinator sets only for a peer advertising
/// `features::COUPLED_SAMPLING`.
pub(crate) fn append_coupling_trailer(buf: &mut Vec<u8>, forward: &LayerForward) {
    let Some(seed) = forward.coupling_seed else {
        return;
    };
    buf.push(0x0B);
    buf.extend_from_slice(&seed.to_le_bytes());
}

/// Length of the coupling trailer, marker included.
const COUPLING_TRAILER_LEN: usize = 9;

/// Read the coupling trailer (`0x0B`) at `cursor`, if present. A seed needs no
/// clamping — every value is a valid seed.
pub(crate) fn read_coupling_trailer(data: &[u8], cursor: &mut usize) -> Option<u64> {
    if data.len() < *cursor + COUPLING_TRAILER_LEN || data[*cursor] != 0x0B {
        return None;
    }
    let mut seed = [0u8; 8];
    seed.copy_from_slice(&data[*cursor + 1..*cursor + COUPLING_TRAILER_LEN]);
    *cursor += COUPLING_TRAILER_LEN;
    Some(u64::from_le_bytes(seed))
}

/// Write the stream trailer: `0x0C | seq u32 LE` — 5 bytes, the forward's
/// place in its request's stream of verifies (`LayerForward::stream_seq`).
/// Written after the coupling trailer, by the ONE function the plaintext
/// frame, the encrypted frame and the AAD all call: the number decides the
/// order the receiver runs forwards in, so a relay must not be able to change
/// it. Emitted only when the forward carries one, which the coordinator sets
/// only for a peer advertising `features::STREAMED_VERIFY`.
pub(crate) fn append_stream_trailer(buf: &mut Vec<u8>, forward: &LayerForward) {
    let Some(seq) = forward.stream_seq else {
        return;
    };
    buf.push(0x0C);
    buf.extend_from_slice(&seq.to_le_bytes());
}

/// Length of the stream trailer, marker included.
const STREAM_TRAILER_LEN: usize = 5;

/// Read the stream trailer (`0x0C`) at `cursor`, if present.
pub(crate) fn read_stream_trailer(data: &[u8], cursor: &mut usize) -> Option<u32> {
    if data.len() < *cursor + STREAM_TRAILER_LEN || data[*cursor] != 0x0C {
        return None;
    }
    let at = *cursor + 1;
    let seq = u32::from_le_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]]);
    *cursor += STREAM_TRAILER_LEN;
    Some(seq)
}

/// Write the prompt-cache trailer: `0x0D | block_tokens u32 | resume_at u32 |
/// n u32 | n × key(32)` — what a split's prompt pass tells a segment about
/// keeping the prompt between turns (`LayerForward::prompt_cache`, FUTURE_WORK
/// #10). After the stream trailer, by the ONE function the plaintext frame, the
/// encrypted frame and the AAD all call: `resume_at` decides which positions the
/// receiver restores instead of computing, so a relay must not change it.
/// Emitted only when the forward carries one, which a coordinator sets only for
/// a peer advertising `features::SPLIT_PROMPT_CACHE`.
pub(crate) fn append_prompt_cache_trailer(buf: &mut Vec<u8>, forward: &LayerForward) {
    let Some(hint) = &forward.prompt_cache else {
        return;
    };
    buf.push(0x0D);
    buf.extend_from_slice(&hint.block_tokens.to_le_bytes());
    buf.extend_from_slice(&hint.resume_at.to_le_bytes());
    buf.extend_from_slice(&(hint.keys.len() as u32).to_le_bytes());
    for key in &hint.keys {
        buf.extend_from_slice(key);
    }
}

/// Read the prompt-cache trailer (`0x0D`) at `cursor`, if present. A frame
/// claiming more keys than [`crate::types::PromptCacheHint::MAX_KEYS`], or more than it
/// holds, carries none: the receiver then computes the whole prompt.
pub(crate) fn read_prompt_cache_trailer(
    data: &[u8],
    cursor: &mut usize,
) -> Option<crate::types::PromptCacheHint> {
    const HEAD: usize = 13;
    if data.len() < *cursor + HEAD || data[*cursor] != 0x0D {
        return None;
    }
    let word = |at: usize| u32::from_le_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]]);
    let block_tokens = word(*cursor + 1);
    let resume_at = word(*cursor + 5);
    let n = word(*cursor + 9) as usize;
    let end = (*cursor + HEAD).checked_add(n.checked_mul(32)?)?;
    if n > crate::types::PromptCacheHint::MAX_KEYS || data.len() < end {
        return None;
    }
    let keys = data[*cursor + HEAD..end].as_chunks::<32>().0.to_vec();
    *cursor = end;
    Some(crate::types::PromptCacheHint {
        block_tokens,
        keys,
        resume_at,
        // Set by the `0x18` trailer after it, where one was sent (#639).
        opening_blocks: 0,
    })
}

/// Write the prompt-span trailer: `0x0E | start u32 | end u32` — 9 bytes, the
/// prompt pass this forward is a piece of (`LayerForward::prompt_span`,
/// FUTURE_WORK #171). After the prompt-cache trailer, by the ONE function the
/// plaintext frame, the encrypted frame and the AAD all call: the span decides
/// whether the receiver starts a pass (clears its cache) or continues one, so a
/// relay must not change it. Emitted only when the forward carries one, which a
/// coordinator sets only for a peer advertising `features::PROMPT_CHUNKS`.
pub(crate) fn append_prompt_span_trailer(buf: &mut Vec<u8>, forward: &LayerForward) {
    let Some(span) = forward.prompt_span else {
        return;
    };
    buf.push(0x0E);
    buf.extend_from_slice(&span.start.to_le_bytes());
    buf.extend_from_slice(&span.end.to_le_bytes());
}

/// Length of the prompt-span trailer, marker included.
const PROMPT_SPAN_TRAILER_LEN: usize = 9;

/// Read the prompt-span trailer (`0x0E`) at `cursor`, if present.
pub(crate) fn read_prompt_span_trailer(
    data: &[u8],
    cursor: &mut usize,
) -> Option<crate::types::PromptSpan> {
    if data.len() < *cursor + PROMPT_SPAN_TRAILER_LEN || data[*cursor] != 0x0E {
        return None;
    }
    let word = |at: usize| u32::from_le_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]]);
    let span = crate::types::PromptSpan {
        start: word(*cursor + 1),
        end: word(*cursor + 5),
    };
    *cursor += PROMPT_SPAN_TRAILER_LEN;
    Some(span)
}

/// Write the image-spans trailer: `0x0F | n u16 | n × (start u32, end u32)` —
/// the prompt pass's pictures whose rows attend both ways
/// (`LayerForward::image_spans`, #115 (2b)). Last in the chain, by the ONE
/// function the plaintext frame, the encrypted frame and the AAD all call: the
/// spans decide which keys a picture's rows see, so a relay must not change
/// them. Emitted only when the forward carries some, which a coordinator sets
/// only for a peer advertising `features::IMAGES_AT_MARKERS`.
pub(crate) fn append_image_spans_trailer(buf: &mut Vec<u8>, forward: &LayerForward) {
    if forward.image_spans.is_empty() {
        return;
    }
    let n = forward
        .image_spans
        .len()
        .min(crate::inference::vision::MAX_IMAGE_SPANS);
    buf.push(0x0F);
    buf.extend_from_slice(&(n as u16).to_le_bytes());
    for span in &forward.image_spans[..n] {
        buf.extend_from_slice(&span.start.to_le_bytes());
        buf.extend_from_slice(&span.end.to_le_bytes());
    }
}

/// Read the image-spans trailer (`0x0F`) at `cursor`: empty when absent, or
/// when it names more spans than `vision::MAX_IMAGE_SPANS` or more than the
/// frame holds — never a read past the frame.
pub(crate) fn read_image_spans_trailer(
    data: &[u8],
    cursor: &mut usize,
) -> Vec<crate::types::PromptSpan> {
    if data.len() < *cursor + 3 || data[*cursor] != 0x0F {
        return Vec::new();
    }
    let n = u16::from_le_bytes([data[*cursor + 1], data[*cursor + 2]]) as usize;
    let body = *cursor + 3;
    if n > crate::inference::vision::MAX_IMAGE_SPANS || data.len() < body + 8 * n {
        return Vec::new();
    }
    let word = |at: usize| u32::from_le_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]]);
    let spans = (0..n)
        .map(|i| crate::types::PromptSpan {
            start: word(body + 8 * i),
            end: word(body + 8 * i + 4),
        })
        .collect();
    *cursor = body + 8 * n;
    spans
}

/// Write the draft-tree trailer: `0x10 | n u16 | n × parent u16` — the shape
/// of a tree of guesses (`LayerForward::draft_parents`, #134). Last in the
/// chain, by the ONE function the plaintext frame, the encrypted frame and the
/// AAD all call: the shape decides which rows a guess reads, so a relay must
/// not change it. Emitted only when the forward carries one, which a
/// coordinator sets only for a peer advertising `features::DRAFT_TREES`.
pub(crate) fn append_draft_tree_trailer(buf: &mut Vec<u8>, forward: &LayerForward) {
    if forward.draft_parents.is_empty() {
        return;
    }
    // Never past what a receiver reads: a longer shape would be refused there
    // anyway, and a u16 count cannot hold more.
    let n = forward
        .draft_parents
        .len()
        .min(crate::inference::draft_tree::MAX_TREE_ROWS);
    buf.push(0x10);
    buf.extend_from_slice(&(n as u16).to_le_bytes());
    for parent in &forward.draft_parents[..n] {
        buf.extend_from_slice(&parent.to_le_bytes());
    }
}

/// Read the draft-tree trailer (`0x10`) at `cursor`: empty when absent.
/// A trailer that names more rows than `draft_tree::MAX_TREE_ROWS` or more than
/// the frame holds is REFUSED, never read as absent: a tree read as a chain
/// would attend every row to its siblings and answer plausibly and wrongly.
pub(crate) fn read_draft_tree_trailer(
    data: &[u8],
    cursor: &mut usize,
) -> Result<Vec<u16>, SwarmError> {
    if data.len() <= *cursor || data[*cursor] != 0x10 {
        return Ok(Vec::new());
    }
    if data.len() < *cursor + 3 {
        return Err(SwarmError::Network("draft-tree trailer truncated".into()));
    }
    let n = u16::from_le_bytes([data[*cursor + 1], data[*cursor + 2]]) as usize;
    let body = *cursor + 3;
    if n == 0 || n > crate::inference::draft_tree::MAX_TREE_ROWS || data.len() < body + 2 * n {
        return Err(SwarmError::Network(format!(
            "draft-tree trailer of {n} rows refused"
        )));
    }
    let parents = (0..n)
        .map(|i| u16::from_le_bytes([data[body + 2 * i], data[body + 2 * i + 1]]))
        .collect();
    *cursor = body + 2 * n;
    Ok(parents)
}

/// Length of the tree-flow trailer, marker included.
const DRAFT_TREE_FLOW_TRAILER_LEN: usize = 5;

/// Write the tree-flow trailer: `0x11 | from u32 LE` — where a tree that
/// flows starts (`LayerForward::draft_tree_from`, #134 (b)). Right after the
/// `0x10` trailer, by the ONE function the plaintext frame, the encrypted frame
/// and the AAD all call: the start decides which cached rows each row reads
/// and which position its draw fills. Emitted only beside a tree, which a
/// requester streams only to peers advertising `features::DRAFT_TREE_FLOW`.
pub(crate) fn append_draft_tree_flow_trailer(buf: &mut Vec<u8>, forward: &LayerForward) {
    let Some(from) = forward.draft_tree_from else {
        return;
    };
    if forward.draft_parents.is_empty() {
        return;
    }
    buf.push(0x11);
    buf.extend_from_slice(&from.to_le_bytes());
}

/// Read the tree-flow trailer (`0x11`) at `cursor`, after the tree's own.
/// REFUSED — never read as absent — when truncated or with no tree beside it:
/// the rows of a tree that flows read as a tree of their own would attend the
/// wrong cached rows and answer plausibly and wrongly.
pub(crate) fn read_draft_tree_flow_trailer(
    data: &[u8],
    cursor: &mut usize,
    has_tree: bool,
) -> Result<Option<u32>, SwarmError> {
    if data.len() <= *cursor || data[*cursor] != 0x11 {
        return Ok(None);
    }
    if data.len() < *cursor + DRAFT_TREE_FLOW_TRAILER_LEN {
        return Err(SwarmError::Network("tree-flow trailer truncated".into()));
    }
    if !has_tree {
        return Err(SwarmError::Network(
            "tree-flow trailer with no tree beside it refused".into(),
        ));
    }
    let at = *cursor + 1;
    let from = u32::from_le_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]]);
    *cursor += DRAFT_TREE_FLOW_TRAILER_LEN;
    Ok(Some(from))
}

/// Length of the look-ahead trailer, marker included.
const STREAM_LOOKAHEAD_TRAILER_LEN: usize = 5;

/// Write the look-ahead trailer: `0x12 | token u32 LE` — the guess a streamed
/// check's coordinator built its next chunk on (`LayerForward::stream_lookahead`,
/// #382). Last, after `0x11`, by the ONE function the plaintext frame, the
/// encrypted frame and the AAD all call. Set only on a check sent to a tail
/// advertising `features::STREAM_LOOKAHEAD` (`dsd_stream::lookahead_to_send`).
pub(crate) fn append_stream_lookahead_trailer(buf: &mut Vec<u8>, forward: &LayerForward) {
    let Some(token) = forward.stream_lookahead else {
        return;
    };
    buf.push(0x12);
    buf.extend_from_slice(&token.to_le_bytes());
}

/// Read the look-ahead trailer (`0x12`) at `cursor`. REFUSED when truncated —
/// a frame cut inside a trailer is not a frame without it.
pub(crate) fn read_stream_lookahead_trailer(
    data: &[u8],
    cursor: &mut usize,
) -> Result<Option<u32>, SwarmError> {
    if data.len() <= *cursor || data[*cursor] != 0x12 {
        return Ok(None);
    }
    if data.len() < *cursor + STREAM_LOOKAHEAD_TRAILER_LEN {
        return Err(SwarmError::Network("look-ahead trailer truncated".into()));
    }
    let at = *cursor + 1;
    let token = u32::from_le_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]]);
    *cursor += STREAM_LOOKAHEAD_TRAILER_LEN;
    Ok(Some(token))
}

/// Length of a spare's branch trailer, marker and kind included.
const STREAM_SPARE_TRAILER_LEN: usize = 14;
/// Length of an after-spare branch trailer, marker and kind included.
const STREAM_AFTER_SPARE_TRAILER_LEN: usize = 6;

/// Write the branch trailer: `0x13 | 0 | of u32 | kept u32 | token u32` for a
/// spare restart, `0x13 | 1 | spare u32` for a check built on one, all LE
/// (`LayerForward::stream_branch`, #381). Last, after `0x12`, by the ONE
/// function the plaintext frame, the encrypted frame and the AAD all call.
/// Set only on a check sent to a tail advertising `features::STREAM_SPARES`.
pub(crate) fn append_stream_branch_trailer(buf: &mut Vec<u8>, forward: &LayerForward) {
    let Some(branch) = forward.stream_branch else {
        return;
    };
    buf.push(0x13);
    match branch {
        crate::types::StreamBranch::Spare { of, kept, token } => {
            buf.push(0);
            buf.extend_from_slice(&of.to_le_bytes());
            buf.extend_from_slice(&kept.to_le_bytes());
            buf.extend_from_slice(&token.to_le_bytes());
        }
        crate::types::StreamBranch::AfterSpare { spare } => {
            buf.push(1);
            buf.extend_from_slice(&spare.to_le_bytes());
        }
    }
}

/// Read the branch trailer (`0x13`) at `cursor`. REFUSED when truncated or of
/// a kind this build does not know — a frame cut inside a trailer is not a
/// frame without it, and a branch read as something else would run a check
/// on rows it was not built on.
pub(crate) fn read_stream_branch_trailer(
    data: &[u8],
    cursor: &mut usize,
) -> Result<Option<crate::types::StreamBranch>, SwarmError> {
    if data.len() <= *cursor || data[*cursor] != 0x13 {
        return Ok(None);
    }
    let u32_at =
        |at: usize| u32::from_le_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]]);
    let (branch, len) = match data.get(*cursor + 1) {
        Some(0) if data.len() >= *cursor + STREAM_SPARE_TRAILER_LEN => (
            crate::types::StreamBranch::Spare {
                of: u32_at(*cursor + 2),
                kept: u32_at(*cursor + 6),
                token: u32_at(*cursor + 10),
            },
            STREAM_SPARE_TRAILER_LEN,
        ),
        Some(1) if data.len() >= *cursor + STREAM_AFTER_SPARE_TRAILER_LEN => (
            crate::types::StreamBranch::AfterSpare {
                spare: u32_at(*cursor + 2),
            },
            STREAM_AFTER_SPARE_TRAILER_LEN,
        ),
        Some(0 | 1) | None => {
            return Err(SwarmError::Network("branch trailer truncated".into()));
        }
        Some(kind) => {
            return Err(SwarmError::Network(format!(
                "branch trailer of unknown kind {kind} refused"
            )));
        }
    };
    *cursor += len;
    Ok(Some(branch))
}

/// Most layers a block drafter's ask names (`0x14`) or its rows carry
/// (`0x0B`) — a drafter reads a handful.
pub(crate) const MOST_BLOCK_ROW_LAYERS: usize = 64;

/// Whether a forward's ask for a block drafter's rows fits its trailer
/// (`0x14`): 1..=[`MOST_BLOCK_ROW_LAYERS`] layers. Both encoders refuse a
/// forward whose ask does not, so the writer never has to cut one short.
pub(crate) fn block_rows_wanted_fit(forward: &LayerForward) -> Result<(), SwarmError> {
    match forward.block_rows_wanted.as_ref() {
        Some(w) if w.layers.is_empty() || w.layers.len() > MOST_BLOCK_ROW_LAYERS => Err(
            SwarmError::Network("block-rows ask does not fit its trailer".into()),
        ),
        _ => Ok(()),
    }
}

/// Write the block-rows trailer: `0x14 | k u8 | k × layer u32 | most_rows
/// u32`, all LE (`LayerForward::block_rows_wanted`, #428 stage 3). Last,
/// after `0x13`, by the ONE function the plaintext frame, the encrypted frame
/// and the AAD all call. Set only on a forward to a peer advertising
/// `features::SENDS_BLOCK_ROWS`; the encoders check it with
/// [`block_rows_wanted_fit`] first.
pub(crate) fn append_block_rows_wanted_trailer(buf: &mut Vec<u8>, forward: &LayerForward) {
    let Some(wanted) = forward.block_rows_wanted.as_ref() else {
        return;
    };
    let layers = &wanted.layers[..wanted.layers.len().min(MOST_BLOCK_ROW_LAYERS)];
    buf.push(0x14);
    buf.push(layers.len() as u8);
    for layer in layers {
        buf.extend_from_slice(&layer.to_le_bytes());
    }
    buf.extend_from_slice(&wanted.most_rows.to_le_bytes());
}

/// Read the block-rows trailer (`0x14`) at `cursor`. REFUSED when truncated
/// or naming no layers or more than its bound.
pub(crate) fn read_block_rows_wanted_trailer(
    data: &[u8],
    cursor: &mut usize,
) -> Result<Option<crate::types::BlockRowsWanted>, SwarmError> {
    if data.len() <= *cursor || data[*cursor] != 0x14 {
        return Ok(None);
    }
    let truncated = || SwarmError::Network("block-rows trailer truncated".into());
    let k = *data.get(*cursor + 1).ok_or_else(truncated)? as usize;
    if k == 0 || k > MOST_BLOCK_ROW_LAYERS {
        return Err(SwarmError::Network(format!(
            "block-rows ask of {k} layers refused"
        )));
    }
    let body = data
        .get(*cursor + 2..*cursor + 2 + 4 * k + 4)
        .ok_or_else(truncated)?;
    let mut words = body
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b));
    let layers: Vec<u32> = words.by_ref().take(k).collect();
    let most_rows = words.next().ok_or_else(truncated)?;
    *cursor += 2 + 4 * k + 4;
    Ok(Some(crate::types::BlockRowsWanted { layers, most_rows }))
}

/// Length of the walk trailer, marker included.
const FLOW_WALK_TRAILER_LEN: usize = 3;

/// Write the walk trailer: `0x15 | row u16 LE` — the row of a tree that flows
/// the coordinator's walk stood on when the forward was sent
/// (`LayerForward::flow_walk`, `docs/plans/recurrent_flow.md`). Last, after
/// `0x14`, by the ONE function the plaintext frame, the encrypted frame and the
/// AAD all call; written only beside the tree-flow trailer (`0x11`), as its
/// reader requires. Set only on a forward to a peer advertising
/// `features::RECURRENT_FLOW`.
pub(crate) fn append_flow_walk_trailer(buf: &mut Vec<u8>, forward: &LayerForward) {
    let Some(walk) = forward.flow_walk else {
        return;
    };
    if forward.draft_tree_from.is_none() || forward.draft_parents.is_empty() {
        return;
    }
    buf.push(0x15);
    buf.extend_from_slice(&walk.to_le_bytes());
}

/// Read the walk trailer (`0x15`) at `cursor`. REFUSED — never read as absent —
/// when truncated or with no tree that flows beside it (`flows`): a walk's row
/// names a row of that tree and nothing else, and a recurrent segment read
/// without it would keep the wrong checkpoint.
pub(crate) fn read_flow_walk_trailer(
    data: &[u8],
    cursor: &mut usize,
    flows: bool,
) -> Result<Option<u16>, SwarmError> {
    if data.len() <= *cursor || data[*cursor] != 0x15 {
        return Ok(None);
    }
    if data.len() < *cursor + FLOW_WALK_TRAILER_LEN {
        return Err(SwarmError::Network("walk trailer truncated".into()));
    }
    if !flows {
        return Err(SwarmError::Network(
            "walk trailer with no tree that flows beside it refused".into(),
        ));
    }
    let walk = u16::from_le_bytes([data[*cursor + 1], data[*cursor + 2]]);
    *cursor += FLOW_WALK_TRAILER_LEN;
    Ok(Some(walk))
}

/// Write the sampling-extras trailer: `0x16 | min_p f32 | repetition_penalty
/// f32 | has_seed u8 | seed u64`, little-endian — 18 bytes. The caller's
/// `min_p`, `repetition_penalty` and `seed` (`SamplingParams::carries_extras`),
/// which the `0x0A` trailer's fixed 23 bytes have no room for: without them a
/// split's remote tail drew as if none were asked (field report 2026-12-11).
///
/// Last, after `0x15`, by the ONE function the plaintext frame, the encrypted
/// frame and the AAD all call; written only beside the sampling trailer and
/// only where the extras are not neutral. Gated at the SENDER on
/// `features::SAMPLING_EXTRAS` in ONE place, `pipeline_stream::encode_forward_for_wire`,
/// which every forward to a peer is encoded through: a peer without the bit is
/// sent the forward with the extras neutral, so this writes nothing for it.
pub(crate) fn append_sampling_extras_trailer(buf: &mut Vec<u8>, forward: &LayerForward) {
    let Some(s) = forward.sampling.as_ref().filter(|s| s.carries_extras()) else {
        return;
    };
    buf.push(0x16);
    buf.extend_from_slice(&s.min_p.to_le_bytes());
    buf.extend_from_slice(&s.repetition_penalty.to_le_bytes());
    buf.push(u8::from(s.seed.is_some()));
    buf.extend_from_slice(&s.seed.unwrap_or(0).to_le_bytes());
}

/// Length of the sampling-extras trailer, marker included.
const SAMPLING_EXTRAS_TRAILER_LEN: usize = 18;

/// Read the sampling-extras trailer (`0x16`) at `cursor` onto `sampling` —
/// RAW, like the `0x0A` trailer it extends (`read_sampling_trailer`): the AAD
/// is rebuilt from these bytes before `crate::api::clamp_peer_sampling` runs.
/// REFUSED when truncated, or with no sampling trailer beside it to extend.
pub(crate) fn read_sampling_extras_trailer(
    data: &[u8],
    cursor: &mut usize,
    sampling: Option<&mut crate::types::SamplingParams>,
) -> Result<(), SwarmError> {
    if data.len() <= *cursor || data[*cursor] != 0x16 {
        return Ok(());
    }
    if data.len() < *cursor + SAMPLING_EXTRAS_TRAILER_LEN {
        return Err(SwarmError::Network(
            "sampling-extras trailer truncated".into(),
        ));
    }
    let Some(sampling) = sampling else {
        return Err(SwarmError::Network(
            "sampling-extras trailer with no sampling trailer beside it refused".into(),
        ));
    };
    let at = *cursor + 1;
    let f32_at = |o: usize| f32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]);
    sampling.min_p = f32_at(at);
    sampling.repetition_penalty = f32_at(at + 4);
    let mut seed = [0u8; 8];
    seed.copy_from_slice(&data[at + 9..at + 17]);
    sampling.seed = (data[at + 8] != 0).then(|| u64::from_le_bytes(seed));
    *cursor += SAMPLING_EXTRAS_TRAILER_LEN;
    Ok(())
}

/// Write the fresh-slice trailer: `0x17`, one byte and nothing after it — the
/// coordinator asks this segment to serve its range from a load of exactly
/// that range, not as a view of a wider copy (`LayerForward::fresh_slice`,
/// FUTURE_WORK #574). Last, after `0x16`, by the ONE function the plaintext
/// frame, the encrypted frame and the AAD all call; written only where the ask
/// is made. Gated at the SENDER on `features::FRESH_SLICE` in ONE place,
/// `pipeline_stream::encode_forward_for_wire`, which strips the ask for a peer
/// without the bit, so this writes nothing for it.
pub(crate) fn append_fresh_slice_trailer(buf: &mut Vec<u8>, forward: &LayerForward) {
    if forward.fresh_slice {
        buf.push(0x17);
    }
}

/// Read the fresh-slice trailer (`0x17`) at `cursor`: whether the coordinator
/// asked for the range loaded on its own. Absent reads as no ask.
pub(crate) fn read_fresh_slice_trailer(data: &[u8], cursor: &mut usize) -> bool {
    if data.get(*cursor) != Some(&0x17) {
        return false;
    }
    *cursor += 1;
    true
}

/// Write the opening trailer: `0x18 | opening_blocks u32 LE` — 5 bytes, the
/// blocks of a first conversation's opening a segment saves at besides the
/// prompt's end (`PromptCacheHint::opening_blocks`, FUTURE_WORK #639). Last,
/// after `0x17`, by the ONE function the plaintext frame, the encrypted frame
/// and the AAD all call; written only beside the prompt-cache trailer and only
/// for an opening. Gated at the SENDER on `features::SPLIT_OPENING_SAVE` in
/// ONE place, `pipeline_stream::encode_forward_for_wire`, which every forward
/// to a peer is encoded through: a peer without the bit is sent the hint with
/// no opening, so this writes nothing for it.
pub(crate) fn append_prompt_opening_trailer(buf: &mut Vec<u8>, forward: &LayerForward) {
    let Some(blocks) = forward
        .prompt_cache
        .as_ref()
        .map(|h| h.opening_blocks)
        .filter(|&b| b > 0)
    else {
        return;
    };
    buf.push(0x18);
    buf.extend_from_slice(&blocks.to_le_bytes());
}

/// Length of the opening trailer, marker included.
const PROMPT_OPENING_TRAILER_LEN: usize = 5;

/// Read the opening trailer (`0x18`) at `cursor` onto the prompt-cache hint it
/// extends. REFUSED — never read as absent — when truncated, or with no hint
/// beside it: an opening names blocks of that hint's chain and nothing else.
/// Its value is the sender's: the worker saves there only where the pass
/// reaches it, short of the prompt's end save (`model_worker::opening_save_at`).
pub(crate) fn read_prompt_opening_trailer(
    data: &[u8],
    cursor: &mut usize,
    prompt_cache: Option<&mut crate::types::PromptCacheHint>,
) -> Result<(), SwarmError> {
    if data.len() <= *cursor || data[*cursor] != 0x18 {
        return Ok(());
    }
    if data.len() < *cursor + PROMPT_OPENING_TRAILER_LEN {
        return Err(SwarmError::Network("opening trailer truncated".into()));
    }
    let Some(hint) = prompt_cache else {
        return Err(SwarmError::Network(
            "opening trailer with no prompt-cache trailer beside it refused".into(),
        ));
    };
    let at = *cursor + 1;
    hint.opening_blocks = u32::from_le_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]]);
    *cursor += PROMPT_OPENING_TRAILER_LEN;
    Ok(())
}

/// Write the decoded-so-far trailer: `0x08 | n(2 LE) | n × id(4 LE)`.
///
/// **The field this carries never reached the wire at all until 2026-09-21.**
/// Both binary encoders built a `LayerForward` without it and both decoders set
/// it empty, so a request with `frequency_penalty` or `presence_penalty` whose
/// SAMPLING segment was remote had its penalties silently dropped:
/// `sampling::apply_repetition_penalties` returns immediately on an empty list.
/// The caller asked for less repetition, got none, and nothing reported it.
///
/// ⚠ **This trailer alone did not fix that.** The penalty VALUES live in
/// `LayerForward.sampling`, which did not reach the wire either — so a remote
/// sampler got the history and applied a penalty of zero to it — until the
/// sampling trailer (`0x0A`, `append_sampling_trailer`) on 2026-09-25.
///
/// Only the last segment samples, so only it is ever sent these — see
/// `PipelineExecutor::forward_through_segments`. Empty means no trailer, so
/// every forward that does not need it is byte-identical to before.
///
/// **Not a privacy step backwards.** These are the tokens of the reply so far
/// and they ride in the cleartext trailer, like every other trailer — but the
/// only node ever sent them is the one that SAMPLED them, and the bytes are
/// still inside the Noise session between the two peers. A relay never sees
/// them: a relayed tensor is ephemeral-sealed for its target in full.
///
/// Capped at `u16::MAX` ids by the length field, which is far above any
/// context window a reply reaches.
pub(crate) fn append_generated_ids_trailer(buf: &mut Vec<u8>, forward: &LayerForward) {
    if forward.generated_ids.is_empty() {
        return;
    }
    let n = forward.generated_ids.len().min(u16::MAX as usize);
    buf.push(0x08);
    buf.extend_from_slice(&(n as u16).to_le_bytes());
    for id in forward.generated_ids.iter().take(n) {
        buf.extend_from_slice(&id.to_le_bytes());
    }
}

/// Read the decoded-so-far trailer (`0x08`) at `cursor`, if present.
///
/// Absent on every node that predates it, in which case the receiver keeps the
/// old behaviour — no penalties — which is why the sender gates on
/// `features::FORWARD_GENERATED_IDS` rather than emitting it blind. An older
/// peer would not merely ignore the bytes: it reconstructs the seal's AAD from
/// the trailers it PARSED, so an unrecognised one makes every encrypted forward
/// fail to open.
/// Write the pre-embedded trailer: `0x09 | flags(1)`, bit 0 set.
///
/// **`pre_embedded` reached the wire ONLY inside the tensor-parallel trailer
/// (`0x02`)**, which an ordinary pipeline forward never carries — so a node
/// handed a locally-embedded prompt read the flag as false and took
/// `String::from_utf8_lossy` to a float tensor, tokenising the bytes as a
/// prompt. Silent nonsense, and it is the whole of
/// `inference.local_embedding_privacy`, which exists precisely to give a REMOTE
/// first segment hidden states rather than raw token ids.
///
/// Emitted only when the flag is set AND no `tp_meta` trailer is present, so a
/// tensor-parallel frame is unchanged (0x02 already carries it) and every
/// forward that is not pre-embedded is byte-identical to before.
pub(crate) fn append_pre_embedded_trailer(buf: &mut Vec<u8>, forward: &LayerForward) {
    if !forward.pre_embedded || forward.tp_meta.is_some() {
        return;
    }
    buf.push(0x09);
    buf.push(0x01);
}

/// Read the pre-embedded trailer (`0x09`) at `cursor`, if present.
pub(crate) fn read_pre_embedded_trailer(data: &[u8], cursor: &mut usize) -> bool {
    if data.len() < *cursor + 2 || data[*cursor] != 0x09 {
        return false;
    }
    let set = data[*cursor + 1] & 0x01 != 0;
    *cursor += 2;
    set
}

pub(crate) fn read_generated_ids_trailer(data: &[u8], cursor: &mut usize) -> Vec<u32> {
    if data.len() < *cursor + 3 || data[*cursor] != 0x08 {
        return Vec::new();
    }
    let n = match data[*cursor + 1..*cursor + 3].try_into() {
        Ok(b) => u16::from_le_bytes(b) as usize,
        Err(_) => return Vec::new(),
    };
    let need = 3 + n * 4;
    if n == 0 || data.len() < *cursor + need {
        return Vec::new();
    }
    let mut ids = Vec::with_capacity(n);
    for i in 0..n {
        let at = *cursor + 3 + i * 4;
        ids.push(u32::from_le_bytes(match data[at..at + 4].try_into() {
            Ok(b) => b,
            Err(_) => return Vec::new(),
        }));
    }
    *cursor += need;
    ids
}

/// Write the chaining trailers: `0x06 | n | n × (node_id(32) | layer_start(4
/// LE) | layer_end(4 LE))` when hops remain, and `0x07 | node_id(32)` — the
/// COORDINATOR the run must answer — whenever the forward names its requester.
///
/// The two are independent on purpose: the LAST hop of a chain receives a
/// forward with NO remaining hops and still has to know whom to answer. (The
/// first cut emitted 0x07 only next to 0x06 and so dropped it on exactly that
/// hop; observed on two machines, 2026-08-21.) The one-hop frame every
/// released node sends and expects stays byte-identical because the
/// coordinator sets `requester_node_id` ONLY on a chained send — see
/// `PipelineExecutor::forward_through_segments` — and every hop copies it
/// onward; each other sender leaves it `None`.
///
/// Shared by `encode_layer_forward`, the encrypted encoder and
/// `build_layer_forward_aad`: all three wrote the 0x06 bytes by hand before
/// 2026-08-21, which is how a fourth copy would have drifted. Both trailers are
/// AAD-bound, so a peer can neither be redirected to another next hop nor told
/// to answer a different coordinator without failing authentication.
///
/// Why 0x07 exists: `requester_node_id` was never on the wire. Every decoder
/// left it `None`, and the serving side fell back to answering the forward's
/// SENDER — correct for one hop, and exactly wrong for a chain, where the
/// sender is the previous hop: the tail answered its predecessor, which had
/// handed the work on and dropped the reply, and the coordinator waited out
/// its whole deadline (observed on two machines). The unit tests built
/// forwards with the field set and never saw it. It is emitted only next to a
/// chain, so the one-hop frame is byte-identical to what every released node
/// sends and expects.
pub(crate) fn append_chain_trailers(buf: &mut Vec<u8>, forward: &LayerForward) {
    if !forward.chain.is_empty() {
        // Bounded by a byte: a pipeline with more than 255 remaining segments
        // is not a routing decision, it is a bug, and truncating is safer than
        // emitting a length nobody can parse.
        let n = forward.chain.len().min(u8::MAX as usize);
        buf.push(0x06);
        buf.push(n as u8);
        for hop in forward.chain.iter().take(n) {
            buf.extend_from_slice(&hop.node_id.0);
            buf.extend_from_slice(&hop.layer_range.0.to_le_bytes());
            buf.extend_from_slice(&hop.layer_range.1.to_le_bytes());
        }
    }
    if let Some(reply_to) = forward.requester_node_id {
        buf.push(0x07);
        buf.extend_from_slice(&reply_to);
    }
}

/// Read the reply-to trailer (`0x07 | node_id(32)`) at `cursor`, if present.
/// It follows the (optional) chain trailer; callers pass the cursor
/// `read_chain_trailer` left. Absent on every released node's frame and on a
/// v1 chain sender's, in which case the receiver keeps the old behaviour
/// (answer the sender) — and the planner does not chain to v1 peers in the
/// first place (`features::PIPELINE_CHAIN_V2`).
pub(crate) fn read_reply_to_trailer(data: &[u8], cursor: &mut usize) -> Option<[u8; 32]> {
    if data.len() < *cursor + 33 || data[*cursor] != 0x07 {
        return None;
    }
    let mut id = [0u8; 32];
    id.copy_from_slice(&data[*cursor + 1..*cursor + 33]);
    *cursor += 33;
    Some(id)
}

/// Read a next-hop trailer at `cursor`, if one is present.
///
/// Shared by the plaintext and encrypted decoders so the two cannot disagree
/// about the wire form — the divergence this codebase keeps being caught by.
pub(crate) fn read_chain_trailer(data: &[u8], cursor: &mut usize) -> Vec<crate::types::ChainHop> {
    if data.len() < *cursor + 2 || data[*cursor] != 0x06 {
        return Vec::new();
    }
    let count = data[*cursor + 1] as usize;
    let need = 2 + count * 40;
    if count == 0 || data.len() < *cursor + need {
        return Vec::new();
    }
    let mut hops = Vec::with_capacity(count);
    for i in 0..count {
        let at = *cursor + 2 + i * 40;
        let mut id = [0u8; 32];
        id.copy_from_slice(&data[at..at + 32]);
        let start = u32::from_le_bytes(match data[at + 32..at + 36].try_into() {
            Ok(b) => b,
            Err(_) => return Vec::new(),
        });
        let end = u32::from_le_bytes(match data[at + 36..at + 40].try_into() {
            Ok(b) => b,
            Err(_) => return Vec::new(),
        });
        // A range that cannot be served is worse than no hop at all: the
        // receiver would forward into nothing. Refuse the whole chain and let
        // the result come home, which costs a round trip and always works.
        if end <= start {
            return Vec::new();
        }
        hops.push(crate::types::ChainHop {
            node_id: crate::types::NodeId(id),
            layer_range: (start, end),
        });
    }
    *cursor += need;
    hops
}

/// Decode a binary tensor envelope back into a LayerForward.
/// Expects the 1-byte tag prefix to already be stripped (or handles both cases).
pub fn decode_layer_forward(data: &[u8]) -> Result<LayerForward, SwarmError> {
    // Skip the tag byte if present
    let data = if !data.is_empty() && data[0] == TENSOR_TAG_FORWARD {
        &data[1..]
    } else {
        data
    };

    // Header: uuid(16) + seq(4) + index_pos(4) + fmt(1) + data_len(4) = 29
    if data.len() < 29 {
        return Err(SwarmError::Network("Tensor envelope too short".to_string()));
    }

    let request_id = uuid::Uuid::from_bytes(
        data[0..16]
            .try_into()
            .map_err(|_| SwarmError::Network("Invalid UUID bytes".into()))?,
    );
    let sequence_num = u32::from_le_bytes(
        data[16..20]
            .try_into()
            .map_err(|_| SwarmError::Network("Invalid sequence_num".into()))?,
    );
    let index_pos = u32::from_le_bytes(
        data[20..24]
            .try_into()
            .map_err(|_| SwarmError::Network("Invalid index_pos".into()))?,
    );
    let format = match data[24] {
        0 => TensorFormat::FP16,
        1 => TensorFormat::FP32,
        2 => TensorFormat::INT8,
        t => {
            return Err(SwarmError::Network(format!(
                "Unknown tensor format tag: {t}"
            )))
        }
    };
    let data_len = u32::from_le_bytes(
        data[25..29]
            .try_into()
            .map_err(|_| SwarmError::Network("Invalid data_len".into()))?,
    ) as usize;

    // SEC: Cap activation size to prevent memory exhaustion from malicious peers
    if data_len > MAX_ACTIVATION_SIZE {
        return Err(SwarmError::Network(format!(
            "LayerForward activation too large: {} bytes (max {})",
            data_len, MAX_ACTIVATION_SIZE
        )));
    }
    if data.len() < 29 + data_len {
        return Err(SwarmError::Network(format!(
            "Tensor data truncated: expected {} bytes, got {}",
            data_len,
            data.len() - 29
        )));
    }

    let activations = data[29..29 + data_len].to_vec();

    // Read required trailer: marker(1) + layer_start(4) + layer_end(4) + model_id_len(2) + model_id(N)
    let trailer_start = 29 + data_len;
    if data.len() < trailer_start + 9 || data[trailer_start] != 0x01 {
        return Err(SwarmError::Network(
            "LayerForward missing required layer_range/model_id trailer".to_string(),
        ));
    }
    let ls = u32::from_le_bytes(
        data[trailer_start + 1..trailer_start + 5]
            .try_into()
            .map_err(|_| SwarmError::Network("Invalid layer_start".into()))?,
    );
    let le = u32::from_le_bytes(
        data[trailer_start + 5..trailer_start + 9]
            .try_into()
            .map_err(|_| SwarmError::Network("Invalid layer_end".into()))?,
    );
    let layer_range = (ls, le);

    // Read model_id: 2-byte length prefix + UTF-8 string
    let mid_len_start = trailer_start + 9;
    if data.len() < mid_len_start + 2 {
        return Err(SwarmError::Network(
            "LayerForward missing model_id length".to_string(),
        ));
    }
    let mid_len = u16::from_le_bytes(
        data[mid_len_start..mid_len_start + 2]
            .try_into()
            .map_err(|_| SwarmError::Network("Invalid model_id_len".into()))?,
    ) as usize;
    let mid_start = mid_len_start + 2;
    if data.len() < mid_start + mid_len {
        return Err(SwarmError::Network(
            "LayerForward model_id truncated".to_string(),
        ));
    }
    let model_id_str = std::str::from_utf8(&data[mid_start..mid_start + mid_len])
        .map_err(|_| SwarmError::Network("Invalid model_id UTF-8".into()))?;
    let model_id = ModelId(model_id_str.to_string());

    // Optional: tp_meta trailer (marker 0x02 + tp_rank(1) + tp_size(1) + single_layer(4) + phase(1))
    let tp_meta_start = mid_start + mid_len;
    let (tp_meta, tp_pre_embedded, mut cursor) =
        if data.len() >= tp_meta_start + 9 && data[tp_meta_start] == 0x02 {
            let tp_rank = data[tp_meta_start + 1];
            let tp_size = data[tp_meta_start + 2];
            let single_layer = u32::from_le_bytes(
                data[tp_meta_start + 3..tp_meta_start + 7]
                    .try_into()
                    .map_err(|_| SwarmError::Network("Invalid tp single_layer".into()))?,
            );
            let phase = match data[tp_meta_start + 7] {
                1 => crate::types::TpPhase::AttnOnly,
                2 => crate::types::TpPhase::FfnOnly,
                3 => crate::types::TpPhase::EmbedOnly,
                _ => crate::types::TpPhase::Full,
            };
            let pre_embedded = data[tp_meta_start + 8] != 0;
            (
                Some(crate::types::TensorParallelMeta {
                    tp_rank,
                    tp_size,
                    single_layer,
                    phase,
                }),
                pre_embedded,
                tp_meta_start + 9,
            )
        } else {
            (None, false, tp_meta_start)
        };

    // Optional: speculative trailer (marker 0x03 + flags(1) + num_drafts(2 LE) + drafts*4)
    // Unknown to older decoders — presence is required to be gated by
    // PipelineAssignment.supports_speculative on the sender.
    let (draft_tokens, spec_logits_requested, spec_walk_at_tail, rows_may_skip) =
        if data.len() >= cursor + 4 && data[cursor] == 0x03 {
            let flags = data[cursor + 1];
            let num_drafts = u16::from_le_bytes(
                data[cursor + 2..cursor + 4]
                    .try_into()
                    .map_err(|_| SwarmError::Network("Invalid num_drafts".into()))?,
            ) as usize;
            cursor += 4;
            // R107/R108: cap peer-controlled num_drafts to keep
            // `Vec::with_capacity` and the subsequent loop bounded. Shared
            // with `encrypted.rs` via `super::MAX_DRAFT_TOKENS` so the
            // plaintext and encrypted decoders cannot drift apart.
            if num_drafts > super::MAX_DRAFT_TOKENS {
                return Err(SwarmError::Network(format!(
                    "num_drafts {num_drafts} > {}",
                    super::MAX_DRAFT_TOKENS
                )));
            }
            if data.len() < cursor + num_drafts * 4 {
                return Err(SwarmError::Network("draft_tokens truncated".into()));
            }
            let mut drafts = Vec::with_capacity(num_drafts);
            for i in 0..num_drafts {
                let off = cursor + i * 4;
                drafts.push(u32::from_le_bytes(
                    data[off..off + 4]
                        .try_into()
                        .map_err(|_| SwarmError::Network("Invalid draft token".into()))?,
                ));
            }
            cursor += num_drafts * 4;
            (
                drafts,
                flags & SPEC_FLAG_LOGITS != 0,
                flags & SPEC_FLAG_WALK_AT_TAIL != 0,
                flags & SPEC_FLAG_ROWS_MAY_SKIP != 0,
            )
        } else {
            (Vec::new(), false, false, false)
        };

    // Optional: KV truncation trailer (marker 0x04 + target_len(4 LE))
    let truncate_kv_to = if data.len() >= cursor + 5 && data[cursor] == 0x04 {
        let len = u32::from_le_bytes(
            data[cursor + 1..cursor + 5]
                .try_into()
                .map_err(|_| SwarmError::Network("Invalid truncate_kv_to".into()))?,
        );
        cursor += 5;
        Some(len)
    } else {
        None
    };

    // Optional: chunk-meta trailer (marker 0x05 + chunk_idx(4 LE) + total_chunks(4 LE)).
    // Carries STREAM-style chunk binding for Tier 4K daemon-side chunked
    // activation send. Bound into AAD via `build_layer_forward_aad` so
    // chunk reorder / wrong-total attempts fail authentication. Frames
    // without this trailer are treated as `(chunk_idx=0, total_chunks=1)`
    // — single-chunk implicit (the common-case decode wire-form pre-R139).
    let chunk_meta = if data.len() >= cursor + 9 && data[cursor] == 0x05 {
        let chunk_idx = u32::from_le_bytes(
            data[cursor + 1..cursor + 5]
                .try_into()
                .map_err(|_| SwarmError::Network("Invalid chunk_idx".into()))?,
        );
        let total_chunks = u32::from_le_bytes(
            data[cursor + 5..cursor + 9]
                .try_into()
                .map_err(|_| SwarmError::Network("Invalid total_chunks".into()))?,
        );
        // SEC: validate self-consistency. A peer sending (idx=5, total=3)
        // would otherwise pass through and crash the assembly state
        // machine.
        if total_chunks == 0 || chunk_idx >= total_chunks {
            return Err(SwarmError::Network(format!(
                "Invalid chunk_meta: chunk_idx={chunk_idx}, total_chunks={total_chunks}"
            )));
        }
        Some(crate::types::ChunkMeta {
            chunk_idx,
            total_chunks,
        })
    } else {
        None
    };
    // The chunk-meta block reads without advancing, because it used to be the
    // last trailer. It no longer is.
    if chunk_meta.is_some() {
        cursor += 9;
    }

    // Optional: next-hop trailer (0x06) — direct peer chaining — and, only
    // after one, the reply-to trailer (0x07) naming the coordinator.
    let chain = read_chain_trailer(data, &mut cursor);
    let requester_node_id = read_reply_to_trailer(data, &mut cursor);
    let generated_ids = read_generated_ids_trailer(data, &mut cursor);
    // Either source may carry it: `0x02` for a tensor-parallel frame, `0x09`
    // for an ordinary one. Read both so neither shape can lose it.
    let pre_embedded_trailer = read_pre_embedded_trailer(data, &mut cursor);
    // No AAD on a plain frame, so the clamp runs at once — after the extras
    // (`0x16`, read last below) are on it.
    let mut sampling = read_sampling_trailer(data, &mut cursor);
    let coupling_seed = read_coupling_trailer(data, &mut cursor);
    let stream_seq = read_stream_trailer(data, &mut cursor);
    let mut prompt_cache = read_prompt_cache_trailer(data, &mut cursor);
    let prompt_span = read_prompt_span_trailer(data, &mut cursor);
    let image_spans = read_image_spans_trailer(data, &mut cursor);
    let draft_parents = read_draft_tree_trailer(data, &mut cursor)?;
    let draft_tree_from =
        read_draft_tree_flow_trailer(data, &mut cursor, !draft_parents.is_empty())?;
    let stream_lookahead = read_stream_lookahead_trailer(data, &mut cursor)?;
    let stream_branch = read_stream_branch_trailer(data, &mut cursor)?;
    let block_rows_wanted = read_block_rows_wanted_trailer(data, &mut cursor)?;
    let flow_walk = read_flow_walk_trailer(data, &mut cursor, draft_tree_from.is_some())?;
    read_sampling_extras_trailer(data, &mut cursor, sampling.as_mut())?;
    let fresh_slice = read_fresh_slice_trailer(data, &mut cursor);
    read_prompt_opening_trailer(data, &mut cursor, prompt_cache.as_mut())?;
    if let Some(s) = sampling.as_mut() {
        crate::api::clamp_peer_sampling(s);
    }
    let _ = cursor;

    Ok(LayerForward {
        request_id,
        sequence_num,
        index_pos,
        activations,
        format,
        model_id,
        layer_range,
        tp_meta,
        vision_embeddings: None,
        chain,
        sender_peer_bytes: None,
        requester_node_id,
        pre_embedded: tp_pre_embedded || pre_embedded_trailer,
        generated_ids,
        adapter_id: None,
        draft_tokens,
        spec_logits_requested,
        spec_walk_at_tail,
        rows_may_skip,
        coupling_seed,
        stream_seq,
        truncate_kv_to,
        prompt_cache,
        chunk_meta,
        sampling,
        prompt_span,
        image_spans,
        draft_parents,
        draft_tree_from,
        stream_lookahead,
        stream_branch,
        block_rows_wanted,
        flow_walk,
        fresh_slice,
    })
}

// Binary layout for LayerResult (v2 with activations):
//   [0..16]      request_id (UUID bytes)
//   [16..20]     num_tokens (u32 LE)
//   [20..20+n*4] token_ids (each u32 LE)
//   [T]          finish_reason tag: 0=None, 1=Stop, 2=MaxTokens, 3=Error
//   [T+1..]      if tag=3: error message (UTF-8 bytes) followed by [4B activations_len][activations]
//                if tag!=3: [4B activations_len][activations data]

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{TensorParallelMeta, TpPhase};

    fn base_forward() -> LayerForward {
        LayerForward {
            request_id: uuid::Uuid::from_u128(0x1122_3344_5566_7788_99AA_BBCC_DDEE_FF00),
            sequence_num: 7,
            index_pos: 13,
            activations: vec![0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02, 0x03, 0x04],
            format: TensorFormat::FP16,
            model_id: ModelId("qwen2.5-7b".into()),
            layer_range: (0, 28),
            tp_meta: None,
            vision_embeddings: None,
            chain: Vec::new(),
            sender_peer_bytes: None,
            requester_node_id: None,
            pre_embedded: false,
            generated_ids: Vec::new(),
            adapter_id: None,
            draft_tokens: Vec::new(),
            spec_logits_requested: false,
            spec_walk_at_tail: false,
            rows_may_skip: false,
            coupling_seed: None,
            stream_seq: None,
            truncate_kv_to: None,
            prompt_cache: None,
            chunk_meta: None,
            sampling: None,
            prompt_span: None,
            image_spans: Vec::new(),
            draft_parents: Vec::new(),
            draft_tree_from: None,
            stream_lookahead: None,
            block_rows_wanted: None,
            stream_branch: None,
            flow_walk: None,
            fresh_slice: false,
        }
    }

    fn assert_roundtrip_eq(orig: &LayerForward, decoded: &LayerForward) {
        assert_eq!(decoded.request_id, orig.request_id);
        assert_eq!(decoded.sequence_num, orig.sequence_num);
        assert_eq!(decoded.index_pos, orig.index_pos);
        assert_eq!(decoded.activations, orig.activations);
        assert!(matches!(
            (&decoded.format, &orig.format),
            (TensorFormat::FP16, TensorFormat::FP16)
                | (TensorFormat::FP32, TensorFormat::FP32)
                | (TensorFormat::INT8, TensorFormat::INT8)
        ));
        assert_eq!(decoded.model_id, orig.model_id);
        assert_eq!(decoded.layer_range, orig.layer_range);
        assert_eq!(decoded.pre_embedded, orig.pre_embedded);
        assert_eq!(decoded.draft_tokens, orig.draft_tokens);
        assert_eq!(decoded.spec_logits_requested, orig.spec_logits_requested);
        assert_eq!(decoded.truncate_kv_to, orig.truncate_kv_to);
        assert_eq!(decoded.chunk_meta, orig.chunk_meta);
        match (&decoded.tp_meta, &orig.tp_meta) {
            (Some(a), Some(b)) => {
                assert_eq!(a.tp_rank, b.tp_rank);
                assert_eq!(a.tp_size, b.tp_size);
                assert_eq!(a.single_layer, b.single_layer);
                assert_eq!(a.phase, b.phase);
            }
            (None, None) => {}
            _ => panic!("tp_meta presence mismatch"),
        }
    }

    #[test]
    fn roundtrip_minimal_forward() {
        let orig = base_forward();
        let bytes = encode_layer_forward(&orig).unwrap();
        let decoded = decode_layer_forward(&bytes).unwrap();
        assert_roundtrip_eq(&orig, &decoded);
    }

    #[test]
    fn roundtrip_with_tp_meta_attn_only() {
        let mut orig = base_forward();
        orig.tp_meta = Some(TensorParallelMeta {
            tp_rank: 2,
            tp_size: 4,
            single_layer: 17,
            phase: TpPhase::AttnOnly,
        });
        let bytes = encode_layer_forward(&orig).unwrap();
        let decoded = decode_layer_forward(&bytes).unwrap();
        assert_roundtrip_eq(&orig, &decoded);
    }

    #[test]
    fn roundtrip_with_tp_meta_ffn_only() {
        let mut orig = base_forward();
        orig.tp_meta = Some(TensorParallelMeta {
            tp_rank: 0,
            tp_size: 2,
            single_layer: 0,
            phase: TpPhase::FfnOnly,
        });
        let bytes = encode_layer_forward(&orig).unwrap();
        let decoded = decode_layer_forward(&bytes).unwrap();
        assert_roundtrip_eq(&orig, &decoded);
    }

    #[test]
    fn roundtrip_all_tp_phases() {
        for phase in [
            TpPhase::Full,
            TpPhase::AttnOnly,
            TpPhase::FfnOnly,
            TpPhase::EmbedOnly,
        ] {
            let mut orig = base_forward();
            orig.tp_meta = Some(TensorParallelMeta {
                tp_rank: 1,
                tp_size: 4,
                single_layer: 5,
                phase: phase.clone(),
            });
            let bytes = encode_layer_forward(&orig).unwrap();
            let decoded = decode_layer_forward(&bytes).unwrap();
            assert_eq!(decoded.tp_meta.as_ref().unwrap().phase, phase);
        }
    }

    /// The plain frame carries the caller's sampling too, and clamps a peer's
    /// numbers on the way in — a NaN temperature from a peer poisons every
    /// probability after it (gotcha #96).
    #[test]
    fn roundtrip_with_sampling_and_a_peers_nan_is_neutralised() {
        let mut orig = base_forward();
        orig.sampling = Some(crate::types::SamplingParams {
            temperature: 0.0,
            top_k: 1,
            ..Default::default()
        });
        let decoded = decode_layer_forward(&encode_layer_forward(&orig).unwrap()).unwrap();
        let got = decoded.sampling.expect("the trailer round-trips");
        assert_eq!((got.temperature, got.top_k), (0.0, 1));

        orig.sampling.as_mut().unwrap().temperature = f32::NAN;
        let decoded = decode_layer_forward(&encode_layer_forward(&orig).unwrap()).unwrap();
        assert!(decoded.sampling.unwrap().temperature.is_finite());

        orig.sampling = None;
        assert!(
            decode_layer_forward(&encode_layer_forward(&orig).unwrap())
                .unwrap()
                .sampling
                .is_none(),
            "absent stays absent — the worker keeps its defaults"
        );
    }

    #[test]
    fn roundtrip_with_tp_meta_and_pre_embedded() {
        let mut orig = base_forward();
        orig.pre_embedded = true;
        orig.tp_meta = Some(TensorParallelMeta {
            tp_rank: 3,
            tp_size: 4,
            single_layer: 25,
            phase: TpPhase::EmbedOnly,
        });
        let bytes = encode_layer_forward(&orig).unwrap();
        let decoded = decode_layer_forward(&bytes).unwrap();
        // pre_embedded is encoded inside the tp_meta trailer (one byte
        // after phase). Without tp_meta, pre_embedded is not on the wire
        // and decode returns false — that's a known limitation.
        assert!(decoded.pre_embedded);
        assert_eq!(decoded.tp_meta.unwrap().phase, TpPhase::EmbedOnly);
    }

    #[test]
    fn roundtrip_with_speculative_drafts() {
        let mut orig = base_forward();
        orig.draft_tokens = vec![100, 101, 102, 103];
        orig.spec_logits_requested = true;
        let bytes = encode_layer_forward(&orig).unwrap();
        let decoded = decode_layer_forward(&bytes).unwrap();
        assert_eq!(decoded.draft_tokens, orig.draft_tokens);
        assert!(decoded.spec_logits_requested);
    }

    #[test]
    fn roundtrip_spec_logits_requested_with_empty_drafts() {
        // Regression test: build_spec_verify_forward intentionally sets
        // draft_tokens=[] (IDs ride in `activations`). The encoder MUST
        // still emit the 0x03 trailer so spec_logits_requested=true
        // survives the round-trip; otherwise the worker computes
        // want_spec_output=false and never returns spec_logits.
        let mut orig = base_forward();
        orig.draft_tokens = Vec::new();
        orig.spec_logits_requested = true;
        let bytes = encode_layer_forward(&orig).unwrap();
        let decoded = decode_layer_forward(&bytes).unwrap();
        assert!(decoded.draft_tokens.is_empty());
        assert!(
            decoded.spec_logits_requested,
            "spec_logits_requested must survive cleartext round-trip when draft_tokens is empty"
        );
    }

    #[test]
    fn a_walk_at_the_tail_survives_the_wire_and_changes_nothing_when_unset() {
        let mut walk = base_forward();
        walk.draft_tokens = vec![11, 22, 33];
        walk.spec_logits_requested = true;
        walk.spec_walk_at_tail = true;
        let decoded = decode_layer_forward(&encode_layer_forward(&walk).unwrap()).unwrap();
        assert!(decoded.spec_walk_at_tail && decoded.spec_logits_requested);
        assert_eq!(decoded.draft_tokens, vec![11, 22, 33]);

        // Unset, the frame is byte-for-byte what an older build writes: the
        // flag must cost a peer that never asked for it nothing at all.
        let mut plain = walk.clone();
        plain.spec_walk_at_tail = false;
        let bytes = encode_layer_forward(&plain).unwrap();
        // The fixture sets no later trailer, so 0x03 is the frame's tail:
        // marker, flags, u16 count, three u32 drafts.
        let at = bytes.len() - (1 + 1 + 2 + 3 * 4);
        assert_eq!(&bytes[at..at + 2], &[0x03, SPEC_FLAG_LOGITS]);
        assert!(!decode_layer_forward(&bytes).unwrap().spec_walk_at_tail);
    }

    #[test]
    fn a_requester_taking_skipped_rows_says_so_on_the_wire_and_only_when_it_does() {
        let mut f = base_forward();
        f.draft_tokens = vec![11, 22, 33];
        f.spec_logits_requested = true;
        f.spec_walk_at_tail = true;
        f.rows_may_skip = true;
        let bytes = encode_layer_forward(&f).unwrap();
        let at = bytes.len() - (1 + 1 + 2 + 3 * 4);
        assert_eq!(
            &bytes[at..at + 2],
            &[
                0x03,
                SPEC_FLAG_LOGITS | SPEC_FLAG_WALK_AT_TAIL | SPEC_FLAG_ROWS_MAY_SKIP
            ]
        );
        let decoded = decode_layer_forward(&bytes).unwrap();
        assert!(decoded.rows_may_skip && decoded.spec_walk_at_tail);
        assert_eq!(decoded.draft_tokens, vec![11, 22, 33]);
        // Unset, the byte is what a build before #510 writes.
        f.rows_may_skip = false;
        let bytes = encode_layer_forward(&f).unwrap();
        assert_eq!(
            &bytes[at..at + 2],
            &[0x03, SPEC_FLAG_LOGITS | SPEC_FLAG_WALK_AT_TAIL]
        );
        assert!(!decode_layer_forward(&bytes).unwrap().rows_may_skip);
    }

    #[test]
    fn a_coupling_seed_survives_the_wire_and_is_absent_when_unset() {
        let mut f = base_forward();
        f.coupling_seed = Some(0x0123_4567_89ab_cdef);
        let bytes = encode_layer_forward(&f).unwrap();
        assert_eq!(
            &bytes[bytes.len() - 9..],
            &[0x0B, 0xef, 0xcd, 0xab, 0x89, 0x67, 0x45, 0x23, 0x01]
        );
        assert_eq!(
            decode_layer_forward(&bytes).unwrap().coupling_seed,
            Some(0x0123_4567_89ab_cdef)
        );
        // Unset: the frame is exactly what it was before the field existed.
        f.coupling_seed = None;
        let plain = encode_layer_forward(&f).unwrap();
        assert_eq!(plain.len(), bytes.len() - 9);
        assert_eq!(decode_layer_forward(&plain).unwrap().coupling_seed, None);
    }

    /// The caller's `min_p`, `repetition_penalty` and `seed` cross on the `0x16`
    /// trailer, last, beside the sampling trailer; a forward whose extras are
    /// neutral is byte-for-byte what it was before the trailer existed; a peer's
    /// out-of-range values are clamped on the way in; and a `0x16` with no
    /// sampling trailer, or cut short, is refused.
    #[test]
    fn the_sampling_extras_survive_the_wire_and_are_absent_when_neutral() {
        let mut f = base_forward();
        f.sampling = Some(crate::types::SamplingParams {
            temperature: 0.9,
            ..Default::default()
        });
        let plain = encode_layer_forward(&f).unwrap();
        assert_eq!(
            decode_layer_forward(&plain).unwrap().sampling.unwrap().seed,
            None
        );

        f.sampling = Some(crate::types::SamplingParams {
            temperature: 0.9,
            min_p: 0.05,
            repetition_penalty: 1.25,
            seed: Some(0x0102_0304_0506_0708),
            ..Default::default()
        });
        let bytes = encode_layer_forward(&f).unwrap();
        assert_eq!(bytes.len(), plain.len() + SAMPLING_EXTRAS_TRAILER_LEN);
        let tail = &bytes[bytes.len() - SAMPLING_EXTRAS_TRAILER_LEN..];
        assert_eq!(tail[0], 0x16);
        assert_eq!(tail[9], 1, "has a seed");
        let back = decode_layer_forward(&bytes).unwrap().sampling.unwrap();
        assert_eq!(back.min_p, 0.05);
        assert_eq!(back.repetition_penalty, 1.25);
        assert_eq!(back.seed, Some(0x0102_0304_0506_0708));
        assert_eq!(back.temperature, 0.9, "the 0x0A trailer still reads");

        // A peer's values outside the door's ranges are clamped, never applied.
        let mut wild = bytes.clone();
        let at = wild.len() - SAMPLING_EXTRAS_TRAILER_LEN + 1;
        wild[at..at + 4].copy_from_slice(&7.0f32.to_le_bytes());
        wild[at + 4..at + 8].copy_from_slice(&f32::NAN.to_le_bytes());
        let back = decode_layer_forward(&wild).unwrap().sampling.unwrap();
        assert_eq!(back.min_p, 1.0);
        assert_eq!(back.repetition_penalty, 1.0);

        // Cut short: refused, never read as absent.
        assert!(decode_layer_forward(&bytes[..bytes.len() - 3]).is_err());
        // With no sampling trailer to extend: refused.
        let mut lone = base_forward();
        lone.sampling = None;
        let mut orphan = encode_layer_forward(&lone).unwrap();
        orphan.extend_from_slice(tail);
        assert!(decode_layer_forward(&orphan).is_err());
    }

    /// A streamed verify's number crosses the wire after the coupling seed,
    /// and a forward without one is byte-for-byte what it was before.
    #[test]
    fn a_stream_number_survives_the_wire_and_is_absent_when_unset() {
        let mut f = base_forward();
        f.coupling_seed = Some(7);
        f.stream_seq = Some(0x0A0B_0C0D);
        let bytes = encode_layer_forward(&f).unwrap();
        assert_eq!(&bytes[bytes.len() - 5..], &[0x0C, 0x0D, 0x0C, 0x0B, 0x0A]);
        let back = decode_layer_forward(&bytes).unwrap();
        assert_eq!(back.stream_seq, Some(0x0A0B_0C0D));
        assert_eq!(
            back.coupling_seed,
            Some(7),
            "the trailer before it still reads"
        );
        // Alone, without the coupling trailer in front of it.
        f.coupling_seed = None;
        let alone = encode_layer_forward(&f).unwrap();
        assert_eq!(
            decode_layer_forward(&alone).unwrap().stream_seq,
            Some(0x0A0B_0C0D)
        );
        f.stream_seq = None;
        let plain = encode_layer_forward(&f).unwrap();
        assert_eq!(plain.len(), alone.len() - 5);
        assert_eq!(decode_layer_forward(&plain).unwrap().stream_seq, None);
    }

    /// FUTURE_WORK #10: a prompt pass's hint survives the wire behind the
    /// stream trailer, is absent when unset, and a frame claiming more keys than
    /// it holds — or than the cap — carries none rather than garbage.
    #[test]
    fn a_prompt_cache_hint_survives_the_wire_and_a_short_one_is_dropped() {
        let hint = crate::types::PromptCacheHint {
            block_tokens: 64,
            keys: vec![[1u8; 32], [2u8; 32], [3u8; 32]],
            resume_at: 128,
            opening_blocks: 0,
        };
        let mut f = base_forward();
        f.stream_seq = Some(5);
        f.prompt_cache = Some(hint.clone());
        let bytes = encode_layer_forward(&f).unwrap();
        let back = decode_layer_forward(&bytes).unwrap();
        assert_eq!(back.prompt_cache, Some(hint.clone()));
        assert_eq!(
            back.stream_seq,
            Some(5),
            "the trailer before it still reads"
        );
        // Alone.
        f.stream_seq = None;
        let alone = encode_layer_forward(&f).unwrap();
        assert_eq!(
            decode_layer_forward(&alone).unwrap().prompt_cache,
            Some(hint)
        );
        // Absent.
        f.prompt_cache = None;
        let plain = encode_layer_forward(&f).unwrap();
        assert_eq!(plain.len(), alone.len() - (13 + 3 * 32));
        assert_eq!(decode_layer_forward(&plain).unwrap().prompt_cache, None);
        // A frame cut short inside the keys reads as no hint at all.
        let cut = &alone[..alone.len() - 10];
        let mut cursor = plain.len();
        assert_eq!(read_prompt_cache_trailer(cut, &mut cursor), None);
        assert_eq!(cursor, plain.len(), "nothing consumed");
        // So does one claiming more keys than the cap.
        let mut over = plain.clone();
        over.push(0x0D);
        over.extend_from_slice(&64u32.to_le_bytes());
        over.extend_from_slice(&0u32.to_le_bytes());
        over.extend_from_slice(&(crate::types::PromptCacheHint::MAX_KEYS as u32 + 1).to_le_bytes());
        over.extend(std::iter::repeat_n(
            0u8,
            32 * (crate::types::PromptCacheHint::MAX_KEYS + 1),
        ));
        let mut cursor = plain.len();
        assert_eq!(read_prompt_cache_trailer(&over, &mut cursor), None);
    }

    /// #639: a first conversation's opening rides last, in five bytes, onto
    /// the hint it extends; none is written for a hint without one, and one
    /// cut short or with no hint beside it is refused, never read as absent.
    #[test]
    fn a_prompt_opening_survives_the_wire_and_a_lone_or_short_one_is_refused() {
        let hint = crate::types::PromptCacheHint {
            block_tokens: 64,
            keys: vec![[1u8; 32], [2u8; 32], [3u8; 32], [4u8; 32]],
            resume_at: 0,
            opening_blocks: 2,
        };
        let mut f = base_forward();
        f.prompt_cache = Some(hint.clone());
        f.fresh_slice = true;
        let bytes = encode_layer_forward(&f).unwrap();
        assert_eq!(&bytes[bytes.len() - 6..], &[0x17, 0x18, 2, 0, 0, 0]);
        let back = decode_layer_forward(&bytes).unwrap();
        assert_eq!(back.prompt_cache, Some(hint.clone()));
        assert!(back.fresh_slice, "the trailer before it still reads");
        let none = crate::types::PromptCacheHint {
            opening_blocks: 0,
            ..hint.clone()
        };
        f.prompt_cache = Some(none.clone());
        let without = encode_layer_forward(&f).unwrap();
        assert_eq!(without.len(), bytes.len() - 5, "no opening, no trailer");
        assert_eq!(
            decode_layer_forward(&without).unwrap().prompt_cache,
            Some(none)
        );
        assert!(
            decode_layer_forward(&bytes[..bytes.len() - 2]).is_err(),
            "cut short"
        );
        f.prompt_cache = None;
        let mut lone = encode_layer_forward(&f).unwrap();
        lone.extend_from_slice(&[0x18, 2, 0, 0, 0]);
        assert!(decode_layer_forward(&lone).is_err(), "no hint beside it");
    }

    /// A piece of a prompt pass (#171): the span travels after the
    /// prompt-cache trailer and reads back beside it; a frame without one is
    /// byte-identical to before, and one cut short inside it carries none.
    #[test]
    fn a_prompt_span_survives_the_wire_after_the_prompt_cache_trailer() {
        let span = crate::types::PromptSpan {
            start: 128,
            end: 4096,
        };
        let mut f = base_forward();
        f.stream_seq = Some(2);
        f.prompt_cache = Some(crate::types::PromptCacheHint {
            block_tokens: 64,
            keys: vec![[1u8; 32], [2u8; 32]],
            resume_at: 128,
            opening_blocks: 0,
        });
        f.prompt_span = Some(span);
        let bytes = encode_layer_forward(&f).unwrap();
        let back = decode_layer_forward(&bytes).unwrap();
        assert_eq!(back.prompt_span, Some(span));
        assert_eq!(
            back.prompt_cache, f.prompt_cache,
            "the trailer before it still reads"
        );
        assert_eq!(back.stream_seq, Some(2));
        f.prompt_span = None;
        let plain = encode_layer_forward(&f).unwrap();
        assert_eq!(plain.len(), bytes.len() - PROMPT_SPAN_TRAILER_LEN);
        assert_eq!(decode_layer_forward(&plain).unwrap().prompt_span, None);
        let cut = &bytes[..bytes.len() - 2];
        let mut cursor = plain.len();
        assert_eq!(read_prompt_span_trailer(cut, &mut cursor), None);
        assert_eq!(cursor, plain.len(), "nothing consumed");
    }

    /// A prompt pass over pictures whose rows attend both ways (#115 (2b)):
    /// the spans travel last, after the prompt-span trailer, and read back
    /// beside it; a frame without any is byte-identical to before; a count
    /// past `MAX_IMAGE_SPANS` or past the frame reads as none, consuming
    /// nothing — never a read past the end.
    #[test]
    fn picture_spans_survive_the_wire_after_the_prompt_span_trailer() {
        let spans = vec![
            crate::types::PromptSpan { start: 5, end: 261 },
            crate::types::PromptSpan {
                start: 300,
                end: 556,
            },
        ];
        let mut f = base_forward();
        f.prompt_span = Some(crate::types::PromptSpan { start: 0, end: 600 });
        f.image_spans = spans.clone();
        let bytes = encode_layer_forward(&f).unwrap();
        let back = decode_layer_forward(&bytes).unwrap();
        assert_eq!(back.image_spans, spans);
        assert_eq!(
            back.prompt_span, f.prompt_span,
            "the trailer before it still reads"
        );
        f.image_spans.clear();
        let plain = encode_layer_forward(&f).unwrap();
        assert_eq!(plain.len(), bytes.len() - (3 + 8 * spans.len()));
        assert!(decode_layer_forward(&plain).unwrap().image_spans.is_empty());

        let cut = &bytes[..bytes.len() - 1];
        let mut cursor = plain.len();
        assert!(read_image_spans_trailer(cut, &mut cursor).is_empty());
        assert_eq!(cursor, plain.len(), "nothing consumed");

        let mut too_many = plain.clone();
        too_many.push(0x0F);
        let n = (crate::inference::vision::MAX_IMAGE_SPANS + 1) as u16;
        too_many.extend_from_slice(&n.to_le_bytes());
        too_many.extend(std::iter::repeat_n(0u8, 8 * n as usize));
        let mut cursor = plain.len();
        assert!(read_image_spans_trailer(&too_many, &mut cursor).is_empty());
        assert_eq!(cursor, plain.len(), "nothing consumed");
    }

    #[test]
    fn roundtrip_with_truncate_kv_to() {
        let mut orig = base_forward();
        orig.truncate_kv_to = Some(42);
        let bytes = encode_layer_forward(&orig).unwrap();
        let decoded = decode_layer_forward(&bytes).unwrap();
        assert_eq!(decoded.truncate_kv_to, Some(42));
    }

    #[test]
    fn roundtrip_with_all_optional_trailers() {
        // tp_meta + speculative drafts + kv truncation all set. The
        // decoder must scan trailers in marker order and not get
        // confused by adjacency.
        let mut orig = base_forward();
        orig.tp_meta = Some(TensorParallelMeta {
            tp_rank: 1,
            tp_size: 2,
            single_layer: 12,
            phase: TpPhase::AttnOnly,
        });
        orig.pre_embedded = true;
        orig.draft_tokens = vec![1, 2, 3, 4, 5];
        orig.spec_logits_requested = true;
        orig.truncate_kv_to = Some(99);

        let bytes = encode_layer_forward(&orig).unwrap();
        let decoded = decode_layer_forward(&bytes).unwrap();
        assert_roundtrip_eq(&orig, &decoded);
    }

    #[test]
    fn decoder_rejects_truncated_envelope() {
        let orig = base_forward();
        let bytes = encode_layer_forward(&orig).unwrap();
        // Truncate to mid-header — decode should error, not panic.
        let result = decode_layer_forward(&bytes[..15]);
        assert!(result.is_err());
    }

    #[test]
    fn decoder_rejects_truncated_activations() {
        let orig = base_forward();
        let mut bytes = encode_layer_forward(&orig).unwrap();
        // Lop off the trailer — decoder should fail on missing
        // layer_range/model_id trailer.
        bytes.truncate(1 + 29 + orig.activations.len() + 3);
        let result = decode_layer_forward(&bytes);
        assert!(result.is_err());
    }

    #[test]
    fn decoder_skips_optional_tp_trailer_when_absent() {
        let orig = base_forward();
        let bytes = encode_layer_forward(&orig).unwrap();
        let decoded = decode_layer_forward(&bytes).unwrap();
        assert!(decoded.tp_meta.is_none());
        assert!(decoded.draft_tokens.is_empty());
        assert!(decoded.truncate_kv_to.is_none());
    }

    #[test]
    fn formats_roundtrip_correctly() {
        for fmt in [TensorFormat::FP16, TensorFormat::FP32, TensorFormat::INT8] {
            let mut orig = base_forward();
            orig.format = fmt.clone();
            let bytes = encode_layer_forward(&orig).unwrap();
            let decoded = decode_layer_forward(&bytes).unwrap();
            // Compare via match since TensorFormat doesn't impl PartialEq.
            let same = matches!(
                (&decoded.format, &fmt),
                (TensorFormat::FP16, TensorFormat::FP16)
                    | (TensorFormat::FP32, TensorFormat::FP32)
                    | (TensorFormat::INT8, TensorFormat::INT8)
            );
            assert!(same, "format roundtrip failed");
        }
    }

    // --- R139 Phase A-rev: chunk-meta trailer (0x05) -----------------------

    #[test]
    fn roundtrip_with_chunk_meta_first_chunk() {
        let mut orig = base_forward();
        orig.chunk_meta = Some(crate::types::ChunkMeta {
            chunk_idx: 0,
            total_chunks: 4,
        });
        let bytes = encode_layer_forward(&orig).unwrap();
        let decoded = decode_layer_forward(&bytes).unwrap();
        assert_roundtrip_eq(&orig, &decoded);
        assert!(!decoded.chunk_meta.unwrap().is_final());
    }

    #[test]
    fn roundtrip_with_chunk_meta_last_chunk_is_final() {
        let mut orig = base_forward();
        orig.chunk_meta = Some(crate::types::ChunkMeta {
            chunk_idx: 3,
            total_chunks: 4,
        });
        let bytes = encode_layer_forward(&orig).unwrap();
        let decoded = decode_layer_forward(&bytes).unwrap();
        assert_roundtrip_eq(&orig, &decoded);
        assert!(decoded.chunk_meta.unwrap().is_final());
    }

    #[test]
    fn chunk_meta_stacks_with_kv_truncate_trailer() {
        // Chunked spec-decode KV-truncate path: 0x04 (kv-truncate) THEN 0x05
        // (chunk-meta) must round-trip without trailer adjacency confusion.
        let mut orig = base_forward();
        orig.truncate_kv_to = Some(42);
        orig.chunk_meta = Some(crate::types::ChunkMeta {
            chunk_idx: 2,
            total_chunks: 5,
        });
        let bytes = encode_layer_forward(&orig).unwrap();
        let decoded = decode_layer_forward(&bytes).unwrap();
        assert_eq!(decoded.truncate_kv_to, Some(42));
        assert_eq!(
            decoded.chunk_meta,
            Some(crate::types::ChunkMeta {
                chunk_idx: 2,
                total_chunks: 5,
            })
        );
    }

    #[test]
    fn decoder_rejects_invalid_chunk_meta_idx_at_or_above_total() {
        // Build a frame manually with chunk_idx == total_chunks (invalid).
        let orig = base_forward();
        let mut bytes = encode_layer_forward(&orig).unwrap();
        bytes.push(0x05);
        bytes.extend_from_slice(&4u32.to_le_bytes()); // chunk_idx = 4
        bytes.extend_from_slice(&4u32.to_le_bytes()); // total_chunks = 4
        let result = decode_layer_forward(&bytes);
        assert!(result.is_err());
    }

    #[test]
    fn decoder_rejects_chunk_meta_with_zero_total() {
        let orig = base_forward();
        let mut bytes = encode_layer_forward(&orig).unwrap();
        bytes.push(0x05);
        bytes.extend_from_slice(&0u32.to_le_bytes()); // chunk_idx = 0
        bytes.extend_from_slice(&0u32.to_le_bytes()); // total_chunks = 0
        let result = decode_layer_forward(&bytes);
        assert!(result.is_err());
    }

    #[test]
    fn legacy_frame_without_chunk_meta_decodes_as_none() {
        // Verify backward-compat: existing peers send frames without the 0x05
        // trailer; receiver sees `chunk_meta: None` and treats as single-chunk
        // implicit (the common-case decode wire-form pre-R139).
        let orig = base_forward();
        let bytes = encode_layer_forward(&orig).unwrap();
        let decoded = decode_layer_forward(&bytes).unwrap();
        assert!(decoded.chunk_meta.is_none());
    }

    /// The next-hop trailer survives a wire round trip, and its absence still
    /// decodes — which is what every node predating chaining sends.
    #[test]
    fn next_hop_survives_a_round_trip_and_is_optional() {
        let mut f = base_forward();
        assert!(f.chain.is_empty(), "the default is no hop");
        let plain = encode_layer_forward(&f).expect("encode");
        assert_eq!(
            decode_layer_forward(&plain).expect("decode").chain,
            Vec::new(),
            "a frame with no trailer decodes to no hop, as an older node sends"
        );

        f.chain = vec![crate::types::ChainHop {
            node_id: crate::types::NodeId([7u8; 32]),
            layer_range: (12, 24),
        }];
        let wire = encode_layer_forward(&f).expect("encode");
        let back = decode_layer_forward(&wire).expect("decode");
        assert_eq!(back.chain, f.chain);
    }

    /// A hop must not coexist incorrectly with the trailer that precedes it.
    /// Chunk-meta used to be last and read without advancing the cursor, so a
    /// frame carrying both would have parsed the hop out of the wrong bytes.
    #[test]
    fn a_hop_decodes_correctly_after_a_chunk_meta_trailer() {
        let mut f = base_forward();
        f.chunk_meta = Some(crate::types::ChunkMeta {
            chunk_idx: 1,
            total_chunks: 3,
        });
        f.chain = vec![crate::types::ChainHop {
            node_id: crate::types::NodeId([9u8; 32]),
            layer_range: (4, 8),
        }];
        let wire = encode_layer_forward(&f).expect("encode");
        let back = decode_layer_forward(&wire).expect("decode");
        assert_eq!(back.chunk_meta, f.chunk_meta, "chunk meta still parses");
        assert_eq!(back.chain, f.chain, "and the hop after it does too");
    }

    /// An empty or inverted layer range is refused rather than forwarded into
    /// nothing. The receiver falls back to replying to the coordinator, which
    /// costs one round trip and always works.
    #[test]
    fn a_nonsensical_hop_range_is_refused() {
        for (a, b) in [(8u32, 8u32), (9, 4)] {
            let mut buf = vec![0x06, 1];
            buf.extend_from_slice(&[3u8; 32]);
            buf.extend_from_slice(&a.to_le_bytes());
            buf.extend_from_slice(&b.to_le_bytes());
            let mut cursor = 0usize;
            assert!(
                read_chain_trailer(&buf, &mut cursor).is_empty(),
                "range ({a},{b}) must be refused"
            );
            assert_eq!(cursor, 0, "a refused trailer must not consume bytes");
        }
    }

    /// A truncated or absurd chain length must not read past the buffer, and
    /// must not consume bytes it did not validate.
    #[test]
    fn a_malformed_chain_length_is_refused_without_reading_past_the_end() {
        // Claims three hops, carries one.
        let mut buf = vec![0x06, 3];
        buf.extend_from_slice(&[1u8; 32]);
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&4u32.to_le_bytes());
        let mut cursor = 0usize;
        assert!(read_chain_trailer(&buf, &mut cursor).is_empty());
        assert_eq!(cursor, 0);

        // Claims zero hops, which is the same as sending no trailer.
        let mut cursor = 0usize;
        assert!(read_chain_trailer(&[0x06, 0], &mut cursor).is_empty());
        assert_eq!(cursor, 0);
    }

    /// A multi-hop chain round-trips in order. Order is the whole meaning of
    /// the field — each node takes the head and passes the tail on.
    #[test]
    fn a_multi_hop_chain_round_trips_in_order() {
        let mut f = base_forward();
        f.chain = (1u8..=4)
            .map(|i| crate::types::ChainHop {
                node_id: crate::types::NodeId([i; 32]),
                layer_range: (i as u32 * 4, i as u32 * 4 + 4),
            })
            .collect();
        let wire = encode_layer_forward(&f).expect("encode");
        let back = decode_layer_forward(&wire).expect("decode");
        assert_eq!(back.chain, f.chain, "hops must survive in order");
    }

    /// A chained forward names the coordinator the tail must answer, and the
    /// name survives the wire. Without it the serving side falls back to
    /// answering the forward's SENDER — right for one hop, wrong for a chain,
    /// where the sender is the previous hop (observed on two machines,
    /// 2026-08-21: the tail answered the head, which had already handed the
    /// work on, and the coordinator waited out its whole deadline).
    #[test]
    fn a_chained_forward_carries_the_coordinator_it_must_answer() {
        let mut f = base_forward();
        f.chain = vec![crate::types::ChainHop {
            node_id: crate::types::NodeId([7u8; 32]),
            layer_range: (12, 28),
        }];
        f.requester_node_id = Some([0xC0; 32]);
        let wire = encode_layer_forward(&f).expect("encode");
        let back = decode_layer_forward(&wire).expect("decode");
        assert_eq!(back.chain, f.chain);
        assert_eq!(
            back.requester_node_id,
            Some([0xC0; 32]),
            "the reply-to trailer must come back as the requester"
        );
    }

    /// The LAST hop of a chain receives a forward with no remaining hops and
    /// still has to know whom to answer — so the reply-to rides on its own,
    /// chain or no chain. (The first cut tied it to the chain trailer and so
    /// dropped it on exactly that hop: the tail answered the head, again.)
    #[test]
    fn the_tail_of_a_chain_still_learns_the_coordinator() {
        let mut f = base_forward();
        f.chain = Vec::new();
        f.requester_node_id = Some([0xC0; 32]);
        let wire = encode_layer_forward(&f).expect("encode");
        let back = decode_layer_forward(&wire).expect("decode");
        assert!(back.chain.is_empty());
        assert_eq!(back.requester_node_id, Some([0xC0; 32]));
    }

    /// A forward that names no requester carries no 0x07 — the frame every
    /// released node sends and expects. Keeping the one-hop wire unchanged is
    /// therefore a SENDER discipline: the coordinator sets the field only on
    /// a chained send, every other constructor leaves it `None`.
    #[test]
    fn a_forward_that_names_no_requester_is_unchanged_on_the_wire() {
        let mut f = base_forward();
        f.requester_node_id = None;
        let wire = encode_layer_forward(&f).expect("encode");
        assert!(
            !wire
                .windows(33)
                .any(|w| w[0] == 0x07 && w.len() == 33 && wire.ends_with(w)),
            "no 0x07 trailer when nothing is named"
        );
        let back = decode_layer_forward(&wire).expect("decode");
        assert_eq!(back.requester_node_id, None);
    }

    /// "Who gets the answer" is a routing decision made by somebody else, so
    /// it is authenticated like "who is next": a different reply-to is a
    /// different AAD, and a tampered one fails Poly1305 rather than quietly
    /// sending the tail's result to an attacker's node.
    #[test]
    fn redirecting_the_reply_changes_the_aad() {
        let mut f = base_forward();
        f.chain = vec![crate::types::ChainHop {
            node_id: crate::types::NodeId([7u8; 32]),
            layer_range: (12, 28),
        }];
        f.requester_node_id = Some([0xC0; 32]);
        let honest = super::super::encrypted::build_layer_forward_aad(&f);
        f.requester_node_id = Some([0xBA; 32]);
        let redirected = super::super::encrypted::build_layer_forward_aad(&f);
        assert_ne!(
            honest, redirected,
            "the reply-to must be bound into the AAD"
        );
        // And the AAD is the same bytes the wire carries for these trailers:
        // one writer, three users.
        let mut wire_tail = Vec::new();
        append_chain_trailers(&mut wire_tail, &f);
        assert!(
            redirected.ends_with(&wire_tail),
            "AAD must end with exactly the chain+reply-to bytes the frame carries"
        );
    }

    /// A tree's shape (#134) travels last, after the picture spans; a forward
    /// without one is byte-identical to before; and a trailer naming no rows,
    /// more than `MAX_TREE_ROWS`, or more than the frame holds is REFUSED —
    /// never read as absent, which would check the tree as a chain.
    #[test]
    fn a_tree_shape_survives_the_wire_and_a_malformed_one_is_refused() {
        let mut f = base_forward();
        f.image_spans = vec![crate::types::PromptSpan { start: 1, end: 4 }];
        f.draft_tokens = vec![7, 8, 9];
        f.spec_walk_at_tail = true;
        f.draft_parents = vec![0, 1, 1, 2];
        let bytes = encode_layer_forward(&f).unwrap();
        let back = decode_layer_forward(&bytes).unwrap();
        assert_eq!(back.draft_parents, f.draft_parents);
        assert_eq!(
            back.image_spans, f.image_spans,
            "the trailer before it reads"
        );
        assert_eq!(back.draft_tokens, f.draft_tokens);

        let mut chain = f.clone();
        chain.draft_parents.clear();
        let plain = encode_layer_forward(&chain).unwrap();
        assert_eq!(plain.len(), bytes.len() - (3 + 2 * f.draft_parents.len()));
        assert!(decode_layer_forward(&plain)
            .unwrap()
            .draft_parents
            .is_empty());

        let with_trailer = |n: u16, rows: usize| {
            let mut b = plain.clone();
            b.push(0x10);
            b.extend_from_slice(&n.to_le_bytes());
            b.extend(std::iter::repeat_n(0u8, 2 * rows));
            b
        };
        let most = crate::inference::draft_tree::MAX_TREE_ROWS;
        assert!(
            decode_layer_forward(&with_trailer(0, 0)).is_err(),
            "no rows"
        );
        assert!(
            decode_layer_forward(&with_trailer(most as u16 + 1, most + 1)).is_err(),
            "more rows than a tree may have"
        );
        assert!(
            decode_layer_forward(&with_trailer(4, 3)).is_err(),
            "more rows than the frame holds"
        );
        assert!(
            decode_layer_forward(&bytes[..bytes.len() - 1]).is_err(),
            "cut short"
        );
        assert_eq!(
            decode_layer_forward(&with_trailer(most as u16, most))
                .unwrap()
                .draft_parents
                .len(),
            most
        );
    }

    /// A tree that flows (#134 (b)) names its start after its shape; a tree
    /// without one is byte-identical to before; and a start cut short, or with
    /// no tree beside it, is REFUSED — read as absent, the rows would be read
    /// as a tree of their own, from the wrong position.
    #[test]
    fn a_flowing_trees_start_survives_the_wire_and_a_malformed_one_is_refused() {
        let mut f = base_forward();
        f.spec_logits_requested = true;
        f.spec_walk_at_tail = true;
        f.draft_parents = vec![0, 1, 1, 2, 3];
        f.draft_tree_from = Some(f.index_pos - 3);
        let bytes = encode_layer_forward(&f).unwrap();
        let back = decode_layer_forward(&bytes).unwrap();
        assert_eq!(back.draft_tree_from, f.draft_tree_from);
        assert_eq!(
            back.draft_parents, f.draft_parents,
            "the tree before it reads"
        );

        let mut tree = f.clone();
        tree.draft_tree_from = None;
        let plain = encode_layer_forward(&tree).unwrap();
        assert_eq!(plain.len(), bytes.len() - DRAFT_TREE_FLOW_TRAILER_LEN);
        assert_eq!(decode_layer_forward(&plain).unwrap().draft_tree_from, None);

        // A start with no shape is never written...
        let mut no_tree = f.clone();
        no_tree.draft_parents.clear();
        let shapeless = encode_layer_forward(&no_tree).unwrap();
        assert_eq!(
            decode_layer_forward(&shapeless).unwrap().draft_tree_from,
            None
        );
        // ...and refused where a sender wrote one anyway.
        let mut forged = shapeless.clone();
        forged.push(0x11);
        forged.extend_from_slice(&7u32.to_le_bytes());
        assert!(
            decode_layer_forward(&forged).is_err(),
            "a start with no tree beside it"
        );
        assert!(
            decode_layer_forward(&bytes[..bytes.len() - 1]).is_err(),
            "cut short"
        );
    }

    /// The walk's row of a tree that flows (`0x15`,
    /// `docs/plans/recurrent_flow.md`) goes after every other trailer; a
    /// forward without one is byte-identical to before; and a row cut short,
    /// or with no tree that flows beside it, is REFUSED — read as absent, a
    /// recurrent segment would refuse the tree or keep its checkpoint at the
    /// wrong row.
    #[test]
    fn a_walks_row_survives_the_wire_and_a_malformed_one_is_refused() {
        let mut f = base_forward();
        f.spec_logits_requested = true;
        f.spec_walk_at_tail = true;
        f.draft_parents = vec![0, 1, 1, 2, 3];
        f.draft_tree_from = Some(f.index_pos - 3);
        f.block_rows_wanted = Some(crate::types::BlockRowsWanted {
            layers: vec![2],
            most_rows: 4,
        });
        f.flow_walk = Some(300);
        let bytes = encode_layer_forward(&f).unwrap();
        let back = decode_layer_forward(&bytes).unwrap();
        assert_eq!(back.flow_walk, Some(300));
        assert_eq!(back.draft_tree_from, f.draft_tree_from);
        assert_eq!(
            back.block_rows_wanted, f.block_rows_wanted,
            "the trailer before it reads"
        );

        let mut unwalked = f.clone();
        unwalked.flow_walk = None;
        let plain = encode_layer_forward(&unwalked).unwrap();
        assert_eq!(plain.len(), bytes.len() - FLOW_WALK_TRAILER_LEN);
        assert_eq!(decode_layer_forward(&plain).unwrap().flow_walk, None);

        // A walk with no tree that flows is never written...
        let mut no_flow = f.clone();
        no_flow.draft_tree_from = None;
        let flowless = encode_layer_forward(&no_flow).unwrap();
        assert_eq!(decode_layer_forward(&flowless).unwrap().flow_walk, None);
        // ...and refused where a sender wrote one anyway.
        let mut forged = flowless.clone();
        forged.push(0x15);
        forged.extend_from_slice(&2u16.to_le_bytes());
        assert!(
            decode_layer_forward(&forged).is_err(),
            "a walk with no tree that flows beside it"
        );
        assert!(
            decode_layer_forward(&bytes[..bytes.len() - 1]).is_err(),
            "cut short"
        );
    }

    /// A streamed check's look-ahead (#382) crosses as `0x12` after every
    /// other trailer, a tree's start included; a check without one is
    /// byte-identical to before; and one cut short is REFUSED, never read as
    /// absent.
    #[test]
    fn a_streamed_checks_lookahead_survives_the_wire_and_a_truncated_one_is_refused() {
        let mut f = base_forward();
        f.spec_logits_requested = true;
        f.spec_walk_at_tail = true;
        f.draft_tokens = vec![11, 12];
        f.stream_seq = Some(5);
        f.stream_lookahead = Some(0xDEAD_BEEF);
        let bytes = encode_layer_forward(&f).unwrap();
        let back = decode_layer_forward(&bytes).unwrap();
        assert_eq!(back.stream_lookahead, Some(0xDEAD_BEEF));
        assert_eq!(back.stream_seq, Some(5), "the trailers before it read");
        assert_eq!(back.draft_tokens, f.draft_tokens);

        let mut none = f.clone();
        none.stream_lookahead = None;
        let plain = encode_layer_forward(&none).unwrap();
        assert_eq!(plain.len(), bytes.len() - STREAM_LOOKAHEAD_TRAILER_LEN);
        assert_eq!(decode_layer_forward(&plain).unwrap().stream_lookahead, None);

        // After a tree's start too, the last trailer of all.
        let mut tree = f.clone();
        tree.draft_parents = vec![0, 1, 1];
        tree.draft_tree_from = Some(tree.index_pos - 2);
        let back = decode_layer_forward(&encode_layer_forward(&tree).unwrap()).unwrap();
        assert_eq!(back.draft_tree_from, tree.draft_tree_from);
        assert_eq!(back.stream_lookahead, Some(0xDEAD_BEEF));

        for cut in 1..STREAM_LOOKAHEAD_TRAILER_LEN {
            assert!(
                decode_layer_forward(&bytes[..bytes.len() - cut]).is_err(),
                "cut {cut} bytes short"
            );
        }
    }

    /// A block drafter's ask (#428 stage 3) crosses as `0x14` after every
    /// other trailer, a branch's included; a forward without one is
    /// byte-identical to before; one cut short, naming no layer or more than
    /// its bound is REFUSED — read as absent, the coordinator's drafter would
    /// wait for rows that never come.
    #[test]
    fn a_block_drafters_ask_survives_the_wire_and_a_malformed_one_is_refused() {
        use crate::types::{BlockRowsWanted, StreamBranch};
        let mut f = base_forward();
        f.spec_logits_requested = true;
        f.spec_walk_at_tail = true;
        f.draft_tokens = vec![11, 12];
        f.stream_seq = Some(6);
        f.stream_branch = Some(StreamBranch::AfterSpare { spare: 5 });
        let none = encode_layer_forward(&f).unwrap();
        let mut with = f.clone();
        with.block_rows_wanted = Some(BlockRowsWanted {
            layers: vec![1, 8, 30],
            most_rows: 16,
        });
        let bytes = encode_layer_forward(&with).unwrap();
        assert_eq!(&bytes[..none.len()], &none[..], "after every older trailer");
        assert_eq!(bytes.len(), none.len() + 2 + 4 * 3 + 4);
        let back = decode_layer_forward(&bytes).unwrap();
        assert_eq!(back.block_rows_wanted, with.block_rows_wanted);
        assert_eq!(back.stream_branch, with.stream_branch, "the branch reads");
        assert_eq!(decode_layer_forward(&none).unwrap().block_rows_wanted, None);
        for cut in 1..(2 + 4 * 3 + 4) {
            assert!(
                decode_layer_forward(&bytes[..bytes.len() - cut]).is_err(),
                "cut {cut} bytes short"
            );
        }
        // A forged ask of no layers is refused, and so is one past the bound.
        let mut forged = none.clone();
        forged.extend_from_slice(&[0x14, 0]);
        forged.extend_from_slice(&16u32.to_le_bytes());
        assert!(decode_layer_forward(&forged).is_err(), "no layers");
        let mut forged = none.clone();
        forged.extend_from_slice(&[0x14, (MOST_BLOCK_ROW_LAYERS + 1) as u8]);
        for l in 0..=MOST_BLOCK_ROW_LAYERS as u32 + 1 {
            forged.extend_from_slice(&l.to_le_bytes());
        }
        assert!(decode_layer_forward(&forged).is_err(), "past the bound");
        // The encoder never writes either.
        let mut empty = with.clone();
        empty.block_rows_wanted.as_mut().unwrap().layers.clear();
        assert!(encode_layer_forward(&empty).is_err());
        let mut wide = with;
        wide.block_rows_wanted.as_mut().unwrap().layers =
            (0..=MOST_BLOCK_ROW_LAYERS as u32).collect();
        assert!(encode_layer_forward(&wide).is_err());
    }

    /// A spare restart (#381) and a check built on one each survive the wire
    /// after the look-ahead; a forward with neither is byte-identical to
    /// before; and a branch cut short, or of a kind this build does not know,
    /// is REFUSED — read as absent, a spare would run as an ordinary restart.
    #[test]
    fn a_streamed_checks_branch_survives_the_wire_and_a_malformed_one_is_refused() {
        use crate::types::StreamBranch;
        let mut f = base_forward();
        f.spec_logits_requested = true;
        f.spec_walk_at_tail = true;
        f.draft_tokens = vec![11, 12];
        f.stream_seq = Some(6);
        f.stream_lookahead = Some(13);
        f.truncate_kv_to = Some(f.index_pos);
        let none = encode_layer_forward(&f).unwrap();
        for (branch, len) in [
            (
                StreamBranch::Spare {
                    of: 5,
                    kept: 1,
                    token: 0xDEAD_BEEF,
                },
                STREAM_SPARE_TRAILER_LEN,
            ),
            (
                StreamBranch::AfterSpare { spare: 0xFEED_F00D },
                STREAM_AFTER_SPARE_TRAILER_LEN,
            ),
        ] {
            let mut with = f.clone();
            with.stream_branch = Some(branch);
            let bytes = encode_layer_forward(&with).unwrap();
            assert_eq!(bytes.len(), none.len() + len);
            let back = decode_layer_forward(&bytes).unwrap();
            assert_eq!(back.stream_branch, Some(branch));
            assert_eq!(
                back.stream_lookahead,
                Some(13),
                "the trailer before it reads"
            );
            assert_eq!(back.truncate_kv_to, f.truncate_kv_to);
            for cut in 1..len {
                assert!(
                    decode_layer_forward(&bytes[..bytes.len() - cut]).is_err(),
                    "{branch:?} cut {cut} bytes short"
                );
            }
            let mut unknown = bytes.clone();
            unknown[none.len() + 1] = 2;
            assert!(
                decode_layer_forward(&unknown).is_err(),
                "a kind this build does not know"
            );
        }
        assert_eq!(decode_layer_forward(&none).unwrap().stream_branch, None);
    }
}
