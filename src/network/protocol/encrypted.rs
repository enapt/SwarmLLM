use crate::error::SwarmError;
use crate::types::{LayerForward, ModelId, TensorFormat};

use super::layer_forward::{SPEC_FLAG_LOGITS, SPEC_FLAG_ROWS_MAY_SKIP, SPEC_FLAG_WALK_AT_TAIL};
use super::TENSOR_TAG_ENCRYPTED;

/// Build the AAD bytes for sealing/opening a `LayerForward` activation payload.
///
/// Layout (header — always present):
/// `request_id(16) | sequence_num(4 LE) | index_pos(4 LE) | fmt(1)
/// | layer_start(4 LE) | layer_end(4 LE) | model_id_len(2 LE) | model_id`.
///
/// Layout (tensor-parallel trailer — present iff `tp_meta.is_some()`):
/// `0x02 marker(1) | tp_rank(1) | tp_size(1) | single_layer(4 LE) | phase(1)
/// | pre_embedded(1)`.
///
/// Layout (spec trailer — present iff `!draft_tokens.is_empty() ||
/// spec_logits_requested`):
/// `0x03 marker(1) | spec_flags(1) | num_drafts(2 LE) | drafts(num_drafts × 4 LE)`.
///
/// Layout (kv-truncate trailer — present iff `truncate_kv_to.is_some()`):
/// `0x04 marker(1) | target_len(4 LE)`.
///
/// Trailers are included in the AAD whenever they're emitted on the wire so
/// an active MITM cannot flip `spec_logits_requested` or modify
/// `truncate_kv_to` without invalidating Poly1305. The wire trailers stay
/// cleartext (the worker reads them after decrypt to dispatch correctly),
/// but their values are now authenticated.
///
/// Both the encrypt path (`network/manager/tensors.rs`,
/// `network/pipeline_stream.rs::encode_forward_for_wire`) and the decrypt
/// path (`decode_layer_forward_encrypted`) MUST produce identical bytes;
/// any drift breaks every encrypted forward. Centralising here pins the
/// contract.
///
/// **Wire compatibility:** extending the AAD layout is a protocol bump for
/// encrypted mode, and only for forwards that actually CARRY the trailer being
/// added — a forward without one produces byte-identical AAD across versions.
/// Plaintext mode (`enable_encryption=false`) is unaffected.
///
/// `enable_encryption` **defaults to true**, so "encrypted mode is opt-in" —
/// which this note used to say — is wrong and made every past bump here look
/// cheaper than it was. What actually bounds the 2026-09-14 tp_meta addition is
/// the other side: `inference.tensor_parallel` defaults to FALSE and is
/// documented as "turn this on only for a genuinely large model on a
/// low-latency LAN, after measuring", so the forwards affected are confined to
/// clusters an operator deliberately configured and controls both ends of.
pub fn build_layer_forward_aad(forward: &LayerForward) -> Vec<u8> {
    let model_id_bytes = forward.model_id.0.as_bytes();
    let mut aad = Vec::with_capacity(35 + model_id_bytes.len());
    aad.extend_from_slice(forward.request_id.as_bytes());
    aad.extend_from_slice(&forward.sequence_num.to_le_bytes());
    aad.extend_from_slice(&forward.index_pos.to_le_bytes());
    let fmt_tag: u8 = match forward.format {
        TensorFormat::FP16 => 0,
        TensorFormat::FP32 => 1,
        TensorFormat::INT8 => 2,
    };
    aad.push(fmt_tag);
    let (layer_start, layer_end) = forward.layer_range;
    aad.extend_from_slice(&layer_start.to_le_bytes());
    aad.extend_from_slice(&layer_end.to_le_bytes());
    aad.extend_from_slice(&(model_id_bytes.len() as u16).to_le_bytes());
    aad.extend_from_slice(model_id_bytes);

    // Tensor-parallel trailer (mirror the 0x02 emission gate in
    // `encode_layer_forward_encrypted`). These bytes decide WHICH SLICE of a
    // tensor-parallel layer the receiver computes: `tp_rank`/`tp_size` key the
    // worker's SplitModel cache and drive `pre_split_for_tp`, and
    // `pre_embedded` says whether the payload has already been through the
    // embedding. Left unauthenticated they could be flipped by anything that
    // sees the wire bytes — which on this network includes a RELAY node, a
    // legitimate endpoint of its own transport session that forwards tensor
    // payloads for others (`features::TENSOR_RELAY`). The result is not a
    // failed request but a silently WRONG one: the wrong slice contributes to
    // the AllReduce, or the shapes disagree.
    //
    // This is the one optional trailer that was added to the wire without the
    // hardening pass every other one got (0x03/0x04 in R100, 0x05 with
    // chunking, 0x06/0x07 with chaining). Found by audit 2026-09-14.
    if let Some(ref tp) = forward.tp_meta {
        aad.push(0x02);
        aad.push(tp.tp_rank);
        aad.push(tp.tp_size);
        aad.extend_from_slice(&tp.single_layer.to_le_bytes());
        let phase_byte: u8 = match tp.phase {
            crate::types::TpPhase::Full => 0,
            crate::types::TpPhase::AttnOnly => 1,
            crate::types::TpPhase::FfnOnly => 2,
            crate::types::TpPhase::EmbedOnly => 3,
        };
        aad.push(phase_byte);
        aad.push(if forward.pre_embedded { 1 } else { 0 });
    }

    // Spec trailer fields (mirror `encode_layer_forward[_encrypted]`'s 0x03
    // emission gate exactly — see `protocol/layer_forward.rs`).
    if !forward.draft_tokens.is_empty() || forward.spec_logits_requested {
        aad.push(0x03);
        let flags = super::layer_forward::spec_trailer_flags(forward);
        aad.push(flags);
        // draft_tokens length is u16-bounded by the encoder. The encode
        // helpers reject overlong drafts before AAD is built; we trust
        // that contract here and saturate as a defence-in-depth.
        let n = forward.draft_tokens.len().min(u16::MAX as usize) as u16;
        aad.extend_from_slice(&n.to_le_bytes());
        for t in &forward.draft_tokens {
            aad.extend_from_slice(&t.to_le_bytes());
        }
    }

    // KV-truncate trailer (mirror 0x04 emission gate).
    if let Some(target_len) = forward.truncate_kv_to {
        aad.push(0x04);
        aad.extend_from_slice(&target_len.to_le_bytes());
    }

    // Chunk-meta trailer (mirror 0x05 emission gate). Binds chunk_idx +
    // total_chunks into the AAD so a peer cannot reorder chunks, forge a
    // wrong total, or substitute a chunk from a different transfer without
    // Poly1305 rejecting the open. Mid-chunk frames have `chunk_meta.is_final
    // == false`; the receiver assembles all `total_chunks` frames before
    // dispatching the reassembled activation to the worker.
    if let Some(cm) = forward.chunk_meta {
        aad.push(0x05);
        aad.extend_from_slice(&cm.chunk_idx.to_le_bytes());
        aad.extend_from_slice(&cm.total_chunks.to_le_bytes());
    }

    // Next-hop trailer (mirror 0x06 emission gate). Binds WHO the receiver is
    // being told to forward its output to. Without this in the AAD an active
    // MITM could redirect a segment's activations to a node of its choosing —
    // the activations are sealed, but the routing decision would not be
    // authenticated, and a chained pipeline is exactly a routing decision made
    // by somebody else.
    // Same bytes the wire carries (0x06 chain, then 0x07 reply-to), from the
    // one writer both encoders use — so "who is next" AND "who gets the
    // answer" are authenticated.
    super::layer_forward::append_chain_trailers(&mut aad, forward);
    // The decoded-so-far trailer (0x08). Bound like every other one: it decides
    // how the LAST segment penalises its own repetitions, so anything that could
    // rewrite it could steer the reply.
    super::layer_forward::append_generated_ids_trailer(&mut aad, forward);
    // The pre-embedded trailer (0x09). Bound like the rest: it decides whether
    // the receiver reads the payload as a tensor or tokenises it as text, so
    // flipping it turns a reply into nonsense without touching the seal.
    super::layer_forward::append_pre_embedded_trailer(&mut aad, forward);
    // The sampling trailer (0x0A). Bound like the rest: it decides how the
    // last segment turns logits into a token — rewriting a temperature is
    // steering the reply.
    super::layer_forward::append_sampling_trailer(&mut aad, forward);
    // The coupling trailer (0x0B): which noise the sampler draws with.
    super::layer_forward::append_coupling_trailer(&mut aad, forward);
    // The stream trailer (0x0C): the order the receiver runs this forward in.
    super::layer_forward::append_stream_trailer(&mut aad, forward);
    // The prompt-cache trailer (0x0D): which positions the receiver restores
    // instead of computing.
    super::layer_forward::append_prompt_cache_trailer(&mut aad, forward);
    // The prompt-span trailer (0x0E): whether the receiver starts a prompt
    // pass or continues one.
    super::layer_forward::append_prompt_span_trailer(&mut aad, forward);
    // The image-spans trailer (0x0F): which keys a picture's rows see.
    super::layer_forward::append_image_spans_trailer(&mut aad, forward);
    // The draft-tree trailer (0x10): which rows each guess reads.
    super::layer_forward::append_draft_tree_trailer(&mut aad, forward);
    // The tree-flow trailer (0x11): which cached rows the tree's rows follow,
    // and which position each row's draw fills.
    super::layer_forward::append_draft_tree_flow_trailer(&mut aad, forward);
    // The look-ahead trailer (0x12): which turns after this check the tail
    // may skip as built on a guess it refused (#382).
    super::layer_forward::append_stream_lookahead_trailer(&mut aad, forward);
    // The branch trailer (0x13): whether this check is a spare restart, or
    // built on one, and which (#381).
    super::layer_forward::append_stream_branch_trailer(&mut aad, forward);
    // The block-rows trailer (0x14): which layers' rows the segment answers
    // with, for the coordinator's block drafter (#428).
    super::layer_forward::append_block_rows_wanted_trailer(&mut aad, forward);
    // The walk trailer (0x15): the row a recurrent segment keeps its
    // checkpoint at, in a tree that flows (`docs/plans/recurrent_flow.md`).
    super::layer_forward::append_flow_walk_trailer(&mut aad, forward);
    // The sampling-extras trailer (0x16): `min_p`, `repetition_penalty` and
    // `seed` steer the draw as much as a temperature does.
    super::layer_forward::append_sampling_extras_trailer(&mut aad, forward);
    // The fresh-slice ask (0x17, #574): which copy of the layers serves the
    // forward is the sender's to ask, so it is bound like the rest.
    super::layer_forward::append_fresh_slice_trailer(&mut aad, forward);
    // The opening trailer (0x18, #639): where a segment saves a first
    // conversation's opening for every new one — the sender's to name.
    super::layer_forward::append_prompt_opening_trailer(&mut aad, forward);

    aad
}

pub fn encode_layer_forward_encrypted(
    forward: &LayerForward,
    sealed_activations: Vec<u8>,
) -> Result<Vec<u8>, SwarmError> {
    let sealed_len = sealed_activations.len();
    let model_id_bytes = forward.model_id.0.as_bytes();
    if model_id_bytes.len() > u16::MAX as usize {
        return Err(SwarmError::Network(format!(
            "Model ID too long: {} bytes (max {})",
            model_id_bytes.len(),
            u16::MAX
        )));
    }
    let total = 1 + 25 + 8 + 2 + model_id_bytes.len() + 4 + sealed_len;
    let mut buf = Vec::with_capacity(total);

    buf.push(TENSOR_TAG_ENCRYPTED);
    buf.extend_from_slice(forward.request_id.as_bytes());
    buf.extend_from_slice(&forward.sequence_num.to_le_bytes());
    buf.extend_from_slice(&forward.index_pos.to_le_bytes());
    let fmt_tag: u8 = match forward.format {
        TensorFormat::FP16 => 0,
        TensorFormat::FP32 => 1,
        TensorFormat::INT8 => 2,
    };
    buf.push(fmt_tag);
    // layer_range (required)
    let (layer_start, layer_end) = forward.layer_range;
    buf.extend_from_slice(&layer_start.to_le_bytes());
    buf.extend_from_slice(&layer_end.to_le_bytes());
    // model_id
    buf.extend_from_slice(&(model_id_bytes.len() as u16).to_le_bytes());
    buf.extend_from_slice(model_id_bytes);
    // sealed payload
    buf.extend_from_slice(&(sealed_len as u32).to_le_bytes());
    buf.extend_from_slice(&sealed_activations);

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

    // Optional: speculative trailer (marker 0x03). In encrypted mode, the draft
    // tokens travel in the cleartext trailer — they are not sensitive (they
    // are just candidate IDs). The sealed activations already carry the
    // coordinator's position; drafts ride alongside as plaintext metadata.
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
        let flags = super::layer_forward::spec_trailer_flags(forward);
        buf.push(flags);
        buf.extend_from_slice(&(forward.draft_tokens.len() as u16).to_le_bytes());
        for t in &forward.draft_tokens {
            buf.extend_from_slice(&t.to_le_bytes());
        }
    }

    // Optional: KV truncation trailer (marker 0x04 + target_len(4 LE))
    if let Some(target_len) = forward.truncate_kv_to {
        buf.push(0x04);
        buf.extend_from_slice(&target_len.to_le_bytes());
    }

    // Optional: chunk-meta trailer (marker 0x05 + chunk_idx(4 LE) +
    // total_chunks(4 LE)). Mirrors the plaintext encoder.
    if let Some(cm) = forward.chunk_meta {
        buf.push(0x05);
        buf.extend_from_slice(&cm.chunk_idx.to_le_bytes());
        buf.extend_from_slice(&cm.total_chunks.to_le_bytes());
    }

    // Optional: next-hop trailer (marker 0x06 + node_id(32) + layer_start(4 LE)
    // + layer_end(4 LE)). Mirrors the plaintext encoder, and must be emitted
    // here too or the receiver reconstructs a different AAD and every chained
    // encrypted forward fails to open.
    super::layer_forward::append_chain_trailers(&mut buf, forward);
    super::layer_forward::append_generated_ids_trailer(&mut buf, forward);
    super::layer_forward::append_pre_embedded_trailer(&mut buf, forward);
    super::layer_forward::append_sampling_trailer(&mut buf, forward);
    super::layer_forward::append_coupling_trailer(&mut buf, forward);
    super::layer_forward::append_stream_trailer(&mut buf, forward);
    super::layer_forward::append_prompt_cache_trailer(&mut buf, forward);
    super::layer_forward::append_prompt_span_trailer(&mut buf, forward);
    super::layer_forward::append_image_spans_trailer(&mut buf, forward);
    super::layer_forward::append_draft_tree_trailer(&mut buf, forward);
    super::layer_forward::append_draft_tree_flow_trailer(&mut buf, forward);
    super::layer_forward::append_stream_lookahead_trailer(&mut buf, forward);
    super::layer_forward::append_stream_branch_trailer(&mut buf, forward);
    super::layer_forward::block_rows_wanted_fit(forward)?;
    super::layer_forward::append_block_rows_wanted_trailer(&mut buf, forward);
    super::layer_forward::append_flow_walk_trailer(&mut buf, forward);
    super::layer_forward::append_sampling_extras_trailer(&mut buf, forward);
    super::layer_forward::append_fresh_slice_trailer(&mut buf, forward);
    super::layer_forward::append_prompt_opening_trailer(&mut buf, forward);

    Ok(buf)
}

/// Decode an encrypted tensor envelope.
/// Returns the cleartext header fields (as a LayerForward with empty activations)
/// plus the sealed activation bytes, along with the AAD bytes.
/// The caller must decrypt the sealed bytes using the SessionManager.
pub fn decode_layer_forward_encrypted(
    data: &[u8],
) -> Result<(LayerForward, Vec<u8>, Vec<u8>), SwarmError> {
    // Skip tag byte if present
    let data = if !data.is_empty() && data[0] == TENSOR_TAG_ENCRYPTED {
        &data[1..]
    } else {
        data
    };

    // Header: uuid(16) + seq(4) + idx_pos(4) + fmt(1) + layer_start(4) + layer_end(4) + model_id_len(2) = 35
    if data.len() < 35 {
        return Err(SwarmError::Network(
            "Encrypted tensor envelope too short".to_string(),
        ));
    }

    let request_id = uuid::Uuid::from_bytes(
        data[0..16]
            .try_into()
            .map_err(|_| SwarmError::Network("Invalid UUID".into()))?,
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
    let layer_start = u32::from_le_bytes(
        data[25..29]
            .try_into()
            .map_err(|_| SwarmError::Network("Invalid layer_start".into()))?,
    );
    let layer_end = u32::from_le_bytes(
        data[29..33]
            .try_into()
            .map_err(|_| SwarmError::Network("Invalid layer_end".into()))?,
    );
    let mid_len = u16::from_le_bytes(
        data[33..35]
            .try_into()
            .map_err(|_| SwarmError::Network("Invalid model_id_len".into()))?,
    ) as usize;

    let mid_start = 35;
    if data.len() < mid_start + mid_len + 4 {
        return Err(SwarmError::Network(
            "Encrypted tensor model_id/sealed truncated".to_string(),
        ));
    }
    let model_id_str = std::str::from_utf8(&data[mid_start..mid_start + mid_len])
        .map_err(|_| SwarmError::Network("Invalid model_id UTF-8".into()))?;
    let model_id = ModelId(model_id_str.to_string());

    // The AAD covers the cleartext header AND the post-payload trailers
    // (spec / kv-truncate). We can't slice the bytes here because the
    // trailers come AFTER the sealed payload — we parse them below first,
    // then reconstruct the AAD via `build_layer_forward_aad` on the parsed
    // forward struct so encrypt and decrypt agree byte-for-byte. See the
    // helper's docstring for the layout contract.
    let sealed_len_start = mid_start + mid_len;
    let sealed_len = u32::from_le_bytes(
        data[sealed_len_start..sealed_len_start + 4]
            .try_into()
            .map_err(|_| SwarmError::Network("Invalid sealed_len".into()))?,
    ) as usize;

    let sealed_start = sealed_len_start + 4;
    if data.len() < sealed_start + sealed_len {
        return Err(SwarmError::Network(
            "Encrypted tensor data truncated".to_string(),
        ));
    }

    let sealed = data[sealed_start..sealed_start + sealed_len].to_vec();

    // Optional: tp_meta trailer after sealed data (marker 0x02 + 7 bytes)
    let tp_meta_start = sealed_start + sealed_len;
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

    // Optional: speculative trailer (marker 0x03)
    let (draft_tokens, spec_logits_requested, spec_walk_at_tail, rows_may_skip) =
        if data.len() >= cursor + 4 && data[cursor] == 0x03 {
            let flags = data[cursor + 1];
            let num_drafts = u16::from_le_bytes(
                data[cursor + 2..cursor + 4]
                    .try_into()
                    .map_err(|_| SwarmError::Network("Invalid num_drafts".into()))?,
            ) as usize;
            cursor += 4;
            // R107/R108: shared cap via `super::MAX_DRAFT_TOKENS` so plaintext
            // and encrypted decoders enforce the same bound (see rationale in
            // `network/protocol/mod.rs`).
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

    // Optional: chunk-meta trailer (marker 0x05 + chunk_idx(4 LE) +
    // total_chunks(4 LE)). Mirrored from the plaintext decoder.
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

    // Next-hop trailer (0x06). Read through the same helper the plaintext
    // decoder uses, so the two wire readers cannot drift apart.
    let chain = super::layer_forward::read_chain_trailer(data, &mut cursor);
    let requester_node_id = super::layer_forward::read_reply_to_trailer(data, &mut cursor);
    let generated_ids = super::layer_forward::read_generated_ids_trailer(data, &mut cursor);
    let pre_embedded_trailer = super::layer_forward::read_pre_embedded_trailer(data, &mut cursor);
    // RAW until the AAD below is rebuilt from it — see `read_sampling_trailer`.
    let mut sampling = super::layer_forward::read_sampling_trailer(data, &mut cursor);
    let coupling_seed = super::layer_forward::read_coupling_trailer(data, &mut cursor);
    let stream_seq = super::layer_forward::read_stream_trailer(data, &mut cursor);
    let mut prompt_cache = super::layer_forward::read_prompt_cache_trailer(data, &mut cursor);
    let prompt_span = super::layer_forward::read_prompt_span_trailer(data, &mut cursor);
    let image_spans = super::layer_forward::read_image_spans_trailer(data, &mut cursor);
    let draft_parents = super::layer_forward::read_draft_tree_trailer(data, &mut cursor)?;
    let draft_tree_from = super::layer_forward::read_draft_tree_flow_trailer(
        data,
        &mut cursor,
        !draft_parents.is_empty(),
    )?;
    let stream_lookahead = super::layer_forward::read_stream_lookahead_trailer(data, &mut cursor)?;
    let stream_branch = super::layer_forward::read_stream_branch_trailer(data, &mut cursor)?;
    let block_rows_wanted =
        super::layer_forward::read_block_rows_wanted_trailer(data, &mut cursor)?;
    let flow_walk =
        super::layer_forward::read_flow_walk_trailer(data, &mut cursor, draft_tree_from.is_some())?;
    // RAW too, onto the sampling it extends, until the AAD is rebuilt.
    super::layer_forward::read_sampling_extras_trailer(data, &mut cursor, sampling.as_mut())?;
    let fresh_slice = super::layer_forward::read_fresh_slice_trailer(data, &mut cursor);
    super::layer_forward::read_prompt_opening_trailer(data, &mut cursor, prompt_cache.as_mut())?;
    let _ = cursor;

    let mut forward = LayerForward {
        request_id,
        sequence_num,
        index_pos,
        activations: vec![], // Will be filled after decryption
        format,
        model_id,
        layer_range: (layer_start, layer_end),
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
    };

    // Reconstruct AAD from the parsed forward via the helper. This MUST
    // match the bytes the encrypt path passed to `session_manager.seal`.
    // The trailer fields (`spec_logits_requested`, `draft_tokens`,
    // `truncate_kv_to`) are now authenticated — flipping them on the wire
    // invalidates Poly1305 even though they ride as cleartext metadata.
    let aad = build_layer_forward_aad(&forward);
    // Now, and not before: the AAD must be rebuilt from the bytes as SENT.
    if let Some(s) = forward.sampling.as_mut() {
        crate::api::clamp_peer_sampling(s);
    }

    Ok((forward, sealed, aad))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{LayerForward, ModelId, TensorFormat, TensorParallelMeta, TpPhase};

    pub(super) fn base_forward() -> LayerForward {
        LayerForward {
            request_id: uuid::Uuid::from_u128(0xDEAD_BEEF_CAFE_F00D_1122_3344_5566_7788),
            sequence_num: 5,
            index_pos: 11,
            activations: vec![],
            format: TensorFormat::FP32,
            model_id: ModelId("qwen2.5-7b".into()),
            layer_range: (4, 12),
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

    #[test]
    fn encrypted_envelope_preserves_spec_trailers() {
        // Locks down the Task-1 claim: encode_layer_forward_encrypted /
        // decode_layer_forward_encrypted preserve all spec trailers
        // (draft_tokens marker 0x03, truncate_kv_to marker 0x04). Without
        // this, lifting the speculative_common_eligible enable_encryption
        // gate would silently corrupt verify rounds when encryption is on.
        let mut orig = base_forward();
        orig.draft_tokens = vec![100, 200, 300, 400, 500];
        orig.spec_logits_requested = true;
        orig.truncate_kv_to = Some(42);

        let sealed = vec![0u8; 256];
        let bytes = encode_layer_forward_encrypted(&orig, sealed.clone()).unwrap();
        let (decoded, sealed_out, _aad) = decode_layer_forward_encrypted(&bytes).unwrap();

        assert_eq!(decoded.request_id, orig.request_id);
        assert_eq!(decoded.sequence_num, orig.sequence_num);
        assert_eq!(decoded.index_pos, orig.index_pos);
        assert_eq!(decoded.layer_range, orig.layer_range);
        assert_eq!(decoded.model_id, orig.model_id);
        assert_eq!(decoded.draft_tokens, orig.draft_tokens);
        assert!(decoded.spec_logits_requested);
        assert_eq!(decoded.truncate_kv_to, Some(42));
        assert_eq!(sealed_out, sealed);
    }

    #[test]
    fn encrypted_envelope_preserves_tp_meta_alongside_spec() {
        // Belt-and-braces: tp_meta + spec trailers + kv_truncate all set.
        // The decoder scans trailers in marker order; adjacency must not
        // confuse the parser.
        let mut orig = base_forward();
        orig.tp_meta = Some(TensorParallelMeta {
            tp_rank: 2,
            tp_size: 4,
            single_layer: 7,
            phase: TpPhase::AttnOnly,
        });
        orig.pre_embedded = true;
        orig.draft_tokens = vec![1, 2, 3];
        orig.spec_logits_requested = true;
        orig.truncate_kv_to = Some(99);

        let sealed = vec![0xABu8; 64];
        let bytes = encode_layer_forward_encrypted(&orig, sealed).unwrap();
        let (decoded, _sealed, _aad) = decode_layer_forward_encrypted(&bytes).unwrap();

        let tp = decoded.tp_meta.expect("tp_meta should round-trip");
        assert_eq!(tp.tp_rank, 2);
        assert_eq!(tp.tp_size, 4);
        assert_eq!(tp.single_layer, 7);
        assert!(matches!(tp.phase, TpPhase::AttnOnly));
        assert!(decoded.pre_embedded);
        assert_eq!(decoded.draft_tokens, vec![1, 2, 3]);
        assert!(decoded.spec_logits_requested);
        assert_eq!(decoded.truncate_kv_to, Some(99));
    }

    #[test]
    fn aad_helper_matches_inline_layout() {
        // build_layer_forward_aad is the documented single source of truth
        // (see .claude/rules/arch-network.md § Centralised Wire-Format
        // Helpers). The encrypt path in network/manager/tensors.rs and the
        // decode path in this file MUST produce byte-identical AAD; pin
        // the layout here so a refactor that subtly drifts the order
        // breaks at unit-test time, not at the wire.
        let mut forward = base_forward();
        forward.sequence_num = 0x1122_3344;
        forward.index_pos = 0x5566_7788;
        forward.format = TensorFormat::INT8;
        forward.layer_range = (0xAABB_CCDD, 0xEEFF_0011);

        let aad = build_layer_forward_aad(&forward);
        // Layout: uuid(16) + seq(4 LE) + idx(4 LE) + fmt(1) + ls(4 LE) + le(4 LE) + mid_len(2 LE) + mid_bytes
        let mid_bytes = forward.model_id.0.as_bytes();
        assert_eq!(aad.len(), 35 + mid_bytes.len());
        assert_eq!(&aad[0..16], forward.request_id.as_bytes());
        assert_eq!(&aad[16..20], &0x1122_3344u32.to_le_bytes());
        assert_eq!(&aad[20..24], &0x5566_7788u32.to_le_bytes());
        assert_eq!(aad[24], 2); // INT8 fmt tag
        assert_eq!(&aad[25..29], &0xAABB_CCDDu32.to_le_bytes());
        assert_eq!(&aad[29..33], &0xEEFF_0011u32.to_le_bytes());
        assert_eq!(&aad[33..35], &(mid_bytes.len() as u16).to_le_bytes());
        assert_eq!(&aad[35..], mid_bytes);
    }

    #[test]
    fn encrypted_envelope_preserves_spec_logits_requested_with_empty_drafts() {
        // Regression test: build_spec_verify_forward intentionally sets
        // draft_tokens=[] (the IDs ride in `activations` for the DSD verify
        // path). The encoder MUST still emit the 0x03 trailer so
        // spec_logits_requested=true survives the round-trip; otherwise
        // the receiver computes want_spec_output=false and the last
        // segment never returns spec_logits, breaking DSD entirely.
        let mut orig = base_forward();
        orig.draft_tokens = Vec::new();
        orig.spec_logits_requested = true;

        let bytes = encode_layer_forward_encrypted(&orig, vec![0u8; 32]).unwrap();
        let (decoded, _sealed, _aad) = decode_layer_forward_encrypted(&bytes).unwrap();
        assert!(decoded.draft_tokens.is_empty());
        assert!(
            decoded.spec_logits_requested,
            "spec_logits_requested must survive encrypted round-trip when draft_tokens is empty"
        );
    }

    #[test]
    fn a_walk_at_the_tail_is_sealed_and_survives_the_encrypted_frame() {
        let mut orig = base_forward();
        orig.draft_tokens = vec![7, 8];
        orig.spec_logits_requested = true;
        orig.spec_walk_at_tail = true;
        let bytes = encode_layer_forward_encrypted(&orig, vec![0u8; 32]).unwrap();
        let (decoded, _sealed, aad) = decode_layer_forward_encrypted(&bytes).unwrap();
        assert!(decoded.spec_walk_at_tail);
        // The receiver's AAD is rebuilt from what it parsed; it must equal the
        // sender's, or the seal fails as if the key were wrong.
        assert_eq!(aad, build_layer_forward_aad(&orig));
        // And the bit is bound: the same forward without it has a different AAD,
        // so a relay flipping it in the cleartext trailer breaks the seal.
        let mut unwalked = orig.clone();
        unwalked.spec_walk_at_tail = false;
        assert_ne!(
            build_layer_forward_aad(&unwalked),
            build_layer_forward_aad(&orig)
        );
    }

    #[test]
    fn skipped_rows_taken_are_sealed_and_survive_the_encrypted_frame() {
        let mut orig = base_forward();
        orig.draft_tokens = vec![7, 8];
        orig.spec_logits_requested = true;
        orig.spec_walk_at_tail = true;
        orig.rows_may_skip = true;
        let bytes = encode_layer_forward_encrypted(&orig, vec![0u8; 32]).unwrap();
        let (decoded, _sealed, aad) = decode_layer_forward_encrypted(&bytes).unwrap();
        assert!(decoded.rows_may_skip);
        assert_eq!(aad, build_layer_forward_aad(&orig));
        // Bound: a relay clearing the bit breaks the seal.
        let mut whole = orig.clone();
        whole.rows_may_skip = false;
        assert_ne!(
            build_layer_forward_aad(&whole),
            build_layer_forward_aad(&orig)
        );
    }

    #[test]
    fn a_coupling_seed_is_sealed_and_survives_the_encrypted_frame() {
        let mut orig = base_forward();
        orig.coupling_seed = Some(42);
        let bytes = encode_layer_forward_encrypted(&orig, vec![0u8; 32]).unwrap();
        let (decoded, _sealed, aad) = decode_layer_forward_encrypted(&bytes).unwrap();
        assert_eq!(decoded.coupling_seed, Some(42));
        assert_eq!(aad, build_layer_forward_aad(&orig));
        let mut other = orig.clone();
        other.coupling_seed = Some(43);
        assert_ne!(
            build_layer_forward_aad(&other),
            aad,
            "a relay must not swap the noise"
        );
    }

    /// The number decides the order the receiver runs a stream in, so it is
    /// sealed: a relay that renumbers a chunk breaks the seal.
    #[test]
    fn a_stream_number_is_sealed_and_survives_the_encrypted_frame() {
        let mut orig = base_forward();
        orig.stream_seq = Some(3);
        let bytes = encode_layer_forward_encrypted(&orig, vec![0u8; 32]).unwrap();
        let (decoded, _sealed, aad) = decode_layer_forward_encrypted(&bytes).unwrap();
        assert_eq!(decoded.stream_seq, Some(3));
        assert_eq!(aad, build_layer_forward_aad(&orig));
        let mut other = orig.clone();
        other.stream_seq = Some(4);
        assert_ne!(
            build_layer_forward_aad(&other),
            aad,
            "a relay must not renumber a chunk"
        );
        other.stream_seq = None;
        assert_ne!(build_layer_forward_aad(&other), aad);
    }

    /// FUTURE_WORK #10: the hint rides the encrypted frame and is sealed — a
    /// relay that moved `resume_at` would make a segment restore positions it
    /// was also sent, or skip ones it was not.
    #[test]
    fn a_prompt_cache_hint_is_sealed_and_survives_the_encrypted_frame() {
        let mut orig = base_forward();
        orig.stream_seq = Some(3);
        orig.prompt_cache = Some(crate::types::PromptCacheHint {
            block_tokens: 64,
            keys: vec![[9u8; 32], [8u8; 32]],
            resume_at: 64,
            opening_blocks: 0,
        });
        let bytes = encode_layer_forward_encrypted(&orig, vec![0u8; 32]).unwrap();
        let (decoded, _sealed, aad) = decode_layer_forward_encrypted(&bytes).unwrap();
        assert_eq!(decoded.prompt_cache, orig.prompt_cache);
        assert_eq!(decoded.stream_seq, Some(3));
        assert_eq!(aad, build_layer_forward_aad(&orig));
        let mut other = orig.clone();
        other.prompt_cache.as_mut().unwrap().resume_at = 128;
        assert_ne!(
            build_layer_forward_aad(&other),
            aad,
            "a relay must not move the resume point"
        );
        other.prompt_cache.as_mut().unwrap().resume_at = 64;
        other.prompt_cache.as_mut().unwrap().keys[1] = [7u8; 32];
        assert_ne!(build_layer_forward_aad(&other), aad, "nor swap a key");
        other.prompt_cache = None;
        assert_ne!(build_layer_forward_aad(&other), aad);
        // #639: a first conversation's opening rides sealed too.
        let mut opening = orig.clone();
        opening.prompt_cache.as_mut().unwrap().opening_blocks = 1;
        let bytes = encode_layer_forward_encrypted(&opening, vec![0u8; 32]).unwrap();
        let (decoded, _sealed, with_opening) = decode_layer_forward_encrypted(&bytes).unwrap();
        assert_eq!(decoded.prompt_cache, opening.prompt_cache);
        assert_eq!(with_opening, build_layer_forward_aad(&opening));
        assert_ne!(
            with_opening, aad,
            "a relay must not add or move the opening"
        );
    }

    /// A piece of a prompt pass (#171): the span survives the encrypted frame
    /// beside the trailers before it, and is sealed — a relay that moved a
    /// piece's span would make the receiver start a pass it should continue.
    #[test]
    fn a_prompt_span_is_sealed_and_survives_the_encrypted_frame() {
        let mut orig = base_forward();
        orig.stream_seq = Some(3);
        orig.prompt_cache = Some(crate::types::PromptCacheHint {
            block_tokens: 64,
            keys: vec![[9u8; 32]],
            resume_at: 0,
            opening_blocks: 0,
        });
        orig.prompt_span = Some(crate::types::PromptSpan {
            start: 0,
            end: 2048,
        });
        let bytes = encode_layer_forward_encrypted(&orig, vec![0u8; 32]).unwrap();
        let (decoded, _sealed, aad) = decode_layer_forward_encrypted(&bytes).unwrap();
        assert_eq!(decoded.prompt_span, orig.prompt_span);
        assert_eq!(decoded.prompt_cache, orig.prompt_cache);
        assert_eq!(decoded.stream_seq, Some(3));
        assert_eq!(aad, build_layer_forward_aad(&orig));
        let mut other = orig.clone();
        other.prompt_span.as_mut().unwrap().start = 512;
        assert_ne!(
            build_layer_forward_aad(&other),
            aad,
            "a relay must not move the start"
        );
        other.prompt_span = None;
        assert_ne!(build_layer_forward_aad(&other), aad);
    }

    /// A prompt pass over pictures whose rows attend both ways (#115 (2b)):
    /// the spans survive the encrypted frame and are sealed — a relay that
    /// moved one would have a picture's rows read with the text beside it.
    #[test]
    fn picture_spans_are_sealed_and_survive_the_encrypted_frame() {
        let mut orig = base_forward();
        orig.image_spans = vec![crate::types::PromptSpan { start: 5, end: 261 }];
        let bytes = encode_layer_forward_encrypted(&orig, vec![0u8; 32]).unwrap();
        let (decoded, _sealed, aad) = decode_layer_forward_encrypted(&bytes).unwrap();
        assert_eq!(decoded.image_spans, orig.image_spans);
        assert_eq!(aad, build_layer_forward_aad(&orig));
        let mut other = orig.clone();
        other.image_spans[0].end = 262;
        assert_ne!(
            build_layer_forward_aad(&other),
            aad,
            "a relay must not move a picture's end"
        );
        other.image_spans.clear();
        assert_ne!(build_layer_forward_aad(&other), aad, "nor drop it");
    }

    /// A tree's shape (#134) decides which rows each guess reads, so it is
    /// sealed like the guesses: reshaped or dropped on the way, the frame no
    /// longer opens — a tree read as a chain answers plausibly and wrongly.
    #[test]
    fn a_tree_shape_is_sealed_and_survives_the_encrypted_frame() {
        let mut orig = base_forward();
        orig.draft_tokens = vec![7, 8, 9];
        orig.spec_walk_at_tail = true;
        orig.draft_parents = vec![0, 1, 1, 2];
        let bytes = encode_layer_forward_encrypted(&orig, vec![0u8; 32]).unwrap();
        let (decoded, _sealed, aad) = decode_layer_forward_encrypted(&bytes).unwrap();
        assert_eq!(decoded.draft_parents, orig.draft_parents);
        assert_eq!(decoded.draft_tokens, orig.draft_tokens);
        assert_eq!(aad, build_layer_forward_aad(&orig));
        let mut other = orig.clone();
        other.draft_parents = vec![0, 1, 2, 3];
        assert_ne!(
            build_layer_forward_aad(&other),
            aad,
            "a relay must not reshape the tree"
        );
        other.draft_parents.clear();
        assert_ne!(build_layer_forward_aad(&other), aad, "nor drop it");
    }

    /// Where a tree that flows starts (#134 (b)) decides which cached rows its
    /// rows follow and which position each draw fills, so it is sealed with
    /// the shape: moved or dropped on the way, the frame no longer opens.
    #[test]
    fn a_flowing_trees_start_is_sealed_and_survives_the_encrypted_frame() {
        let mut orig = base_forward();
        orig.spec_logits_requested = true;
        orig.spec_walk_at_tail = true;
        orig.draft_parents = vec![0, 1, 1, 2, 3, 3];
        orig.draft_tree_from = Some(orig.index_pos - 4);
        let bytes = encode_layer_forward_encrypted(&orig, vec![0u8; 32]).unwrap();
        let (decoded, _sealed, aad) = decode_layer_forward_encrypted(&bytes).unwrap();
        assert_eq!(decoded.draft_tree_from, orig.draft_tree_from);
        assert_eq!(decoded.draft_parents, orig.draft_parents);
        assert_eq!(aad, build_layer_forward_aad(&orig));
        let mut other = orig.clone();
        other.draft_tree_from = Some(orig.index_pos - 3);
        assert_ne!(
            build_layer_forward_aad(&other),
            aad,
            "a relay must not move the tree's start"
        );
        other.draft_tree_from = None;
        assert_ne!(build_layer_forward_aad(&other), aad, "nor drop it");
    }

    /// The walk's row of a tree that flows (`docs/plans/recurrent_flow.md`)
    /// decides where every recurrent segment keeps its checkpoint, so it is
    /// sealed with the tree: moved or dropped on the way, the frame no longer
    /// opens.
    #[test]
    fn a_walks_row_is_sealed_and_survives_the_encrypted_frame() {
        let mut orig = base_forward();
        orig.spec_logits_requested = true;
        orig.spec_walk_at_tail = true;
        orig.draft_parents = vec![0, 1, 1, 2, 3, 3];
        orig.draft_tree_from = Some(orig.index_pos - 4);
        orig.flow_walk = Some(2);
        let bytes = encode_layer_forward_encrypted(&orig, vec![0u8; 32]).unwrap();
        let (decoded, _sealed, aad) = decode_layer_forward_encrypted(&bytes).unwrap();
        assert_eq!(decoded.flow_walk, Some(2));
        assert_eq!(aad, build_layer_forward_aad(&orig));
        let mut other = orig.clone();
        other.flow_walk = Some(1);
        assert_ne!(
            build_layer_forward_aad(&other),
            aad,
            "a relay must not move the walk"
        );
        other.flow_walk = None;
        assert_ne!(build_layer_forward_aad(&other), aad, "nor drop it");
    }

    /// The ask for a range loaded on its own (#574) decides which copy of the
    /// layers serves the forward, so it is sealed: dropped or added on the
    /// way, the frame no longer opens. It is the LAST trailer, behind the
    /// sampling extras, in the encrypted frame and the plain one alike, and a
    /// frame without it reads as no ask.
    #[test]
    fn a_fresh_slice_ask_is_sealed_and_survives_both_frames() {
        let mut orig = base_forward();
        orig.sampling = Some(crate::types::SamplingParams {
            temperature: 0.7,
            min_p: 0.05,
            seed: Some(3),
            ..Default::default()
        });
        orig.fresh_slice = true;
        let bytes = encode_layer_forward_encrypted(&orig, vec![0u8; 32]).unwrap();
        assert_eq!(bytes.last(), Some(&0x17), "last, after the extras");
        let (decoded, _sealed, aad) = decode_layer_forward_encrypted(&bytes).unwrap();
        assert!(decoded.fresh_slice);
        assert_eq!(decoded.sampling.unwrap().seed, Some(3), "0x16 still reads");
        assert_eq!(aad, build_layer_forward_aad(&orig));
        let mut other = orig.clone();
        other.fresh_slice = false;
        assert_ne!(
            build_layer_forward_aad(&other),
            aad,
            "a relay must not drop the ask"
        );
        let unasked = encode_layer_forward_encrypted(&other, vec![0u8; 32]).unwrap();
        assert_eq!(unasked.len() + 1, bytes.len(), "no ask, no byte");
        assert!(
            !decode_layer_forward_encrypted(&unasked)
                .unwrap()
                .0
                .fresh_slice
        );

        let plain = crate::network::protocol::encode_layer_forward(&orig).unwrap();
        assert_eq!(plain.last(), Some(&0x17));
        assert!(
            crate::network::protocol::decode_layer_forward(&plain)
                .unwrap()
                .fresh_slice
        );
        let plain_unasked = crate::network::protocol::encode_layer_forward(&other).unwrap();
        assert!(
            !crate::network::protocol::decode_layer_forward(&plain_unasked)
                .unwrap()
                .fresh_slice
        );
    }

    /// A streamed check's look-ahead (#382) decides which of the stream's
    /// later turns the tail skips, so it is sealed: changed, added or dropped
    /// on the way, the frame no longer opens.
    #[test]
    fn a_streamed_checks_lookahead_is_sealed_and_survives_the_encrypted_frame() {
        let mut orig = base_forward();
        orig.spec_logits_requested = true;
        orig.spec_walk_at_tail = true;
        orig.draft_tokens = vec![11, 12];
        orig.stream_seq = Some(9);
        orig.stream_lookahead = Some(42);
        let bytes = encode_layer_forward_encrypted(&orig, vec![0u8; 32]).unwrap();
        let (decoded, _sealed, aad) = decode_layer_forward_encrypted(&bytes).unwrap();
        assert_eq!(decoded.stream_lookahead, Some(42));
        assert_eq!(decoded.stream_seq, Some(9));
        assert_eq!(aad, build_layer_forward_aad(&orig));
        let mut other = orig.clone();
        other.stream_lookahead = Some(43);
        assert_ne!(
            build_layer_forward_aad(&other),
            aad,
            "a relay must not change the look-ahead"
        );
        other.stream_lookahead = None;
        assert_ne!(build_layer_forward_aad(&other), aad, "nor drop it");
        let mut none = orig.clone();
        none.stream_lookahead = None;
        let (decoded, _, _) = decode_layer_forward_encrypted(
            &encode_layer_forward_encrypted(&none, vec![0u8; 32]).unwrap(),
        )
        .unwrap();
        assert_eq!(decoded.stream_lookahead, None, "absent reads absent");
    }

    /// A streamed check's branch (#381) decides whether the tail runs it at
    /// all, and on which rows, so it is sealed: changed, added or dropped on
    /// the way, the frame no longer opens.
    #[test]
    fn a_streamed_checks_branch_is_sealed_and_survives_the_encrypted_frame() {
        use crate::types::StreamBranch;
        let mut orig = base_forward();
        orig.spec_logits_requested = true;
        orig.spec_walk_at_tail = true;
        orig.draft_tokens = vec![11, 12];
        orig.stream_seq = Some(9);
        orig.truncate_kv_to = Some(orig.index_pos);
        orig.stream_branch = Some(StreamBranch::Spare {
            of: 8,
            kept: 1,
            token: 42,
        });
        let bytes = encode_layer_forward_encrypted(&orig, vec![0u8; 32]).unwrap();
        let (decoded, _sealed, aad) = decode_layer_forward_encrypted(&bytes).unwrap();
        assert_eq!(decoded.stream_branch, orig.stream_branch);
        assert_eq!(aad, build_layer_forward_aad(&orig));
        let mut other = orig.clone();
        other.stream_branch = Some(StreamBranch::Spare {
            of: 8,
            kept: 1,
            token: 43,
        });
        assert_ne!(
            build_layer_forward_aad(&other),
            aad,
            "a relay must not change the token a spare waits for"
        );
        other.stream_branch = Some(StreamBranch::AfterSpare { spare: 8 });
        assert_ne!(build_layer_forward_aad(&other), aad, "nor its kind");
        other.stream_branch = None;
        assert_ne!(
            build_layer_forward_aad(&other),
            aad,
            "nor drop it, which would make the spare an ordinary restart"
        );
        let mut none = orig.clone();
        none.stream_branch = None;
        let (decoded, _, _) = decode_layer_forward_encrypted(
            &encode_layer_forward_encrypted(&none, vec![0u8; 32]).unwrap(),
        )
        .unwrap();
        assert_eq!(decoded.stream_branch, None, "absent reads absent");
    }

    /// A block drafter's ask (#428 stage 3) decides which layers' rows the
    /// segment sends back and how many, so it is sealed: changed, added or
    /// dropped on the way, the frame no longer opens.
    #[test]
    fn a_block_drafters_ask_is_sealed_and_survives_the_encrypted_frame() {
        use crate::types::BlockRowsWanted;
        let mut orig = base_forward();
        orig.spec_logits_requested = true;
        orig.draft_tokens = vec![11, 12];
        orig.block_rows_wanted = Some(BlockRowsWanted {
            layers: vec![1, 8, 30],
            most_rows: 3,
        });
        let bytes = encode_layer_forward_encrypted(&orig, vec![0u8; 32]).unwrap();
        let (decoded, _sealed, aad) = decode_layer_forward_encrypted(&bytes).unwrap();
        assert_eq!(decoded.block_rows_wanted, orig.block_rows_wanted);
        assert_eq!(aad, build_layer_forward_aad(&orig));
        let mut other = orig.clone();
        other.block_rows_wanted.as_mut().unwrap().most_rows = 64;
        assert_ne!(
            build_layer_forward_aad(&other),
            aad,
            "a relay must not change how many rows come back"
        );
        other.block_rows_wanted.as_mut().unwrap().most_rows = 3;
        other.block_rows_wanted.as_mut().unwrap().layers = vec![1, 8, 31];
        assert_ne!(build_layer_forward_aad(&other), aad, "nor which layers");
        other.block_rows_wanted = None;
        assert_ne!(build_layer_forward_aad(&other), aad, "nor drop it");
        let mut none = orig.clone();
        none.block_rows_wanted = None;
        let (decoded, _, _) = decode_layer_forward_encrypted(
            &encode_layer_forward_encrypted(&none, vec![0u8; 32]).unwrap(),
        )
        .unwrap();
        assert_eq!(decoded.block_rows_wanted, None, "absent reads absent");
        let mut empty = orig;
        empty.block_rows_wanted.as_mut().unwrap().layers.clear();
        assert!(encode_layer_forward_encrypted(&empty, vec![0u8; 32]).is_err());
    }

    #[test]
    fn aad_includes_spec_trailer_when_emitted() {
        // Spec trailer fields MUST be in the AAD whenever they're emitted on
        // the wire. The presence/length of the spec trailer in AAD is gated
        // by the same condition the encoder uses for the 0x03 wire trailer:
        // `!draft_tokens.is_empty() || spec_logits_requested`.
        let mut forward = base_forward();
        forward.draft_tokens = vec![100, 200, 300];
        forward.spec_logits_requested = true;

        let aad = build_layer_forward_aad(&forward);
        let mid_bytes = forward.model_id.0.as_bytes();
        let header_end = 35 + mid_bytes.len();
        // Header byte length: 35 + mid_bytes.len()
        // Spec trailer: 1 (marker) + 1 (flags) + 2 (num_drafts) + 3*4 (drafts) = 16
        assert_eq!(aad.len(), header_end + 16);
        assert_eq!(aad[header_end], 0x03);
        assert_eq!(aad[header_end + 1], 1); // spec_logits_requested flag
        assert_eq!(&aad[header_end + 2..header_end + 4], &3u16.to_le_bytes(),);
        assert_eq!(&aad[header_end + 4..header_end + 8], &100u32.to_le_bytes(),);
    }

    #[test]
    fn aad_includes_kv_truncate_when_set() {
        let mut forward = base_forward();
        forward.truncate_kv_to = Some(0xCAFE_BABE);

        let aad = build_layer_forward_aad(&forward);
        let mid_bytes = forward.model_id.0.as_bytes();
        let header_end = 35 + mid_bytes.len();
        // KV-truncate trailer: 1 (marker) + 4 (target_len) = 5
        assert_eq!(aad.len(), header_end + 5);
        assert_eq!(aad[header_end], 0x04);
        assert_eq!(
            &aad[header_end + 1..header_end + 5],
            &0xCAFE_BABEu32.to_le_bytes(),
        );
    }

    #[test]
    fn aad_omits_trailers_when_absent() {
        // When neither spec nor kv_truncate trailers are emitted, the AAD
        // is just the header bytes (preserves backward-compat for the
        // common no-trailer case).
        let forward = base_forward();
        let aad = build_layer_forward_aad(&forward);
        let mid_bytes = forward.model_id.0.as_bytes();
        assert_eq!(aad.len(), 35 + mid_bytes.len());
    }

    #[test]
    fn aad_authenticates_spec_logits_requested_flip() {
        // Lock down the security claim: an attacker who flips
        // `spec_logits_requested` on the wire MUST produce a different AAD
        // than the one the sender used to seal. The encoder's spec trailer
        // is cleartext (so the worker can read it without decrypting), but
        // the value is now in the AAD, so MITM tampering invalidates the
        // Poly1305 tag.
        //
        // This test compares the helper's output for two LayerForwards
        // that differ only in `spec_logits_requested` and asserts the AAD
        // bytes diverge. Decrypt-side enforcement is exercised by
        // `decode_layer_forward_encrypted` calling `build_layer_forward_aad`
        // on the parsed forward — see the matching round-trip test.
        let mut a = base_forward();
        a.spec_logits_requested = true;
        let aad_a = build_layer_forward_aad(&a);

        let mut b = a.clone();
        b.spec_logits_requested = false;
        let aad_b = build_layer_forward_aad(&b);

        assert_ne!(
            aad_a, aad_b,
            "flipping spec_logits_requested MUST change AAD bytes"
        );
    }

    #[test]
    fn aad_authenticates_truncate_kv_to_change() {
        let mut a = base_forward();
        a.truncate_kv_to = Some(42);
        let aad_a = build_layer_forward_aad(&a);

        let mut b = a.clone();
        b.truncate_kv_to = Some(43);
        let aad_b = build_layer_forward_aad(&b);

        assert_ne!(
            aad_a, aad_b,
            "modifying truncate_kv_to MUST change AAD bytes"
        );
    }

    #[test]
    fn encrypted_envelope_rejects_truncated_input() {
        let orig = base_forward();
        let bytes = encode_layer_forward_encrypted(&orig, vec![0u8; 32]).unwrap();
        // Lop off most of the payload — decoder must error, not panic.
        assert!(decode_layer_forward_encrypted(&bytes[..10]).is_err());
    }

    // --- R139 Phase A-rev: chunk-meta in encrypted envelope ---------------

    #[test]
    fn encrypted_envelope_preserves_chunk_meta() {
        let mut orig = base_forward();
        orig.chunk_meta = Some(crate::types::ChunkMeta {
            chunk_idx: 2,
            total_chunks: 5,
        });
        let sealed = vec![0u8; 256];
        let bytes = encode_layer_forward_encrypted(&orig, sealed.clone()).unwrap();
        let (decoded, sealed_out, _aad) = decode_layer_forward_encrypted(&bytes).unwrap();
        assert_eq!(decoded.chunk_meta, orig.chunk_meta);
        assert_eq!(sealed_out, sealed);
    }

    /// **The defect (2026-09-21): the decoded-so-far ids never reached the
    /// wire.** Both binary encoders built a frame without them and both
    /// decoders set the field empty, so a distributed request carrying
    /// `frequency_penalty` or `presence_penalty` had them silently dropped
    /// whenever the segment that SAMPLES was remote —
    /// `sampling::apply_repetition_penalties` returns immediately on an empty
    /// list. The caller asked for less repetition and got none.
    #[test]
    fn encrypted_envelope_preserves_the_decoded_so_far_ids() {
        let mut orig = base_forward();
        orig.generated_ids = vec![9, 8, 7, 6, 5];
        let bytes = encode_layer_forward_encrypted(&orig, vec![0u8; 64]).unwrap();
        let (decoded, _sealed, _aad) = decode_layer_forward_encrypted(&bytes).unwrap();
        assert_eq!(
            decoded.generated_ids, orig.generated_ids,
            "without these the sampling segment applies no penalty at all"
        );
    }

    /// The trailer sits after the chaining ones, so a forward carrying both
    /// must still read both. Adjacency is where a positional parser breaks.
    #[test]
    fn the_ids_trailer_survives_beside_a_chain() {
        let mut orig = base_forward();
        orig.chain = vec![crate::types::ChainHop {
            node_id: crate::types::NodeId([4u8; 32]),
            layer_range: (8, 16),
        }];
        orig.requester_node_id = Some([2u8; 32]);
        orig.generated_ids = vec![11, 22, 33];
        let bytes = encode_layer_forward_encrypted(&orig, vec![0u8; 32]).unwrap();
        let (decoded, _sealed, _aad) = decode_layer_forward_encrypted(&bytes).unwrap();
        assert_eq!(decoded.chain, orig.chain);
        assert_eq!(decoded.requester_node_id, orig.requester_node_id);
        assert_eq!(decoded.generated_ids, orig.generated_ids);
    }

    /// Bound into the AAD like every other trailer: these decide how the last
    /// segment penalises its own repetitions, so anything able to rewrite them
    /// could steer the reply without touching the sealed activations.
    #[test]
    fn aad_authenticates_the_decoded_so_far_ids() {
        let mut a = base_forward();
        a.generated_ids = vec![1, 2, 3];
        let aad_a = build_layer_forward_aad(&a);

        let mut b = a.clone();
        b.generated_ids = vec![1, 2, 4];
        assert_ne!(aad_a, build_layer_forward_aad(&b), "changing an id");

        let mut c = a.clone();
        c.generated_ids = Vec::new();
        assert_ne!(aad_a, build_layer_forward_aad(&c), "stripping them");
    }

    /// **The compatibility argument, asserted rather than claimed.** A forward
    /// with no ids must be byte-identical to what every released node sends and
    /// expects — the trailer is why this one is feature-gated, and an
    /// unconditional emission would make every encrypted forward to an older
    /// peer fail to open.
    #[test]
    fn a_forward_without_ids_is_byte_identical_to_before() {
        let plain = base_forward();
        assert!(plain.generated_ids.is_empty());
        let aad = build_layer_forward_aad(&plain);

        let mut with_ids = plain.clone();
        with_ids.generated_ids = vec![1, 2, 3];
        let aad_with = build_layer_forward_aad(&with_ids);
        // 1 marker + 2 length + 3 x 4 bytes.
        assert_eq!(aad_with.len(), aad.len() + 15);
        assert_eq!(
            &aad_with[..aad.len()],
            &aad[..],
            "the trailer is appended; it must not disturb the bytes before it"
        );
    }

    /// **The second field that never reached the wire (2026-09-21).**
    ///
    /// `pre_embedded` travelled only inside the tensor-parallel trailer, which
    /// an ordinary pipeline forward never carries. It decides whether the
    /// receiver reads the payload as a TENSOR or tokenises it as TEXT, so
    /// losing it means a node handed a locally-embedded prompt runs
    /// `String::from_utf8_lossy` over float bytes and answers nonsense. That is
    /// the whole of `inference.local_embedding_privacy`.
    #[test]
    fn encrypted_envelope_preserves_pre_embedded_without_tensor_parallelism() {
        let mut orig = base_forward();
        assert!(orig.tp_meta.is_none(), "an ordinary pipeline forward");
        orig.pre_embedded = true;
        let bytes = encode_layer_forward_encrypted(&orig, vec![0u8; 64]).unwrap();
        let (decoded, _sealed, _aad) = decode_layer_forward_encrypted(&bytes).unwrap();
        assert!(
            decoded.pre_embedded,
            "without this the receiver tokenises a tensor as a prompt"
        );
    }

    /// A tensor-parallel frame already carries the flag in `0x02`, so it must
    /// not gain a second trailer — that would change bytes a released node
    /// already parses.
    #[test]
    fn a_tensor_parallel_frame_does_not_gain_a_second_pre_embedded_trailer() {
        let mut tp = base_forward();
        tp.tp_meta = Some(TensorParallelMeta {
            tp_rank: 0,
            tp_size: 2,
            single_layer: 3,
            phase: TpPhase::Full,
        });
        tp.pre_embedded = true;
        let with_tp = build_layer_forward_aad(&tp);

        let mut same_but_not_pre_embedded = tp.clone();
        same_but_not_pre_embedded.pre_embedded = false;
        // The 0x02 trailer carries the flag, so the two differ by the byte
        // INSIDE it and not by an extra trailer's length.
        assert_eq!(
            with_tp.len(),
            build_layer_forward_aad(&same_but_not_pre_embedded).len()
        );

        let (decoded, _s, _a) = decode_layer_forward_encrypted(
            &encode_layer_forward_encrypted(&tp, vec![0u8; 8]).unwrap(),
        )
        .unwrap();
        assert!(decoded.pre_embedded);
    }

    /// Bound into the AAD: flipping it turns a reply into nonsense without
    /// touching a byte of the sealed activations.
    #[test]
    fn aad_authenticates_pre_embedded() {
        let mut a = base_forward();
        a.pre_embedded = true;
        let mut b = a.clone();
        b.pre_embedded = false;
        assert_ne!(build_layer_forward_aad(&a), build_layer_forward_aad(&b));
    }

    fn sampling(temperature: f32) -> crate::types::SamplingParams {
        crate::types::SamplingParams {
            temperature,
            top_p: 0.5,
            top_k: 1,
            frequency_penalty: 0.25,
            presence_penalty: -0.5,
            logprobs: true,
            top_logprobs: 3,
            ..Default::default()
        }
    }

    /// FUTURE_WORK #106: the caller's sampling reaches a remote sampling
    /// segment — through the sealed frame, which is how pipeline forwards go.
    #[test]
    fn encrypted_envelope_carries_the_callers_sampling() {
        let mut orig = base_forward();
        orig.sampling = Some(sampling(0.0));
        let bytes = encode_layer_forward_encrypted(&orig, vec![0u8; 64]).unwrap();
        let (decoded, _sealed, aad) = decode_layer_forward_encrypted(&bytes).unwrap();
        let got = decoded.sampling.expect("the trailer survives the envelope");
        assert_eq!(
            (
                got.temperature,
                got.top_p,
                got.top_k,
                got.frequency_penalty,
                got.presence_penalty
            ),
            (0.0, 0.5, 1, 0.25, -0.5)
        );
        assert!(got.logprobs && got.top_logprobs == 3);
        assert_eq!(
            aad,
            build_layer_forward_aad(&orig),
            "the receiver rebuilds the SAME AAD"
        );
    }

    /// Bound into the AAD — a rewritten temperature is a steered reply — and
    /// absent means byte-identical: a forward with no sampling is exactly the
    /// frame an older build sends and parses.
    #[test]
    fn aad_authenticates_sampling_and_its_absence_changes_nothing() {
        let mut a = base_forward();
        a.sampling = Some(sampling(0.0));
        let mut b = a.clone();
        b.sampling = Some(sampling(1.0));
        assert_ne!(build_layer_forward_aad(&a), build_layer_forward_aad(&b));
        let without = base_forward();
        assert!(without.sampling.is_none());
        assert_eq!(
            build_layer_forward_aad(&without).len() + 23,
            build_layer_forward_aad(&a).len(),
            "the trailer is exactly its 23 bytes and nothing else moved"
        );
    }

    /// The extras trailer (`0x16`) is bound into the AAD like the sampling it
    /// extends — a rewritten seed or `min_p` is a steered reply — and read back
    /// raw on the encrypted path, clamped only after the AAD is rebuilt.
    #[test]
    fn aad_authenticates_the_sampling_extras_and_clamps_them_after() {
        let mut a = base_forward();
        a.sampling = Some(crate::types::SamplingParams {
            seed: Some(1),
            ..sampling(0.5)
        });
        let mut b = a.clone();
        b.sampling.as_mut().unwrap().seed = Some(2);
        assert_ne!(build_layer_forward_aad(&a), build_layer_forward_aad(&b));

        let mut wild = base_forward();
        wild.sampling = Some(crate::types::SamplingParams {
            min_p: 3.0,
            repetition_penalty: 50.0,
            seed: Some(u64::MAX),
            ..sampling(0.5)
        });
        let bytes = encode_layer_forward_encrypted(&wild, vec![0u8; 16]).unwrap();
        let (decoded, _sealed, aad) = decode_layer_forward_encrypted(&bytes).unwrap();
        assert_eq!(
            aad,
            build_layer_forward_aad(&wild),
            "AAD from the bytes as sent"
        );
        let got = decoded.sampling.unwrap();
        assert_eq!(got.min_p, 1.0);
        assert_eq!(got.repetition_penalty, crate::api::REPETITION_PENALTY_MAX);
        assert_eq!(got.seed, Some(u64::MAX));
    }

    /// A peer's numbers are clamped (gotcha #96) — but only AFTER the AAD is
    /// rebuilt from them as sent. Clamping first would rebuild different bytes
    /// for any out-of-range value and fail the seal, which reads as a key
    /// problem instead of a bad number.
    #[test]
    fn a_peers_sampling_is_clamped_after_the_seal_is_checked() {
        let mut orig = base_forward();
        orig.sampling = Some(crate::types::SamplingParams {
            top_logprobs: 200,
            ..sampling(9.0)
        });
        let bytes = encode_layer_forward_encrypted(&orig, vec![0u8; 16]).unwrap();
        let (decoded, _sealed, aad) = decode_layer_forward_encrypted(&bytes).unwrap();
        assert_eq!(
            aad,
            build_layer_forward_aad(&orig),
            "AAD from the bytes as sent"
        );
        let got = decoded.sampling.unwrap();
        assert_eq!(got.temperature, 2.0, "clamped to [0, 2]");
        assert_eq!(got.top_logprobs, 20, "clamped to 20");
    }

    #[test]
    fn encrypted_envelope_preserves_next_hop() {
        let mut orig = base_forward();
        orig.chain = vec![crate::types::ChainHop {
            node_id: crate::types::NodeId([5u8; 32]),
            layer_range: (16, 32),
        }];
        let sealed = vec![0u8; 256];
        let bytes = encode_layer_forward_encrypted(&orig, sealed.clone()).unwrap();
        let (decoded, sealed_out, _aad) = decode_layer_forward_encrypted(&bytes).unwrap();
        assert_eq!(decoded.chain, orig.chain);
        assert_eq!(sealed_out, sealed);
    }

    /// A chained pipeline is a routing decision made by somebody else, so WHO a
    /// segment is told to forward to has to be authenticated. Redirecting a
    /// hop must change the AAD, so Poly1305 rejects the open rather than the
    /// activations being delivered to an attacker's node of choice.
    #[test]
    fn aad_authenticates_the_next_hop() {
        let mut a = base_forward();
        a.chain = vec![crate::types::ChainHop {
            node_id: crate::types::NodeId([1u8; 32]),
            layer_range: (8, 16),
        }];
        let aad_a = build_layer_forward_aad(&a);

        // Redirected to a different node.
        let mut b = a.clone();
        b.chain = vec![crate::types::ChainHop {
            node_id: crate::types::NodeId([2u8; 32]),
            layer_range: (8, 16),
        }];
        assert_ne!(
            aad_a,
            build_layer_forward_aad(&b),
            "redirecting a hop MUST change the AAD"
        );

        // Same node, different layers — also a routing change.
        let mut c = a.clone();
        c.chain = vec![crate::types::ChainHop {
            node_id: crate::types::NodeId([1u8; 32]),
            layer_range: (8, 24),
        }];
        assert_ne!(
            aad_a,
            build_layer_forward_aad(&c),
            "changing the hop's layer range MUST change the AAD"
        );

        // And stripping the hop entirely, which would silently turn a chained
        // forward back into one that replies to the coordinator.
        let mut d = a.clone();
        d.chain = Vec::new();
        assert_ne!(
            aad_a,
            build_layer_forward_aad(&d),
            "removing a hop MUST change the AAD"
        );
    }

    #[test]
    fn aad_authenticates_chunk_idx_flip() {
        // Security claim: an attacker who reorders chunks on the wire (swaps
        // chunk_idx between two captured frames) MUST produce a different AAD
        // than the sender used to seal — Poly1305 rejects the open. This locks
        // the chunk-meta-in-AAD binding from the encoder side.
        let mut a = base_forward();
        a.chunk_meta = Some(crate::types::ChunkMeta {
            chunk_idx: 0,
            total_chunks: 4,
        });
        let aad_a = build_layer_forward_aad(&a);

        let mut b = a.clone();
        b.chunk_meta = Some(crate::types::ChunkMeta {
            chunk_idx: 1,
            total_chunks: 4,
        });
        let aad_b = build_layer_forward_aad(&b);

        assert_ne!(
            aad_a, aad_b,
            "swapping chunk_idx MUST change AAD bytes (prevents reorder attack)"
        );
    }

    #[test]
    fn aad_authenticates_total_chunks_change() {
        let mut a = base_forward();
        a.chunk_meta = Some(crate::types::ChunkMeta {
            chunk_idx: 0,
            total_chunks: 4,
        });
        let aad_a = build_layer_forward_aad(&a);

        let mut b = a.clone();
        b.chunk_meta = Some(crate::types::ChunkMeta {
            chunk_idx: 0,
            total_chunks: 5,
        });
        let aad_b = build_layer_forward_aad(&b);

        assert_ne!(
            aad_a, aad_b,
            "modifying total_chunks MUST change AAD bytes (prevents truncation attack)"
        );
    }

    #[test]
    fn aad_omits_chunk_trailer_when_none() {
        // Legacy single-frame forwards have no 0x05 trailer in the AAD —
        // preserves backward compat with peers that don't emit the trailer.
        let forward = base_forward();
        let aad = build_layer_forward_aad(&forward);
        let mid_bytes = forward.model_id.0.as_bytes();
        assert_eq!(aad.len(), 35 + mid_bytes.len());
    }

    #[test]
    fn aad_includes_chunk_trailer_when_set() {
        let mut forward = base_forward();
        forward.chunk_meta = Some(crate::types::ChunkMeta {
            chunk_idx: 7,
            total_chunks: 10,
        });
        let aad = build_layer_forward_aad(&forward);
        let mid_bytes = forward.model_id.0.as_bytes();
        // Chunk-meta trailer: 1 (marker 0x05) + 4 (chunk_idx) + 4 (total_chunks) = 9
        assert_eq!(aad.len(), 35 + mid_bytes.len() + 9);
        let trailer_start = 35 + mid_bytes.len();
        assert_eq!(aad[trailer_start], 0x05);
        assert_eq!(
            &aad[trailer_start + 1..trailer_start + 5],
            &7u32.to_le_bytes()
        );
        assert_eq!(
            &aad[trailer_start + 5..trailer_start + 9],
            &10u32.to_le_bytes()
        );
    }
}

// Serde impls for SwarmRequest/SwarmResponse
// Note: TensorPayload variants are never JSON-serialized (handled by binary codec path),

#[cfg(test)]
mod tp_meta_authentication_tests {
    use super::*;
    use crate::types::{LayerForward, TensorParallelMeta, TpPhase};

    fn tp_forward(tp_rank: u8, tp_size: u8, pre_embedded: bool) -> LayerForward {
        let mut f = super::tests::base_forward();
        f.tp_meta = Some(TensorParallelMeta {
            tp_rank,
            tp_size,
            single_layer: 7,
            phase: TpPhase::AttnOnly,
        });
        f.pre_embedded = pre_embedded;
        f
    }

    /// These bytes decide which SLICE of a tensor-parallel layer the receiver
    /// computes — `tp_rank`/`tp_size` key the worker's SplitModel cache and
    /// drive `pre_split_for_tp`. They ride the wire in CLEARTEXT after the
    /// sealed payload, so if they are not in the AAD, anything that sees the
    /// bytes can flip them undetected. On this network that includes a relay
    /// node, which is a legitimate endpoint of its own transport session and
    /// forwards tensor payloads for others (`features::TENSOR_RELAY`).
    ///
    /// The failure is not a rejected request but a silently wrong one: the
    /// wrong slice contributes to the AllReduce.
    ///
    /// Every other optional trailer got this treatment — 0x03/0x04 in R100,
    /// 0x05 with chunking, 0x06/0x07 with chaining. 0x02 was added to the wire
    /// without it.
    #[test]
    fn flipping_any_tp_field_changes_the_authenticated_bytes() {
        let base = build_layer_forward_aad(&tp_forward(0, 4, false));

        for (name, other) in [
            ("tp_rank", tp_forward(1, 4, false)),
            ("tp_size", tp_forward(0, 8, false)),
            ("pre_embedded", tp_forward(0, 4, true)),
        ] {
            assert_ne!(
                base,
                build_layer_forward_aad(&other),
                "{name} is not bound into the AAD — it can be flipped on the wire \
                 without invalidating Poly1305"
            );
        }

        // `single_layer` and `phase` too — both steer the computation.
        let mut layer = tp_forward(0, 4, false);
        if let Some(ref mut tp) = layer.tp_meta {
            tp.single_layer = 9;
        }
        assert_ne!(base, build_layer_forward_aad(&layer), "single_layer");

        let mut phase = tp_forward(0, 4, false);
        if let Some(ref mut tp) = phase.tp_meta {
            tp.phase = TpPhase::FfnOnly;
        }
        assert_ne!(base, build_layer_forward_aad(&phase), "phase");
    }

    /// A forward WITHOUT tp_meta must produce byte-identical AAD to before, or
    /// this change breaks every ordinary encrypted forward rather than only the
    /// tensor-parallel ones. That is the whole compatibility argument.
    #[test]
    fn a_forward_without_tp_meta_is_unaffected() {
        let plain = super::tests::base_forward();
        assert!(plain.tp_meta.is_none());
        let aad = build_layer_forward_aad(&plain);
        assert!(
            !aad.contains(&0x02) || {
                // 0x02 may appear incidentally inside the header bytes; what
                // must not happen is a trailer being appended for it.
                let with_tp = build_layer_forward_aad(&tp_forward(0, 4, false));
                with_tp.len() == aad.len() + 9
            },
            "a tp_meta-free forward must not gain a trailer"
        );
        let with_tp = build_layer_forward_aad(&tp_forward(0, 4, false));
        assert_eq!(
            with_tp.len(),
            aad.len() + 9,
            "the trailer is exactly the 9 bytes the encoder writes"
        );
        assert_eq!(
            &with_tp[..aad.len()],
            &aad[..],
            "the trailer is appended; it must not disturb the bytes before it"
        );
    }

    /// The encoder and the AAD builder must agree about WHEN the trailer
    /// exists, or encrypt and decrypt compute different AAD and every
    /// tensor-parallel forward fails to open.
    #[test]
    fn the_aad_trailer_appears_exactly_when_the_wire_trailer_does() {
        for forward in [super::tests::base_forward(), tp_forward(2, 4, true)] {
            let expect_trailer = forward.tp_meta.is_some();
            let wire = encode_layer_forward_encrypted(&forward, vec![0u8; 32]).unwrap();
            let (decoded, _sealed, aad_from_decode) =
                decode_layer_forward_encrypted(&wire).unwrap();
            assert_eq!(decoded.tp_meta.is_some(), expect_trailer);
            assert_eq!(
                aad_from_decode,
                build_layer_forward_aad(&forward),
                "the decoder's reconstructed AAD must match the sender's, or \
                 nothing opens"
            );
        }
    }
}
