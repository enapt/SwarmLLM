//! Tensor-parallel segment execution — 2-phase AllReduce coordination.
//!
//! Carved out of pipeline.rs to keep the segment + per-token hot path
//! (forward_through_segments, process_local_segment, wait_for_result)
//! separate from the AllReduce protocol. The function is a private method
//! on PipelineExecutor and is only called from forward_through_segments.

use crate::error::SwarmError;
use crate::inference::split;
use crate::types::{NetworkCommand, PipelineSegment};

use super::PipelineExecutor;

impl PipelineExecutor {
    /// Execute a tensor-parallel segment.
    ///
    /// The local node's TP computation is done inline; remote nodes receive
    /// LayerForward messages with TensorParallelMeta.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn execute_tp_segment(
        &self,
        request_id: uuid::Uuid,
        sequence_num: u32,
        index_pos: usize,
        activation_bytes: &[u8],
        segment: &PipelineSegment,
        tp_group: &crate::types::TensorParallelGroup,
        is_last: bool,
    ) -> Result<Vec<u8>, SwarmError> {
        let model_id = &segment.shard_id.model_id;
        let (layer_start, layer_end) = (
            segment.layer_range.0 as usize,
            segment.layer_range.1 as usize,
        );
        let local_node_id = self.shared_state.identity.node_id().clone();
        let tp_size = tp_group.tp_size();

        // Find our rank in the TP group
        let local_tp_rank = tp_group.rank_of(&local_node_id);

        tracing::info!(
            request_id = %request_id,
            tp_size,
            local_rank = ?local_tp_rank,
            layers = ?(layer_start..layer_end),
            "Starting tensor-parallel segment execution"
        );

        let split_key = self.ensure_split_model_entry(model_id, layer_start, layer_end)?;

        // Touch the metadata entry
        if let Some(entry) = self.shared_state.split_models.get(&split_key) {
            entry.value().touch();
        }

        // TP execution: layer-by-layer with AllReduce coordination in main process.
        // Each layer's partial computation is routed to the worker subprocess via
        // LayerForward with tp_meta set. Remote TP peers receive the same LayerForward
        // over the network and send their partials as TpAllReduceRequests to us (rank 0).
        if let Some(tp_rank) = local_tp_rank {
            // We are in the TP group — per-layer partial computation via subprocess + AllReduce

            // Resolve PeerId bytes for each remote TP peer (needed to send LayerForward)
            let remote_tp_peers: Vec<(usize, Vec<u8>)> = tp_group
                .nodes
                .iter()
                .enumerate()
                .filter(|(rank, _)| *rank != tp_rank)
                .filter_map(|(rank, node_id)| {
                    self.shared_state
                        .resolve_peer_id_bytes(node_id)
                        .map(|b| (rank, b))
                })
                .collect();

            if remote_tp_peers.len() != tp_size - 1 {
                return Err(SwarmError::Network(format!(
                    "Cannot resolve PeerId for all TP peers (got {}, need {})",
                    remote_tp_peers.len(),
                    tp_size - 1
                )));
            }

            // Pre-embed the prompt so we have tensor-format hidden states for residual management.
            // The EmbedOnly phase tokenizes + embeds without running any layers.
            let embedded = {
                let embed_fwd = crate::types::LayerForward {
                    request_id,
                    sequence_num,
                    index_pos: index_pos as u32,
                    activations: activation_bytes.to_vec(),
                    format: crate::types::TensorFormat::FP16,
                    model_id: model_id.clone(),
                    layer_range: (layer_start as u32, layer_end as u32),
                    tp_meta: Some(crate::types::TensorParallelMeta {
                        tp_rank: tp_rank as u8,
                        tp_size: tp_size as u8,
                        single_layer: 0,
                        phase: crate::types::TpPhase::EmbedOnly,
                    }),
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
                };
                self.shared_state
                    .model_process_pool
                    .forward(embed_fwd)
                    .await?
            };
            let mut current_activations_bytes = embedded.activations;

            for abs_layer in layer_start..layer_end {
                // 2-phase TP protocol: AttnOnly → AllReduce → residual add → FfnOnly → AllReduce → residual add
                // Residuals are managed here (not in the worker) since AllReduce must complete before add.

                // --- Send AttnOnly LayerForward to remote TP peers FIRST (so they start in parallel) ---
                for (rank, peer_bytes) in &remote_tp_peers {
                    let remote_forward = crate::types::LayerForward {
                        request_id,
                        sequence_num,
                        index_pos: index_pos as u32,
                        activations: current_activations_bytes.clone(),
                        format: crate::types::TensorFormat::FP16,
                        model_id: model_id.clone(),
                        layer_range: (layer_start as u32, layer_end as u32),
                        tp_meta: Some(crate::types::TensorParallelMeta {
                            tp_rank: *rank as u8,
                            tp_size: tp_size as u8,
                            single_layer: abs_layer as u32,
                            phase: crate::types::TpPhase::AttnOnly,
                        }),
                        vision_embeddings: None,
                        chain: Vec::new(),
                        sender_peer_bytes: None,
                        requester_node_id: None,
                        pre_embedded: true,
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
                    };
                    let _ = self
                        .network_tx
                        .send(NetworkCommand::SendTensor {
                            target_peer_bytes: peer_bytes.clone(),
                            forward: remote_forward,
                        })
                        .await;
                }

                // Phase 1: AttnOnly — norm → head-sliced attention → partial output (local)
                let attn_forward = crate::types::LayerForward {
                    request_id,
                    sequence_num,
                    index_pos: index_pos as u32,
                    activations: current_activations_bytes.clone(),
                    format: crate::types::TensorFormat::FP16,
                    model_id: model_id.clone(),
                    layer_range: (layer_start as u32, layer_end as u32),
                    tp_meta: Some(crate::types::TensorParallelMeta {
                        tp_rank: tp_rank as u8,
                        tp_size: tp_size as u8,
                        single_layer: abs_layer as u32,
                        phase: crate::types::TpPhase::AttnOnly,
                    }),
                    vision_embeddings: None,
                    chain: Vec::new(),
                    sender_peer_bytes: None,
                    requester_node_id: None,
                    pre_embedded: true,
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
                };
                let attn_partial = self
                    .shared_state
                    .model_process_pool
                    .forward(attn_forward)
                    .await?;

                // AllReduce attention partials → full post-attention output
                // Extract raw f32 bytes (strip tensor header) for AllReduce
                let attn_tensor = split::bytes_to_tensor(&attn_partial.activations)
                    .map_err(|e| SwarmError::Internal(format!("Deserialize attn partial: {e}")))?;
                let attn_shape: Vec<u32> = attn_tensor.dims().iter().map(|&d| d as u32).collect();
                let attn_raw = split::tensor_to_raw_f32(&attn_tensor)
                    .map_err(|e| SwarmError::Internal(format!("Extract attn f32: {e}")))?;
                let attn_expected_bytes = attn_raw.len();
                let attn_compressed = zstd::encode_all(std::io::Cursor::new(&attn_raw), 1)
                    .map_err(|e| SwarmError::Internal(format!("Compress attn partial: {e}")))?;

                // Use layer*2 as AllReduce step ID for attn phase, layer*2+1 for FFN phase
                let attn_resp = crate::inference::allreduce::allreduce_sum(
                    &self.shared_state,
                    &self.network_tx,
                    &self.shared_state.allreduce_registry,
                    request_id,
                    abs_layer as u32 * 2,
                    tp_group,
                    tp_rank,
                    attn_compressed,
                    attn_shape,
                )
                .await?;

                // Decompress raw f32 AllReduce result, reconstruct tensor, add residual
                // Capped at our own partial's size: the sum has its shape.
                let post_attn_raw = crate::inference::allreduce::decompress_peer_bytes(
                    &attn_resp.reduced_data,
                    attn_expected_bytes,
                )
                .map_err(|e| SwarmError::Inference(format!("Decompress attn AR: {e}")))?;
                // SEC: Reject NaN/Inf from the coordinator's reduced output. A
                // malicious coordinator (or any peer that contributed a poisoned
                // partial that slipped through) would otherwise corrupt every
                // layer downstream.
                if post_attn_raw.len() % 4 == 0
                    && post_attn_raw
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .any(|c| !f32::from_le_bytes(*c).is_finite())
                {
                    return Err(SwarmError::Inference(
                        "Attn AllReduce result contains NaN/Inf — possible tensor poisoning".into(),
                    ));
                }
                let attn_reduced_bytes =
                    split::raw_f32_to_tensor_bytes(&post_attn_raw, &attn_resp.shape);
                // Residual add: post_attn = AllReduce(attn_partials) + layer_input
                let post_attn_bytes =
                    split::tensor_bytes_add(&attn_reduced_bytes, &current_activations_bytes)
                        .map_err(|e| SwarmError::Internal(format!("Attn residual add: {e}")))?;

                // --- Send FfnOnly LayerForward to remote TP peers ---
                for (rank, peer_bytes) in &remote_tp_peers {
                    let remote_forward = crate::types::LayerForward {
                        request_id,
                        sequence_num,
                        index_pos: index_pos as u32,
                        activations: post_attn_bytes.clone(),
                        format: crate::types::TensorFormat::FP16,
                        model_id: model_id.clone(),
                        layer_range: (layer_start as u32, layer_end as u32),
                        tp_meta: Some(crate::types::TensorParallelMeta {
                            tp_rank: *rank as u8,
                            tp_size: tp_size as u8,
                            single_layer: abs_layer as u32,
                            phase: crate::types::TpPhase::FfnOnly,
                        }),
                        vision_embeddings: None,
                        chain: Vec::new(),
                        sender_peer_bytes: None,
                        requester_node_id: None,
                        pre_embedded: true,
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
                    };
                    let _ = self
                        .network_tx
                        .send(NetworkCommand::SendTensor {
                            target_peer_bytes: peer_bytes.clone(),
                            forward: remote_forward,
                        })
                        .await;
                }

                // Phase 2: FfnOnly — ffn_norm → column-sliced FFN → partial output (local)
                let ffn_forward = crate::types::LayerForward {
                    request_id,
                    sequence_num,
                    index_pos: index_pos as u32,
                    activations: post_attn_bytes.clone(),
                    format: crate::types::TensorFormat::FP16,
                    model_id: model_id.clone(),
                    layer_range: (layer_start as u32, layer_end as u32),
                    tp_meta: Some(crate::types::TensorParallelMeta {
                        tp_rank: tp_rank as u8,
                        tp_size: tp_size as u8,
                        single_layer: abs_layer as u32,
                        phase: crate::types::TpPhase::FfnOnly,
                    }),
                    vision_embeddings: None,
                    chain: Vec::new(),
                    sender_peer_bytes: None,
                    requester_node_id: None,
                    pre_embedded: true,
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
                };
                let ffn_partial = self
                    .shared_state
                    .model_process_pool
                    .forward(ffn_forward)
                    .await?;

                // AllReduce FFN partials → full post-FFN output
                // Extract raw f32 bytes (strip tensor header) for AllReduce
                let ffn_tensor = split::bytes_to_tensor(&ffn_partial.activations)
                    .map_err(|e| SwarmError::Internal(format!("Deserialize ffn partial: {e}")))?;
                let ffn_shape: Vec<u32> = ffn_tensor.dims().iter().map(|&d| d as u32).collect();
                let ffn_raw = split::tensor_to_raw_f32(&ffn_tensor)
                    .map_err(|e| SwarmError::Internal(format!("Extract ffn f32: {e}")))?;
                let ffn_expected_bytes = ffn_raw.len();
                let ffn_compressed = zstd::encode_all(std::io::Cursor::new(&ffn_raw), 1)
                    .map_err(|e| SwarmError::Internal(format!("Compress ffn partial: {e}")))?;

                let ffn_resp = crate::inference::allreduce::allreduce_sum(
                    &self.shared_state,
                    &self.network_tx,
                    &self.shared_state.allreduce_registry,
                    request_id,
                    abs_layer as u32 * 2 + 1,
                    tp_group,
                    tp_rank,
                    ffn_compressed,
                    ffn_shape,
                )
                .await?;

                // Decompress raw f32 AllReduce result, reconstruct tensor, add residual
                let ffn_raw = crate::inference::allreduce::decompress_peer_bytes(
                    &ffn_resp.reduced_data,
                    ffn_expected_bytes,
                )
                .map_err(|e| SwarmError::Inference(format!("Decompress ffn AR: {e}")))?;
                // SEC: see attn AR check above — reject NaN/Inf from coordinator.
                if ffn_raw.len() % 4 == 0
                    && ffn_raw
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .any(|c| !f32::from_le_bytes(*c).is_finite())
                {
                    return Err(SwarmError::Inference(
                        "Ffn AllReduce result contains NaN/Inf — possible tensor poisoning".into(),
                    ));
                }
                let ffn_reduced_bytes = split::raw_f32_to_tensor_bytes(&ffn_raw, &ffn_resp.shape);
                // Residual add: next_layer_input = AllReduce(ffn_partials) + post_attn
                current_activations_bytes =
                    split::tensor_bytes_add(&ffn_reduced_bytes, &post_attn_bytes)
                        .map_err(|e| SwarmError::Internal(format!("FFN residual add: {e}")))?;
            }

            if is_last {
                // Last segment: the final activations need token sampling
                let final_tensor = split::bytes_to_tensor(&current_activations_bytes)
                    .map_err(|e| SwarmError::Internal(format!("Deserialize TP output: {e}")))?;
                let token_id =
                    split::sample_token_with_params(&final_tensor, &self.request.sampling_params)?;
                let mut result = vec![0x01];
                result.extend_from_slice(&(token_id as i64).to_le_bytes());
                Ok(result)
            } else {
                // Intermediate segment: prefix raw activations with 0x00 tag
                let mut result = vec![0x00];
                result.extend(current_activations_bytes);
                Ok(result)
            }
        } else {
            // Not in TP group — run full forward via subprocess (non-TP path)
            let layer_forward = crate::types::LayerForward {
                request_id,
                sequence_num,
                index_pos: index_pos as u32,
                activations: activation_bytes.to_vec(),
                format: crate::types::TensorFormat::FP16,
                model_id: model_id.clone(),
                layer_range: (layer_start as u32, layer_end as u32),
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
            };
            let layer_result = self
                .shared_state
                .model_process_pool
                .forward(layer_forward)
                .await?;

            if is_last {
                let final_tensor = split::bytes_to_tensor(&layer_result.activations)
                    .map_err(|e| SwarmError::Internal(format!("Deserialize output: {e}")))?;
                let token_id =
                    split::sample_token_with_params(&final_tensor, &self.request.sampling_params)?;
                let mut result = vec![0x01];
                result.extend_from_slice(&(token_id as i64).to_le_bytes());
                Ok(result)
            } else {
                let mut result = vec![0x00];
                result.extend(layer_result.activations);
                Ok(result)
            }
        }
    }

    /// Roll this request's local KV cache back to `index_pos` after a failed
    /// tensor-parallel segment, so the caller can safely recompute the segment
    /// with a plain (non-TP) forward.
    ///
    /// A TP segment runs one AllReduce-coordinated layer at a time and each
    /// `AttnOnly` phase appends to the same per-request KV cache a normal
    /// forward uses — `SplitModel::kv_model_key()` is `"{start}-{end}-{blocks}"`,
    /// which carries no TP rank/size, so the two paths share a namespace. If
    /// the group dies at layer k, layers `0..k` already hold entries for this
    /// step; recomputing from layer 0 without truncating would double-append
    /// and silently corrupt the attention context.
    ///
    /// Best-effort: a truncate failure is logged, not propagated. The caller is
    /// already on a degraded path and a wrong-but-present KV is caught by the
    /// worker's own bounds checks on the retry.
    pub(super) async fn reset_kv_after_tp_failure(
        &self,
        request_id: uuid::Uuid,
        segment: &PipelineSegment,
        index_pos: usize,
    ) {
        let truncate_to = u32::try_from(index_pos).unwrap_or(u32::MAX);
        let forward = super::build_kv_truncate_forward(
            request_id,
            segment,
            truncate_to,
            self.shared_state.identity.node_id().0,
        );
        if let Err(e) = self.shared_state.model_process_pool.forward(forward).await {
            tracing::warn!(
                request_id = %request_id,
                truncate_to,
                error = %e,
                "KV truncate after TP failure did not complete — local retry may see stale cache"
            );
        }
    }
}
