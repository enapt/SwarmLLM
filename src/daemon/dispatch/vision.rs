use std::sync::Arc;

use tokio::sync::mpsc;

use crate::types::{NetworkCommand, SwarmMessage};

use super::super::state::SharedState;

/// SEC: Maximum peer-supplied image payload size accepted for vision
/// encoding. Rejection happens BEFORE module load to prevent a malicious
/// peer from triggering expensive module loading with large payloads.
const MAX_IMAGE_BYTES: usize = 20 * 1024 * 1024; // 20 MB

/// Tell the asker this computer does not read its picture: an answer with no
/// rows, so it asks another holder at once. Every refusal was silent, and the
/// asker waited out its two minutes (#709). A release before 0.3.359 reads the
/// empty answer as unreadable image data and fails there and then. Never waits:
/// the dispatch loop calls it.
pub(super) fn refuse(
    network_tx: &mpsc::Sender<NetworkCommand>,
    req: &crate::types::VisionEncodeRequest,
) {
    if let Some(msg) = answer(req, 0, 0, Vec::new()) {
        if let Err(e) = network_tx.try_send(msg) {
            tracing::warn!(error = %e, "Failed to send VisionEncodeResponse");
        }
    }
}

fn answer(
    req: &crate::types::VisionEncodeRequest,
    num_tokens: u32,
    hidden_dim: u32,
    embeddings: Vec<u8>,
) -> Option<NetworkCommand> {
    let Some(target_peer_bytes) = req.sender_peer_bytes.clone() else {
        tracing::warn!(request_id = %req.request_id, "VisionEncodeResponse has no sender — dropping");
        return None;
    };
    Some(NetworkCommand::SendDirectMessage {
        target_peer_bytes,
        message: SwarmMessage::VisionEncodeResponse(crate::types::VisionEncodeResponse {
            request_id: req.request_id,
            embeddings,
            num_tokens,
            hidden_dim,
        }),
        delivery_request_id: None,
    })
}

pub(super) async fn handle_vision_encode_request(
    shared_state: Arc<SharedState>,
    network_tx: mpsc::Sender<NetworkCommand>,
    req: crate::types::VisionEncodeRequest,
) {
    match read_the_picture(&shared_state, &req) {
        Some((num_tokens, hidden_dim, zstd)) => {
            tracing::info!(
                request_id = %req.request_id,
                num_tokens,
                hidden_dim,
                compressed_bytes = zstd.len(),
                "VisionEncodeRequest completed, sending response"
            );
            if let Some(msg) = answer(&req, num_tokens, hidden_dim, zstd) {
                if let Err(e) = network_tx.send(msg).await {
                    tracing::warn!(error = %e, "Failed to send VisionEncodeResponse");
                }
            }
        }
        None => refuse(&network_tx, &req),
    }
}

/// The picture's rows (count, width, zstd), or `None` — why is logged — when
/// this computer cannot read it.
fn read_the_picture(
    shared_state: &SharedState,
    req: &crate::types::VisionEncodeRequest,
) -> Option<(u32, u32, Vec<u8>)> {
    let model_id = &req.model_id;

    if req.image_data.len() > MAX_IMAGE_BYTES {
        tracing::warn!(
            request_id = %req.request_id,
            size = req.image_data.len(),
            max = MAX_IMAGE_BYTES,
            "VisionEncodeRequest image_data too large — rejecting"
        );
        return None;
    }

    tracing::info!(
        request_id = %req.request_id,
        model = %model_id,
        image_bytes = req.image_data.len(),
        "Handling VisionEncodeRequest"
    );

    // Load or get the vision module
    let vision_module = if let Some(entry) = shared_state.vision_modules.get(model_id) {
        entry.value().clone()
    } else {
        // Try to load mmproj on-demand
        let model_dir = shared_state.model_dir(&model_id.0);
        let mmproj_path = model_dir.join(crate::model::shard::MMPROJ_FILENAME);
        if !mmproj_path.exists() {
            tracing::warn!(
                request_id = %req.request_id,
                model = %model_id,
                "VisionEncodeRequest received but no mmproj.gguf found"
            );
            return None;
        }
        match crate::inference::vision::load_from_mmproj_gguf(
            &mmproj_path,
            &candle_core::Device::Cpu,
        ) {
            Ok(module) => {
                let module = Arc::new(module);
                shared_state
                    .vision_modules
                    .insert(model_id.clone(), module.clone());
                module
            }
            Err(e) => {
                tracing::warn!(
                    request_id = %req.request_id,
                    error = %e,
                    "Failed to load mmproj for VisionEncodeRequest"
                );
                return None;
            }
        }
    };

    // Decode JPEG image into ImageData. (The image_data byte cap was checked
    // at the top of this function — req.image_data is immutable, so a
    // re-check here would be unreachable.)
    let img = match image::load_from_memory(&req.image_data) {
        Ok(dyn_img) => {
            let rgb = dyn_img.to_rgb8();
            let (w, h) = rgb.dimensions();
            crate::types::ImageData {
                rgb_bytes: rgb.into_raw(),
                width: w,
                height: h,
            }
        }
        Err(e) => {
            tracing::warn!(
                request_id = %req.request_id,
                error = %e,
                "Failed to decode image in VisionEncodeRequest"
            );
            return None;
        }
    };

    // Encode image to vision embeddings (CPU-bound)
    let read = tokio::task::block_in_place(|| vision_module.encode_images(&[img]))
        .and_then(|rows| crate::inference::vision::rows_for_the_wire(&rows));
    read.map_err(|e| {
        tracing::warn!(request_id = %req.request_id, error = %e, "Vision encoding failed");
    })
    .ok()
}
