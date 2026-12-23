//! A request's picture before a plan is made: is there a reader for it, and if
//! this computer can fetch one, fetch it and hold the request meanwhile (#709).
//!
//! Until 2026-12-23 no reader was ever fetched because someone wanted a picture
//! read: only a node downloading the model from HuggingFace took it along
//! (#422), so on the real swarm nobody held one, and every picture was refused
//! after the plan, 2-9 s in, with a text naming two causes at once.
//!
//! Prior art: Ollama pulls a model's projector layer with the model, before the
//! first request; here a model arrives part by part and most owners never send
//! a picture, so 0.6-0.9 GB is fetched for the first one that does. The hold is
//! gRPC's `wait_for_ready`, as `distributed_exec::hold_for_own_parts`.

use std::sync::Arc;
use std::time::Duration;

use tokio::sync::mpsc;

use crate::daemon::state::pictures::PictureSupport;
use crate::daemon::SharedState;
use crate::error::SwarmError;
use crate::inference::trace::RequestTrace;
use crate::types::{InferenceRequest, NetworkCommand, ShardId};

/// How long a request is held while the reader is on its way: 851 MB at
/// 5 MB/s. The download goes on past it, and the refusal says to ask again.
const READER_WAIT: Duration = Duration::from_secs(180);
const READER_POLL: Duration = Duration::from_millis(250);

/// `Ok` when the request carries no picture to read or a computer in reach reads it.
/// Refused before any plan otherwise, each cause as its own error; where this
/// computer can fetch the reader, held until it lands.
pub(super) async fn settle(
    shared: &Arc<SharedState>,
    network_tx: &mpsc::Sender<NetworkCommand>,
    request: &InferenceRequest,
    trace: &RequestTrace,
) -> Result<(), SwarmError> {
    // A picture that came read (`PictureRows`, #741) needs no reader.
    let all_read = crate::inference::vision::collect_images(&request.messages)
        .iter()
        .all(|picture| picture.rows.is_some());
    if all_read {
        return Ok(());
    }
    let model_id = &request.model_id;
    match shared.picture_support(model_id) {
        PictureSupport::Now => return Ok(()),
        PictureSupport::AfterAFetch => {
            trace.note_fetching_picture_reader(true);
            hold_while_it_is_fetched(shared, network_tx, request).await;
            trace.note_fetching_picture_reader(false);
        }
        PictureSupport::NoReader | PictureSupport::TextOnly => {}
    }
    // Asked again: the fetch may have landed, or found nothing listed.
    match shared.picture_support(model_id) {
        PictureSupport::Now => Ok(()),
        PictureSupport::TextOnly => Err(SwarmError::PicturesNotRead {
            model_id: model_id.clone(),
            instead: shared.a_model_that_reads_pictures(),
        }),
        PictureSupport::NoReader | PictureSupport::AfterAFetch => {
            Err(SwarmError::VisionEncoderUnavailable(model_id.clone()))
        }
    }
}

/// Every computer that said it holds the reader declined this picture or said
/// nothing (`pipeline::vision`): fetch it here, where this computer may. `true`
/// once it holds one. Until 2026-12-24 such a picture failed, and the next one
/// was sent to the same computers (#725).
pub(in crate::inference) async fn fetch_it_here(
    shared: &Arc<SharedState>,
    network_tx: &mpsc::Sender<NetworkCommand>,
    request: &InferenceRequest,
    trace: Option<&RequestTrace>,
) -> bool {
    if !shared.may_fetch_a_picture_reader(&request.model_id) {
        return false;
    }
    if let Some(trace) = trace {
        trace.note_fetching_picture_reader(true);
    }
    hold_while_it_is_fetched(shared, network_tx, request).await;
    if let Some(trace) = trace {
        trace.note_fetching_picture_reader(false);
    }
    shared.reads_pictures_itself(&request.model_id)
}

/// Fetch the reader from the model's own upload, in a task of its own so it
/// lands even if the asker leaves, and wait for it at most [`READER_WAIT`]. A
/// second request finds the first one's download and waits on the same file.
async fn hold_while_it_is_fetched(
    shared: &Arc<SharedState>,
    network_tx: &mpsc::Sender<NetworkCommand>,
    request: &InferenceRequest,
) {
    let model_id = request.model_id.clone();
    let Some(source) = shared
        .models
        .hf_sources
        .get(&model_id)
        .map(|s| s.value().clone())
    else {
        return;
    };
    let fetch = {
        let (shared, network_tx, model_id) = (shared.clone(), network_tx.clone(), model_id.clone());
        tokio::spawn(async move {
            crate::model::huggingface::vision_encoder::fetch_from_origin(
                &shared,
                &network_tx,
                &model_id,
                &source.repo_id,
                &source.filename,
            )
            .await
        })
    };
    let reader = ShardId::mmproj_for(model_id.clone());
    let held = tokio::time::Instant::now();
    while held.elapsed() < READER_WAIT && !request.is_cancelled() {
        let under_way =
            !fetch.is_finished() || shared.models.shard_download_claims.contains(&reader);
        if !under_way {
            break;
        }
        tokio::time::sleep(READER_POLL).await;
    }
    tracing::info!(
        request_id = %request.id,
        model = %model_id,
        held_ms = held.elapsed().as_millis() as u64,
        support = ?shared.picture_support(&model_id),
        "DIAG: held a request with a picture while this computer fetched the part that reads it (#709)"
    );
}
