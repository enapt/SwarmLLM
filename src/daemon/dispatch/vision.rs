use std::sync::Arc;

use tokio::sync::mpsc;

use crate::types::{NetworkCommand, SwarmMessage};

use super::super::state::{prompt_progress, SharedState};

/// SEC: Maximum peer-supplied image payload size accepted for vision
/// encoding. Rejection happens BEFORE module load to prevent a malicious
/// peer from triggering expensive module loading with large payloads.
const MAX_IMAGE_BYTES: usize = 20 * 1024 * 1024; // 20 MB

/// Tell the asker this computer does not read its picture: an answer with no
/// rows, so it asks another holder at once. Every refusal was silent, and the
/// asker waited out its two minutes (#709). A release before 0.3.359 reads the
/// empty answer as unreadable image data and fails there and then. `busy` when
/// it would read one at another moment: the asker struck a holder that was only
/// busy off as a reader until it next announced its parts (pre-release review,
/// 2026-12-24). Never waits: the dispatch loop calls it.
pub(super) fn refuse(
    network_tx: &mpsc::Sender<NetworkCommand>,
    req: &crate::types::VisionEncodeRequest,
    busy: bool,
) {
    if let Some(msg) = answer(req, 0, 0, Vec::new(), busy) {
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
    busy: bool,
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
            busy,
        }),
        delivery_request_id: None,
    })
}

pub(super) async fn handle_vision_encode_request(
    shared_state: Arc<SharedState>,
    network_tx: mpsc::Sender<NetworkCommand>,
    asker: &crate::types::NodeId,
    req: crate::types::VisionEncodeRequest,
) {
    let mut busy = false;
    let read = match may_be_read_here(&shared_state, &req) {
        Err(why) => {
            tracing::warn!(request_id = %req.request_id, model = %req.model_id,
                bytes = req.image_data.len(), "VisionEncodeRequest refused: {why}");
            None
        }
        // One at a time: a read takes every core for seconds and a picture's
        // memory, and a computer may have a dozen requests here at once.
        Ok(()) => {
            let turn = shared_state.pictures.a_turn_for_another_computer();
            match tokio::time::timeout(TURN_WAIT, turn).await {
                Ok(_turn) => {
                    let shown = shared_state.a_picture_is_read_for_a_peer(
                        req.request_id,
                        &req.model_id,
                        asker.clone(),
                    );
                    let reports = shared_state
                        .peer_advertises_feature(asker, crate::types::features::PROMPT_PROGRESS)
                        .then(|| ReportsToTheAsker::new(&network_tx, &req));
                    let read = read_the_picture(&shared_state, &req, &|done, total| {
                        if let Some(reports) = &reports {
                            reports.layers_read(done, total, std::time::Instant::now());
                        }
                        true
                    });
                    shown.is_over(read.is_some());
                    read
                }
                Err(_) => {
                    tracing::info!(request_id = %req.request_id,
                        "VisionEncodeRequest refused: busy with other computers' pictures");
                    busy = true;
                    None
                }
            }
        }
    };
    match read {
        Some((num_tokens, hidden_dim, zstd)) => {
            tracing::info!(
                request_id = %req.request_id,
                num_tokens,
                hidden_dim,
                compressed_bytes = zstd.len(),
                "VisionEncodeRequest completed, sending response"
            );
            if let Some(msg) = answer(&req, num_tokens, hidden_dim, zstd, false) {
                if let Err(e) = network_tx.send(msg).await {
                    tracing::warn!(error = %e, "Failed to send VisionEncodeResponse");
                }
            }
        }
        None => refuse(&network_tx, &req, busy),
    }
}

/// Tells the computer that sent a picture how far this one has read it (#725),
/// in the message a hand-off's prompt read is reported with (#430,
/// `SwarmMessage::PromptProgress`), so it waits as long as the read moves: its
/// fixed two minutes were a minimum speed for the reader's processor. A share of
/// the reader's layers, which says nothing about anyone else's picture.
struct ReportsToTheAsker<'a> {
    network_tx: &'a mpsc::Sender<NetworkCommand>,
    request_id: uuid::Uuid,
    asker_peer: Option<&'a Vec<u8>>,
    last_sent: std::cell::Cell<Option<std::time::Instant>>,
}

impl<'a> ReportsToTheAsker<'a> {
    fn new(
        network_tx: &'a mpsc::Sender<NetworkCommand>,
        req: &'a crate::types::VisionEncodeRequest,
    ) -> Self {
        Self {
            network_tx,
            request_id: req.request_id,
            asker_peer: req.sender_peer_bytes.as_ref(),
            last_sent: std::cell::Cell::new(None),
        }
    }

    /// At most every [`prompt_progress::EVERY`]; the rows themselves say the end.
    fn layers_read(&self, done: u32, total: u32, now: std::time::Instant) {
        let due = self
            .last_sent
            .get()
            .is_none_or(|at| now.saturating_duration_since(at) >= prompt_progress::EVERY);
        let (true, Some(asker)) = (due && done < total, self.asker_peer) else {
            return;
        };
        self.last_sent.set(Some(now));
        prompt_progress::send_report(
            self.network_tx,
            (
                asker.clone(),
                crate::types::PromptProgress {
                    request_id: self.request_id,
                    processed: done,
                    total,
                },
            ),
        );
    }
}

/// How long another computer's picture waits for the one before it: less than
/// half the silence its asker allows (`pipeline::vision`, two minutes), so it hears
/// "ask another" and not nothing.
const TURN_WAIT: std::time::Duration = std::time::Duration::from_secs(60);

/// Is this a picture this computer would read at all? Asked before anything of
/// it is decoded or waited for: decoding came first, so any computer admitted
/// here could spend this one's memory on a picture it has no reader for
/// (pre-release review, 2026-12-24).
fn may_be_read_here(
    shared_state: &SharedState,
    req: &crate::types::VisionEncodeRequest,
) -> Result<(), &'static str> {
    if !req.takes_binary_rows {
        return Err("its release cannot be sent a picture's rows (#738)");
    }
    if req.image_data.len() > MAX_IMAGE_BYTES {
        return Err("the file is too large");
    }
    if !shared_state.has_a_picture_reader_here(&req.model_id) {
        return Err("this computer holds no image reader for the model");
    }
    Ok(())
}

/// The picture's rows (count, width, zstd), or `None` — why is logged — when
/// this computer cannot read it. [`may_be_read_here`] first.
fn read_the_picture(
    shared_state: &SharedState,
    req: &crate::types::VisionEncodeRequest,
    moved: crate::inference::vision::LayersRead<'_>,
) -> Option<(u32, u32, Vec<u8>)> {
    let model_id = &req.model_id;
    if !shared_state.has_room_to_read_a_picture(model_id) {
        tracing::warn!(
            request_id = %req.request_id,
            model = %model_id,
            "Too little memory free to load the image reader for another computer's picture"
        );
        return None;
    }
    tracing::info!(
        request_id = %req.request_id,
        model = %model_id,
        image_bytes = req.image_data.len(),
        "Handling VisionEncodeRequest"
    );
    // Processor-bound, for seconds, the decoding too.
    tokio::task::block_in_place(|| {
        let most = crate::inference::vision::MAX_IMAGE_PIXELS;
        let picture = crate::inference::vision::decode_picture(&req.image_data, most)
            .map_err(crate::error::SwarmError::Inference)?;
        shared_state.read_a_picture(model_id, &picture, moved)
    })
    .map_err(|e| {
        tracing::warn!(request_id = %req.request_id, error = %e, "Vision encoding failed");
    })
    .ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    /// A picture's reader says how far it is, at most every two seconds, and
    /// leaves the end to the rows themselves.
    #[test]
    fn a_reader_reports_its_layers_and_not_each_one() {
        let (tx, mut rx) = mpsc::channel(8);
        let req = crate::types::VisionEncodeRequest {
            request_id: uuid::Uuid::from_u128(7),
            model_id: crate::types::ModelId("gemma-3-4b-it-q4-k-m".into()),
            image_data: Vec::new(),
            takes_binary_rows: true,
            sender_peer_bytes: Some(vec![1, 2, 3]),
        };
        let reports = ReportsToTheAsker::new(&tx, &req);
        let start = Instant::now();
        for (done, at_ms) in [(1, 0), (2, 900), (3, 2_100), (4, 3_000), (27, 9_000)] {
            reports.layers_read(done, 27, start + Duration::from_millis(at_ms));
        }
        let mut sent = Vec::new();
        while let Ok(NetworkCommand::SendDirectMessage {
            target_peer_bytes,
            message: SwarmMessage::PromptProgress(p),
            ..
        }) = rx.try_recv()
        {
            assert_eq!(target_peer_bytes, [1, 2, 3]);
            assert_eq!(p.request_id, req.request_id);
            sent.push((p.processed, p.total));
        }
        assert_eq!(sent, [(1, 27), (3, 27)]);
    }

    /// **Busy is not "reads no pictures"**: a holder that was only busy was
    /// struck off as a reader until it next announced its parts.
    #[tokio::test(start_paused = true)]
    async fn a_reader_that_is_only_busy_says_so() {
        let state = crate::daemon::state::pictures::tests::test_state();
        let asker = crate::types::NodeId([5; 32]);
        let req = crate::types::VisionEncodeRequest {
            request_id: uuid::Uuid::from_u128(9),
            model_id: crate::types::ModelId("llava-tiny-q4-k-m".into()),
            image_data: b"not a picture".to_vec(),
            takes_binary_rows: true,
            sender_peer_bytes: Some(vec![1, 2, 3]),
        };
        let (tx, mut rx) = mpsc::channel(8);
        let mut said_busy = || match rx.try_recv() {
            Ok(NetworkCommand::SendDirectMessage {
                message: SwarmMessage::VisionEncodeResponse(answer),
                ..
            }) => {
                assert_eq!(answer.num_tokens, 0);
                answer.busy
            }
            other => panic!("an answer without rows, not {other:?}"),
        };
        handle_vision_encode_request(state.clone(), tx.clone(), &asker, req.clone()).await;
        assert!(!said_busy(), "it holds no reader");

        let dir = state.model_dir(&req.model_id.0);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(crate::model::shard::MMPROJ_FILENAME), b"x").unwrap();
        let _turn = state.pictures.a_turn_for_another_computer().await;
        handle_vision_encode_request(state.clone(), tx, &asker, req).await;
        assert!(said_busy(), "another picture was being read");
    }

    /// The owner sees a picture this computer tried to read for another: here
    /// the file is no picture reader, so it did not finish (#748).
    #[tokio::test(flavor = "multi_thread")]
    async fn a_picture_read_for_another_computer_shows() {
        let state = crate::daemon::state::pictures::tests::test_state();
        let req = crate::types::VisionEncodeRequest {
            request_id: uuid::Uuid::from_u128(11),
            model_id: crate::types::ModelId("llava-tiny-q4-k-m".into()),
            image_data: b"not a picture".to_vec(),
            takes_binary_rows: true,
            sender_peer_bytes: Some(vec![1, 2, 3]),
        };
        let (tx, _rx) = mpsc::channel(8);
        let asker = crate::types::NodeId([5; 32]);
        handle_vision_encode_request(state.clone(), tx.clone(), &asker, req.clone()).await;
        assert!(
            state.work_for_others().1.is_empty(),
            "turned away, not read"
        );

        let dir = state.model_dir(&req.model_id.0);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(crate::model::shard::MMPROJ_FILENAME), b"x").unwrap();
        handle_vision_encode_request(state.clone(), tx, &asker, req).await;
        let (now, over) = state.work_for_others();
        assert!(now.is_empty());
        assert_eq!(over.len(), 1);
        assert_eq!(over[0].part, crate::daemon::state::PartServed::Picture);
        assert_eq!(over[0].outcome, Some(crate::daemon::state::Outcome::Failed));
        assert_eq!(over[0].computer.as_deref(), Some("05050505"));
    }

    /// **A computer that reads no pictures says so before it decodes one**: the
    /// file is another computer's word for its size, and decoding it came first.
    #[test]
    fn a_picture_is_refused_before_it_is_decoded_where_no_reader_is_held() {
        let state = crate::daemon::state::pictures::tests::test_state();
        let mut req = crate::types::VisionEncodeRequest {
            request_id: uuid::Uuid::from_u128(8),
            model_id: crate::types::ModelId("llava-tiny-q4-k-m".into()),
            image_data: b"not a picture".to_vec(),
            takes_binary_rows: true,
            sender_peer_bytes: None,
        };
        assert!(may_be_read_here(&state, &req).is_err());
        let dir = state.model_dir(&req.model_id.0);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(crate::model::shard::MMPROJ_FILENAME), b"x").unwrap();
        assert_eq!(may_be_read_here(&state, &req), Ok(()));
        // A release that could not be sent the rows is not read for either.
        req.takes_binary_rows = false;
        assert!(may_be_read_here(&state, &req).is_err());
        req.takes_binary_rows = true;
        req.image_data = vec![0; MAX_IMAGE_BYTES + 1];
        assert!(may_be_read_here(&state, &req).is_err());
    }
}
