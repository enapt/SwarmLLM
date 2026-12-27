//! Vision-embedding pre-computation for multimodal inference. Encodes
//! image inputs either locally (if an mmproj is loaded/available) or by
//! offloading to a remote peer that holds the mmproj shard.

use crate::error::SwarmError;
use crate::types::{NetworkCommand, NodeId, SwarmMessage};

use super::remote_generate::first_token_deadline_after;
use super::PipelineExecutor;
use crate::daemon::state::pictures::{PictureWait, PICTURE_PHASE};
use crate::daemon::state::pictures_read::{PictureKey, ReadBy};
use crate::daemon::state::prompt_progress::ProgressSeen;
use crate::inference::router::picture_reader;
use crate::inference::trace::RequestTrace;
use std::sync::Arc;
use std::time::Instant;

impl PipelineExecutor {
    /// The picture spans a forward starting at `index_pos` carries: all of
    /// them while any picture ends after `index_pos` — the prompt pass, and a
    /// stand-in's replay from position 0 — none for a forward past every
    /// picture, which reads in order anyway. The ONE answer for every send of
    /// this request, local, remote and stand-in.
    pub(super) fn image_spans_from(&self, index_pos: usize) -> Vec<crate::types::PromptSpan> {
        if self.image_spans.iter().any(|s| s.end as usize > index_pos) {
            self.image_spans.clone()
        } else {
            Vec::new()
        }
    }

    /// Does `node` read an image prompt as this node does: this node, or a peer
    /// advertising `features::IMAGES_AT_MARKERS` — one that tokenizes the
    /// prompt with its markers and puts each image's rows there, as this node
    /// counted it. An older peer prepends the rows and reads the markers as
    /// text, so every position after the prompt would be off.
    ///
    /// The same bit says a peer reads the picture spans (the `0x0F` trailer,
    /// #115 (2b)), so where a prompt carries them this is asked of EVERY
    /// segment and stand-in, not only the first: each one's layers apply them,
    /// and an older peer would read its part of the picture in order without
    /// a word.
    pub(super) fn may_send_image_prompt_to(&self, node: &crate::types::NodeId) -> bool {
        node == self.shared_state.identity.node_id()
            || self
                .shared_state
                .peer_advertises_feature(node, swarmllm_types::node::features::IMAGES_AT_MARKERS)
                && self
                    .shared_state
                    .places_the_pictures_of(node, &self.request.model_id)
    }

    /// May `node` hold the first segment of a prompt with a picture: it must read
    /// the rows where they travel (#740) and place them as this node counted them.
    pub(super) fn may_hand_a_picture_to(&self, node: &crate::types::NodeId) -> bool {
        self.shared_state.pictures_cross_to(node) && self.may_send_image_prompt_to(node)
    }

    /// The positions each picture's rows take in `prompt`, for a family whose
    /// picture rows attend both ways (`vision::rows_attend_both_ways`, #115
    /// (2b)); empty for every other family and for a prompt with no picture.
    ///
    /// Counted from the tokenization the first segment builds its input from
    /// (`vision::encode_prompt_with_images`) and the rows the payload states,
    /// so the spans and the splice describe one prompt — the first segment
    /// checks that it does. Without a tokenizer here the rows are read in
    /// order, as before, and the log says so. `SWARMLLM_IMAGE_BOTH_WAYS=0` is
    /// the control arm: every picture read in order, as before #115 (2b).
    pub(super) fn image_spans_for(
        &self,
        prompt: &str,
        rows: &crate::inference::vision::RowsOfEach,
    ) -> Vec<crate::types::PromptSpan> {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let switched_off = *OFF.get_or_init(|| {
            std::env::var("SWARMLLM_IMAGE_BOTH_WAYS")
                .map(|v| v == "0" || v.eq_ignore_ascii_case("false"))
                .unwrap_or(false)
        });
        if rows.together == 0 || switched_off {
            return Vec::new();
        }
        let model_id = &self.request.model_id;
        let both_ways = self.shared_state.gguf_meta_for(model_id).is_some_and(|m| {
            crate::inference::vision::rows_attend_both_ways(&m.architecture, m.runs_only_whole())
        });
        if !both_ways {
            return Vec::new();
        }
        let Some(tokenizer) = self.shared_state.standalone_tokenizer(model_id) else {
            tracing::warn!(
                request_id = %self.request.id,
                model = %model_id,
                "no tokenizer for this model here, so its pictures are read in order \
                 rather than as a whole — the reply may describe them less well"
            );
            return Vec::new();
        };
        let ids = crate::inference::vision::encode_prompt_with_images(&tokenizer, prompt);
        let spans: Vec<crate::types::PromptSpan> =
            crate::inference::vision::image_spans(&ids, rows)
                .into_iter()
                .map(|s| crate::types::PromptSpan {
                    start: s.start as u32,
                    end: s.end as u32,
                })
                .collect();
        tracing::info!(
            request_id = %self.request.id,
            pictures = spans.len(),
            spans = ?spans.iter().map(|s| (s.start, s.end)).collect::<Vec<_>>(),
            "DIAG: picture rows attend both ways"
        );
        spans
    }

    /// The rows of every picture of the request, as the first segment reads them
    /// (`vision::wire_payload`), or `None` for a request without one. Each picture
    /// is read once, here or on a computer that holds the reader, and kept for the
    /// conversation's next question (`Pictures`, #730).
    pub(super) async fn precompute_vision_embeddings(&self) -> Result<Option<Vec<u8>>, SwarmError> {
        let payloads = self.each_pictures_rows().await?;
        if payloads.is_empty() {
            return Ok(None);
        }
        crate::inference::vision::joined_payloads(&payloads).map(Some)
    }

    /// The conversation's pictures for the computer that will lead it (#741):
    /// each one's rows, with the turn it belongs to. Empty for a request without
    /// one, and `None` where they do not fit in the message the hand-off goes in —
    /// this computer then runs the reply itself, a round trip a word.
    ///
    /// Rows and not the picture: the asker has them already, or gets them where
    /// it always does, and the head need not hold the model's image reader.
    pub(super) async fn pictures_for_the_head(
        &self,
    ) -> Result<Option<Vec<crate::types::PictureRows>>, SwarmError> {
        use base64::Engine;
        let rows = self.each_pictures_rows().await?;
        let turns = self.request.messages.iter().enumerate();
        let turns = turns.flat_map(|(turn, m)| m.images.iter().map(move |_| turn as u32));
        let pictures: Vec<_> = turns
            .zip(&rows)
            .map(|(turn, rows)| crate::types::PictureRows {
                turn,
                rows: base64::engine::general_purpose::STANDARD.encode(rows.as_slice()),
            })
            .collect();
        let bytes: usize = pictures.iter().map(|p| p.rows.len()).sum();
        // The words go twice, as turns and as the prompt they render to.
        let words = serde_json::to_vec(&self.request.messages).map_or(0, |m| 2 * m.len())
            + serde_json::to_vec(&self.request.tools).map_or(0, |t| 2 * t.len());
        if !pictures.is_empty() && bytes + words > MOST_A_PICTURE_HAND_OFF_CARRIES {
            tracing::info!(
                request_id = %self.request.id,
                pictures = pictures.len(),
                bytes,
                "the pictures are too large to hand the reply over with — running it from here"
            );
            return Ok(None);
        }
        Ok(Some(pictures))
    }

    /// Every picture's rows, in the conversation's order.
    async fn each_pictures_rows(&self) -> Result<Vec<Arc<Vec<u8>>>, SwarmError> {
        let pictures = crate::inference::vision::collect_images(&self.request.messages);
        let model_id = &self.request.model_id;
        let state = &self.shared_state;
        let mut payloads = Vec::with_capacity(pictures.len());
        // Whom to ask, once a picture is neither kept nor read here.
        let mut readers: Option<Vec<NodeId>> = None;
        for (nth, picture) in pictures.iter().enumerate() {
            crate::inference::cancel::bail_if_cancelled(self.request.cancel.as_ref())?;
            if let Some(rows) = &picture.rows {
                payloads.push(rows.clone());
                continue;
            }
            let key = PictureKey::of(model_id, picture);
            self.wait_for_a_read_ahead(&key, nth, pictures.len())
                .await?;
            if let Some(kept) = state.pictures.rows_of(&key, Instant::now()) {
                payloads.push(kept);
                continue;
            }
            let mut read = None;
            if !state.reads_pictures_itself(model_id) {
                let asked = match readers.take() {
                    Some(asked) => asked,
                    None => self.readers_to_ask()?,
                };
                let (rows, still_reading) = self.read_elsewhere(picture, asked).await?;
                readers = Some(still_reading);
                read = rows;
                // Everyone who said it could read it declined, or said nothing:
                // this computer fetches the reader and reads it itself (#725).
                if read.is_none()
                    && !picture_reader::fetch_it_here(
                        state,
                        &self.network_tx,
                        &self.request,
                        self.trace().as_deref(),
                    )
                    .await
                {
                    return Err(SwarmError::VisionEncoderUnavailable(model_id.clone()));
                }
            }
            let (payload, read_by) = match read {
                Some(payload) => (payload, ReadBy::Another),
                None => (
                    self.read_here(picture, nth, pictures.len())?,
                    ReadBy::ThisComputer,
                ),
            };
            let kept = state
                .pictures
                .keep_rows(key, model_id, payload, read_by, Instant::now());
            payloads.push(kept);
        }
        Ok(payloads)
    }

    /// The computers a picture of this request may be sent to, in the order they
    /// are asked: connected ones that hold the model's reader (one that has left
    /// would be waited on for the whole limit, #709), the first segment's own
    /// first — its rows go there anyway.
    fn readers_to_ask(&self) -> Result<Vec<NodeId>, SwarmError> {
        let model_id = &self.request.model_id;
        let holders: Vec<NodeId> = self
            .shared_state
            .model_registry
            .mmproj_holders(model_id)
            .into_iter()
            .filter(|h| self.shared_state.connected_node_ids.contains(h))
            .collect();
        if holders.is_empty() {
            return Err(SwarmError::VisionEncoderUnavailable(model_id.clone()));
        }
        // The image goes only where this request may go
        // (`pool::scope::request_scope`, the scope the plan was built under).
        // Until 2026-10-12 this picked ANY holder when the plan's first node
        // had no encoder, so a private-mode node could hand the user's image
        // to a computer outside its pool.
        let mut asked = in_request_scope(
            holders,
            crate::pool::scope::request_scope(&self.shared_state, model_id, self.request.keep)
                .as_ref(),
        );
        if asked.is_empty() {
            if let Some(kept) =
                crate::pool::scope::kept_here(&self.shared_state, model_id, self.request.keep)
            {
                return Err(
                    kept.refusal(model_id.0.clone(), vec![crate::types::MMPROJ_SHARD_INDEX])
                );
            }
            return Err(crate::pool::scope::home_scope(&self.shared_state)
                .unwrap_or(crate::pool::scope::HomeScope::Private)
                .refusal(model_id.0.clone(), vec![crate::types::MMPROJ_SHARD_INDEX]));
        }
        // Nobody trusted with what the user writes: nobody is asked, and this
        // computer reads it itself.
        asked.retain(|h| self.shared_state.may_be_sent_a_picture(h, None));
        if let Some(first) = self.assignment.segments.first().map(|s| &s.node_id) {
            asked.sort_by_key(|h| h != first);
        }
        Ok(asked)
    }

    /// Have one of `asked` read a picture: its rows, and who is left to ask about
    /// the next one. One that says it cannot, or says nothing, is passed over.
    async fn read_elsewhere(
        &self,
        picture: &crate::types::ImageData,
        mut asked: Vec<NodeId>,
    ) -> Result<(Option<Vec<u8>>, Vec<NodeId>), SwarmError> {
        let jpeg_bytes = crate::inference::vision::jpeg_for_the_wire(picture)?;
        // Over all of them: behind the last one this computer reads it itself.
        let until = Instant::now() + MOST_READING_ELSEWHERE_TAKES;
        while let Some(holder) = asked.first().cloned() {
            if Instant::now() >= until {
                asked.clear();
                break;
            }
            let jpeg_bytes = jpeg_bytes.clone();
            if let Some(payload) = self.encoded_by(&holder, jpeg_bytes, until).await? {
                return Ok((Some(payload), asked));
            }
            asked.remove(0);
        }
        Ok((None, asked))
    }

    pub(super) fn trace(&self) -> Option<Arc<RequestTrace>> {
        self.shared_state
            .active_traces
            .get(&self.request.id)
            .map(|t| Arc::clone(t.value()))
    }

    /// Wait out this picture's read where it began when the picture was attached
    /// (`SharedState::read_a_picture_ahead`, #743), shown as this request's own:
    /// a second one beside it would take the same cores and start from nothing.
    async fn wait_for_a_read_ahead(
        &self,
        key: &PictureKey,
        nth: usize,
        of: usize,
    ) -> Result<(), SwarmError> {
        let Some(mut how_far) = self.shared_state.pictures.being_read_ahead(key) else {
            return Ok(());
        };
        let trace = self.trace();
        let read = async {
            loop {
                let (done, total) = *how_far.borrow_and_update();
                if let (Some(trace), 1..) = (&trace, total) {
                    let (nth, of) = (nth as u32, of as u32);
                    trace.set_progress(PICTURE_PHASE, nth * total + done, of * total);
                }
                // Closed: the read has ended, one way or the other.
                if how_far.changed().await.is_err() {
                    return Ok(());
                }
            }
        };
        let cancel = self.request.cancel.as_ref();
        let waited = crate::inference::cancel::unless_cancelled(read, cancel).await;
        if let Some(trace) = &trace {
            trace.clear_progress_in(PICTURE_PHASE);
        }
        waited
    }

    /// Read picture `nth` of the request's `of` with this computer's own reader.
    fn read_here(
        &self,
        picture: &crate::types::ImageData,
        nth: usize,
        of: usize,
    ) -> Result<Vec<u8>, SwarmError> {
        let started = Instant::now();
        let trace = self.trace();
        let read = tokio::task::block_in_place(|| {
            let model_id = &self.request.model_id;
            self.shared_state
                .read_a_picture(model_id, picture, &|done, total| {
                    if let Some(trace) = &trace {
                        let (nth, of) = (nth as u32, of as u32);
                        trace.set_progress(PICTURE_PHASE, nth * total + done, of * total);
                    }
                    true
                })
        });
        if let Some(trace) = &trace {
            trace.clear_progress_in(PICTURE_PHASE);
        }
        let (rows, hidden, zstd) = read?;
        let payload = crate::inference::vision::wire_payload(rows, hidden, &zstd);
        tracing::info!(
            request_id = %self.request.id,
            picture = nth + 1,
            pictures = of,
            compressed_bytes = payload.len(),
            took_ms = started.elapsed().as_millis() as u64,
            "DIAG: precompute_vision_embeddings local"
        );
        Ok(payload)
    }

    /// Have `remote_node` read this request's picture. `None` when it says it
    /// cannot (an answer with no rows: `daemon::dispatch::vision::refuse`) or
    /// says nothing for [`PICTURE_SILENCE`]. While it reports that its read moves
    /// (`SwarmMessage::PromptProgress`), it is waited for as a hand-off's prompt
    /// read is ([`first_token_deadline_after`]): a fixed limit was a minimum
    /// speed for the reader's processor that nobody chose (#725).
    async fn encoded_by(
        &self,
        remote_node: &crate::types::NodeId,
        jpeg_bytes: Vec<u8>,
        until: Instant,
    ) -> Result<Option<Vec<u8>>, SwarmError> {
        tracing::info!(
            request_id = %self.request.id,
            remote_node = %remote_node,
            "DIAG: precompute_vision_embeddings remote"
        );
        let target_peer_bytes = self
            .shared_state
            .peer_id_map
            .get(remote_node)
            .map(|r| r.value().clone())
            .or_else(|| {
                self.shared_state
                    .peer_registry
                    .get(remote_node)
                    .and_then(|p| p.peer_id_bytes.clone())
            })
            .ok_or_else(|| {
                SwarmError::Network(format!("No peer_id_bytes for vision node {}", remote_node))
            })?;

        // Named by itself, not by the request: a request asks once a picture and
        // once a computer, and a late answer to one was taken for the next.
        let ask = uuid::Uuid::new_v4();
        let (waiting, rows) =
            WaitingForAPicture::on(&self.shared_state, ask, remote_node, self.trace())?;
        let sent_at = std::time::Instant::now();
        self.network_tx
            .send(NetworkCommand::SendDirectMessage {
                target_peer_bytes,
                message: SwarmMessage::VisionEncodeRequest(crate::types::VisionEncodeRequest {
                    request_id: ask,
                    model_id: self.request.model_id.clone(),
                    image_data: jpeg_bytes,
                    takes_binary_rows: true,
                    sender_peer_bytes: None,
                }),
                delivery_request_id: None,
            })
            .await
            .map_err(|e| SwarmError::Network(format!("Failed to send VisionEncodeRequest: {e}")))?;

        // Watched, not merely bounded: a client gives up long before a slow
        // reader ends (`inference::cancel`).
        let answer = crate::inference::cancel::unless_cancelled(
            async { Ok(rows_while_it_moves(rows, sent_at, until, &waiting.seen).await) },
            self.request.cancel.as_ref(),
        )
        .await?;
        let took_ms = sent_at.elapsed().as_millis() as u64;
        match answer {
            Some(resp) if resp.num_tokens > 0 => {
                tracing::info!(
                    request_id = %self.request.id,
                    num_tokens = resp.num_tokens,
                    hidden_dim = resp.hidden_dim,
                    compressed_bytes = resp.embeddings.len(),
                    took_ms,
                    "Received VisionEncodeResponse from remote node"
                );
                let payload = crate::inference::vision::wire_payload(
                    resp.num_tokens,
                    resp.hidden_dim,
                    &resp.embeddings,
                );
                // Kept for the whole conversation, so rows this model cannot
                // take are that computer's failure now, not every question's
                // later.
                let width = self
                    .shared_state
                    .gguf_meta_for(&self.request.model_id)
                    .map(|m| m.embedding_length);
                let unusable = match rows_as_taken_in(&payload, width) {
                    Ok(payload) => return Ok(Some(payload)),
                    Err(e) => e,
                };
                self.shared_state
                    .note_a_picture_went_unread(&self.request.model_id, remote_node);
                tracing::warn!(
                    request_id = %self.request.id,
                    remote_node = %remote_node,
                    rows_wide = resp.hidden_dim,
                    model_width = ?width,
                    error = %unusable,
                    "A picture's rows came back unusable"
                );
                Ok(None)
            }
            declined => {
                let busy = declined.as_ref().is_some_and(|answer| answer.busy);
                if !busy {
                    self.shared_state
                        .note_a_picture_went_unread(&self.request.model_id, remote_node);
                }
                tracing::warn!(
                    request_id = %self.request.id,
                    remote_node = %remote_node,
                    answered = declined.is_some(),
                    busy,
                    layers_read = ?waiting.seen.last_advance().map(|l| (l.processed, l.total)),
                    took_ms,
                    "A computer that holds this model's image reader did not read the picture"
                );
                Ok(None)
            }
        }
    }
}

/// How long a computer asked to read a picture may say nothing at all before
/// it is passed over: the load of its reader and its first layer. Once it
/// reports, the wait is [`first_token_deadline_after`]'s.
const PICTURE_SILENCE: std::time::Duration = std::time::Duration::from_secs(120);

/// The longest a picture is waited for elsewhere, however its readers report and
/// however many are asked: sixty times what eight cores take for Gemma 3's
/// reader. Not a prompt's hour: behind them this computer reads it itself.
const MOST_READING_ELSEWHERE_TAKES: std::time::Duration = std::time::Duration::from_secs(15 * 60);

/// More rows than any reader this build loads makes of one picture (Gemma 3's
/// 256, LLaVA's 576): thousands would push the conversation out of the model's
/// context.
const MOST_ROWS_A_PICTURE_TAKES: u32 = 1024;

/// What a hand-off's pictures and words may come to: the 4 MB a JSON message may
/// be, less room for the rest of it. One picture of any model read here up to
/// Gemma 3 27B's 2.75 MB of rows (3.7 as base64).
const MOST_A_PICTURE_HAND_OFF_CARRIES: usize = 4 * 1024 * 1024 - 64 * 1024;

/// What the pictures of one hand-off may unpack to. Rows hardly compress (Gemma 3
/// 4B's 1.31 MB cross as 1.31), so four times the message is nobody's pictures.
pub(crate) const MOST_ROWS_BYTES_HANDED_OVER: usize = 4 * MOST_A_PICTURE_HAND_OFF_CARRIES;

/// What a picture's rows take unpacked, by its header alone, which is held to the
/// model's `width` where that is known and to what a reader makes of one picture.
pub(crate) fn rows_bytes_as_stated(
    payload: &[u8],
    width: Option<usize>,
) -> Result<usize, SwarmError> {
    match crate::inference::vision::wire_shape(payload) {
        Some((count, wide))
            if (1..=MOST_ROWS_A_PICTURE_TAKES as usize).contains(&count)
                && width.is_none_or(|width| width == wide) =>
        {
            Ok(count.saturating_mul(wide).saturating_mul(2))
        }
        Some((count, wide)) => Err(SwarmError::Validation(format!(
            "a picture's {count} rows of {wide} are not this model's"
        ))),
        None => Err(SwarmError::Validation("a picture without rows".into())),
    }
}

/// Rows another computer sent, as this one keeps and passes them on: held to
/// [`rows_bytes_as_stated`] before any is unpacked, read, and written again from
/// what was read — beside a few rows a payload may carry megabytes no reader of it
/// looks at (security review, 2026-12-24).
pub(crate) fn rows_as_taken_in(
    payload: &[u8],
    width: Option<usize>,
) -> Result<Vec<u8>, SwarmError> {
    rows_bytes_as_stated(payload, width)?;
    let rows = crate::inference::vision::decode_wire_embeddings(payload)?;
    let (count, wide, zstd) = crate::inference::vision::rows_for_the_wire(&rows)?;
    Ok(crate::inference::vision::wire_payload(count, wide, &zstd))
}

type RowsRx = tokio::sync::oneshot::Receiver<crate::types::VisionEncodeResponse>;

/// The reader's answer, waited for as long as its reports move; `None` once
/// they stop, or never came.
async fn rows_while_it_moves(
    mut rows: RowsRx,
    sent_at: std::time::Instant,
    until: std::time::Instant,
    seen: &ProgressSeen,
) -> Option<crate::types::VisionEncodeResponse> {
    let deadline = || {
        first_token_deadline_after(sent_at + PICTURE_SILENCE, sent_at, seen.last_advance())
            .min(until)
    };
    loop {
        let until = deadline();
        match tokio::time::timeout_at(until.into(), &mut rows).await {
            Ok(answer) => return answer.ok(),
            Err(_) if deadline() > until => {}
            Err(_) => return None,
        }
    }
}

/// This request's entry in `pending_vision_results`, taken out however the wait
/// ends — an answer takes it out itself.
struct WaitingForAPicture<'a> {
    state: &'a crate::daemon::SharedState,
    request_id: uuid::Uuid,
    seen: Arc<ProgressSeen>,
    trace: Option<Arc<RequestTrace>>,
}

impl<'a> WaitingForAPicture<'a> {
    fn on(
        state: &'a crate::daemon::SharedState,
        request_id: uuid::Uuid,
        reader: &crate::types::NodeId,
        trace: Option<Arc<RequestTrace>>,
    ) -> Result<(Self, RowsRx), SwarmError> {
        // Never over a live waiter: an id used twice would leave the first
        // request waiting for ever.
        let dashmap::mapref::entry::Entry::Vacant(slot) =
            state.pending_vision_results.entry(request_id)
        else {
            return Err(SwarmError::Internal(format!(
                "duplicate vision request_id {request_id} — refusing to overwrite live waiter"
            )));
        };
        let (tx, rx) = tokio::sync::oneshot::channel();
        let seen = Arc::<ProgressSeen>::default();
        slot.insert(PictureWait {
            reader: reader.clone(),
            rows: tx,
            seen: seen.clone(),
            trace: trace.clone(),
        });
        let waiting = Self {
            state,
            request_id,
            seen,
            trace,
        };
        Ok((waiting, rx))
    }
}

impl Drop for WaitingForAPicture<'_> {
    fn drop(&mut self) {
        self.state.pending_vision_results.remove(&self.request_id);
        if let Some(trace) = &self.trace {
            trace.clear_progress_in(PICTURE_PHASE);
        }
    }
}

/// The holders a request's image may be sent to: every one when nothing
/// restricts the request (`allowed` is `None`), else those inside the scope.
fn in_request_scope(
    holders: Vec<crate::types::NodeId>,
    allowed: Option<&std::collections::HashSet<crate::types::NodeId>>,
) -> Vec<crate::types::NodeId> {
    match allowed {
        None => holders,
        Some(scope) => holders.into_iter().filter(|n| scope.contains(n)).collect(),
    }
}

#[cfg(test)]
mod scope_tests {
    use super::*;
    use crate::types::NodeId;

    /// Private mode: a holder outside the pool never receives the image, and
    /// with no holder inside it the request is refused as private mode's,
    /// naming the encoder rather than a shard number.
    #[test]
    fn an_image_is_never_sent_outside_private_modes_scope() {
        let pool_member = NodeId([1u8; 32]);
        let stranger = NodeId([2u8; 32]);
        let scope: std::collections::HashSet<NodeId> = [pool_member.clone()].into();
        assert_eq!(
            in_request_scope(vec![stranger.clone(), pool_member.clone()], Some(&scope)),
            vec![pool_member]
        );
        assert!(in_request_scope(vec![stranger.clone()], Some(&scope)).is_empty());
        assert_eq!(
            in_request_scope(vec![stranger.clone()], None),
            vec![stranger]
        );

        let refusal = SwarmError::PrivateModeUnavailable {
            model_id: "llava".into(),
            missing_shards: vec![crate::types::MMPROJ_SHARD_INDEX],
        }
        .to_string();
        assert!(refusal.contains("its image encoder"), "{refusal}");
        assert!(!refusal.contains(&u32::MAX.to_string()), "{refusal}");
    }
}

#[cfg(test)]
mod wait_tests {
    use super::*;
    use std::time::Duration;

    fn rows() -> crate::types::VisionEncodeResponse {
        crate::types::VisionEncodeResponse {
            request_id: uuid::Uuid::nil(),
            embeddings: vec![1],
            num_tokens: 256,
            hidden_dim: 2560,
            busy: false,
        }
    }

    /// **A reader that reports for ever is waited for a quarter of an hour**, not
    /// for a prompt's hour.
    #[tokio::test(start_paused = true)]
    async fn a_reader_that_only_reports_is_not_waited_for_for_ever() {
        let seen = Arc::new(ProgressSeen::default());
        let (tx, rx) = tokio::sync::oneshot::channel();
        let sent_at = tokio::time::Instant::now();
        let reader = tokio::spawn({
            let seen = seen.clone();
            async move {
                for layer in 1..=127 {
                    tokio::time::sleep(Duration::from_secs(100)).await;
                    seen.note(layer, 128, tokio::time::Instant::now().into_std());
                }
                drop(tx);
            }
        });
        let until = sent_at.into_std() + MOST_READING_ELSEWHERE_TAKES;
        assert!(rows_while_it_moves(rx, sent_at.into_std(), until, &seen)
            .await
            .is_none());
        assert_eq!(sent_at.elapsed(), MOST_READING_ELSEWHERE_TAKES);
        reader.abort();
    }

    /// Seen 2026-12-23: a picture sent to a volunteer's processor failed after
    /// exactly two minutes, however far its read had got. A reader that says it
    /// moves is waited for; one that says nothing is passed over.
    #[tokio::test(start_paused = true)]
    async fn a_picture_is_waited_for_while_its_reader_says_it_moves() {
        let now = || tokio::time::Instant::now().into_std();
        for reports in [5u32, 0] {
            let seen = Arc::new(ProgressSeen::default());
            let (tx, rx) = tokio::sync::oneshot::channel();
            let sent_at = now();
            let reader = tokio::spawn({
                let seen = seen.clone();
                async move {
                    for layer in 1..=reports {
                        tokio::time::sleep(Duration::from_secs(80)).await;
                        seen.note(layer, 27, tokio::time::Instant::now().into_std());
                    }
                    let rest = if reports > 0 { 80 } else { 300 };
                    tokio::time::sleep(Duration::from_secs(rest)).await;
                    let _ = tx.send(rows());
                }
            });
            let answer =
                rows_while_it_moves(rx, sent_at, sent_at + MOST_READING_ELSEWHERE_TAKES, &seen)
                    .await;
            assert_eq!(answer.is_some(), reports > 0, "{reports} reports");
            let waited = now().saturating_duration_since(sent_at).as_secs();
            assert_eq!(waited, if reports > 0 { 480 } else { 120 });
            reader.abort();
        }
    }
}
