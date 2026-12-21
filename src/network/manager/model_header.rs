//! #589: a model's header (`gguf_header.bin`) served to a peer and asked of
//! one. Mirrors the prefix-KV fetch: the request is JSON, the answer a binary
//! frame (`WIRE_TAG_MODEL_HEADER`), the header checked and read off the event
//! loop and answered through a ticket, and the asker's oneshot resolved on the
//! answer or on the request's failure. A header is served only where it
//! matches the digest this node's manifest names (`ModelRegistry::header_digest`),
//! the one the asker checks it against.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};

use libp2p::request_response::{self, OutboundRequestId};

use super::NetworkManager;
use crate::model::shard::{HEADER_FILENAME, MOST_HEADER_BYTES};
use crate::network::protocol::{
    ModelHeaderDataResp, ModelHeaderFetchReq, SwarmRequest, SwarmResponse, MODEL_HEADER_PIECE_BYTES,
};
use crate::types::{HeaderAnswer, HeaderDigest, HeaderPiece, NetworkCommand};

/// The most header asks this node serves at once. The first ask of a model's
/// header hashes it (milliseconds, once per file: `CHECKED`), and a node asks
/// for a header once per model it lacks one of; past it the answer is BUSY.
pub(super) const MOST_HEADER_ASKS_SERVED: usize = 2;

impl NetworkManager {
    /// Answer a peer's [`ModelHeaderFetchReq`]. Declined to an unauthenticated
    /// peer, for a copy that is not the swarm's upload, a model kept on this
    /// computer, on a metered connection, or one whose manifest names no header
    /// digest — the gates a part's transfer and a prompt's saved state answer
    /// to; BUSY past [`MOST_HEADER_ASKS_SERVED`] or where the one upload limit
    /// is spoken for (#335: a piece books its share like a part's answer, and
    /// goes when its share ends). Else checked and read off the event loop.
    pub(super) fn serve_model_header(
        &mut self,
        peer: libp2p::PeerId,
        req: ModelHeaderFetchReq,
        channel: request_response::ResponseChannel<SwarmResponse>,
    ) {
        let authenticated = self
            .peer_to_node
            .get(&peer)
            .is_some_and(|nid| self.shared_state.peer_registry.contains_key(&*nid));
        let declined = if !authenticated {
            Some("the peer is not authenticated")
        } else if self
            .shared_state
            .model_registry
            .model_is_withheld(&req.model_id)
        {
            Some("this copy is not the swarm's upload")
        } else if self.shared_state.kept_on_this_computer(&req.model_id) {
            Some("the model is kept on this computer")
        } else if self.shared_state.metered_hold_now() {
            Some("this connection is metered")
        } else {
            None
        };
        let digest = self
            .shared_state
            .model_registry
            .header_digest(&req.model_id);
        let digest = match (declined, digest) {
            (None, Some(digest)) => digest,
            (why, _) => {
                let why = why.unwrap_or("no header digest of the model is known here");
                tracing::debug!(%peer, model = %req.model_id, why, "Not serving a model's header");
                self.answer_header_ask(channel, req.request_id, HeaderAnswer::Declined);
                return;
            }
        };
        if self.pending_model_header_inbound.len() >= MOST_HEADER_ASKS_SERVED {
            self.answer_header_ask(channel, req.request_id, HeaderAnswer::Busy);
            return;
        }
        let header = self
            .shard_store
            .model_dir(&req.model_id)
            .join(HEADER_FILENAME);
        // Nothing is booked for a header this node does not hold, or holds
        // another of: a stat (as a part's answer makes, `prepare_shard_read`)
        // and a verdict kept in memory. A peer asking for headers held nowhere
        // here booked the one upload limit and sent nothing (security review,
        // 2026-12-13).
        let held = std::fs::metadata(&header)
            .ok()
            .filter(|m| m.len() == digest.size_bytes)
            .is_some_and(|m| {
                checked_verdict(&header, m.len(), m.modified().ok(), &digest) != Some(false)
            });
        if !held {
            tracing::debug!(%peer, model = %req.model_id, "Not serving a model's header: none matching its digest is held here");
            self.answer_header_ask(channel, req.request_id, HeaderAnswer::Declined);
            return;
        }
        // What the piece will carry: the digest says how long the header is.
        let to_book = digest
            .size_bytes
            .saturating_sub(req.offset)
            .min(MODEL_HEADER_PIECE_BYTES);
        let bw_limit = self
            .shared_state
            .cfg()
            .resources
            .shard_upload_mbps(self.shared_state.contribution());
        let from = super::upload_pacer::network_share_on().then(|| {
            self.peer_remote_addrs
                .get(&peer)
                .map_or(crate::network::helpers::NetGroup::UNADDRESSED, |r| r.group)
        });
        // A reply crossing this computer comes first (#642), as for a part.
        let yielding = self.uploads_yield_now();
        let asking = self.asking(
            peer,
            super::upload_pacer::Fetched::Header(req.model_id.clone()),
            req.offset,
        );
        let (grant, news) = self.upload_pacer.grant(
            std::time::Instant::now(),
            asking,
            to_book,
            bw_limit,
            from,
            yielding,
        );
        super::upload_pacer::log_size_news(&peer, news);
        let (most, release) = match grant {
            super::upload_pacer::Grant::Serve { bytes, release } => (bytes, release),
            super::upload_pacer::Grant::Busy { .. } => {
                self.answer_header_ask(channel, req.request_id, HeaderAnswer::Busy);
                return;
            }
        };
        let granted_at = std::time::Instant::now();
        let ticket = uuid::Uuid::new_v4();
        self.pending_model_header_inbound
            .insert(ticket, (req.request_id, granted_at, channel));
        let net_tx = self.internal_cmd_tx.clone();
        let state = self.shared_state.clone();
        let (request_id, offset) = (req.request_id, req.offset);
        tokio::spawn(async move {
            let piece =
                tokio::task::spawn_blocking(move || header_piece(&header, &digest, offset, most))
                    .await
                    .ok()
                    .flatten();
            let answer = match piece {
                Some(piece) => {
                    // Sent when its share of the upload limit ends, counted
                    // with the parts' bytes it shares the limit with — busy
                    // instead if a reply began crossing this computer while
                    // it waited (#642).
                    tokio::time::sleep_until(tokio::time::Instant::from_std(release)).await;
                    if super::upload_pacer::turned_busy_at_release(
                        granted_at,
                        release,
                        &state.metrics.inference,
                    ) {
                        HeaderAnswer::Busy
                    } else {
                        state.metrics.shard_bytes_out.fetch_add(
                            piece.bytes.len() as u64,
                            std::sync::atomic::Ordering::Relaxed,
                        );
                        HeaderAnswer::Piece(piece)
                    }
                }
                None => HeaderAnswer::Declined,
            };
            let _ = net_tx
                .send(NetworkCommand::DeliverModelHeaderResponse {
                    ticket,
                    request_id,
                    answer,
                })
                .await;
        });
    }

    fn answer_header_ask(
        &mut self,
        channel: request_response::ResponseChannel<SwarmResponse>,
        request_id: uuid::Uuid,
        answer: HeaderAnswer,
    ) {
        let resp = SwarmResponse::ModelHeaderData(ModelHeaderDataResp { request_id, answer });
        let _ = self
            .swarm
            .behaviour_mut()
            .request_response
            .send_response(channel, resp);
    }

    /// Send what [`Self::serve_model_header`]'s task read on the channel it
    /// stored.
    pub(super) fn deliver_model_header(
        &mut self,
        ticket: uuid::Uuid,
        request_id: uuid::Uuid,
        answer: HeaderAnswer,
    ) {
        let Some((stored_request_id, _, channel)) =
            self.pending_model_header_inbound.remove(&ticket)
        else {
            tracing::debug!(%ticket, "A served header piece's channel was already swept");
            return;
        };
        let served = match &answer {
            HeaderAnswer::Piece(p) => p.bytes.len(),
            // The task answers busy only for a reply that began crossing this
            // computer while the piece waited (#642): counted on the hold.
            HeaderAnswer::Busy => {
                self.note_answer_held_at_release();
                0
            }
            _ => 0,
        };
        // The stored id: the task was handed it, and only this is the asker's.
        let answer = if stored_request_id == request_id {
            answer
        } else {
            HeaderAnswer::Declined
        };
        let resp = SwarmResponse::ModelHeaderData(ModelHeaderDataResp {
            request_id: stored_request_id,
            answer,
        });
        if self
            .swarm
            .behaviour_mut()
            .request_response
            .send_response(channel, resp)
            .is_err()
        {
            tracing::debug!(%ticket, "A served header piece's channel closed");
        } else {
            tracing::debug!(%ticket, bytes = served, "DIAG: served a model's header piece");
        }
    }

    /// Ask `target_peer_bytes` for a piece of `model_id`'s header; the oneshot
    /// in `state.models.pending_header_fetches` is answered `Declined` here
    /// when the peer cannot be asked.
    pub(super) fn send_model_header_fetch(
        &mut self,
        target_peer_bytes: Vec<u8>,
        request_id: uuid::Uuid,
        model_id: crate::types::ModelId,
        offset: u64,
    ) {
        let peer = libp2p::PeerId::from_bytes(&target_peer_bytes)
            .ok()
            .filter(|p| self.swarm.is_connected(p));
        let Some(peer) = peer else {
            self.model_header_answered(request_id, HeaderAnswer::Declined);
            return;
        };
        let outbound = self.swarm.behaviour_mut().request_response.send_request(
            &peer,
            SwarmRequest::ModelHeaderFetch(ModelHeaderFetchReq {
                request_id,
                model_id,
                offset,
            }),
        );
        self.pending_model_header_outbound
            .insert(outbound, request_id);
    }

    /// A response arrived for `outbound`: if it was a header ask, resolve its
    /// asker — with the answer, or `Declined` where the holder answered with
    /// something else — and say so (`true`).
    pub(super) fn model_header_arrived(
        &mut self,
        outbound: OutboundRequestId,
        response: &SwarmResponse,
    ) -> bool {
        // The asker's own id, never the one the answer names.
        let Some(request_id) = self.pending_model_header_outbound.remove(&outbound) else {
            return false;
        };
        let answer = match response {
            SwarmResponse::ModelHeaderData(resp) => resp.answer.clone(),
            _ => HeaderAnswer::Declined,
        };
        self.model_header_answered(request_id, answer);
        true
    }

    /// `outbound` failed: resolve its asker, if it was a header ask.
    pub(super) fn model_header_failed(&mut self, outbound: &OutboundRequestId) {
        if let Some(request_id) = self.pending_model_header_outbound.remove(outbound) {
            self.model_header_answered(request_id, HeaderAnswer::Declined);
        }
    }

    fn model_header_answered(&self, request_id: uuid::Uuid, answer: HeaderAnswer) {
        if let Some((_, tx)) = self
            .shared_state
            .models
            .pending_header_fetches
            .remove(&request_id)
        {
            let _ = tx.send(answer);
        }
    }
}

/// A header file checked against a digest, as it was when checked, and
/// whether it matched: a file replaced since (another length or change time),
/// or a digest changed since, is checked again.
struct Checked {
    len: u64,
    modified: Option<std::time::SystemTime>,
    digest: HeaderDigest,
    matches: bool,
}

/// Every header checked here, by its path — a mismatch kept as a match is —
/// so an asker asking piece after piece cannot make every piece hash the
/// header again. Bounded all the same; past it an entry goes.
static CHECKED: LazyLock<Mutex<HashMap<PathBuf, Checked>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
const MOST_CHECKED: usize = 512;

/// What [`CHECKED`] knows of the header at `header` as it is now — `None`
/// where it was not checked as it is, against `digest`. Memory only.
fn checked_verdict(
    header: &Path,
    len: u64,
    modified: Option<std::time::SystemTime>,
    digest: &HeaderDigest,
) -> Option<bool> {
    CHECKED
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .get(header)
        .filter(|c| c.len == len && c.modified == modified && c.digest == *digest)
        .map(|c| c.matches)
}

/// The piece of the header at `header` starting at `offset`, at most `most`
/// bytes — or `None` where this node holds no header there, the header does
/// not match `digest` (another upload's, or none this node's manifest
/// describes), or `offset` is past its end. Blocking: reads, and the first time
/// hashes, the header.
fn header_piece(
    header: &Path,
    digest: &HeaderDigest,
    offset: u64,
    most: u64,
) -> Option<HeaderPiece> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = std::fs::File::open(header).ok()?;
    let meta = file.metadata().ok()?;
    let (len, modified) = (meta.len(), meta.modified().ok());
    if len != digest.size_bytes || len == 0 || len > MOST_HEADER_BYTES {
        return None;
    }
    let matches = match checked_verdict(header, len, modified, digest) {
        Some(matches) => matches,
        None => {
            let mut hasher = blake3::Hasher::new();
            // Bounded just above by `MOST_HEADER_BYTES`.
            let read = std::io::copy(&mut (&mut file).take(len), &mut hasher).ok()?;
            let matches = read == len && *hasher.finalize().as_bytes() == digest.hash;
            let mut checked = CHECKED.lock().unwrap_or_else(|p| p.into_inner());
            if checked.len() >= MOST_CHECKED && !checked.contains_key(header) {
                if let Some(any) = checked.keys().next().cloned() {
                    checked.remove(&any);
                }
            }
            checked.insert(
                header.to_path_buf(),
                Checked {
                    len,
                    modified,
                    digest: *digest,
                    matches,
                },
            );
            matches
        }
    };
    if !matches {
        return None;
    }
    if offset >= len || most == 0 {
        return None;
    }
    let piece_len = (len - offset).min(MODEL_HEADER_PIECE_BYTES).min(most) as usize;
    let mut bytes = vec![0u8; piece_len];
    file.seek(SeekFrom::Start(offset)).ok()?;
    file.read_exact(&mut bytes).ok()?;
    Some(HeaderPiece {
        header_len: len,
        offset,
        bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A header is served in pieces that make it whole only where it matches
    /// the digest it is served by; another file under the same digest — another
    /// upload's header, or one changed since — is served nothing.
    #[test]
    fn a_header_is_served_only_where_it_matches_the_digest() {
        let dir = tempfile::tempdir().unwrap();
        let header = dir.path().join(HEADER_FILENAME);
        let bytes: Vec<u8> = (0..3 * 1024 + 17).map(|i| (i % 251) as u8).collect();
        std::fs::write(&header, &bytes).unwrap();
        let digest = HeaderDigest {
            size_bytes: bytes.len() as u64,
            hash: *blake3::hash(&bytes).as_bytes(),
        };

        let first = header_piece(&header, &digest, 0, 1024).expect("a piece at 0");
        assert_eq!(
            first.bytes.len(),
            1024,
            "a piece is cut at what its share allows"
        );
        assert_eq!(first.header_len, bytes.len() as u64);
        let mut whole = first.bytes;
        while (whole.len() as u64) < digest.size_bytes {
            let next = header_piece(&header, &digest, whole.len() as u64, 1024).unwrap();
            assert_eq!(next.offset, whole.len() as u64);
            whole.extend(next.bytes);
        }
        assert_eq!(whole, bytes);
        assert!(header_piece(&header, &digest, digest.size_bytes, 1024).is_none());

        // Another upload's header of the same length.
        let other = HeaderDigest {
            hash: *blake3::hash(b"another").as_bytes(),
            ..digest
        };
        assert!(header_piece(&header, &other, 0, 1024).is_none());
        assert_eq!(
            checked_verdict(
                &header,
                digest.size_bytes,
                std::fs::metadata(&header).unwrap().modified().ok(),
                &other
            ),
            Some(false),
            "a mismatch is kept, so the next ask books nothing and hashes nothing"
        );
        // A header of another length than the digest says.
        let longer = HeaderDigest {
            size_bytes: digest.size_bytes + 1,
            ..digest
        };
        assert!(header_piece(&header, &longer, 0, 1024).is_none());
        // The same length, changed since it was checked.
        let mut changed = bytes.clone();
        changed[5] ^= 1;
        std::fs::write(&header, &changed).unwrap();
        let later = std::time::SystemTime::now() + std::time::Duration::from_secs(5);
        std::fs::File::options()
            .write(true)
            .open(&header)
            .unwrap()
            .set_modified(later)
            .unwrap();
        assert!(header_piece(&header, &digest, 0, 1024).is_none());
        assert!(header_piece(&dir.path().join("none.bin"), &digest, 0, 1024).is_none());
    }
}
