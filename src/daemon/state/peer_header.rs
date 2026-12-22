//! #589: a model's header asked of a computer holding its parts, kept only
//! when it matches the header digest this node's manifest names
//! (`ModelRegistry::header_digest`) — for a node that cannot reach
//! HuggingFace, which otherwise loads no segment of the model and renders
//! every prompt from the model's name.
//!
//! Prior art: BitTorrent's metadata exchange (BEP 9, `ut_metadata`): a peer
//! that has only the info-hash fetches the metadata from peers in pieces and
//! keeps it only once the WHOLE hashes to it; a peer without it says so. The
//! header is our metadata and the manifest's digest our info-hash. A proof
//! against part 0's hash was tried first and dropped: a part is cut at its
//! layers' tensors, so no part holds the header.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use super::SharedState;
use crate::model::shard::MOST_HEADER_BYTES;
use crate::types::{
    features, HeaderAnswer, HeaderDigest, HeaderPiece, ModelId, NetworkCommand, NodeId, ShardId,
};

/// The most holders asked for one header before this gives up.
const MOST_HOLDERS_ASKED: usize = 3;

/// Why no peer's header was taken: `asked` says whether a holder was there
/// to ask. Nobody to ask is a moment (at start, before the holders connect
/// and the header's digest is gossiped) and is tried again soon; a holder that
/// answered wrongly or not at all is held off like a failed fetch from
/// HuggingFace (`model_header_here`). `look_again`: whether looking again in a
/// few seconds may find someone to ask — not where nothing could ask.
#[derive(Debug, Clone)]
pub struct PeerHeaderMiss {
    pub why: String,
    pub asked: bool,
    look_again: bool,
}

impl PeerHeaderMiss {
    /// Nobody to ask YET: no holder connected, or no digest known.
    fn before_asking(why: impl Into<String>) -> Self {
        Self {
            why: why.into(),
            asked: false,
            look_again: true,
        }
    }

    /// Nothing could ask: the network is not running, or the digest known
    /// here names no header a peer could send.
    fn cannot_ask(why: impl Into<String>) -> Self {
        Self {
            why: why.into(),
            asked: false,
            look_again: false,
        }
    }
}

/// Why one holder's header was not taken: it was busy (asked again soon, as a
/// part's BUSY is, never counted as the holder failing), or it failed.
#[derive(Debug, Clone, PartialEq, Eq)]
enum HolderMiss {
    Busy,
    Failed(String),
}

impl From<String> for HolderMiss {
    fn from(why: String) -> Self {
        Self::Failed(why)
    }
}

impl std::fmt::Display for HolderMiss {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Busy => f.write_str("busy"),
            Self::Failed(why) => f.write_str(why),
        }
    }
}

/// The fewest bytes a piece may carry short of the header's end. A holder's
/// share of its upload limit is never under 500 KB (4 s at 1 Mbps,
/// `upload_pacer`), so an honest piece is never shorter; a holder answering in
/// slivers would otherwise keep the model's one fetch for millions of round
/// trips (security review, 2026-12-13).
const LEAST_HEADER_PIECE: u64 = 256 * 1024;

/// How long a holder is waited for: a minute, plus the header at 32 KB/s —
/// a bound on the WHOLE fetch from one holder, scaled by what it sends (the
/// timeout rule: bound what varies), so one that stalls each piece cannot keep
/// the model's one fetch for long. Request-response's own timeout answers a
/// silent peer earlier where it can (`model_header_failed`).
const HOLDER_FLOOR: Duration = Duration::from_secs(60);
const SLOWEST_HEADER_BYTES_PER_SEC: u64 = 32 * 1024;

fn holder_deadline(started: tokio::time::Instant, bytes: u64) -> tokio::time::Instant {
    started + HOLDER_FLOOR + Duration::from_secs(bytes / SLOWEST_HEADER_BYTES_PER_SEC)
}

/// How long HuggingFace is tried alone before the holders of its parts are asked
/// beside it. A refused or unresolvable connection is a TRANSIENT error to the
/// probe, retried after 5, 30 and 120 s (`NETWORK_RETRY_DELAYS`), so behind a
/// blocked or dead link the origin alone takes minutes to fail — the two-node
/// run of 2026-12-13 sent a split to a node still waiting on it. Under a
/// caller's own wait (`GEOMETRY_PROBE_BUDGET`, 8 s), so a holder can answer the
/// request that started the fetch.
const ORIGIN_HEAD_START: Duration = Duration::from_secs(6);
/// How long the holders are looked for while none is known (just after a
/// start, before their parts lists arrive), and how often.
const HOLDERS_LOOKED_FOR: Duration = Duration::from_secs(60);
const HOLDERS_LOOKED_FOR_EVERY: Duration = Duration::from_secs(10);

/// Where a header came from, as the log says it.
fn from_the_origin(source: &super::HfSource) -> String {
    format!("HuggingFace ({})", source.repo_id)
}
fn from_a_holder(holder: &NodeId) -> String {
    format!("{holder}, a computer holding its parts, checked against the manifest's header hash")
}

impl SharedState {
    /// `model_id`'s header from HuggingFace or, where HuggingFace is slow or
    /// out of reach, from a computer holding its parts (#589) — the fetch
    /// `model_header_here` runs. `Ok` says where it came from; `Err` says why
    /// neither gave one, and whether a holder was there to ask.
    ///
    /// A hedged request: HuggingFace alone for [`ORIGIN_HEAD_START`], then
    /// the holders asked beside it, the first header CHECKED kept and the other
    /// fetch dropped. Prior art: hedged requests (Dean & Barroso, "The Tail at
    /// Scale", CACM 2013: a backup request after a short delay, the first
    /// answer kept); BitTorrent's web seeds (BEP 19) fetch from an HTTP origin
    /// and from peers at once. The header is stateless and either copy is the
    /// same bytes, so this is not the hedging of a stateful step #94 removed;
    /// both writers stage to a file of their own and rename, so the one dropped
    /// cannot leave half a header behind. While no holder is known, they are
    /// looked for again every [`HOLDERS_LOOKED_FOR_EVERY`], for
    /// [`HOLDERS_LOOKED_FOR`] or while HuggingFace is still tried.
    pub(super) async fn fetch_model_header_anywhere(
        self: &Arc<Self>,
        model_id: &ModelId,
    ) -> Result<String, (String, bool)> {
        let origin = self.fetch_model_header(model_id);
        tokio::pin!(origin);
        let mut origin_failed = match tokio::time::timeout(ORIGIN_HEAD_START, &mut origin).await {
            Ok(Ok((_, source))) => return Ok(from_the_origin(&source)),
            Ok(Err(why)) => Some(why),
            Err(_) => None,
        };
        let looked_until = tokio::time::Instant::now() + HOLDERS_LOOKED_FOR;
        loop {
            let holders = self.fetch_model_header_from_peers(model_id);
            tokio::pin!(holders);
            let asked = match origin_failed {
                Some(_) => (&mut holders).await,
                None => tokio::select! {
                    got = &mut origin => match got {
                        Ok((_, source)) => return Ok(from_the_origin(&source)),
                        Err(why) => {
                            origin_failed = Some(why);
                            (&mut holders).await
                        }
                    },
                    got = &mut holders => got,
                },
            };
            let miss = match asked {
                Ok((_, holder)) => return Ok(from_a_holder(&holder)),
                Err(miss) => miss,
            };
            let done_looking =
                miss.asked || !miss.look_again || tokio::time::Instant::now() >= looked_until;
            if done_looking {
                let why = match origin_failed {
                    Some(why) => why,
                    None => match (&mut origin).await {
                        Ok((_, source)) => return Ok(from_the_origin(&source)),
                        Err(why) => why,
                    },
                };
                return Err((
                    format!("{why}; from the computers holding its parts: {}", miss.why),
                    miss.asked,
                ));
            }
            // Nobody to ask yet: look again shortly, HuggingFace still tried.
            match origin_failed {
                Some(_) => tokio::time::sleep(HOLDERS_LOOKED_FOR_EVERY).await,
                None => tokio::select! {
                    got = &mut origin => match got {
                        Ok((_, source)) => return Ok(from_the_origin(&source)),
                        Err(why) => origin_failed = Some(why),
                    },
                    _ = tokio::time::sleep(HOLDERS_LOOKED_FOR_EVERY) => {}
                },
            }
        }
    }

    /// Fetch `model_id`'s header from a computer holding a part of it that
    /// serves one (`features::SERVES_MODEL_HEADER`), among those its parts
    /// may come from (`permitted_part_sources`), and keep it only once the
    /// whole matches the header digest this node knows
    /// (`ModelRegistry::header_digest`: its own check on HuggingFace, else its
    /// manifest's) — the manifest this node takes its parts' hashes from, so a
    /// header taken this way is as trusted as the parts beside it. Returns the
    /// header's path and the holder it came from; asked after HuggingFace was
    /// slow or failed (`fetch_model_header_anywhere`).
    pub async fn fetch_model_header_from_peers(
        self: &Arc<Self>,
        model_id: &ModelId,
    ) -> Result<(PathBuf, NodeId), PeerHeaderMiss> {
        let asks = self
            .models
            .header_asks
            .get()
            .and_then(|w| w.upgrade())
            .ok_or_else(|| PeerHeaderMiss::cannot_ask("the network is not running"))?;
        let Some(digest) = self.model_registry.header_digest(model_id) else {
            let asked = self.ask_holders_for_the_manifest(&asks, model_id);
            return Err(PeerHeaderMiss::before_asking(format!(
                "no hash of its header is known here to check one by (its manifest asked of {asked} \
                 computers holding its parts)"
            )));
        };
        if digest.size_bytes == 0 || digest.size_bytes > MOST_HEADER_BYTES {
            return Err(PeerHeaderMiss::cannot_ask(format!(
                "its manifest names a header of {} bytes",
                digest.size_bytes
            )));
        }
        let holders = self.header_holders(model_id);
        if holders.is_empty() {
            return Err(PeerHeaderMiss::before_asking(
                "no computer holding its parts that serves its header is connected",
            ));
        }
        let (mut why, mut failed) = (Vec::new(), false);
        for holder in holders {
            match self
                .header_from_holder(&asks, model_id, &holder, &digest)
                .await
            {
                Ok(path) => return Ok((path, holder)),
                Err(e) => {
                    tracing::debug!(model = %model_id, %holder, why = %e, "A holder's header was not taken");
                    failed |= e != HolderMiss::Busy;
                    why.push(format!("{holder}: {e}"));
                }
            }
        }
        // Holders that were only busy were not a failure: asked again soon.
        Err(PeerHeaderMiss {
            why: why.join("; "),
            asked: failed,
            look_again: true,
        })
    }

    /// Ask the computers a header would be asked of for their manifest of
    /// `model_id` — the `getdata` of announce-then-pull (#91), a
    /// `SwarmMessage::ManifestPull` answered as any catch-up and merged unknown
    /// → known (`ModelRegistry::register`): a node whose manifest settled
    /// before a holder pinned the header's digest is never told it by gossip,
    /// which repeats a manifest only when its hash changes, and the digest is
    /// outside the hash (the two-node run of 2026-12-13: a holder pinned it 30 s
    /// after the asker had the manifest, and its broadcast was held for the
    /// day). Returns how many were asked.
    fn ask_holders_for_the_manifest(
        &self,
        asks: &tokio::sync::mpsc::Sender<NetworkCommand>,
        model_id: &ModelId,
    ) -> usize {
        let mut asked = 0;
        for holder in self.header_holders(model_id) {
            let Some(target_peer_bytes) = self.resolve_connected_peer_id_bytes(&holder) else {
                continue;
            };
            let pull = crate::types::SwarmMessage::ManifestPull(crate::types::ManifestPull {
                models: vec![model_id.clone()],
            });
            let sent = asks
                .try_send(NetworkCommand::SendDirectMessage {
                    target_peer_bytes,
                    message: pull,
                    delivery_request_id: None,
                })
                .is_ok();
            asked += usize::from(sent);
        }
        asked
    }

    /// Up to [`MOST_HOLDERS_ASKED`] computers to ask for `model_id`'s header:
    /// holders of any of its parts that serve one, among those a part itself
    /// may come from — so a header never reaches past where a part could.
    /// Every holder of a part holds the header its parts load by.
    fn header_holders(&self, model_id: &ModelId) -> Vec<NodeId> {
        let parts = self
            .model_registry
            .get_manifest(model_id)
            .map(|m| m.shards.iter().map(|s| s.index).collect::<Vec<_>>())
            .unwrap_or_default();
        let mut holders: Vec<NodeId> = Vec::new();
        for index in parts {
            let of_part = self.model_registry.shard_holders(&ShardId {
                model_id: model_id.clone(),
                index,
            });
            for holder in self.permitted_part_sources(&of_part) {
                if holders.len() >= MOST_HOLDERS_ASKED {
                    return holders;
                }
                if !holders.contains(holder)
                    && self.peer_advertises_feature(holder, features::SERVES_MODEL_HEADER)
                {
                    holders.push(holder.clone());
                }
            }
        }
        holders
    }

    /// May a worker load `model_id` here — is there a header to read its parts
    /// by? On disk; cut now from a file that begins with it — the model held
    /// whole as one part, or its source GGUF (`ensure_gguf_header`, the
    /// loader's own cut); or fetched now (`model_header_here`: HuggingFace,
    /// else a holder of its parts, #589). Asked before the loads a node starts
    /// without a request of its own — its parts landing
    /// (`check_and_load_model`) and a peer's forward — so a node that cannot
    /// reach HuggingFace serves the parts it holds. Holding part 0 alone is no
    /// answer: a part cut at its layers' tensors holds no header.
    ///
    /// With the header here, the side files the parts here are read with are
    /// asked for where this node lacks them (#672, #673), and not waited for: a
    /// request that loads the model waits (`side_files_for_a_load`).
    pub async fn header_for_a_load(self: &Arc<Self>, model_id: &ModelId) -> bool {
        let dir = self.model_dir(&model_id.0);
        let here = dir.join(crate::model::shard::HEADER_FILENAME).exists() || {
            let cut = tokio::task::spawn_blocking(move || {
                crate::inference::split::ensure_gguf_header(&dir).is_ok()
            })
            .await
            .unwrap_or(false);
            cut || self.model_header_here(model_id).await.is_some()
        };
        if here {
            let _ = self.side_files_asked_for(model_id, None);
        }
        here
    }

    /// Ask `holder` for the header in pieces, check the whole against
    /// `digest`, and keep it. A header that does not match is dropped whole:
    /// one holder sent every piece of it, so that holder is the one that
    /// failed.
    async fn header_from_holder(
        &self,
        asks: &tokio::sync::mpsc::Sender<NetworkCommand>,
        model_id: &ModelId,
        holder: &NodeId,
        digest: &HeaderDigest,
    ) -> Result<PathBuf, HolderMiss> {
        let peer_bytes = self
            .peer_id_map
            .get(holder)
            .map(|b| b.clone())
            .filter(|b| !b.is_empty())
            .ok_or_else(|| "not connected".to_string())?;
        let header_len = digest.size_bytes;
        let started = tokio::time::Instant::now();
        let deadline = holder_deadline(started, header_len);
        // Bounded by the caller: at most `MOST_HEADER_BYTES`.
        let mut header = Vec::with_capacity(header_len as usize);
        loop {
            let piece = self
                .ask_header_piece(asks, &peer_bytes, model_id, header.len() as u64, deadline)
                .await?;
            let left = header_len - header.len() as u64;
            let carried = piece.bytes.len() as u64;
            let fits = piece.header_len == header_len
                && piece.offset == header.len() as u64
                && carried >= LEAST_HEADER_PIECE.min(left)
                && carried <= left;
            if !fits {
                return Err(format!(
                    "a piece of {carried} bytes at {} of a {}-byte header does not continue the \
                     {header_len}-byte header its manifest names",
                    piece.offset, piece.header_len
                )
                .into());
            }
            header.extend_from_slice(&piece.bytes);
            if header.len() as u64 == header_len {
                break;
            }
        }

        // Checked BEFORE it is written, and written once, atomically, so a
        // load never reads a header this check would refuse.
        let expected = digest.hash;
        let dir = self.model_dir(&model_id.0);
        let header_path = dir.join(crate::model::shard::HEADER_FILENAME);
        let written = header_path.clone();
        tokio::task::spawn_blocking(move || -> Result<(), String> {
            if *blake3::hash(&header).as_bytes() != expected {
                return Err("a header other than the one its manifest names".into());
            }
            std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
            let tmp = dir.join(format!("gguf_header.peer.{}.tmp", uuid::Uuid::new_v4()));
            std::fs::write(&tmp, &header).map_err(|e| e.to_string())?;
            std::fs::rename(&tmp, &written).map_err(|e| {
                let _ = std::fs::remove_file(&tmp);
                e.to_string()
            })
        })
        .await
        .map_err(|e| format!("the check stopped: {e}"))??;
        Ok(header_path)
    }

    /// One piece of `model_id`'s header at `offset`, asked of `peer_bytes`,
    /// waited for until `deadline`.
    async fn ask_header_piece(
        &self,
        asks: &tokio::sync::mpsc::Sender<NetworkCommand>,
        peer_bytes: &[u8],
        model_id: &ModelId,
        offset: u64,
        deadline: tokio::time::Instant,
    ) -> Result<HeaderPiece, HolderMiss> {
        /// Takes the ask's oneshot back when the wait ends, however it ends.
        struct Forget<'a>(&'a SharedState, uuid::Uuid);
        impl Drop for Forget<'_> {
            fn drop(&mut self) {
                self.0.models.pending_header_fetches.remove(&self.1);
            }
        }
        let request_id = uuid::Uuid::new_v4();
        let (tx, rx) = tokio::sync::oneshot::channel();
        self.models.pending_header_fetches.insert(request_id, tx);
        let _forget = Forget(self, request_id);
        asks.send(NetworkCommand::SendModelHeaderFetch {
            target_peer_bytes: peer_bytes.to_vec(),
            request_id,
            model_id: model_id.clone(),
            offset,
        })
        .await
        .map_err(|_| "the network loop stopped".to_string())?;
        match tokio::time::timeout_at(deadline, rx).await {
            Ok(Ok(HeaderAnswer::Piece(piece))) => Ok(piece),
            Ok(Ok(HeaderAnswer::Busy)) => Err(HolderMiss::Busy),
            Ok(Ok(HeaderAnswer::Declined)) => {
                Err(HolderMiss::Failed("it declined, or did not answer".into()))
            }
            Ok(Err(_)) => Err(HolderMiss::Failed("no answer".into())),
            Err(_) => Err(HolderMiss::Failed("too slow".into())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::NetworkCommand;

    fn test_state() -> Arc<SharedState> {
        let dir = tempfile::tempdir().unwrap().keep();
        let mut config = crate::config::Config::default();
        config.node.data_dir = dir.clone();
        let db = crate::storage::db::Database::open(&dir).unwrap();
        let executor = Arc::new(tokio::sync::Mutex::new(
            crate::inference::executor::ModelExecutor::new(),
        ));
        let (state, _, _) = SharedState::new(
            config,
            crate::identity::Identity::generate(),
            db,
            executor,
            None,
        );
        state
    }

    /// A header of ~600 KB — several pieces of `LEAST_HEADER_PIECE` — and
    /// its digest.
    fn header() -> (Vec<u8>, HeaderDigest) {
        let bytes: Vec<u8> = (0..600 * 1024 + 17).map(|i| (i % 251) as u8).collect();
        let digest = HeaderDigest {
            size_bytes: bytes.len() as u64,
            hash: *blake3::hash(&bytes).as_bytes(),
        };
        (bytes, digest)
    }

    /// A holder answering every ask with a piece of `header` of
    /// `LEAST_HEADER_PIECE`, turned into an answer by `spoil`.
    fn holder_answering(
        state: &Arc<SharedState>,
        header: Vec<u8>,
        spoil: fn(HeaderPiece) -> HeaderAnswer,
    ) -> tokio::sync::mpsc::Sender<NetworkCommand> {
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let state = state.clone();
        tokio::spawn(async move {
            let header_len = header.len() as u64;
            while let Some(cmd) = rx.recv().await {
                let NetworkCommand::SendModelHeaderFetch {
                    request_id, offset, ..
                } = cmd
                else {
                    continue;
                };
                // The smallest pieces an honest holder sends, so the header
                // crosses in several.
                let end = (offset + LEAST_HEADER_PIECE).min(header_len);
                let piece = HeaderPiece {
                    header_len,
                    offset,
                    bytes: header[offset as usize..end as usize].to_vec(),
                };
                if let Some((_, tx)) = state.models.pending_header_fetches.remove(&request_id) {
                    let _ = tx.send(spoil(piece));
                }
            }
        });
        tx
    }

    /// #589: a header asked of a holder is kept only when the whole matches
    /// the digest this node knows. A holder that changes one byte, names
    /// another length, or answers in slivers leaves no header behind; a busy
    /// one is told apart from a failed one.
    #[tokio::test]
    async fn a_peers_header_is_kept_only_when_it_matches_the_digest() {
        let state = test_state();
        let model = ModelId("m-589".into());
        let holder = NodeId([7; 32]);
        state.peer_id_map.insert(holder.clone(), vec![1, 2, 3]);
        let (header, digest) = header();
        let header_path = state
            .model_dir(&model.0)
            .join(crate::model::shard::HEADER_FILENAME);

        assert!(
            digest.size_bytes > 2 * LEAST_HEADER_PIECE,
            "the header crosses in pieces"
        );
        type Spoil = fn(HeaderPiece) -> HeaderAnswer;
        let spoils: [(&str, Spoil); 4] = [
            ("a changed byte", |mut p| {
                if p.offset == LEAST_HEADER_PIECE {
                    p.bytes[100] ^= 1;
                }
                HeaderAnswer::Piece(p)
            }),
            ("a changed last byte", |mut p| {
                if p.offset + p.bytes.len() as u64 == p.header_len {
                    if let Some(b) = p.bytes.last_mut() {
                        *b ^= 1;
                    }
                }
                HeaderAnswer::Piece(p)
            }),
            ("another length", |mut p| {
                p.header_len += 1;
                HeaderAnswer::Piece(p)
            }),
            ("a sliver", |mut p| {
                p.bytes.truncate(100);
                HeaderAnswer::Piece(p)
            }),
        ];
        for (what, spoil) in spoils {
            let asks = holder_answering(&state, header.clone(), spoil);
            let got = state
                .header_from_holder(&asks, &model, &holder, &digest)
                .await;
            assert!(
                matches!(got, Err(HolderMiss::Failed(_))),
                "{what} was taken: {got:?}"
            );
            assert!(!header_path.exists(), "{what} left a header behind");
        }
        let asks = holder_answering(&state, header.clone(), |_| HeaderAnswer::Busy);
        let got = state
            .header_from_holder(&asks, &model, &holder, &digest)
            .await;
        assert_eq!(got, Err(HolderMiss::Busy));

        let asks = holder_answering(&state, header.clone(), HeaderAnswer::Piece);
        let got = state
            .header_from_holder(&asks, &model, &holder, &digest)
            .await;
        assert_eq!(got, Ok(header_path.clone()));
        assert_eq!(std::fs::read(&header_path).unwrap(), header);
        assert!(state.models.pending_header_fetches.is_empty());
    }
}
