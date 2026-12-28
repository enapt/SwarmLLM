//! Messages about the swarm sent PACKED (FUTURE_WORK #806): their JSON through zstd,
//! before it is sealed (gossip) or framed (to one computer).
//!
//! What a computer says of itself is JSON whose keys and model names repeat: a
//! capability packs to a quarter, a model's description to a tenth (119 KB → 11).
//! Together they were most of what an idle node received after #804 and #805.
//!
//! A packed message is told from a plain one by zstd's own first four bytes, which no
//! JSON begins with. It is WRITTEN only for computers that say they read it
//! (`features::More::READS_PACKED`): to one computer when it does, to everyone while
//! nobody is about who does not (`SharedState::all_peers_read_packed`) — gossip has no
//! recipient to ask.
//!
//! **A stranger chose the packed bytes.** zstd turns a few hundred of them into
//! gigabytes, so the size a frame states is judged before anything is unpacked: no
//! more than [`MAX_UNPACKED_BYTES`], and no more than [`MOST_TIMES_SMALLER`] times
//! what arrived, so a small message cannot buy the parsing of a large one. One that
//! states no size is refused. [`pack`] keeps to the same rule, so nothing it writes
//! is refused.
//!
//! A/B: `SWARMLLM_PACKED_MESSAGES=0` writes every message plain and still reads both.

use std::borrow::Cow;

/// A message under this many bytes goes plain: there is little in it to repeat.
const PACK_FROM_BYTES: usize = 512;

/// The most a message unpacks to: a quarter of what a plain one may hold. The largest
/// of 73 model descriptions held here is 124 KB (2026-12-29), and go-f3's limit for a
/// packed gossip message is the same. Every node that hears one parses it.
const MAX_UNPACKED_BYTES: usize = 1 << 20;

/// The most times larger a message may be than what arrived of it. Model descriptions,
/// which repeat themselves most, pack 7-11 times smaller.
const MOST_TIMES_SMALLER: usize = 24;

const ZSTD_MAGIC: [u8; 4] = [0x28, 0xB5, 0x2F, 0xFD];

const LEVEL: i32 = 3;

/// `SWARMLLM_PACKED_MESSAGES=0`: this node writes none (the A/B arm).
pub(crate) fn packing_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("SWARMLLM_PACKED_MESSAGES").is_ok_and(|v| v == "0"))
}

/// The messages that go packed: what a node says of itself and of the models it knows,
/// public all of it. Not a conversation, nor a pool's own messages: a packed one's
/// length tells something of its words.
pub(crate) fn tells_of_the_swarm(msg: &crate::types::SwarmMessage) -> bool {
    use crate::types::SwarmMessage as M;
    matches!(
        msg,
        M::ModelManifest(_)
            | M::ShardAnnounce(_)
            | M::NodeCapabilityUpdate(_)
            | M::ManifestDigest(_)
            | M::ManifestPull(_)
    )
}

fn a_size_it_may_have(packed: usize, unpacked: usize) -> bool {
    unpacked <= MAX_UNPACKED_BYTES && unpacked <= packed.saturating_mul(MOST_TIMES_SMALLER)
}

/// `json` packed; `None` where it goes plain: packing gains nothing, or the reader
/// would refuse what it makes.
pub(crate) fn pack(json: &[u8]) -> Option<Vec<u8>> {
    if json.len() < PACK_FROM_BYTES {
        return None;
    }
    let packed = zstd::bulk::compress(json, LEVEL).ok()?;
    (packed.len() < json.len() && a_size_it_may_have(packed.len(), json.len())).then_some(packed)
}

/// The JSON of a message that arrived packed or plain.
pub(crate) fn unpack(arrived: &[u8]) -> Result<Cow<'_, [u8]>, String> {
    if !arrived.starts_with(&ZSTD_MAGIC) {
        return Ok(Cow::Borrowed(arrived));
    }
    let stated = zstd::zstd_safe::get_frame_content_size(arrived)
        .ok()
        .flatten()
        .and_then(|size| usize::try_from(size).ok())
        .ok_or("a packed message that states no size")?;
    if !a_size_it_may_have(arrived.len(), stated) {
        return Err(format!(
            "a packed message of {} bytes that states {stated}",
            arrived.len()
        ));
    }
    crate::inference::allreduce::decompress_peer_bytes(arrived, stated).map(Cow::Owned)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn a_description(parts: usize) -> Vec<u8> {
        let parts: Vec<_> = (0..parts)
            .map(|i| {
                serde_json::json!({
                    "index": i,
                    "sha256": blake3::hash(&i.to_le_bytes()).to_hex().to_string(),
                    "tensors": [format!("blk.{i}.attn_q.weight"), format!("blk.{i}.attn_k.weight")],
                })
            })
            .collect();
        serde_json::to_vec(&serde_json::json!({ "shards": parts })).unwrap()
    }

    #[test]
    fn a_message_comes_back_as_it_was_and_a_short_one_goes_plain() {
        let long = a_description(200);
        let packed = pack(&long).unwrap();
        assert!(
            packed.len() * 2 < long.len(),
            "{} of {}",
            packed.len(),
            long.len()
        );
        assert_eq!(unpack(&packed).unwrap(), long);
        assert_eq!(
            unpack(&long).unwrap(),
            long,
            "a plain one is read as before"
        );

        let short = br#"{"HealthPong":{"nonce":1}}"#.to_vec();
        assert_eq!(pack(&short), None);
    }

    /// What a stranger can send: a few hundred bytes that unpack to megabytes, a size
    /// that is not the real one, none at all, and bytes cut short.
    #[test]
    fn a_packed_message_is_judged_by_its_stated_size_before_it_is_unpacked() {
        let zeros = |n: usize| zstd::bulk::compress(&vec![0u8; n], LEVEL).unwrap();
        let bomb = zeros(MAX_UNPACKED_BYTES);
        assert!(bomb.len() < 2_000, "{}", bomb.len());
        assert!(unpack(&bomb).unwrap_err().contains("states"));
        assert!(unpack(&zeros(MAX_UNPACKED_BYTES * 8)).is_err());

        // A stream written without its size, as an encoder that does not know it writes.
        let mut unsized_frame = Vec::new();
        {
            use std::io::Write;
            let mut out = zstd::stream::write::Encoder::new(&mut unsized_frame, LEVEL).unwrap();
            out.write_all(&a_description(50)).unwrap();
            out.finish().unwrap();
        }
        assert!(unpack(&unsized_frame).unwrap_err().contains("no size"));

        // Two frames in a row: the second is past the size the first states.
        let one = pack(&a_description(50)).unwrap();
        let two = [one.clone(), one.clone()].concat();
        assert!(unpack(&two).is_err());
        assert!(unpack(&one[..one.len() / 2]).is_err());
        assert!(unpack(&ZSTD_MAGIC).is_err());
    }

    /// Whatever is packed is read: one that packs smaller than the reader accepts goes
    /// plain instead.
    #[test]
    fn a_message_too_repetitive_for_the_reader_goes_plain() {
        assert_eq!(pack(&vec![b' '; 100_000]), None);
        let too_long = a_description(MAX_UNPACKED_BYTES / 100);
        assert!(too_long.len() > MAX_UNPACKED_BYTES);
        assert_eq!(pack(&too_long), None);
    }
}
