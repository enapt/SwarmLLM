//! A picture's rows as one binary payload, for a computer that asked for them so
//! (`VisionEncodeRequest::takes_binary_rows`).
//!
//! As JSON each byte is written as a number, 3.6 characters on average, and a JSON
//! message is refused past 4 MB: Gemma 3 4B's rows (1.3 MB) came to 4.3, LLaVA's to
//! 16. So the answer was built, never left the computer that read the picture, and
//! the one that asked waited two minutes for nothing (#738).
//!
//! ```text
//! [0]       tag = TENSOR_TAG_PICTURE_ROWS (0x03)
//! [1..17]   request_id (UUID)
//! [17..21]  rows (u32 LE)
//! [21..25]  width (u32 LE)
//! [25..]    zstd of the rows as f16
//! ```

use crate::error::SwarmError;
use crate::types::{LayerForward, VisionEncodeResponse};

/// First byte of the payload, beside `TENSOR_TAG_FORWARD` and `TENSOR_TAG_RESULT`.
pub const TENSOR_TAG_PICTURE_ROWS: u8 = 0x03;

const HEADER: usize = 1 + 16 + 4 + 4;

pub fn encode_picture_rows(answer: &VisionEncodeResponse) -> Vec<u8> {
    let mut payload = Vec::with_capacity(HEADER + answer.embeddings.len());
    payload.push(TENSOR_TAG_PICTURE_ROWS);
    payload.extend_from_slice(answer.request_id.as_bytes());
    payload.extend_from_slice(&answer.num_tokens.to_le_bytes());
    payload.extend_from_slice(&answer.hidden_dim.to_le_bytes());
    payload.extend_from_slice(&answer.embeddings);
    payload
}

/// Larger than any reader's rows (1,024 of them, 8,192 wide, as f16), where the
/// frame they come in may hold 256 MB.
const MOST_ROWS_BYTES: usize = 16 << 20;

/// `None` for anything that is not such a payload, or that nobody here waits
/// for (`waited_for`, by its id) — asked before a byte of it is copied: this
/// frame is read from any peer. What the rows claim to be is checked where they
/// are read (`vision::decode_wire_embeddings`).
pub fn decode_picture_rows(
    payload: &[u8],
    waited_for: impl FnOnce(&uuid::Uuid) -> bool,
) -> Option<VisionEncodeResponse> {
    let (header, rows) = payload.split_at_checked(HEADER)?;
    let word = |at: usize| Some(u32::from_le_bytes(header.get(at..at + 4)?.try_into().ok()?));
    let request_id = uuid::Uuid::from_slice(&header[1..17]).ok()?;
    let taken = header[0] == TENSOR_TAG_PICTURE_ROWS
        && rows.len() <= MOST_ROWS_BYTES
        && waited_for(&request_id);
    taken.then_some(())?;
    Some(VisionEncodeResponse {
        request_id,
        num_tokens: word(17)?,
        hidden_dim: word(21)?,
        embeddings: rows.to_vec(),
        busy: false,
    })
}

/// Opens a first segment's prompt that brings its pictures' rows with it. No
/// text starts so (0xFF is in no UTF-8), and read as a token id it is past every
/// vocabulary's.
const PROMPT_WITH_ROWS: [u8; 4] = [0xFF, b'P', b'I', b'C'];

/// `prompt` with its pictures' `rows` (`vision::wire_payload`) in front of it:
/// `PROMPT_WITH_ROWS | rows' length (u32 LE) | rows | prompt`, what a forward
/// carries to a first segment on another computer.
///
/// Neither encoder wrote [`LayerForward::vision_embeddings`], so a first segment
/// anywhere but here was sent the prompt without its picture (#740). In the
/// payload and not in a trailer, because only the payload is SEALED: a trailer is
/// authenticated, and a relay could read a picture there.
pub(crate) fn prompt_with_its_rows(prompt: &[u8], rows: &[u8]) -> Vec<u8> {
    let mut payload = Vec::with_capacity(8 + rows.len() + prompt.len());
    payload.extend_from_slice(&PROMPT_WITH_ROWS);
    payload.extend_from_slice(&(rows.len() as u32).to_le_bytes());
    payload.extend_from_slice(rows);
    payload.extend_from_slice(prompt);
    payload
}

/// Puts a received forward's rows back where the worker reads them, once, where
/// every forward from a peer comes in. A forward without them is left as it is;
/// one whose lengths do not add up, or whose rows are more than any segment
/// reads, is refused. Nothing is copied but the prompt: this runs before the
/// sender's turn is asked.
pub(crate) fn take_the_rows_off_the_prompt(forward: &mut LayerForward) -> Result<(), SwarmError> {
    let a_first_prompt_pass = forward.layer_range.0 == 0
        && forward.sequence_num == 0
        && forward.index_pos == 0
        && !forward.pre_embedded;
    if !a_first_prompt_pass || !forward.activations.starts_with(&PROMPT_WITH_ROWS) {
        return Ok(());
    }
    // The four bytes that open it, then the rows' length.
    let opening = PROMPT_WITH_ROWS.len() + 4;
    let prompt_at = forward.activations[PROMPT_WITH_ROWS.len()..]
        .first_chunk::<4>()
        .map(|length| u32::from_le_bytes(*length) as usize)
        .filter(|rows| *rows <= crate::inference::vision::MAX_VISION_EMBEDDING_BYTES)
        .map(|rows| opening + rows)
        .filter(|at| *at <= forward.activations.len())
        .ok_or_else(|| SwarmError::Network("a picture's rows cut short, or too many".into()))?;
    let mut rows = std::mem::take(&mut forward.activations);
    forward.activations = rows.split_off(prompt_at);
    rows.drain(..opening);
    forward.vision_embeddings = Some(rows);
    Ok(())
}
