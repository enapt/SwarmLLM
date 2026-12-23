//! Image readers in memory and the pictures they read: one load, one read a picture, and an end to both.
//!
//! A conversation sends its pictures again with every question (the OpenAI and Anthropic APIs keep no state), and each
//! was read from the start each time: 23 s of eight cores for Gemma 3's reader, minutes on a slower processor, for every
//! follow-up. And a reader once loaded stayed until the program ended, on every computer that ever read one picture:
//! 1.7 GB for Gemma 3's (851 MB of f16, held as f32).
//!
//! Prior art: llama.cpp's server keys a picture by a hash of its pixels and keeps its place in the prompt cache; vLLM's
//! multi-modal processor cache and SGLang's embedding cache keep a picture's rows by the same kind of hash, least
//! recently used first out. Ours keeps the rows as a wire carries them, so a picture another computer read is kept the
//! same way.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use dashmap::DashMap;

use super::SharedState;
use crate::error::SwarmError;
use crate::inference::vision::{self, VisionModule};
use crate::types::{ImageData, ModelId};

/// Memory the read pictures may take: 48 of Gemma 3's (1.3 MB each), 13 of LLaVA's.
const MOST_ROWS_BYTES: usize = 64 * 1024 * 1024;

/// A picture nobody asked about for this long is read again if somebody does.
const ROWS_KEPT_FOR: Duration = Duration::from_secs(30 * 60);

/// Which picture, for which model: a hash of the model's id and the pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct PictureKey([u8; 32]);

impl PictureKey {
    pub(crate) fn of(model_id: &ModelId, picture: &ImageData) -> Self {
        let mut hash = blake3::Hasher::new();
        hash.update(&(model_id.0.len() as u64).to_le_bytes());
        hash.update(model_id.0.as_bytes());
        hash.update(&picture.width.to_le_bytes());
        hash.update(&picture.height.to_le_bytes());
        hash.update(&picture.rgb_bytes);
        Self(*hash.finalize().as_bytes())
    }
}

struct KeptRows {
    model_id: ModelId,
    payload: Arc<Vec<u8>>,
    used: Instant,
    read_by: ReadBy,
}

/// Whose reader made a picture's rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReadBy {
    ThisComputer,
    /// Nothing here can check them beyond their shape, so they go
    /// [`ROWS_KEPT_FOR`] after they came however often they are asked for: a
    /// computer that reads pictures wrongly spoils half an hour, not every
    /// question of a conversation.
    Another,
}

struct HeldReader {
    module: Arc<VisionModule>,
    used: Instant,
}

/// `SharedState::pictures`.
#[derive(Default)]
pub struct Pictures {
    readers: DashMap<ModelId, HeldReader>,
    /// Held while a reader loads: two pictures at once would load it twice.
    loading: Mutex<()>,
    /// Held while another computer's picture is read: one at a time.
    for_another: tokio::sync::Mutex<()>,
    rows: Mutex<HashMap<PictureKey, KeptRows>>,
}

impl Pictures {
    /// Wait for the turn to read a picture for ANOTHER computer.
    pub(crate) async fn a_turn_for_another_computer(&self) -> tokio::sync::MutexGuard<'_, ()> {
        self.for_another.lock().await
    }

    /// The rows of a picture read before, as a wire carries them (`vision::wire_payload`).
    pub(crate) fn rows_of(&self, key: &PictureKey, now: Instant) -> Option<Arc<Vec<u8>>> {
        let mut rows = self.rows.lock().unwrap_or_else(|e| e.into_inner());
        let kept = rows.get_mut(key)?;
        if kept.read_by == ReadBy::ThisComputer {
            kept.used = now;
        } else if now.saturating_duration_since(kept.used) >= ROWS_KEPT_FOR {
            return None;
        }
        Some(kept.payload.clone())
    }

    /// Keep a picture's rows for the conversation's next question.
    pub(crate) fn keep_rows(
        &self,
        key: PictureKey,
        model_id: &ModelId,
        payload: Vec<u8>,
        read_by: ReadBy,
        now: Instant,
    ) -> Arc<Vec<u8>> {
        let payload = Arc::new(payload);
        let kept = KeptRows {
            model_id: model_id.clone(),
            payload: payload.clone(),
            used: now,
            read_by,
        };
        let mut rows = self.rows.lock().unwrap_or_else(|e| e.into_inner());
        rows.insert(key, kept);
        while rows.values().map(|r| r.payload.len()).sum::<usize>() > MOST_ROWS_BYTES {
            let Some(oldest) = rows.iter().min_by_key(|(_, r)| r.used).map(|(k, _)| *k) else {
                break;
            };
            rows.remove(&oldest);
        }
        payload
    }

    /// Does this computer have `model_id`'s reader in memory?
    pub(crate) fn has_reader(&self, model_id: &ModelId) -> bool {
        self.readers.contains_key(model_id)
    }

    /// The model was deleted, or its files are to be: its reader and rows go with it.
    pub(crate) fn forget(&self, model_id: &ModelId) {
        self.readers.remove(model_id);
        self.rows
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|_, r| r.model_id != *model_id);
    }

    /// Let go of rows nobody has asked about lately, and of readers that have read nothing for `reader_kept_for`
    /// (`None`: never). A reader at work is not let go: its read holds it too. Answers the models whose reader went.
    pub(crate) fn let_go_of_the_idle(
        &self,
        now: Instant,
        reader_kept_for: Option<Duration>,
    ) -> Vec<ModelId> {
        let idle = |used: Instant, kept_for| now.saturating_duration_since(used) >= kept_for;
        self.rows
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|_, r| !idle(r.used, ROWS_KEPT_FOR));
        let mut gone = Vec::new();
        self.readers.retain(|model_id, r| {
            let keep = Arc::strong_count(&r.module) > 1
                || reader_kept_for.is_none_or(|kept_for| !idle(r.used, kept_for));
            if !keep {
                gone.push(model_id.clone());
            }
            keep
        });
        gone
    }

    fn reader(&self, model_id: &ModelId) -> Option<Arc<VisionModule>> {
        let mut held = self.readers.get_mut(model_id)?;
        held.used = Instant::now();
        Some(held.module.clone())
    }
}

impl SharedState {
    /// One picture's rows as a wire carries them (`vision::wire_payload`), read by this computer's own reader; `moved`
    /// is told each layer. The one road to that reader, for this computer's pictures and another's. Takes a processor
    /// many seconds: never on a runtime thread outside `block_in_place`. Keeps nothing: only the computer whose
    /// conversation it is does ([`Pictures::keep_rows`]), since a picture can partly be made out from its rows.
    pub(crate) fn read_a_picture(
        &self,
        model_id: &ModelId,
        picture: &ImageData,
        moved: vision::LayersRead<'_>,
    ) -> Result<(u32, u32, Vec<u8>), SwarmError> {
        let reader = self.picture_reader(model_id)?;
        let rows = reader.encode_images(std::slice::from_ref(picture), moved)?;
        // The idle time counts from the end of the read, which may outlast it.
        self.pictures.reader(model_id);
        vision::rows_for_the_wire(&rows)
    }

    /// Is `model_id`'s image reader on this computer, in memory or on disk?
    pub(crate) fn has_a_picture_reader_here(&self, model_id: &ModelId) -> bool {
        self.pictures.has_reader(model_id) || self.picture_reader_file(model_id).is_file()
    }

    fn picture_reader_file(&self, model_id: &ModelId) -> std::path::PathBuf {
        self.model_dir(&model_id.0)
            .join(crate::model::shard::MMPROJ_FILENAME)
    }

    /// This computer's own image reader for a model, loaded once.
    fn picture_reader(&self, model_id: &ModelId) -> Result<Arc<VisionModule>, SwarmError> {
        if let Some(held) = self.pictures.reader(model_id) {
            return Ok(held);
        }
        let _one_at_a_time = self
            .pictures
            .loading
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(held) = self.pictures.reader(model_id) {
            return Ok(held);
        }
        let file = self.picture_reader_file(model_id);
        if !file.exists() {
            return Err(SwarmError::VisionEncoderUnavailable(model_id.clone()));
        }
        let started = Instant::now();
        let module = Arc::new(vision::load_from_mmproj_gguf(
            &file,
            &candle_core::Device::Cpu,
        )?);
        tracing::info!(
            model = %model_id,
            took_ms = started.elapsed().as_millis() as u64,
            "Image reader loaded"
        );
        self.pictures.readers.insert(
            model_id.clone(),
            HeldReader {
                module: module.clone(),
                used: Instant::now(),
            },
        );
        Ok(module)
    }

    /// Every health tick: a reader is kept as long as an idle model is (`auto_manage.idle_unload_secs`, 0 = always).
    pub(crate) fn let_go_of_idle_picture_readers(&self) {
        let idle_secs = self.cfg().auto_manage.idle_unload_secs;
        let kept_for = (idle_secs > 0).then(|| Duration::from_secs(idle_secs));
        for model_id in self.pictures.let_go_of_the_idle(Instant::now(), kept_for) {
            tracing::info!(model = %model_id, idle_secs, "Image reader unloaded: no picture lately");
        }
    }

    /// Is there memory to read a picture for ANOTHER computer? Its own user's pictures are read regardless. The file
    /// holds f16, the reader f32, and a read takes a few hundred megabytes beside it.
    pub(crate) fn has_room_to_read_a_picture(&self, model_id: &ModelId) -> bool {
        const BESIDE_THE_READER_MB: u64 = 1024;
        if self.pictures.has_reader(model_id) {
            return true;
        }
        let file = self.picture_reader_file(model_id);
        let reader_mb = std::fs::metadata(file).map_or(0, |m| m.len() * 2 / (1024 * 1024));
        let (_, available_mb) = crate::daemon::machine_memory::machine_memory_mb();
        // 0: not known on this system.
        available_mb == 0 || available_mb >= reader_mb + BESIDE_THE_READER_MB
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn picture(shade: u8) -> ImageData {
        ImageData {
            rgb_bytes: (0..3 * 12 * 6)
                .map(|i| (i as u8).wrapping_mul(7) ^ shade)
                .collect(),
            width: 12,
            height: 6,
            rows: None,
        }
    }

    /// Every question of a conversation carries its pictures again. The reader goes when no picture has come for a
    /// while and the rows stay for the next question; both go with the model.
    #[tokio::test]
    async fn a_pictures_rows_are_kept_and_its_reader_is_let_go() {
        let state = crate::daemon::state::pictures::tests::test_state();
        let model = ModelId("llava-tiny-q4-k-m".into());
        let dir = state.model_dir(&model.0);
        std::fs::create_dir_all(&dir).unwrap();
        let layers = Cell::new(0);
        let count = |_, _| layers.set(layers.get() + 1);
        let missing = state.read_a_picture(&model, &picture(0), &count);
        assert!(matches!(
            missing,
            Err(SwarmError::VisionEncoderUnavailable(_))
        ));
        let file = vision::tests::tiny_llava_mmproj(&[], false);
        std::fs::copy(file.path(), dir.join(crate::model::shard::MMPROJ_FILENAME)).unwrap();
        let (rows, hidden, zstd) = state.read_a_picture(&model, &picture(0), &count).unwrap();
        assert_eq!((rows, layers.replace(0)), (4, 3));
        let key = PictureKey::of(&model, &picture(0));
        assert!(
            state.pictures.rows_of(&key, Instant::now()).is_none(),
            "a read keeps nothing: it may be another computer's picture"
        );
        let payload = vision::wire_payload(rows, hidden, &zstd);
        state.pictures.keep_rows(
            key,
            &model,
            payload.clone(),
            ReadBy::ThisComputer,
            Instant::now(),
        );

        // Idle: the reader goes, never one at work, and the rows answer the next question without it.
        let five = Some(Duration::from_secs(300));
        let soon = Instant::now() + Duration::from_secs(301);
        let at_work = state.pictures.reader(&model).unwrap();
        assert!(state.pictures.let_go_of_the_idle(soon, five).is_empty());
        drop(at_work);
        assert!(state
            .pictures
            .let_go_of_the_idle(Instant::now(), five)
            .is_empty());
        assert!(
            state.pictures.let_go_of_the_idle(soon, None).is_empty(),
            "switched off"
        );
        assert_eq!(
            state.pictures.let_go_of_the_idle(soon, five),
            std::slice::from_ref(&model)
        );
        assert!(!state.pictures.has_reader(&model));
        let kept = state.pictures.rows_of(&key, Instant::now());
        assert_eq!(*kept.expect("kept without its reader"), payload);
        let other = PictureKey::of(&model, &picture(9));
        assert!(state.pictures.rows_of(&other, Instant::now()).is_none());

        state
            .pictures
            .let_go_of_the_idle(Instant::now() + ROWS_KEPT_FOR, five);
        assert!(state.pictures.rows_of(&key, Instant::now()).is_none());

        state.read_a_picture(&model, &picture(0), &count).unwrap();
        state
            .pictures
            .keep_rows(key, &model, payload, ReadBy::ThisComputer, Instant::now());
        state.pictures.forget(&model);
        assert!(!state.pictures.has_reader(&model));
        assert!(state.pictures.rows_of(&key, Instant::now()).is_none());
    }

    /// **Rows another computer read end half an hour after they came**, however
    /// often a conversation asks for them; this computer's own stay while asked.
    #[test]
    fn rows_another_computer_read_are_not_kept_by_asking_for_them() {
        for (read_by, stay) in [(ReadBy::ThisComputer, true), (ReadBy::Another, false)] {
            let (pictures, model) = (Pictures::default(), ModelId("m".into()));
            let (key, start) = (PictureKey::of(&model, &picture(1)), Instant::now());
            pictures.keep_rows(key, &model, vec![1], read_by, start);
            for minutes in [10, 20, 29] {
                let at = start + Duration::from_secs(minutes * 60);
                assert!(
                    pictures.rows_of(&key, at).is_some(),
                    "{read_by:?} {minutes}"
                );
            }
            let later = start + ROWS_KEPT_FOR + Duration::from_secs(60);
            assert_eq!(pictures.rows_of(&key, later).is_some(), stay, "{read_by:?}");
        }
    }

    /// The oldest go first once the read pictures take their share of memory.
    #[test]
    fn read_pictures_take_a_bounded_share_of_memory() {
        let pictures = Pictures::default();
        let model = ModelId("m".into());
        let start = Instant::now();
        let keys: Vec<_> = (0..5)
            .map(|i| PictureKey::of(&model, &picture(i)))
            .collect();
        for (i, key) in keys.iter().enumerate() {
            let at = start + Duration::from_secs(i as u64);
            let rows = vec![0; MOST_ROWS_BYTES / 4];
            pictures.keep_rows(*key, &model, rows, ReadBy::ThisComputer, at);
            // The first is asked about all along.
            pictures.rows_of(&keys[0], at);
        }
        let kept: Vec<bool> = keys
            .iter()
            .map(|k| pictures.rows_of(k, start).is_some())
            .collect();
        assert_eq!(kept, [true, false, true, true, true]);
        assert_ne!(
            PictureKey::of(&model, &picture(0)),
            PictureKey::of(&ModelId("n".into()), &picture(0)),
            "another model reads the same picture its own way"
        );
    }
}
