//! A block drafter (#428) fetched for a model this node can run from its first
//! layer to its output head — the only place one is attached
//! (`SplitModel::attach_block_drafter`: a whole model, or a split's first
//! segment beside the head's part). Without it every split of Qwen 3.5/3.6
//! decoded one token a round trip (#427); with it the 9B split across 130 ms
//! wrote code 1.6-1.8x and a story 1.10-1.15x faster (#428 stage 3).
//!
//! Prior art: no runtime pairs a drafter with its model on its own —
//! llama.cpp takes `-md`, LM Studio has the user pick one of the same
//! vocabulary, SGLang `--speculative-draft-model-path` (searched 2026-11-08).
//! So the pairing is ours, and it is a PIN, never a search: each entry names
//! its target by the header's `general.name` and width, and the file by its
//! repository, size and SHA-256 as HuggingFace lists them — a byte that
//! differs is refused (Ollama's `verifyBlob`, #422's rule). A wrong pairing
//! costs nothing past the download: the loader refuses a drafter of another
//! width, layer count or token table, and a drafter that guesses badly is set
//! aside by what it writes (`arch-scheduling.md` § "Speculation that does not
//! pay").

use crate::daemon::state::SharedState;
use crate::types::ModelId;

/// A drafter this build fetches for one target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PinnedDrafter {
    /// The target's `general.name`, compared [`folded`] — every upload of the
    /// model writes it, a fine-tune writes its own.
    pub target_name: &'static str,
    /// The target's `general.architecture`.
    pub target_architecture: &'static str,
    /// The target's `embedding_length` — the drafter's own, by construction.
    pub target_width: usize,
    pub repo: &'static str,
    pub file: &'static str,
    pub size_bytes: u64,
    /// HuggingFace's listed SHA-256, hex.
    pub sha256: &'static str,
}

/// The most a drafter may be: a user holds small things (the split drafter's
/// `MOST_DRAFTER_BYTES_TO_FETCH`, 2 GiB).
pub(crate) const MOST_DRAFTER_BYTES: u64 = 2 << 30;

/// DFlash drafters for the models people run (#427's ranking), Q8_0, one
/// publisher's llama.cpp conversions of z-lab's weights (Anbeeld, read
/// 2026-11-08: each header checked — width, target layers inside the model,
/// the mask token, no tensor this loader lacks). Qwen3.8-27B's drafter is
/// DFlash 2 (dynamic convolutions, a selector; built 2026-11-22), pinned to
/// z-lab's own Q8_0 conversion (the header read: 5 layers, block 8, kernel 2,
/// groups of 16, selector rank 256 and top 16, target layers inside the 64,
/// mask token 248070; 1.92 GiB, under the bound).
/// Gemma 4's (#428 stage 4, read 2026-11-16, the same checks): the 12B's
/// states Gemma's embedding scale and cap, which the loader takes only as the
/// target's own; the 26B-A4B's and 31B's state neither (converted before
/// llama.cpp's PR #29802) and are embedded as their target embeds, √hidden —
/// the scale that PR measured kept more.
pub(crate) const PINNED: &[PinnedDrafter] = &[
    PinnedDrafter {
        target_name: "Qwen3.6 35B A3B",
        target_architecture: "qwen35moe",
        target_width: 2048,
        repo: "Anbeeld/Qwen3.6-35B-A3B-DFlash-GGUF",
        file: "qwen36-35b-a3b-dflash-Q8_0.gguf",
        size_bytes: 421_060_320,
        sha256: "b9749d1793b8c90706168ec6b7cfedee74d3c76e67c4c61cf477e08ea478761c",
    },
    PinnedDrafter {
        target_name: "Qwen3.6 27B",
        target_architecture: "qwen35",
        target_width: 5120,
        repo: "Anbeeld/Qwen3.6-27B-DFlash-GGUF",
        file: "Qwen3.6-27B-DFlash-Q8_0.gguf",
        size_bytes: 1_849_481_312,
        sha256: "1a13e32db05bac10ce6d060370f5c5006178f19c60955ab619c669bfb67c760d",
    },
    PinnedDrafter {
        target_name: "Qwen3.5 9B",
        target_architecture: "qwen35",
        target_width: 4096,
        repo: "Anbeeld/Qwen3.5-9B-DFlash-GGUF",
        file: "qwen35-9b-dflash-Q8_0.gguf",
        size_bytes: 1_383_767_744,
        sha256: "a745a9cbad9a9869954643aa24fb800068003c452c5b85c91958b8008aa44957",
    },
    PinnedDrafter {
        target_name: "Qwen3.5 4B",
        target_architecture: "qwen35",
        target_width: 2560,
        repo: "Anbeeld/Qwen3.5-4B-DFlash-GGUF",
        file: "qwen35-4b-dflash-Q8_0.gguf",
        size_bytes: 685_133_504,
        sha256: "9b6ffdd36bd9cb88a694461fe0aef68f6983ea1c3a79d63e0da552b326013a02",
    },
    PinnedDrafter {
        target_name: "Qwen3.5 35B A3B",
        target_architecture: "qwen35moe",
        target_width: 2048,
        repo: "Anbeeld/Qwen3.5-35B-A3B-DFlash-GGUF",
        file: "Qwen3.5-35B-A3B-DFlash-Q8_0.gguf",
        size_bytes: 421_060_928,
        sha256: "137520fa4fcd6964d0683189638dc1389bd9f26ddeaac66e642ea439c4bb2029",
    },
    PinnedDrafter {
        target_name: "Qwen3.5 122B A10B",
        target_architecture: "qwen35moe",
        target_width: 3072,
        repo: "Anbeeld/Qwen3.5-122B-A10B-DFlash-GGUF",
        file: "Qwen3.5-122B-A10B-DFlash-Q8_0.gguf",
        size_bytes: 833_339_712,
        sha256: "c5a380222670a4f3a7903eba4e967fb4e97e50415c306fa40bdd621fca3d9d17",
    },
    PinnedDrafter {
        target_name: "Qwen3.5 397B A17B",
        target_architecture: "qwen35moe",
        target_width: 4096,
        repo: "Anbeeld/Qwen3.5-397B-A17B-DFlash-GGUF",
        file: "Qwen3.5-397B-A17B-DFlash-Q8_0.gguf",
        size_bytes: 1_383_768_384,
        sha256: "8e62fe5f759646fa0d3d693b9c99793090791f2b66b4328af047ed013e3cd270",
    },
    PinnedDrafter {
        target_name: "Gemma 4 12B It",
        target_architecture: "gemma4",
        target_width: 3840,
        repo: "Anbeeld/gemma4-12B-it-DFlash-GGUF",
        file: "gemma4-12B-it-DFlash-Q8_0.gguf",
        size_bytes: 788_890_592,
        sha256: "746effb9a2325922762c389412d20d19b8f3a3d5d7e7541cd2ab90c4dcdad0c0",
    },
    PinnedDrafter {
        target_name: "Gemma 4 26B A4B It",
        target_architecture: "gemma4",
        target_width: 2816,
        repo: "Anbeeld/gemma-4-26B-A4B-it-DFlash-GGUF",
        file: "gemma4-26b-a4b-it-dflash-Q8_0.gguf",
        size_bytes: 472_433_632,
        sha256: "ef04c31d43002711bd651d722d0017276f1bcab7e46e6eefbbb3137277781a6c",
    },
    PinnedDrafter {
        target_name: "Gemma 4 31B It",
        target_architecture: "gemma4",
        target_width: 5376,
        repo: "Anbeeld/gemma-4-31B-it-DFlash-GGUF",
        file: "gemma4-31b-it-dflash-Q8_0.gguf",
        size_bytes: 1_647_944_672,
        sha256: "703529e40dc132fca3992a151c5e78d7644c377da48f433c5360560764d9b957",
    },
    PinnedDrafter {
        target_name: "Qwen3.8 27B",
        target_architecture: "qwen35",
        target_width: 5120,
        repo: "z-lab/Qwen3.8-27B-DFlash2-GGUF",
        file: "Qwen3.8-27B-DFlash2-Q8_0.gguf",
        size_bytes: 2_056_414_816,
        sha256: "c18e800daedc59ca68fd13b6a856d795746af6d399a9279ac6a277d1d422f87e",
    },
];

/// Gemma 4's own helpers (#745, `split::shared_kv_head`), Q8_0 conversions of
/// Google's `gemma-4-*-it-assistant` (Apache 2.0), read 2026-12-24: the sizes
/// and SHA-256 HuggingFace lists, and for the 12B and 26B the files' own. Not
/// the E2B's and E4B's: their last layers keep no cache for one to read.
pub(crate) const HELPERS: &[PinnedDrafter] = &[
    PinnedDrafter {
        target_name: "Gemma 4 12B It",
        target_architecture: "gemma4",
        target_width: 3840,
        repo: "ggufvault/gemma-4-12B-it-assistant-GGUF",
        file: "gemma-4-12B-it-assistant-Q8_0.gguf",
        size_bytes: 465_109_248,
        sha256: "360b10911bb3446c4a3ef952f71876b441361904f2333fdf642d9f427606661b",
    },
    PinnedDrafter {
        target_name: "Gemma 4 26B A4B It",
        target_architecture: "gemma4",
        target_width: 2816,
        repo: "AtomicChat/gemma-4-26B-A4B-it-assistant-GGUF",
        file: "gemma-4-26B-A4B-it-assistant.Q8_0.gguf",
        size_bytes: 461_766_880,
        sha256: "918d48b5c219035561e0ff791f2926c939cd367d71ee21b002e99222bdecab8b",
    },
    PinnedDrafter {
        target_name: "Gemma 4 31B It",
        target_architecture: "gemma4",
        target_width: 5376,
        repo: "AtomicChat/gemma-4-31B-it-assistant-GGUF",
        file: "gemma-4-31B-it-assistant.Q8_0.gguf",
        size_bytes: 514_687_200,
        sha256: "f4f0edc6cca782520e256cf2d57f6dc4633d51881a65020f29c2326918d74cba",
    },
];

/// The guessers fetched for a model, each a file of its own beside its parts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Guesser {
    /// Beside a model's first layer and its output head: a whole model, or a
    /// split's first segment.
    Block,
    /// Beside the END of a Gemma 4, whole or a split's last segment: it reads
    /// the caches of the model's last two layers.
    GemmaHelper,
}

impl Guesser {
    const ALL: [Guesser; 2] = [Guesser::GemmaHelper, Guesser::Block];

    fn pins(self) -> &'static [PinnedDrafter] {
        match self {
            Guesser::Block => PINNED,
            Guesser::GemmaHelper => HELPERS,
        }
    }

    fn file_here(self) -> &'static str {
        match self {
            Guesser::Block => crate::inference::split::BLOCK_DRAFTER_FILE,
            Guesser::GemmaHelper => crate::inference::split::SHARED_KV_HEAD_FILE,
        }
    }

    /// Not switched off by its A/B switch.
    fn on(self) -> bool {
        match self {
            Guesser::Block => crate::inference::split::block_drafter_on(),
            Guesser::GemmaHelper => crate::inference::split::gemma_helper_on(),
        }
    }

    /// Where this node stands on the parts it attaches beside.
    fn ends_here(self, state: &SharedState, model_id: &ModelId, tied: bool) -> Ends {
        let Some(manifest) = state.model_registry.get_manifest(model_id) else {
            return Ends::Unsure;
        };
        let reads = self.reads(&manifest, tied);
        where_they_stand(&reads, &state.parts_servable_here(&manifest), || {
            state.parts_landed_here(&manifest)
        })
    }

    /// The parts of the model it attaches beside. The helper's are the ones a
    /// split ends on: held to a WHOLE model before 0.3.361, it was in no split,
    /// where a guess made at the end saves a trip.
    fn reads(self, manifest: &crate::types::ModelManifest, tied: bool) -> Vec<u32> {
        match self {
            Guesser::Block => vec![0, head_part_for_the_drafter(manifest.shard_count, tied)],
            Guesser::GemmaHelper => crate::inference::shard_layout::parts_of_the_last(
                manifest,
                crate::inference::split::HELPER_READS_LAYERS,
            ),
        }
    }
}

/// A name with case, spaces and punctuation taken out: "Qwen3.5-9B" and
/// "Qwen3.5 9B" are one model's two uploads.
fn folded(name: &str) -> String {
    name.chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// The one of `pins` made for a model with this header, if any.
fn pinned_for(
    pins: &'static [PinnedDrafter],
    name: Option<&str>,
    architecture: &str,
    width: usize,
) -> Option<&'static PinnedDrafter> {
    let name = folded(name?);
    pins.iter().find(|p| {
        folded(p.target_name) == name
            && p.target_architecture == architecture
            && p.target_width == width
    })
}

/// Whether the family's own helper for a model's END is pinned for
/// `model_id`: the computer that ends a split of it may hold one
/// ([`Guesser::GemmaHelper`]). Whether it does, only its answers say.
pub(crate) fn a_helper_is_made_for(state: &SharedState, model_id: &ModelId) -> bool {
    state.gguf_meta_for(model_id).is_some_and(|m| {
        pinned_for(
            HELPERS,
            m.model_name.as_deref(),
            &m.architecture,
            m.embedding_length,
        )
        .is_some()
    })
}

/// Models whose drafter fetch failed lately, so the download pass, which runs
/// every few minutes, tries again only after [`TRY_AGAIN_AFTER`].
static FAILED_LATELY: std::sync::LazyLock<
    std::sync::Mutex<std::collections::HashMap<(ModelId, &'static str), std::time::Instant>>,
> = std::sync::LazyLock::new(Default::default);

const TRY_AGAIN_AFTER: std::time::Duration = std::time::Duration::from_secs(6 * 3600);

/// One fetch at a time for the whole node.
static FETCHING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

struct FetchSlot;

impl FetchSlot {
    fn take() -> Option<Self> {
        FETCHING
            .compare_exchange(
                false,
                true,
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Acquire,
            )
            .is_ok()
            .then_some(FetchSlot)
    }
}

impl Drop for FetchSlot {
    fn drop(&mut self) {
        FETCHING.store(false, std::sync::atomic::Ordering::Release);
    }
}

/// What this node should do about one model's drafter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Step {
    Fetch(&'static PinnedDrafter),
    /// A drafter on disk beside a model whose ends left: nothing can attach it.
    GiveBack,
    /// A drafter on disk that no load here attaches ([`attaches_here`]).
    NotUsedHere,
    Nothing,
}

/// `attaches_here`: would a load of this model here attach its drafter
/// ([`attaches_here`])? Where it would not, nothing is fetched and what is on
/// disk goes.
fn step_for(
    pinned: Option<&'static PinnedDrafter>,
    ends: Ends,
    on_disk: bool,
    failed_lately: bool,
    attaches_here: bool,
) -> Step {
    match (pinned, ends, on_disk) {
        (_, Ends::Gone, true) => Step::GiveBack,
        (_, Ends::Held, true) if !attaches_here => Step::NotUsedHere,
        (Some(p), Ends::Held, false) if !failed_lately && attaches_here => Step::Fetch(p),
        _ => Step::Nothing,
    }
}

/// Would a load of this model here attach a block drafter? Not where this
/// computer's models never go to a card
/// (`auto_manage::vram::models_go_to_the_card`) and the file carries its own
/// guess head (`split::mtp::head_in_shape`, one next-token block): a load
/// there runs the head alone (`SplitModel::head_guesses_better_here` — the
/// head writes faster on the processor), so a fetch held 0.4-1.85 GB of the
/// user's disk for nothing. `SWARMLLM_BLOCK_DRAFTER=processor` attaches it
/// there, and fetches it.
/// `block_count` is the trunk's (the header's count less its next-token
/// blocks), `has` answers for a tensor name in the file's table.
fn attaches_here(to_a_card: bool, block_count: usize, has: impl Fn(&str) -> bool) -> bool {
    use crate::inference::split::{block_drafter_on_the_processor_anyway, head_in_shape, mtp_on};
    let one_head = mtp_on()
        && head_in_shape(block_count, &has)
        && !has(&format!("blk.{}.nextn.eh_proj.weight", block_count + 1));
    to_a_card || !one_head || block_drafter_on_the_processor_anyway()
}

/// Where this node stands on the parts a guesser attaches beside
/// ([`Guesser::reads`]). A block drafter's: part 0 (the token table) and the head's part (the output head it reads its guesses
/// with, `loader::shards::drafter_head_info`) — which, for a weight-tied model
/// (every Gemma 4), IS part 0: its head is the token table a first segment
/// holds (#428 stage 4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ends {
    /// All whole and checked here, none being fetched again.
    Held,
    /// None has landed here: nothing could attach the guesser.
    Gone,
    /// Some of them, one being fetched again, or no manifest to say.
    Unsure,
}

/// The part holding the head a drafter reads its guesses through: the
/// model's head part, or part 0 where the head is the token table.
fn head_part_for_the_drafter(shard_count: u32, head_is_the_table: bool) -> u32 {
    if head_is_the_table {
        0
    } else {
        crate::inference::shard_layout::head_part(shard_count)
    }
}

fn where_they_stand(reads: &[u32], servable: &[u32], landed: impl FnOnce() -> Vec<u32>) -> Ends {
    if reads.iter().all(|part| servable.contains(part)) {
        return Ends::Held;
    }
    let landed = landed();
    if reads.iter().any(|part| landed.contains(part)) {
        Ends::Unsure
    } else {
        Ends::Gone
    }
}

/// One download-pass step: fetch the pinned guessers of every model this node
/// holds what they attach beside, one at a time, and give back one whose
/// model's ends have gone. A download nobody asked for: it waits on a metered
/// connection, and it leaves the disk's reserve free.
pub(crate) async fn fetch_for_models_held_end_to_end(state: &std::sync::Arc<SharedState>) {
    let Some(_slot) = FetchSlot::take() else {
        return;
    };
    let models = crate::model::auto_manage::canonical::models_kept_on_disk(state);
    let each = models
        .iter()
        .flat_map(|m| Guesser::ALL.map(|g| (m, g)))
        .filter(|(_, g)| g.on());
    for (model_id, guesser) in each {
        let dir = state.model_dir(&model_id.0);
        let path = dir.join(guesser.file_here());
        let (pinned, attaches, tied) =
            state
                .gguf_meta_for(model_id)
                .map_or((None, true, false), |m| {
                    (
                        pinned_for(
                            guesser.pins(),
                            m.model_name.as_deref(),
                            &m.architecture,
                            m.embedding_length,
                        ),
                        attaches_here(
                            crate::model::auto_manage::vram::models_go_to_the_card(state),
                            m.block_count,
                            |name| m.tensors.contains_key(name),
                        ),
                        !m.tensors.is_empty() && !m.tensors.contains_key("output.weight"),
                    )
                });
        let failed_lately = FAILED_LATELY
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&(model_id.clone(), guesser.file_here()))
            .is_some_and(|at| at.elapsed() < TRY_AGAIN_AFTER);
        match step_for(
            pinned,
            guesser.ends_here(state, model_id, tied),
            path.is_file(),
            failed_lately,
            attaches,
        ) {
            Step::Nothing => {}
            Step::NotUsedHere => {
                if state.model_is_in_use(model_id) {
                    continue;
                }
                match std::fs::remove_file(&path) {
                    Ok(()) => tracing::info!(model = %model_id,
                        "Gave back the model's guesser: on this computer's processor the model's own guess head writes faster"),
                    Err(e) => tracing::debug!(model = %model_id, error = %e,
                        "Could not remove the model's guesser"),
                }
            }
            Step::GiveBack => {
                if state.model_is_in_use(model_id) {
                    continue;
                }
                match std::fs::remove_file(&path) {
                    Ok(()) => tracing::info!(model = %model_id,
                        "Gave back the model's guesser: this computer no longer holds the parts it sits beside"),
                    Err(e) => tracing::debug!(model = %model_id, error = %e,
                        "Could not remove the model's guesser"),
                }
            }
            Step::Fetch(p) => {
                if state.metered_hold().await {
                    return;
                }
                let Some(disk) = crate::model::auto_manage::disk_space_for(&dir) else {
                    continue;
                };
                if disk.free_bytes < p.size_bytes.saturating_add(disk.reserve_bytes()) {
                    tracing::debug!(model = %model_id, "No room on disk for the model's guesser");
                    continue;
                }
                let Ok(sha256) = hex::decode(p.sha256)
                    .ok()
                    .and_then(|b| <[u8; 32]>::try_from(b).ok())
                    .ok_or(())
                else {
                    continue;
                };
                tracing::info!(model = %model_id, repo = p.repo, file = p.file,
                    mb = p.size_bytes >> 20, "Fetching a guesser for the model (#428, #745)");
                match super::download::download_listed_file(
                    p.repo,
                    p.file,
                    p.size_bytes,
                    &sha256,
                    MOST_DRAFTER_BYTES,
                    &dir,
                    guesser.file_here(),
                )
                .await
                {
                    Ok(_) => tracing::info!(model = %model_id,
                        "Fetched the model's guesser — it is used from the model's next load"),
                    Err(e) => {
                        tracing::warn!(model = %model_id, repo = p.repo, error = %e,
                            "Could not fetch the model's guesser");
                        FAILED_LATELY
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .insert(
                                (model_id.clone(), guesser.file_here()),
                                std::time::Instant::now(),
                            );
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every pin names a file of a checkable size and a whole SHA-256, under
    /// the size a user is asked to hold, and no two pins claim one target.
    #[test]
    fn every_pin_is_checkable_and_names_one_target() {
        for (pins, p) in [PINNED, HELPERS]
            .into_iter()
            .flat_map(|t| t.iter().map(move |p| (t, p)))
        {
            assert!(
                p.size_bytes > 0 && p.size_bytes <= MOST_DRAFTER_BYTES,
                "{p:?}"
            );
            let sha = hex::decode(p.sha256).expect("hex");
            assert_eq!(sha.len(), 32, "{p:?}");
            assert!(p.file.ends_with(".gguf"), "{p:?}");
            let same = pins
                .iter()
                .filter(|q| {
                    folded(q.target_name) == folded(p.target_name)
                        && q.target_architecture == p.target_architecture
                })
                .count();
            assert_eq!(same, 1, "{p:?}");
        }
    }

    /// Two uploads' spellings of one model find its drafter; a fine-tune, a
    /// model of another width or architecture finds none.
    #[test]
    fn a_drafter_is_found_by_the_targets_name_and_shape() {
        let p = pinned_for(PINNED, Some("Qwen3.5-9B"), "qwen35", 4096).expect("unsloth's 9B");
        assert_eq!(p.repo, "Anbeeld/Qwen3.5-9B-DFlash-GGUF");
        assert_eq!(
            pinned_for(PINNED, Some("Qwen3.5 9B"), "qwen35", 4096),
            Some(p)
        );
        let moe =
            pinned_for(PINNED, Some("Qwen3.6 35B A3B"), "qwen35moe", 2048).expect("bartowski's");
        assert_eq!(moe.size_bytes, 421_060_320);
        assert_eq!(
            pinned_for(PINNED, Some("Ornith-1.5-35B"), "qwen35moe", 2048),
            None
        );
        assert_eq!(
            pinned_for(PINNED, Some("Qwen3.6 35B A3B"), "qwen35", 2048),
            None
        );
        assert_eq!(pinned_for(PINNED, Some("Qwen3.5 9B"), "qwen35", 2560), None);
        assert_eq!(pinned_for(PINNED, None, "qwen35", 4096), None);
        // Qwen3.8-27B's DFlash 2, by the name bartowski's upload carries.
        let q38 =
            pinned_for(PINNED, Some("Qwen3.8 27B"), "qwen35", 5120).expect("the 27B's DFlash 2");
        assert_eq!(q38.repo, "z-lab/Qwen3.8-27B-DFlash2-GGUF");
        assert_eq!(
            pinned_for(PINNED, Some("Qwen3.8-27B"), "qwen35", 5120),
            Some(q38)
        );
        assert_eq!(
            pinned_for(PINNED, Some("Qwen3.5 27B"), "qwen35", 5120),
            None
        );
        // Gemma 4, as bartowski's and Google's uploads name it.
        let g = pinned_for(PINNED, Some("Gemma 4 12B It"), "gemma4", 3840).expect("the 12B");
        assert_eq!(g.repo, "Anbeeld/gemma4-12B-it-DFlash-GGUF");
        assert!(pinned_for(PINNED, Some("gemma-4-26B-A4B-it"), "gemma4", 2816).is_some());
        assert!(pinned_for(PINNED, Some("Gemma 4 31B It"), "gemma4", 5376).is_some());
        assert_eq!(
            pinned_for(PINNED, Some("Gemma 4 E4B It"), "gemma4", 2560),
            None
        );
        assert_eq!(
            pinned_for(PINNED, Some("Gemma 4 31B It"), "gemma4", 3840),
            None
        );
        // Each of the three has its own helper too, and the E4B none.
        for (name, width) in [
            ("Gemma 4 12B It", 3840),
            ("gemma-4-26B-A4B-it", 2816),
            ("Gemma 4 31B It", 5376),
        ] {
            let h = pinned_for(HELPERS, Some(name), "gemma4", width).expect(name);
            assert!(h.repo.ends_with("-assistant-GGUF"), "{h:?}");
        }
        assert_eq!(
            pinned_for(HELPERS, Some("Gemma 4 E4B It"), "gemma4", 2560),
            None
        );
        assert_eq!(
            pinned_for(HELPERS, Some("Qwen3.5 9B"), "qwen35", 4096),
            None
        );
    }

    #[test]
    fn a_drafter_is_fetched_only_beside_both_ends_and_given_back_when_they_go() {
        let p = &PINNED[0];
        assert_eq!(
            step_for(Some(p), Ends::Held, false, false, true),
            Step::Fetch(p)
        );
        assert_eq!(
            step_for(Some(p), Ends::Held, false, true, true),
            Step::Nothing
        );
        assert_eq!(
            step_for(Some(p), Ends::Held, true, false, true),
            Step::Nothing
        );
        assert_eq!(
            step_for(Some(p), Ends::Unsure, false, false, true),
            Step::Nothing
        );
        assert_eq!(
            step_for(Some(p), Ends::Gone, false, false, true),
            Step::Nothing
        );
        // A part being fetched again, or no manifest yet, gives nothing back.
        assert_eq!(
            step_for(Some(p), Ends::Unsure, true, false, true),
            Step::Nothing
        );
        assert_eq!(
            step_for(Some(p), Ends::Gone, true, false, true),
            Step::GiveBack
        );
        assert_eq!(
            step_for(None, Ends::Gone, true, false, true),
            Step::GiveBack
        );
        assert_eq!(
            step_for(None, Ends::Held, false, false, true),
            Step::Nothing
        );
    }

    /// Gemma 4's helper is fetched by whoever can end a split of the model — the
    /// parts of its last two layers — and goes when the last of those does. A
    /// block drafter of a tied model still asks for part 0 alone.
    #[test]
    fn the_gemma_helper_is_fetched_where_a_split_ends() {
        let mut manifest = crate::model::registry::servability_tests::manifest("gemma-4", 4, 8);
        let ranges = [(0, 3), (3, 5), (5, 7), (7, 8)];
        for (shard, range) in manifest.shards.iter_mut().zip(ranges) {
            shard.layer_range = range;
        }
        let reads = Guesser::GemmaHelper.reads(&manifest, true);
        assert_eq!(reads, [2, 3], "layers 6 and 7");
        assert_eq!(Guesser::Block.reads(&manifest, true), [0, 0]);
        let stand = |held: &[u32]| where_they_stand(&reads, held, || held.to_vec());
        assert_eq!(stand(&[0, 1, 2, 3]), Ends::Held, "the whole model");
        assert_eq!(stand(&[2, 3]), Ends::Held, "the end of a split");
        assert_eq!(stand(&[1, 3]), Ends::Unsure, "one layer short");
        assert_eq!(stand(&[0, 1]), Ends::Gone, "the split's other computer");
    }

    /// A tied model's head is its token table, in part 0: a node holding part
    /// 0 holds both ends a drafter attaches beside. An untied one's is in its
    /// head part.
    #[test]
    fn a_tied_models_drafter_needs_only_its_first_part() {
        assert_eq!(head_part_for_the_drafter(15, true), 0);
        assert_eq!(
            head_part_for_the_drafter(15, false),
            crate::inference::shard_layout::head_part(15)
        );
        assert_ne!(head_part_for_the_drafter(15, false), 0);
    }

    /// Where no load here attaches it, a drafter is never fetched, and one on
    /// disk goes — beside both ends only; a model whose ends left goes as before.
    #[test]
    fn a_drafter_no_load_here_attaches_is_not_fetched_and_goes() {
        let p = &PINNED[0];
        assert_eq!(
            step_for(Some(p), Ends::Held, false, false, false),
            Step::Nothing
        );
        assert_eq!(
            step_for(Some(p), Ends::Held, true, false, false),
            Step::NotUsedHere
        );
        assert_eq!(
            step_for(Some(p), Ends::Unsure, true, false, false),
            Step::Nothing
        );
        assert_eq!(
            step_for(Some(p), Ends::Gone, true, false, false),
            Step::GiveBack
        );
    }

    /// A processor-only computer attaches no drafter beside a file that
    /// carries ONE guess head in the loader's shape, and does beside a file
    /// with none (an upload that left it out, #431) or two.
    #[test]
    fn a_processor_only_computer_attaches_no_drafter_beside_the_files_own_head() {
        let head = [
            "nextn.eh_proj.weight",
            "nextn.enorm.weight",
            "nextn.hnorm.weight",
            "attn_norm.weight",
            "post_attention_norm.weight",
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
        ];
        let names_with = |blocks: &[usize]| -> std::collections::HashSet<String> {
            blocks
                .iter()
                .flat_map(|b| head.iter().map(move |t| format!("blk.{b}.{t}")))
                .collect()
        };
        let attaches = |to_a_card: bool, names: &std::collections::HashSet<String>| {
            attaches_here(to_a_card, 32, |n| names.contains(n))
        };
        let with_head = names_with(&[32]);
        assert!(!attaches(false, &with_head), "the head writes faster here");
        assert!(attaches(true, &with_head), "a card attaches it");
        assert!(attaches(false, &names_with(&[])), "no head of its own");
        assert!(
            attaches(false, &names_with(&[32, 33])),
            "two blocks are not one head"
        );
        let mut odd = names_with(&[32]);
        odd.insert("blk.32.nextn.embed_tokens.weight".into());
        assert!(attaches(false, &odd), "a head the loader does not run");
    }
}
