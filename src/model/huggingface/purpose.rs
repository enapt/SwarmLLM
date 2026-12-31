//! The models people run for one purpose — the five tiles above the model
//! search ("Write code", "See images", …), which are what someone who knows no
//! model's name presses first.
//!
//! A tile was only a filter over a search, and with nothing typed there is no
//! search: all five answered "No results" (2026-12-23). A purpose is now
//! answered by HuggingFace's own lists, narrowed as the list of what people run
//! is (`popular::choose`): families this build loads, one upload per base
//! model, a few for each size of computer. No list of models is kept here —
//! one would age with every release.
//!
//! Only what this build does is promised: "See images" lists the families whose
//! image reader it loads (`pictures::reads_pictures_by_name`), not HuggingFace's
//! `image-text-to-text`, which names dozens it reads as text only.

use std::collections::HashSet;
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures::StreamExt;

use super::popular::{self, ListedRepo, PopularBase, PopularSnapshot};
use super::HfModelResult;

/// A purpose the model search is asked for (`tasks=` without a query).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Purpose {
    Chat,
    Code,
    Reasoning,
    Vision,
    Multilingual,
}

/// Lists read at once, and repos asked for their files at once.
const ASKED_AT_ONCE: usize = 6;

/// A purpose's answer is kept this long: the lists behind it move by the day.
const KEPT_FOR: Duration = Duration::from_secs(3600);

/// Families whose makers train and test them in many languages: Qwen 3 (119)
/// and 3.5, Gemma 3 and 4 (over 140). HuggingFace's `multilingual` tag is on
/// almost no upload of them, so the families are named here.
const MANY_LANGUAGES: &[&str] = &[
    "qwen3",
    "qwen3moe",
    "qwen3next",
    "qwen35",
    "qwen35moe",
    "gemma3",
    "gemma4",
];

impl Purpose {
    /// Off the `tasks` token the browser sends.
    pub(crate) fn parse(token: &str) -> Option<Self> {
        Some(match token {
            "chat" => Self::Chat,
            "code" => Self::Code,
            "reasoning" => Self::Reasoning,
            "vision" => Self::Vision,
            "multilingual" => Self::Multilingual,
            _ => return None,
        })
    }

    pub(crate) fn token(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Code => "code",
            Self::Reasoning => "reasoning",
            Self::Vision => "vision",
            Self::Multilingual => "multilingual",
        }
    }

    /// The HuggingFace lists read for it, by the part of the address that
    /// differs. Several where one misses models people use: gpt-oss carries no
    /// `reasoning` tag.
    fn lists(self) -> &'static [&'static str] {
        match self {
            Self::Chat | Self::Multilingual => &["filter=gguf,conversational"],
            Self::Code => &["filter=gguf&search=coder", "filter=gguf&search=devstral"],
            Self::Reasoning => &[
                "filter=gguf,reasoning",
                "filter=gguf&search=thinking",
                "filter=gguf&search=r1-distill",
                "filter=gguf&search=gpt-oss",
            ],
            Self::Vision => &["filter=gguf&search=gemma-3-", "filter=gguf&search=llava"],
        }
    }

    /// Answered from the daily list of what people run, where that is fresh.
    fn is_read_from_what_people_run(self) -> bool {
        matches!(self, Self::Chat | Self::Multilingual)
    }

    /// Is a model of this name and family one for the purpose? A model with its
    /// safety training removed is never SUGGESTED, on any tile, as `auto` never
    /// names one (`SharedState::unchosen_uncensored_model`); a search finds it.
    fn takes(self, repo_id: &str, architecture: &str, tags: &[String]) -> bool {
        let id = repo_id.to_ascii_lowercase();
        if super::is_uncensored_model(&id, tags) {
            return false;
        }
        match self {
            Self::Chat | Self::Reasoning => true,
            Self::Code => ["coder", "devstral"].iter().any(|n| id.contains(n)),
            Self::Vision => crate::daemon::state::pictures::reads_pictures_by_name(&id),
            Self::Multilingual => MANY_LANGUAGES.contains(&architecture),
        }
    }

    /// The repos for this purpose, best known first, out of `listed`.
    fn choose(self, listed: Vec<ListedRepo>, held: &HashSet<String>, now: i64) -> Vec<PopularBase> {
        let mut seen = HashSet::new();
        let listed: Vec<ListedRepo> = listed
            .into_iter()
            .filter(|r| {
                let architecture = r.gguf.as_ref().and_then(|g| g.architecture.as_deref());
                architecture.is_some_and(|a| self.takes(&r.repo_id, a, &r.tags))
            })
            .filter(|r| seen.insert(r.repo_id.to_ascii_lowercase()))
            .collect();
        popular::choose(
            &listed,
            &|arch| crate::inference::model_arch::ModelArch::from_gguf_arch(arch).is_supported(),
            &|repo| held.contains(&repo.to_ascii_lowercase()),
            now,
        )
    }
}

type Kept = dashmap::DashMap<Purpose, (Instant, Arc<Vec<HfModelResult>>)>;
static KEPT: std::sync::LazyLock<Kept> = std::sync::LazyLock::new(Kept::new);

/// What a repository's files hold for this computer.
#[derive(Debug, PartialEq, Eq)]
enum Offers {
    Ordinary,
    /// Nothing but formats of one to three bits ([`super::is_a_last_resort`]).
    LastResorts,
    Nothing,
}

fn offers(files: &[HfModelResult]) -> Offers {
    let last_resort = |f: &HfModelResult| {
        super::extract_quant_tag(&f.filename).is_some_and(|tag| super::is_a_last_resort(&tag))
    };
    let mut hostable = files
        .iter()
        .filter(|f| super::cannot_host(&f.filename).is_none())
        .peekable();
    if hostable.peek().is_none() {
        Offers::Nothing
    } else if hostable.all(last_resort) {
        Offers::LastResorts
    } else {
        Offers::Ordinary
    }
}

/// The files of the models people run for `purpose`, as a search returns them.
/// `held`: the repos (lower-case) this node's models came from, whose upload is
/// the one shown for its base. An error only where nothing could be read.
pub(crate) async fn models_for(
    purpose: Purpose,
    what_people_run: &PopularSnapshot,
    held: &HashSet<String>,
) -> Result<Arc<Vec<HfModelResult>>, String> {
    let kept = KEPT.get(&purpose).map(|k| k.value().clone());
    if let Some((_, models)) = kept.filter(|(read_at, _)| read_at.elapsed() < KEPT_FOR) {
        return Ok(models);
    }
    let now = chrono::Utc::now().timestamp();
    let bases = if purpose.is_read_from_what_people_run() && what_people_run.fresh(now) {
        let for_it = |b: &&PopularBase| purpose.takes(&b.repo_id, &b.architecture, &[]);
        what_people_run
            .bases
            .iter()
            .filter(for_it)
            .cloned()
            .collect()
    } else {
        purpose.choose(read_lists(purpose).await?, held, now)
    };
    let uploads = bases.into_iter().map(|b| async move {
        // The upload already settled for it first, else in their order.
        let settled = (!b.repo_id.is_empty()).then(|| b.repo_id.clone());
        // One of nothing but last resorts is shown only where no other upload
        // has an ordinary file.
        let mut last_resorts = None;
        for repo_id in settled.into_iter().chain(b.uploads.iter().cloned()) {
            match super::search::files_of_repo(&repo_id).await {
                Ok(files) => match offers(&files) {
                    Offers::Ordinary => return Ok(files),
                    Offers::LastResorts => last_resorts = last_resorts.or(Some(files)),
                    Offers::Nothing => {}
                },
                Err(e) => {
                    tracing::debug!(repo = %repo_id, error = %e, "files of a suggested model not read");
                    return Err(e);
                }
            }
        }
        Ok(last_resorts.unwrap_or_default())
    });
    let read: Vec<Result<Vec<HfModelResult>, String>> = futures::stream::iter(uploads)
        .buffered(ASKED_AT_ONCE)
        .collect()
        .await;
    let failed = read.iter().find_map(|r| r.as_ref().err().cloned());
    let models: Vec<HfModelResult> = read.into_iter().flatten().flatten().collect();
    if let (true, Some(e)) = (models.is_empty(), &failed) {
        return Err(e.clone());
    }
    tracing::info!(
        purpose = purpose.token(),
        files = models.len(),
        complete = failed.is_none(),
        "DIAG: models people run for a purpose read from HuggingFace"
    );
    let models = Arc::new(models);
    // Part of an answer is shown, never kept.
    if failed.is_none() && !models.is_empty() {
        KEPT.insert(purpose, (Instant::now(), models.clone()));
    }
    Ok(models)
}

/// Every list of `purpose`, joined. One that fails leaves the others standing;
/// an error only where none could be read.
async fn read_lists(purpose: Purpose) -> Result<Vec<ListedRepo>, String> {
    let lists = purpose.lists().iter().map(|which| async move {
        let url = format!(
            "https://huggingface.co/api/models?{which}&sort=downloads&direction=-1&limit=100\
             &expand[]=gguf&expand[]=downloads&expand[]=likes&expand[]=pipeline_tag\
             &expand[]=tags&expand[]=createdAt"
        );
        // Up to 2.4 MB each: a stalled read ends it, never a total time.
        let most = popular::MOST_LIST_BYTES;
        let bytes = super::watcher::get_capped(&super::HF_DOWNLOAD_CLIENT, &url, most)
            .await
            .map_err(|e| e.to_string())?;
        serde_json::from_slice::<Vec<ListedRepo>>(&bytes)
            .map_err(|e| format!("HuggingFace's list for {}: {e}", purpose.token()))
    });
    let mut joined = Vec::new();
    let mut failed = None;
    for list in futures::future::join_all(lists).await {
        match list {
            Ok(repos) => joined.extend(repos),
            Err(e) => {
                tracing::debug!(purpose = purpose.token(), error = %e, "a list for a purpose not read");
                failed = Some(e);
            }
        }
    }
    match failed {
        Some(e) if joined.is_empty() => Err(e),
        _ => Ok(joined),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn listed(id: &str, downloads: u64, arch: &str, params: u64) -> ListedRepo {
        serde_json::from_value(serde_json::json!({
            "id": id, "downloads": downloads, "createdAt": "2026-01-01T00:00:00.000Z",
            "gguf": { "architecture": arch, "total": params },
        }))
        .unwrap()
    }

    /// An upload of nothing but one to three bits is told from one with an
    /// ordinary file, which is shown before it.
    #[test]
    fn an_upload_of_last_resorts_alone_is_told_apart() {
        let holds = |names: &[&str]| {
            let files: Vec<HfModelResult> = names
                .iter()
                .map(|name| HfModelResult {
                    repo_id: "o/m".into(),
                    filename: name.to_string(),
                    size_bytes: 1,
                    downloads: 0,
                    likes: 0,
                    embedding: false,
                    architecture: None,
                })
                .collect();
            offers(&files)
        };
        assert_eq!(holds(&["m-IQ1_S.gguf", "m-Q4_K_M.gguf"]), Offers::Ordinary);
        assert_eq!(holds(&["m-IQ2_M.gguf", "m.gguf"]), Offers::Ordinary);
        assert_eq!(holds(&["m-IQ1_S.gguf", "m-Q2_0.gguf"]), Offers::LastResorts);
        assert_eq!(
            holds(&["m-IQ1_S.gguf", "m-TQ1_0.gguf"]),
            Offers::LastResorts
        );
        assert_eq!(holds(&["m-TQ1_0.gguf"]), Offers::Nothing);
        assert_eq!(holds(&[]), Offers::Nothing);
    }

    fn chosen(purpose: Purpose, repos: Vec<ListedRepo>) -> Vec<String> {
        let now = 1_798_000_000;
        let bases = purpose.choose(repos, &HashSet::new(), now);
        bases.into_iter().map(|b| b.uploads[0].clone()).collect()
    }

    /// **"See images" lists what this build sees images with**, never what
    /// HuggingFace files under pictures: a Qwen 3.5 upload there is read here as
    /// text only, and Gemma 3's 1B has no image reader at all.
    #[test]
    fn see_images_lists_only_models_whose_pictures_are_read_here() {
        let repos = vec![
            listed(
                "unsloth/Qwen3.5-9B-GGUF",
                4_000_000,
                "qwen35",
                9_000_000_000,
            ),
            listed(
                "ggml-org/gemma-3-1b-it-GGUF",
                700_000,
                "gemma3",
                1_000_000_000,
            ),
            listed(
                "ggml-org/gemma-3-4b-it-GGUF",
                200_000,
                "gemma3",
                3_900_000_000,
            ),
            listed(
                "someone/llava-v1.5-7b-gguf",
                150_000,
                "llama",
                6_700_000_000,
            ),
        ];
        assert_eq!(
            chosen(Purpose::Vision, repos),
            ["ggml-org/gemma-3-4b-it-GGUF", "someone/llava-v1.5-7b-gguf"]
        );
    }

    /// A tile lists models for its purpose, of families this build loads, each
    /// once though two of the lists name it.
    #[test]
    fn write_code_lists_coding_models_this_build_loads_once_each() {
        let coder = || {
            listed(
                "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
                593_000,
                "qwen2",
                7_600_000_000,
            )
        };
        let repos = vec![
            listed(
                "someone/New-Coder-35B-GGUF",
                2_000_000,
                "no-such-family",
                35_000_000_000,
            ),
            listed(
                "bartowski/Llama-3.2-3B-Instruct-GGUF",
                900_000,
                "llama",
                3_200_000_000,
            ),
            coder(),
            coder(),
        ];
        assert_eq!(
            chosen(Purpose::Code, repos),
            ["Qwen/Qwen2.5-Coder-7B-Instruct-GGUF"]
        );
    }

    /// **A model with its safety training removed is never suggested**, on any
    /// tile, however popular; a search still finds it.
    #[test]
    fn no_tile_suggests_a_model_with_its_safety_training_removed() {
        for token in ["chat", "code", "reasoning", "vision", "multilingual"] {
            let purpose = Purpose::parse(token).unwrap();
            assert_eq!(purpose.token(), token);
            assert!(!purpose.lists().is_empty(), "{token}: nothing to ask");
            for arch in ["qwen35", "gemma3"] {
                let id = "someone/gemma-3-4b-coder-abliterated-GGUF";
                let repo = listed(id, 9_000_000, arch, 3_900_000_000);
                assert!(chosen(purpose, vec![repo]).is_empty(), "{token}");
            }
        }
        assert_eq!(Purpose::parse("embedding"), None);
    }
}
