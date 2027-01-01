use futures::StreamExt;

use super::private_types::{HfFileInfo, HfModelDetail, HfRepoInfo};
use super::urlencoding;
use super::{hf_headers, validate_hf_repo_id, HfModelResult, HF_META_CLIENT};

/// A file's own name, the folders of its repository aside.
fn own_name(filename: &str) -> &str {
    filename.rsplit(['/', '\\']).next().unwrap_or(filename)
}

pub fn extract_quant_tag(filename: &str) -> Option<String> {
    // Common GGUF quant patterns: Q4_K_M, Q8_0, Q5_K_S, Q6_K, IQ4_XS, F16, F32, BF16
    let stem = own_name(filename).trim_end_matches(".gguf");
    // Split by common delimiters and look for known quant patterns
    for part in stem.split(&['-', '.', '_'][..]) {
        let up = part.to_uppercase();
        // Match direct hits: F16, F32, BF16
        if matches!(up.as_str(), "F16" | "F32" | "BF16") {
            return Some(up);
        }
    }
    // Try regex-like pattern matching for Q/IQ patterns with underscore-joined parts
    // e.g. "model-Q4_K_M.gguf" or "model.Q8_0.gguf"
    for segment in stem.split(&['-', '.'][..]) {
        let up = segment.to_uppercase();
        // `Q4_K_M`, `IQ2_XS`, `TQ1_0`, and the Ternary Bonsai uploads' `PQ2_0`, `PTQ1_0`.
        let digits = ["PTQ", "PQ", "IQ", "TQ", "Q"]
            .iter()
            .find_map(|family| up.strip_prefix(family));
        if up.len() >= 3 && digits.is_some_and(|d| d.starts_with(|c: char| c.is_ascii_digit())) {
            return Some(up);
        }
        // `NVFP4` no pattern above shapes, nor a type the refused list names: a
        // file of one is known by its name too.
        if up == "NVFP4"
            || crate::inference::split::UNREADABLE_GGML_TYPES
                .iter()
                .any(|&(_, name)| name == up)
        {
            return Some(up);
        }
    }
    None
}

/// Why this node could not host a HuggingFace file, judged by its NAME — the
/// one rule every path that offers a file to download asks before any header
/// is fetched: the search's recommendation (`api::admin_hf::search`), the
/// daily list of what people run (`popular::pick_file`) and the trending
/// list's size (`offered_quant`). A tester's search recommended an IQ2_XS file
/// in a repository folder that no node could take (field report 2026-11-03).
/// The header check stays the real answer — a K-quant's name can hide IQ
/// tensors (unsloth's Q2_K keeps IQ4_NL down experts) — and passes a file over
/// when it refuses one (#394). `None`: nothing in the name says it cannot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CannotHost {
    /// A quantization candle does not read ([`quant_is_unreadable`]): the header
    /// check refuses each.
    UnreadableQuantization,
    /// A later file of an upload in several, or files numbered in another way
    /// than llama.cpp's: such an upload is named by its first
    /// ([`super::several_files`]).
    SplitAcrossFiles,
    /// A file in a folder that no download takes ([`super::is_a_repo_file`]):
    /// mostly one whose own name says no quantisation, only the folder's.
    InAFolder,
}

impl CannotHost {
    /// The reason as the search reports it to the browser, which words it.
    pub fn as_str(self) -> &'static str {
        match self {
            CannotHost::UnreadableQuantization => "unreadable_quantization",
            CannotHost::SplitAcrossFiles => "split_across_files",
            CannotHost::InAFolder => "in_a_folder",
        }
    }
}

/// [`CannotHost`] for `filename`, or `None` where its name raises no reason.
pub fn cannot_host(filename: &str) -> Option<CannotHost> {
    if own_name(filename) != filename && !super::is_a_repo_file(filename) {
        return Some(CannotHost::InAFolder);
    }
    let names_an_upload = super::several_files::piece_of(filename).is_some_and(|p| p.number == 1);
    if is_one_file_of_several(filename) && !names_an_upload {
        return Some(CannotHost::SplitAcrossFiles);
    }
    extract_quant_tag(filename)
        .filter(|tag| quant_is_unreadable(tag))
        .map(|_| CannotHost::UnreadableQuantization)
}

/// How the files uploaded BESIDE a model begin: a multi-token-prediction head,
/// or a small helper that guesses ahead for it. llama.cpp's `sidecars`
/// (`common/download.cpp`, read 2026-12-27).
const COMPANION_PREFIXES: &[&str] = &["mtp-", "dflash-", "eagle3-", "dspark-"];

/// Is `filename` the model itself — not a vision projector (`mmproj`), a head or
/// helper ([`COMPANION_PREFIXES`]), a quantizer's calibration
/// ([`is_a_calibration`]), a file its builds share
/// ([`super::several_files::is_shared_by_builds`]) or a LoRA patch uploaded beside it? unsloth's Muse Glimmer 1.5 30B, 3.5 million
/// downloads, has ONE file tagged Q4_K_M, its 1.9 GB `dflash-` helper, and that
/// was the file chosen (2026-12-27). The one answer for
/// every path that offers a repo's files: the search's file list
/// (`model_files`, so its recommendation and its variants), the trending list's
/// size (`offered_quant`) and the daily list of what people run
/// (`popular::pick_file`). Two of the three asked it in their own words and the
/// search did not, so it recommended an `mmproj` file as the model (field
/// report 2026-11-04). Judged by the file's own name, a folder aside.
pub fn is_the_model_file(filename: &str) -> bool {
    let lower = filename.to_ascii_lowercase();
    let name = own_name(&lower);
    let stem = name.strip_suffix(".gguf").unwrap_or(name);
    !name.contains("mmproj")
        && !super::several_files::is_shared_by_builds(name)
        && !is_a_word_table_or_lacks_it(stem)
        && !is_a_calibration(stem)
        && !stem.ends_with("-lora")
        && !COMPANION_PREFIXES.iter().any(|p| name.starts_with(p))
        && !stem.split('-').any(is_a_block_drafter)
}

/// `…-DFlash2-Q8_0.gguf` names a guess helper in the middle of its name, beside the
/// model it guesses for (`prism-ml/Ternary-Bonsai-2-9B-gguf`).
fn is_a_block_drafter(word: &str) -> bool {
    word.strip_prefix("dflash")
        .is_some_and(|version| version.chars().all(|c| c.is_ascii_digit()))
}

/// Is `stem`, a file's lower-case name without its ending, Qwen4's table of word groups
/// uploaded by itself (`ple-Qwen4-35B-A3B-Q8_0`, `Qwen4-35B-A3B-PLE-Q4`, `…-engram-Q5_1`),
/// or a build made to be used beside one (`…-Q4_K_M-no-ple`, `…-noPLE`)? Neither answers
/// alone. Where the word comes behind a build's own format it says how that build keeps its
/// table (`…-IQ2_XS-PLE`, `…-IQ1-PLE4-Mixed`), and the file is whole. Read off the 260
/// uploads most downloaded of the families that have one, 2027-01-02.
fn is_a_word_table_or_lacks_it(stem: &str) -> bool {
    let words: Vec<&str> = stem.split('-').collect();
    let a_format = |word: &&str| {
        let named = word
            .find(|c: char| c.is_ascii_digit())
            .map(|at| &word[..at]);
        named.is_some_and(|n| ["q", "iq", "tq", "f", "bf", "fp", "mxfp", "nvfp"].contains(&n))
    };
    words.iter().enumerate().any(|(at, word)| match *word {
        "engram" | "nople" => true,
        "ple" => at == 0 || words[at - 1] == "no" || words.get(at + 1).is_some_and(a_format),
        _ => false,
    })
}

/// The family HuggingFace read off a repository's header, where it read the MODEL's. It reads
/// one file of a repository, and that may be the image reader (`clip`), a guess helper
/// (`dflash`), a steering vector or a table of word groups beside it: 810,000 downloads a
/// month of Qwen3.8 27B were called a family this build cannot run (2027-01-02). `None` is
/// what a repository without the field has: judged by its header when it is fetched.
fn a_models_family(named: &str) -> Option<&str> {
    let beside_a_model = ["clip", "controlvector", "eagle3", "strata-ple"].contains(&named)
        || is_a_block_drafter(named);
    (!beside_a_model).then_some(named)
}

/// What a repository's own page offers: its model files ([`model_files`]) and their family
/// ([`a_models_family`]). Where HuggingFace read a steering vector, only a file that names its
/// format is taken for a model: a page may hold a hundred vectors and no model. Beside an image
/// reader or a guess helper, which are told by their own names, `llava-v1.5-7b.gguf` is one.
pub(super) fn offered(
    siblings: Vec<HfFileInfo>,
    named: Option<&str>,
) -> (Vec<HfFileInfo>, Option<String>) {
    let mut files = model_files(siblings);
    let family = named.and_then(a_models_family);
    if named == Some("controlvector") {
        files.retain(|f| extract_quant_tag(&f.rfilename).is_some());
    }
    (files, family.map(String::from))
}

/// Is `stem`, a file's lower-case name without its ending, a quantizer's
/// calibration? Such a file begins with `imatrix`, or ends with it and names no
/// quantisation; with one, or with the word in the middle, it is a model made
/// with a calibration (`Qwen3.8-27B-iMatrix-NVFP4`, 1.2 million downloads). Read
/// off the 130 pages most downloaded or found by the word, 2026-12-27.
fn is_a_calibration(stem: &str) -> bool {
    stem.starts_with("imatrix") || (stem.ends_with("imatrix") && extract_quant_tag(stem).is_none())
}

/// The files of a repo's listing the search offers: GGUF files that are the
/// model itself ([`is_the_model_file`]), an upload in several files once, by its
/// first and at the size of them all.
pub(super) fn model_files(siblings: Vec<HfFileInfo>) -> Vec<HfFileInfo> {
    let sizes: std::collections::HashMap<String, Option<u64>> = siblings
        .iter()
        .map(|f| (f.rfilename.clone(), f.size))
        .collect();
    let shared = super::several_files::shared_second_file(
        siblings.iter().map(|f| (f.rfilename.as_str(), f.size)),
    )
    .map(|(_, size)| size);
    siblings
        .into_iter()
        .filter(|f| f.rfilename.ends_with(".gguf") && is_the_model_file(&f.rfilename))
        .filter_map(|f| {
            let Some(piece) = super::several_files::piece_of(&f.rfilename) else {
                return Some(f);
            };
            if piece.number != 1 {
                return None;
            }
            // Every piece must be there: `None` for a set with one missing, but for a
            // second of two that the repository keeps once for all its builds.
            let each: Option<Vec<Option<u64>>> = (1..=piece.of)
                .map(|n| {
                    let own = sizes.get(&piece.name_of(n)).copied();
                    own.or_else(|| shared.filter(|_| (n, piece.of) == (2, 2)).map(Some))
                })
                .collect();
            let size = each?.into_iter().sum();
            Some(HfFileInfo {
                size,
                lfs: f.lfs.clone().filter(|_| piece.of == 1),
                rfilename: f.rfilename.clone(),
            })
        })
        .collect()
}

/// The file of `repo_id` a fetch by repository takes, for
/// `swarmllm get-model user/repo[:QUANT]` — the form HuggingFace's "Use this
/// model" hands a local app. `quant` names the quantisation (any case); without
/// it, the search's own pick ([`super::offered_quant`]: Q4_K_M, else a Q4, else
/// the lightest). Only a file this node could host ([`cannot_host`]): one of an
/// unreadable quantisation, say, is never chosen, and the refusal says what the
/// repository does offer.
///
/// Prior art: llama.cpp's `-hf user/repo[:quant]` and Ollama's
/// `hf.co/user/repo[:quant]` — the quant is optional and case-insensitive,
/// Q4_K_M when it is left out, else another file of the repository.
pub async fn file_for_quant(repo_id: &str, quant: Option<&str>) -> Result<String, FileChoice> {
    let (files, _) = fetch_gguf_files(&HF_META_CLIENT, repo_id)
        .await
        .map_err(|e| {
            // HuggingFace answers 401 for a repository that does not exist (or
            // is private) when asked without a token, 404 with one.
            if e.starts_with(&format!("{LISTING_REFUSED}401"))
                || e.starts_with(&format!("{LISTING_REFUSED}404"))
            {
                FileChoice::NoSuchRepository(format!(
                    "HuggingFace has no public repository named {repo_id}: check the name \
                     (owner/repo, as its page shows it)"
                ))
            } else {
                FileChoice::Listing(e)
            }
        })?;
    let names: Vec<&str> = files.iter().map(|f| f.rfilename.as_str()).collect();
    choose_file(repo_id, &names, quant).map_err(FileChoice::NoneFits)
}

/// Why [`file_for_quant`] chose no file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FileChoice {
    /// No public repository of that name (or a private one).
    NoSuchRepository(String),
    /// HuggingFace could not list it — its own trouble or the network's.
    Listing(String),
    /// The repository is listed and no file of it fits the ask.
    NoneFits(String),
}

/// [`file_for_quant`]'s choice among a repository's model files (`names`, as
/// [`model_files`] lists them). An asked quantisation is read as the Hub names
/// it ([`hub_quant_label`]), as the file's own name, or as its bare tag.
pub(crate) fn choose_file(
    repo_id: &str,
    names: &[&str],
    quant: Option<&str>,
) -> Result<String, String> {
    let mut hostable: Vec<&str> = names
        .iter()
        .copied()
        .filter(|f| is_the_model_file(f) && cannot_host(f).is_none())
        .collect();
    // Of one quantisation in two shapes, the one every release can take, and the one
    // with the model's own guess head.
    hostable.sort_by_key(|f| (!super::is_one_file_at_the_top(f), !has_its_guess_head(f)));
    let mut offered: Vec<String> = hostable.iter().filter_map(|f| hub_quant_label(f)).collect();
    offered.sort();
    offered.dedup();
    let none_in = |want: &str| {
        if offered.is_empty() {
            format!("{repo_id} has no GGUF file in {want} that this computer can fetch")
        } else {
            format!(
                "{repo_id} has no GGUF file in {want} that this computer can fetch; it offers {}",
                offered.join(", ")
            )
        }
    };
    let by = |pick: &dyn Fn(&str) -> bool| {
        hostable
            .iter()
            .copied()
            .find(|f| pick(f))
            .map(str::to_string)
    };
    let Some(asked) = quant else {
        if let Some(picked) = makers_pick(names.iter().copied()) {
            return Ok(picked.to_string());
        }
        let want = super::offered_quant(names.iter().copied());
        // A file whose name says no quantisation comes before a last resort, as
        // in the search (`admin_hf::search::recommended_file`).
        if want.as_deref().is_none_or(is_a_last_resort) {
            if let Some(untagged) = by(&|f| extract_quant_tag(f).is_none()) {
                return Ok(untagged);
            }
        }
        let want = want.ok_or_else(|| {
            if names.is_empty() {
                format!("{repo_id} has no GGUF model file")
            } else {
                format!(
                    "None of {repo_id}'s GGUF files can be fetched by this computer: each is in a \
                     quantisation it cannot read, or named in a way it does not know"
                )
            }
        })?;
        return by(&|f| extract_quant_tag(f).as_deref() == Some(want.as_str()))
            .ok_or_else(|| none_in(&want));
    };
    let want = asked.trim().to_ascii_uppercase();
    // The Hub's own label first (`UD-Q4_K_XL`), then the file's exact name, then
    // the bare tag, so `Q4_K_XL` still finds an Unsloth file named only `UD-`.
    by(&|f| hub_quant_label(f).as_deref() == Some(want.as_str()))
        .or_else(|| by(&|f| f.to_ascii_uppercase() == want))
        .or_else(|| by(&|f| extract_quant_tag(f).as_deref() == Some(want.as_str())))
        .ok_or_else(|| none_in(&want))
}

/// The quantisation HuggingFace's pages name `filename` by, which its "Use this
/// model" commands pass as `owner/repo:<label>`: [`extract_quant_tag`]'s, with an
/// Unsloth dynamic quant's `UD-` prefix kept (`UD-Q4_K_XL`), since a repository
/// may hold both. Prior art: huggingface.js `packages/tasks/src/gguf.ts`,
/// `GGUF_QUANT_RE` = `(?<prefix>UD-)?(?<quant>…)`, the label llama.cpp's `-hf`
/// and Ollama's `hf.co/` resolve too.
fn hub_quant_label(filename: &str) -> Option<String> {
    let tag = extract_quant_tag(filename)?;
    let ud = format!("UD-{tag}");
    Some(if filename.to_ascii_uppercase().contains(&ud) {
        ud
    } else {
        tag
    })
}

/// A quantization tag this engine cannot read: a type
/// `split::UNREADABLE_GGML_TYPES` lists, or any `TQ*`. Every `IQ*` is read
/// (#404), a mix's name (`IQ2_M`, `IQ3_XS`) as well as a type's.
pub fn quant_is_unreadable(tag: &str) -> bool {
    let up = tag.to_ascii_uppercase();
    up.starts_with("TQ")
        || crate::inference::split::UNREADABLE_GGML_TYPES
            .iter()
            .any(|&(_, name)| name == up)
}

/// A quantisation taken by default only where a repository offers nothing else:
/// llama.cpp's formats of one to three bits, read since #404. A person who
/// names one gets it; the pick made for them was never one while none was
/// read, and a reply suffers visibly below Q3_K. Not PQ2_0 and PTQ1_0: nothing is
/// crushed INTO them, their models were trained in them (the makers' own table puts the
/// 27B's 6 GB 2.2 points of 84.3 behind the full one, ahead of every file of two and three
/// bits), so one is a model like any other, for `auto` and for the lists too.
pub fn is_a_last_resort(tag: &str) -> bool {
    let up = tag.to_ascii_uppercase();
    up == "Q2_0" || ["IQ1", "IQ2", "IQ3"].iter().any(|low| up.starts_with(low))
}

/// PQ2_0 or PTQ1_0 (`tag` in capitals): the Ternary Bonsai uploads' own formats
/// (FUTURE_WORK #837). Their repositories offer ONE set of weights, each -1, 0 or 1
/// times a scale, in three packings, Q2_0 the third.
fn is_ternary_packed(tag: &str) -> bool {
    matches!(tag, "PQ2_0" | "PTQ1_0")
}

/// Is the model's own guess head in the file, by its name (`…-PTQ1_0-mtp.gguf`)? A
/// twentieth more to hold, and replies come faster.
fn has_its_guess_head(filename: &str) -> bool {
    let name = own_name(filename).to_ascii_lowercase();
    let stem = name.strip_suffix(".gguf").unwrap_or(&name);
    stem.split('-').skip(1).any(|word| word == "mtp")
}

/// The file to take unasked where a repository's makers fitted the weights to their
/// formats, so that the ordinary rule (Q4_K_M, else a Q4) gives a bigger file and nothing
/// for it. `None` for every other repository, where the smallest of such files is the worst.
/// - Packed ternary files ([`is_ternary_packed`]): the tightest packing, which loses nothing
///   against the others and is read fastest, with the model's guess head where it comes so.
/// - ISTA-DASLab's GSQ builds: the heaviest of three bits and a half. In the makers' tables
///   it keeps 98.4 to 100.2% of the full model (four models, 2027-01-01) at 11.8 GB for a
///   27B, where a Q4_K_M takes 17; the 4.5-bit one of Qwen4 35B-A3B adds 4.3 GB and is as
///   good within the noise.
pub fn makers_pick<'a>(names: impl IntoIterator<Item = &'a str>) -> Option<&'a str> {
    let tagged: Vec<(String, &str)> = (names.into_iter())
        .filter(|f| is_the_model_file(f) && cannot_host(f).is_none())
        .filter_map(|f| Some((extract_quant_tag(f)?, f)))
        .collect();
    let packed = (tagged.iter())
        .filter(|(tag, _)| is_ternary_packed(tag))
        .min_by_key(|(tag, f)| (tag != "PTQ1_0", !has_its_guess_head(f)));
    let fitted = (tagged.iter())
        .filter(|(tag, f)| tag.starts_with("IQ3") && is_a_gsq_build(f))
        .max_by_key(|(tag, f)| (tag == "IQ3_S", has_its_guess_head(f)));
    packed.or(fitted).map(|&(_, f)| f)
}

/// Does `filename` say GSQ, ISTA-DASLab's fitting of a model to formats of two to four
/// bits (`Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf`; arXiv 2604.18556)?
fn is_a_gsq_build(filename: &str) -> bool {
    let name = own_name(filename).to_ascii_lowercase();
    name.split('-').any(|word| word == "gsq")
}

/// `name-00001-of-00003.gguf`: digits, `-of-`, digits.
fn is_one_file_of_several(filename: &str) -> bool {
    let lower = filename.to_ascii_lowercase();
    lower.match_indices("-of-").any(|(at, _)| {
        lower[..at].ends_with(|c: char| c.is_ascii_digit())
            && lower[at + 4..].starts_with(|c: char| c.is_ascii_digit())
    })
}

/// Search HuggingFace for GGUF model files.
///
/// Uses the HF API to find repos, then checks for GGUF files in each.
/// Returns a flat list of downloadable GGUF files with repo + filename.
pub async fn search_gguf_models(query: &str) -> Result<Vec<HfModelResult>, String> {
    let client = &*HF_META_CLIENT;

    // Search HF API for models matching query, filtered to gguf tag
    let url = format!(
        "https://huggingface.co/api/models?search={}&filter=gguf&sort=downloads&direction=-1&limit=20",
        urlencoding::encode(query)
    );

    let resp = hf_headers(client.get(&url))
        .send()
        .await
        .map_err(|e| format!("HF API request failed: {}", crate::http::why_it_failed(&e)))?;

    if !resp.status().is_success() {
        return Err(format!("HF API returned {}", resp.status()));
    }

    let repos: Vec<HfRepoInfo> = resp
        .json()
        .await
        .map_err(|e| format!("Failed to parse HF response: {e}"))?;

    // Each repo's files, several repos at a time: one after another, ten took
    // 3 to 6 seconds of a search. The order stays HuggingFace's.
    let repos_count = repos.len();
    let results: Vec<HfModelResult> = futures::stream::iter(repos.into_iter().take(10))
        .map(|repo| async move {
            files_of_repo(&repo.id).await.unwrap_or_else(|e| {
                tracing::debug!(repo = %repo.id, error = %e, "Failed to list files for repo");
                Vec::new()
            })
        })
        .buffered(LISTED_AT_ONCE)
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .flatten()
        .collect();

    tracing::debug!(
        query,
        repos_count,
        gguf_files_found = results.len(),
        "DIAG: search_gguf_models complete"
    );

    Ok(results)
}

/// How [`fetch_gguf_files`] words HuggingFace refusing the listing, before
/// the status code ([`file_for_quant`] reads it back).
const LISTING_REFUSED: &str = "File list returned ";

/// A HuggingFace repo's own page: its files with their sizes, and what it says
/// of itself.
async fn fetch_detail(client: &reqwest::Client, repo_id: &str) -> Result<HfModelDetail, String> {
    validate_hf_repo_id(repo_id)?;
    let url = format!("https://huggingface.co/api/models/{repo_id}?blobs=true");

    let resp = hf_headers(client.get(&url)).send().await.map_err(|e| {
        format!(
            "File list request failed: {}",
            crate::http::why_it_failed(&e)
        )
    })?;

    if !resp.status().is_success() {
        return Err(format!("{LISTING_REFUSED}{}", resp.status().as_u16()));
    }

    resp.json()
        .await
        .map_err(|e| format!("Failed to parse file list: {e}"))
}

/// The file `repo_id` keeps once in the place of every build's second of two
/// ([`super::several_files::shared_second_file`]), by its name.
pub(super) async fn shared_second_file_of(repo_id: &str) -> Result<Option<String>, String> {
    let files = fetch_detail(&HF_META_CLIENT, repo_id).await?.siblings;
    let files = files.unwrap_or_default();
    let named = files.iter().map(|f| (f.rfilename.as_str(), f.size));
    Ok(super::several_files::shared_second_file(named).map(|(name, _)| name.to_string()))
}

/// Repos asked for their files at once by one search.
const LISTED_AT_ONCE: usize = 5;

/// Everything a search row says about `repo_id`, off its own page: the model
/// files it offers, one entry each. The one reading behind the search and the
/// suggestions ([`super::purpose`]).
pub(super) async fn files_of_repo(repo_id: &str) -> Result<Vec<HfModelResult>, String> {
    let detail = fetch_detail(&HF_META_CLIENT, repo_id).await?;
    let embedding = super::is_embedding_repo(detail.pipeline_tag.as_deref(), &detail.tags);
    let named = detail.gguf.and_then(|g| g.architecture);
    let (downloads, likes) = (detail.downloads.unwrap_or(0), detail.likes.unwrap_or(0));
    let (files, architecture) = offered(detail.siblings.unwrap_or_default(), named.as_deref());
    Ok((files.into_iter())
        .map(|file| HfModelResult {
            repo_id: repo_id.to_string(),
            size_bytes: file.size.unwrap_or(0),
            filename: file.rfilename,
            downloads,
            likes,
            embedding,
            architecture: architecture.clone(),
        })
        .collect())
}

/// Fetch the list of GGUF files in a HuggingFace repo, and the model family
/// HuggingFace read off its header (`gguf.architecture`, in the same reply).
async fn fetch_gguf_files(
    client: &reqwest::Client,
    repo_id: &str,
) -> Result<(Vec<HfFileInfo>, Option<String>), String> {
    let detail = fetch_detail(client, repo_id).await?;

    let named = detail.gguf.and_then(|g| g.architecture);
    let (gguf_files, architecture) = offered(detail.siblings.unwrap_or_default(), named.as_deref());

    tracing::debug!(
        repo_id,
        file_count = gguf_files.len(),
        architecture = architecture.as_deref().unwrap_or("-"),
        "DIAG: fetch_gguf_files complete"
    );

    Ok((gguf_files, architecture))
}
