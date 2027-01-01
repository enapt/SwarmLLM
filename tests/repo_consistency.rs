//! Consistency checks between the repo's files and the docs describing them.
//!
//! These exist because a claim in prose has no compiler. The i18n entry count
//! is stated independently in `CLAUDE.md` and `docs/ARCHITECTURE.md`, and a
//! round that adds keys tends to update one and not the other — sweep rounds
//! have caught that same drift roughly twenty times. Remembering has been
//! tried; a test is cheaper.

use std::collections::BTreeSet;
use std::path::PathBuf;

/// Locale files carry two metadata entries that are not translatable strings.
const NON_TRANSLATION_KEYS: usize = 2; // `_lang`, `_dir`

/// Every language listed in `.claude/rules/i18n.md`.
const EXPECTED_LOCALES: usize = 21;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn locale_files() -> Vec<PathBuf> {
    let dir = repo_root().join("frontend/i18n");
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", dir.display()))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .collect();
    files.sort();
    files
}

fn keys_of(path: &PathBuf) -> BTreeSet<String> {
    let raw = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    let map: serde_json::Map<String, serde_json::Value> = serde_json::from_str(&raw)
        .unwrap_or_else(|e| panic!("{} is not a JSON object: {e}", path.display()));
    map.keys().cloned().collect()
}

/// Read the `<N> entries per locale` / `<N> translation keys` figures a doc
/// claims. Panics rather than silently skipping if the wording changed — a
/// check that quietly stops checking is worse than no check.
fn claimed_count(text: &str, needle: &str, doc: &str) -> usize {
    let idx = text.find(needle).unwrap_or_else(|| {
        panic!("{doc}: no '<N>{needle}' claim found — wording changed? Update this test with it.")
    });
    let digits: String = text[..idx]
        .chars()
        .rev()
        .take_while(char::is_ascii_digit)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    digits
        .parse()
        .unwrap_or_else(|_| panic!("{doc}: no number immediately before '{needle}'"))
}

#[test]
fn every_locale_has_the_same_key_set() {
    let files = locale_files();
    assert_eq!(
        files.len(),
        EXPECTED_LOCALES,
        "expected {EXPECTED_LOCALES} locale files, found {}",
        files.len()
    );

    let en = repo_root().join("frontend/i18n/en.json");
    let reference = keys_of(&en);

    for path in &files {
        if *path == en {
            continue;
        }
        let keys = keys_of(path);
        let missing: Vec<_> = reference.difference(&keys).cloned().collect();
        let extra: Vec<_> = keys.difference(&reference).cloned().collect();
        assert!(
            missing.is_empty() && extra.is_empty(),
            "{} is out of parity with en.json\n  missing {} key(s): {:?}\n  extra {} key(s): {:?}",
            path.file_name().unwrap().to_string_lossy(),
            missing.len(),
            missing,
            extra.len(),
            extra
        );
    }
}

#[test]
fn docs_report_the_actual_i18n_counts() {
    let entries = keys_of(&repo_root().join("frontend/i18n/en.json")).len();
    let translation_keys = entries - NON_TRANSLATION_KEYS;

    // Both docs state these independently, which is exactly why they drift.
    for doc in ["CLAUDE.md", "docs/ARCHITECTURE.md"] {
        let text = std::fs::read_to_string(repo_root().join(doc))
            .unwrap_or_else(|e| panic!("cannot read {doc}: {e}"));

        assert_eq!(
            claimed_count(&text, " entries per locale", doc),
            entries,
            "{doc} claims the wrong per-locale entry count (actual {entries}). \
             Adding or removing i18n keys means updating BOTH {doc} and its sibling doc."
        );
        assert_eq!(
            claimed_count(&text, " translation keys", doc),
            translation_keys,
            "{doc} claims the wrong translation-key count \
             (actual {translation_keys} = {entries} entries - {NON_TRANSLATION_KEYS} metadata keys)."
        );
    }
}

/// Every CLI command that sends an authenticated request must translate a 401
/// into `cli::exit_api_key_rejected`'s explanation, via
/// `cli::exit_if_api_key_rejected`.
///
/// The daemon answers a stale or mismatched key with 401, and each command used
/// to render that in its own words — "Download request failed (401
/// Unauthorized)", "Could not remove <model>: request failed", reqwest's raw
/// `error_for_status` text, or, worst, `discover_model`'s "No models available
/// — load a model first", which sends the user to download a model to fix an
/// auth problem. None of them named the cause, which is almost always the CLI
/// and the daemon disagreeing about the data directory.
///
/// This is the codebase's signature defect — one invariant, N paths, with a
/// correct helper that two of eight callers used. A grep test is the cheapest
/// thing that makes a NEW command inherit the requirement rather than having to
/// remember it.
#[test]
fn cli_commands_explain_a_rejected_key() {
    let cli_dir = repo_root().join("src/cli");
    let mut offenders = Vec::new();

    for entry in std::fs::read_dir(&cli_dir).expect("src/cli must exist") {
        let path = entry.expect("readable dir entry").path();
        if path.extension().and_then(|e| e.to_str()) != Some("rs") {
            continue;
        }
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        // `mod.rs` defines the helpers; `run.rs` starts the daemon rather than
        // calling it; `update.rs` talks to GitHub, not to our own API.
        if matches!(name.as_str(), "mod.rs" | "run.rs" | "update.rs") {
            continue;
        }
        let src = std::fs::read_to_string(&path).expect("readable source");

        // "Sends an authenticated request" = builds an Authorization header, by
        // either spelling reqwest offers.
        let authenticates = src.contains("Bearer ") || src.contains("bearer_auth");
        if !authenticates {
            continue;
        }
        // Commands that delegate every authenticated call to a shared helper
        // (`discover_model`, `pool_post`) inherit the check from it.
        let handles_it =
            src.contains("exit_if_api_key_rejected") || src.contains("exit_api_key_rejected");
        if !handles_it {
            offenders.push(name);
        }
    }

    assert!(
        offenders.is_empty(),
        "these CLI commands send authenticated requests but never explain a rejected key: {offenders:?}\n\
         Call `super::exit_if_api_key_rejected(status, data_dir, port)` on the response status \
         before interpreting the body — otherwise a stale api_key file surfaces as a confusing \
         message about models, downloads or the transport."
    );
}

/// Remove `{placeholder}` names so they are not mistaken for words.
fn strip_placeholders(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut depth = 0usize;
    for c in s.chars() {
        match c {
            '{' => depth += 1,
            '}' => depth = depth.saturating_sub(1),
            _ if depth == 0 => out.push(c),
            _ => {}
        }
    }
    out
}

/// English strings that are meant to read identically in every language, so a
/// locale repeating them verbatim is correct rather than untranslated.
///
/// Keep this list SHORT and specific. Every entry is a promise that the string
/// carries no translatable words; adding one to silence the check below is how
/// the panel this test exists for came to ship in English.
fn identical_by_nature(english: &str) -> bool {
    // A string with no run of three or more letters is punctuation, digits,
    // units or symbols: "≤ 25%", "#", "{n}k ctx", "A–Z".
    let has_word = english
        .split(|c: char| !c.is_alphabetic())
        .any(|w| w.chars().count() >= 3);
    if !has_word {
        return true;
    }
    // Acronyms and proper nouns that every locale keeps.
    const KEEP: &[&str] = &[
        "LAN",
        "CPU",
        "GPU",
        "RAM",
        "VRAM",
        "API",
        "ID",
        "HuggingFace",
        "SwarmLLM",
        "AI",
        "Ping",
        "tok/s",
        "Offline",
        "ctx",
        "KB",
        "MB",
        "GB",
    ];
    english
        .split(|c: char| !c.is_alphanumeric() && c != '/')
        .filter(|w| w.chars().any(char::is_alphabetic))
        .all(|w| KEEP.iter().any(|k| k.eq_ignore_ascii_case(w)))
}

/// Brand names a non-Latin locale writes in Latin letters too, beside
/// `identical_by_nature`'s acronyms.
const BRANDS_KEPT_IN_LATIN: &[&str] = &["Discord"];

/// Whether `locale` is written mostly outside the Latin alphabet (Arabic,
/// Devanagari, Thai, Cyrillic, CJK): read off its own values, so a new locale is
/// judged without a list to update.
fn writes_outside_latin(locale: &serde_json::Map<String, serde_json::Value>) -> bool {
    let (mut latin, mut other) = (0usize, 0usize);
    for v in locale.values().filter_map(|v| v.as_str()) {
        for c in strip_placeholders(v).chars().filter(|c| c.is_alphabetic()) {
            if c.is_ascii() {
                latin += 1;
            } else {
                other += 1;
            }
        }
    }
    other > latin
}

/// A locale written in another alphabet must not show a one-word English label.
///
/// `locales_do_not_fall_back_to_english_prose` judges phrases only, because a
/// one-word label genuinely coincides across Latin-script languages ("Status",
/// "Computer", "Hardware"). In Thai, Hindi or Japanese it cannot: an English word
/// there is untranslated, and the 2026-12-09 sweep found 15 such labels by
/// reading. Acronyms and brands (`identical_by_nature`, `BRANDS_KEPT_IN_LATIN`)
/// stay as they are.
#[test]
fn non_latin_locales_do_not_show_english_words() {
    let root = repo_root().join("frontend/i18n");
    let en_raw = std::fs::read_to_string(root.join("en.json")).expect("read en.json");
    let en: serde_json::Map<String, serde_json::Value> =
        serde_json::from_str(&en_raw).expect("en.json is a JSON object");

    let mut judged = 0;
    let mut offenders: Vec<String> = Vec::new();
    for path in locale_files() {
        let name = path.file_stem().unwrap().to_string_lossy().to_string();
        let raw = std::fs::read_to_string(&path).expect("read locale");
        let loc: serde_json::Map<String, serde_json::Value> =
            serde_json::from_str(&raw).expect("locale is a JSON object");
        if name == "en" || !writes_outside_latin(&loc) {
            continue;
        }
        judged += 1;
        for (key, value) in &en {
            let Some(english) = value.as_str() else {
                continue;
            };
            if key.starts_with('_') || loc.get(key).and_then(|v| v.as_str()) != Some(english) {
                continue;
            }
            let prose = strip_placeholders(english);
            let brand = |w: &str| {
                BRANDS_KEPT_IN_LATIN
                    .iter()
                    .any(|b| b.eq_ignore_ascii_case(w))
            };
            let english_words = prose
                .split(|c: char| !c.is_alphanumeric() && c != '/')
                .filter(|w| w.chars().any(char::is_alphabetic))
                .any(|w| !brand(w) && !identical_by_nature(w));
            if english_words {
                offenders.push(format!("  {name}: {key} = {english:?}"));
            }
        }
    }

    // ar, hi, ja, ko, ru, th, uk, zh — a scan that judged none proves nothing.
    assert!(
        judged >= 8,
        "only {judged} locales read as written outside the Latin alphabet"
    );
    assert!(
        offenders.is_empty(),
        "{} labels are still in English in a locale written in another alphabet.\n\
         Translate them in `frontend/i18n/<lang>.json` — see `.claude/rules/i18n.md`. \
         An acronym or brand every locale keeps goes in `identical_by_nature` or \
         `BRANDS_KEPT_IN_LATIN`:\n{}",
        offenders.len(),
        offenders.join("\n")
    );
}

/// A locale must carry its own words, not English ones.
///
/// Key parity — which `every_locale_has_the_same_key_set` already checks — says
/// nothing about VALUES, and that gap shipped: the whole network-status panel,
/// the first thing a user reads when something looks wrong, was extended with
/// 25 new strings that were added to all 21 files with their ENGLISH text. Every
/// key was present, so every existing check passed, and 20 languages showed
/// sentences like "Just your computer — share your peer address to invite
/// others" untranslated.
///
/// The rule is enforced against a whole phrase rather than a single word,
/// because a one-word label genuinely does coincide across languages often
/// enough that flagging it would train people to ignore this test.
#[test]
fn locales_do_not_fall_back_to_english_prose() {
    let root = repo_root().join("frontend/i18n");
    let en_raw = std::fs::read_to_string(root.join("en.json")).expect("read en.json");
    let en: serde_json::Map<String, serde_json::Value> =
        serde_json::from_str(&en_raw).expect("en.json is a JSON object");

    let mut offenders: Vec<String> = Vec::new();
    for path in locale_files() {
        let name = path.file_stem().unwrap().to_string_lossy().to_string();
        if name == "en" {
            continue;
        }
        let raw = std::fs::read_to_string(&path).expect("read locale");
        let loc: serde_json::Map<String, serde_json::Value> =
            serde_json::from_str(&raw).expect("locale is a JSON object");

        for (key, value) in &en {
            if key.starts_with('_') {
                continue;
            }
            let Some(english) = value.as_str() else {
                continue;
            };
            // Only judge real sentences. `{placeholder}` names are code, not
            // words — counting them made "{size} VRAM" look like a phrase.
            let prose = strip_placeholders(english);
            let words = prose
                .split_whitespace()
                .filter(|w| w.chars().filter(|c| c.is_alphabetic()).count() >= 3)
                .count();
            if words < 2 || identical_by_nature(&prose) {
                continue;
            }
            if loc.get(key).and_then(|v| v.as_str()) == Some(english) {
                offenders.push(format!("  {name}: {key} = {english:?}"));
            }
        }
    }

    assert!(
        offenders.is_empty(),
        "{} strings are still in English in a non-English locale.\n\
         Translate them in `frontend/i18n/<lang>.json` — see `.claude/rules/i18n.md`.\n\
         If a string genuinely reads the same in every language, say so in \
         `identical_by_nature` rather than leaving it to look untranslated:\n{}",
        offenders.len(),
        offenders.join("\n")
    );
}

/// Every setting a user can write must be read by something.
///
/// Three have shipped that were not, each declared, defaulted, documented in
/// the configuration reference, and consulted nowhere: `max_peers` (gotcha
/// #236), `network.enable_relay_client`, and `[ui] theme`. A setting that does
/// nothing is worse than a missing one — the user believes it took effect and
/// configures around a behaviour they never changed.
///
/// The check is deliberately crude: a field name must appear in some source
/// file OTHER than the one declaring it. That catches "nothing reads this at
/// all", which is the failure that keeps happening, without pretending to know
/// whether a read is meaningful. A field consumed only inside its own module
/// (none today) would need an entry here explaining why.
#[test]
fn every_config_setting_is_read_somewhere() {
    let root = repo_root();
    let cfg_dir = root.join("src/config");
    let mut sources: Vec<(PathBuf, String)> = Vec::new();
    let mut stack = vec![root.join("src"), root.join("crates")];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for e in rd.filter_map(|e| e.ok()) {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|x| x == "rs") {
                if let Ok(t) = std::fs::read_to_string(&p) {
                    sources.push((p, t));
                }
            }
        }
    }

    // Each file's identifiers, split ONCE. Splitting every file again for every
    // field made this the slowest guard in the suite by two orders of magnitude
    // (26 s of repo_consistency's 27 s on 2026-10-02), and the suite runs before
    // every commit that touches a document and again before every push.
    let words: Vec<(&PathBuf, std::collections::HashSet<&str>)> = sources
        .iter()
        .map(|(p, t)| {
            let set = t
                .split(|c: char| !(c.is_alphanumeric() || c == '_'))
                .filter(|w| !w.is_empty())
                .collect();
            (p, set)
        })
        .collect();

    let mut dead: Vec<String> = Vec::new();
    for (path, text) in sources.iter().filter(|(p, _)| p.starts_with(&cfg_dir)) {
        for line in text.lines() {
            let line = line.trim();
            let Some(rest) = line.strip_prefix("pub ") else {
                continue;
            };
            let Some((name, _)) = rest.split_once(':') else {
                continue;
            };
            let name = name.trim();
            if name.is_empty()
                || !name
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
            {
                continue; // types, generics, fn signatures
            }
            let used_elsewhere = words
                .iter()
                .any(|(p, set)| *p != path && set.contains(name));
            if !used_elsewhere {
                dead.push(format!(
                    "  {} (declared in {})",
                    name,
                    path.strip_prefix(&root).unwrap_or(path).display()
                ));
            }
        }
    }
    dead.sort();
    dead.dedup();

    assert!(
        dead.is_empty(),
        "{} configuration setting(s) are read by nothing. Either wire them up or \
         remove them — a setting that silently does nothing is worse than no \
         setting, because the user believes it took effect:\n{}",
        dead.len(),
        dead.join("\n")
    );
}

/// Fields on a workflow matrix cell that feed the build cache key or the
/// compiled output. `rustflags` is the one that actually bit: it is hashed into
/// the `rust-cache` key AND into cargo's own fingerprint.
const CACHE_KEY_FIELDS: &[&str] = &[
    "runner",
    "target",
    "features",
    "rustflags",
    "cuda_linux",
    "cuda_windows",
    "vulkan",
];

/// Parse a GitHub Actions `matrix.include:` list into `name -> {field: value}`.
///
/// Deliberately a small hand parser rather than a YAML dependency: the two
/// files have a fixed, flat shape, and a parse that stops matching is a loud
/// test failure rather than a silent pass.
fn workflow_matrix(file: &str) -> std::collections::BTreeMap<String, Vec<(String, String)>> {
    let path = repo_root().join(".github/workflows").join(file);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {file}: {e}"));
    let mut cells: std::collections::BTreeMap<String, Vec<(String, String)>> = Default::default();
    let mut current: Option<String> = None;
    for raw in text.lines() {
        let line = raw.trim();
        if let Some(rest) = line.strip_prefix("- name: ") {
            let name = rest.trim().trim_matches('"').to_string();
            // Only matrix cells, not job/step names: those sit at a shallower
            // indent and carry no `runner:`/`target:` beneath them. Recording
            // an extra key is harmless — it simply never matches the other file.
            current = Some(name.clone());
            cells.entry(name).or_default();
            continue;
        }
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some(name) = current.clone() else {
            continue;
        };
        if let Some((k, v)) = line.split_once(": ") {
            let k = k.trim();
            if CACHE_KEY_FIELDS.contains(&k) {
                let v = v.trim().trim_matches('"').to_string();
                cells.entry(name).or_default().push((k.to_string(), v));
            }
        }
    }
    cells
}

/// An omitted matrix flag and an explicit `false` mean the same thing to
/// `${{ matrix.x && ... }}`, so they must not read as divergence. Only values
/// that actually change the build are compared.
fn normalize(value: &str) -> &str {
    match value {
        "false" => "",
        other => other,
    }
}

/// Every cell `cache-warm.yml` warms must match `release.yml`'s cell of the same
/// name on everything that feeds the cache key.
///
/// Adding `-C target-cpu=x86-64-v3` to release.yml in v0.3.79 without mirroring
/// it here made every warmed cache unrestorable, and the CUDA release build went
/// from 12 minutes to 78. It survived two releases because a cache miss still
/// produces a correct binary — it is only slow. cache-warm.yml already carried a
/// comment saying its cells must mirror release.yml; a comment is not a check.
#[test]
fn cache_warm_mirrors_the_release_matrix() {
    let release = workflow_matrix("release.yml");
    let warm = workflow_matrix("cache-warm.yml");

    let warmed: Vec<_> = warm
        .iter()
        .filter(|(_, fields)| fields.iter().any(|(k, _)| k == "runner"))
        .collect();
    assert!(
        !warmed.is_empty(),
        "parsed no matrix cells out of cache-warm.yml — the parser has stopped \
         matching the file's shape, so this test is no longer checking anything"
    );

    let mut problems = Vec::new();
    for (name, warm_fields) in warmed {
        let Some(release_fields) = release.get(name) else {
            problems.push(format!(
                "cache-warm warms `{name}`, which release.yml does not build — \
                 warming a cell nothing restores is pure cost"
            ));
            continue;
        };
        for (key, warm_value) in warm_fields {
            let release_value = release_fields
                .iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v.as_str())
                .unwrap_or("");
            if normalize(release_value) != normalize(warm_value) {
                problems.push(format!(
                    "`{name}` differs on `{key}`: cache-warm has {warm_value:?}, \
                     release.yml has {release_value:?}"
                ));
            }
        }
        // The reverse direction matters just as much: a field present only on
        // the release cell (as `rustflags` was) still diverges the key.
        for (key, release_value) in release_fields {
            if !CACHE_KEY_FIELDS.contains(&key.as_str()) {
                continue;
            }
            let warmed_value = warm_fields.iter().find(|(k, _)| k == key);
            if warmed_value.is_none() && !normalize(release_value).is_empty() {
                problems.push(format!(
                    "`{name}` sets `{key}` = {release_value:?} in release.yml but \
                     not in cache-warm.yml — the warmed cache will not restore"
                ));
            }
        }
    }

    assert!(
        problems.is_empty(),
        "cache-warm.yml and release.yml disagree on {} cache-key input(s). Every \
         release built by an affected cell recompiles from scratch:\n  {}",
        problems.len(),
        problems.join("\n  ")
    );
}

/// Every `CUDA_COMPUTE_CAP: ... '<NN>' ...` value a workflow pins, in file order.
///
/// The workflows set it inside a GitHub expression rather than as a bare value
/// (`${{ (matrix.cuda_linux || matrix.cuda_windows) && '80' || '' }}`), so the
/// digits are pulled out of the quoted branch. An empty result is a hard
/// failure: a check that silently stops finding anything is worse than no check.
fn pinned_compute_caps(file: &str) -> Vec<String> {
    let path = repo_root().join(".github/workflows").join(file);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {file}: {e}"));
    let mut found = Vec::new();
    for line in text.lines() {
        let Some(rest) = line.trim().strip_prefix("CUDA_COMPUTE_CAP:") else {
            continue;
        };
        // Either `"80"` / `'80'` directly, or the first quoted run of digits
        // inside the expression. Both reduce to "first quoted number".
        let digits: String = rest
            .split(['\'', '"'])
            .find(|s| !s.is_empty() && s.chars().all(|c| c.is_ascii_digit()))
            .unwrap_or_default()
            .to_string();
        assert!(
            !digits.is_empty(),
            "{file}: found a CUDA_COMPUTE_CAP line with no quoted number in it \
             ({line:?}) — the shape changed, so this test has stopped checking"
        );
        found.push(digits);
    }
    assert!(
        !found.is_empty(),
        "{file}: no CUDA_COMPUTE_CAP pin found at all — either the key was \
         renamed or the build has stopped pinning it, and candle-kernels then \
         auto-detects the BUILDER's GPU (or panics with `ParseIntError` on a \
         runner that has none)"
    );
    found
}

/// The compute-capability floor is stated in five places that cannot disagree.
///
/// `MIN_COMPUTE_CAP` decides at RUNTIME whether to route a card to the CPU;
/// `CUDA_COMPUTE_CAP` decides at BUILD time which kernels exist. If the
/// constant is lower than the build, cards that cannot run a single forward are
/// sent to the GPU anyway and every request fails with
/// `CUDA_ERROR_NO_BINARY_FOR_GPU`. If it is higher, working cards are silently
/// demoted to the CPU and nobody finds out except by wondering why it is slow.
///
/// cache-warm.yml matters for a third reason: it shares one rust-cache key with
/// release.yml, so a divergent value there means the release restores a cache
/// built for a different architecture. `Dockerfile.cuda` is built only when a
/// release is published, so no other check compiles it: it stayed at 75 when the
/// floor rose to 80 (2026-08-07), and v0.3.249's CUDA image failed on an sm_80
/// intrinsic (`__reduce_add_sync`) the release binaries compiled fine.
#[test]
fn compute_cap_matches_release_workflow() {
    let expected = format!(
        "{}{}",
        swarmllm::daemon::gpu_support::MIN_COMPUTE_CAP.0,
        swarmllm::daemon::gpu_support::MIN_COMPUTE_CAP.1
    );

    let mut problems = Vec::new();
    for file in ["release.yml", "cache-warm.yml", "ci.yml"] {
        for pinned in pinned_compute_caps(file) {
            if pinned != expected {
                problems.push(format!(
                    "{file} builds kernels for compute capability {pinned}, but \
                     daemon::gpu_support::MIN_COMPUTE_CAP is {expected}"
                ));
            }
        }
    }
    let dockerfile = std::fs::read_to_string(repo_root().join("Dockerfile.cuda"))
        .unwrap_or_else(|e| panic!("read Dockerfile.cuda: {e}"));
    let docker_pins: Vec<&str> = dockerfile
        .lines()
        .filter_map(|line| line.trim().strip_prefix("ENV CUDA_COMPUTE_CAP="))
        .map(str::trim)
        .collect();
    assert!(
        !docker_pins.is_empty(),
        "Dockerfile.cuda: no `ENV CUDA_COMPUTE_CAP=` pin found — the shape changed, \
         so this test has stopped checking the image"
    );
    for pinned in docker_pins {
        if pinned != expected {
            problems.push(format!(
                "Dockerfile.cuda builds kernels for compute capability {pinned}, but \
                 daemon::gpu_support::MIN_COMPUTE_CAP is {expected}"
            ));
        }
    }
    assert!(
        problems.is_empty(),
        "the compute-capability floor disagrees across {} place(s):\n  {}\n\
         Both must move together — see src/daemon/gpu_support.rs.",
        problems.len(),
        problems.join("\n  ")
    );
}

/// The `SWARMLLM_CUDA_MACHINE_CODE_ALSO: …` lines of one workflow, trimmed, in file order.
fn machine_code_also_pins(text: &str) -> Vec<String> {
    text.lines()
        .map(str::trim)
        .filter(|line| line.starts_with("SWARMLLM_CUDA_MACHINE_CODE_ALSO:"))
        .map(str::to_string)
        .collect()
}

/// Machine code for newer cards (#326) is built the same way by every build that
/// makes or warms a release.
///
/// release.yml and cache-warm.yml share one cache: a release restoring flash-attention
/// objects built for another list recompiles them all cold (~1 h on CI). And the list
/// reaches three libraries through two vendored build scripts, which carry the same
/// `machine_code_also` — a script that stopped reading it would ship its library
/// without the RTX 50-series code, with nothing failing.
#[test]
fn extra_machine_code_is_built_the_same_way_everywhere() {
    let read = |path: &str| {
        std::fs::read_to_string(repo_root().join(path))
            .unwrap_or_else(|e| panic!("read {path}: {e}"))
    };
    let release = machine_code_also_pins(&read(".github/workflows/release.yml"));
    let warm = machine_code_also_pins(&read(".github/workflows/cache-warm.yml"));
    // The build step sets it, and the step after it checks the libraries against it.
    assert_eq!(release.len(), 2, "release.yml: expected the build and the check step to set SWARMLLM_CUDA_MACHINE_CODE_ALSO, found {release:?}");
    assert!(
        release.iter().all(|line| *line == release[0]),
        "release.yml: the build and its check name different machine code: {release:?}"
    );
    assert_eq!(
        release, warm,
        "release.yml and cache-warm.yml build different machine code — the release would restore a cache built for another list"
    );

    let kernels = read("vendor/candle/candle-kernels/build.rs");
    let flash = read("vendor/candle-flash-attn/build.rs");
    let body = |src: &str, file: &str| {
        fn_body(src, "fn machine_code_also()")
            .unwrap_or_else(|| panic!("{file}: no `fn machine_code_also()` — the list no longer reaches its libraries"))
            .replace("std::env::var", "env::var")
    };
    assert_eq!(
        body(&kernels, "candle-kernels/build.rs"),
        body(&flash, "candle-flash-attn/build.rs"),
        "the two vendored build scripts read SWARMLLM_CUDA_MACHINE_CODE_ALSO differently"
    );
    for workflow in ["release.yml", "cache-warm.yml"] {
        assert!(
            read(&format!(".github/workflows/{workflow}"))
                .contains("run: bash examples/check_card_machine_code.sh"),
            "{workflow}: the step that checks the libraries carry the extra machine code is gone"
        );
    }
    for (file, src, use_site) in [
        (
            "candle-kernels/build.rs",
            &kernels,
            "moe_builder = moe_builder.arg(&gencode)",
        ),
        (
            "candle-flash-attn/build.rs",
            &flash,
            "builder = builder.arg(&gencode)",
        ),
    ] {
        assert!(
            src.contains(use_site),
            "{file}: `{use_site}` is gone — a library is built without the extra machine code"
        );
    }
    // MMQ must stay on the floor alone: its host side reads the compiled generations, and a
    // 12.1 card would run the floor's PTX under a Blackwell configuration (build.rs says why).
    assert!(
        !kernels.contains("mmq_builder = mmq_builder.arg(&gencode)") && !kernels.contains("mmq_builder = mmq_builder.arg(gencode)"),
        "candle-kernels/build.rs hands MMQ the extra machine code — unsafe until its host check is patched (#326)"
    );
    // ...but 8.6's beside a lower floor, never 12.x's: sm_80's tile kernels spill, and RTX 30/40
    // cards ran them (#147, 2026-11-29). `check_card_machine_code.sh` checks the built library.
    let pin = "const MMQ_ALSO_FOR_CONSUMER_AMPERE: usize = ";
    let cap: usize = kernels
        .split(pin)
        .nth(1)
        .and_then(|rest| rest.split(';').next())
        .and_then(|n| n.trim().parse().ok())
        .unwrap_or_else(|| {
            panic!("candle-kernels/build.rs: no `{pin}…;` — MMQ lost its 8.6 machine code (#147)")
        });
    assert!(
        (86..100).contains(&cap),
        "MMQ_ALSO_FOR_CONSUMER_AMPERE = {cap}: 8.6-8.9 only (12.x is unsafe for MMQ, #326)"
    );
    let gate = "if compute_cap < MMQ_ALSO_FOR_CONSUMER_AMPERE {";
    let handed = kernels.find(gate).and_then(|at| {
        let open = at + gate.len() - 1;
        let close = closing_brace(kernels.as_bytes(), open)?;
        Some(kernels[open..close].contains("mmq_builder = mmq_builder.arg("))
    });
    assert_eq!(
        handed,
        Some(true),
        "candle-kernels/build.rs no longer hands MMQ the 8.6 machine code under `{gate}` (#147)"
    );
}

#[test]
fn the_machine_code_guard_sees_a_disagreement() {
    let release = "    env:\n          SWARMLLM_CUDA_MACHINE_CODE_ALSO: ${{ matrix.cuda_linux && '120' || '' }}\n";
    let warm =
        "          SWARMLLM_CUDA_MACHINE_CODE_ALSO: ${{ matrix.cuda_linux && '90,120' || '' }}\n";
    assert_eq!(machine_code_also_pins(release).len(), 1);
    assert_ne!(
        machine_code_also_pins(release),
        machine_code_also_pins(warm)
    );
    assert!(machine_code_also_pins("CUDA_COMPUTE_CAP: '80'\n").is_empty());
}

/// FlashAttention is the whole reason the floor is 8.0, so the two must not
/// drift apart in either direction.
///
/// Dropping `flash-attn` from `cuda` while leaving the floor at 80 would keep
/// pre-Ampere cards excluded for nothing — the exact trade this change accepted
/// only because it bought something. Adding it back to a build below 8.0 does
/// not compile: every `candle-flash-attn` kernel source is `_sm80`.
#[test]
fn flash_attn_and_the_compute_cap_floor_agree() {
    let manifest =
        std::fs::read_to_string(repo_root().join("Cargo.toml")).expect("read Cargo.toml");
    let cuda_line = manifest
        .lines()
        .find(|l| l.trim_start().starts_with("cuda = ["))
        .expect("no `cuda = [...]` feature in Cargo.toml — was it renamed?");

    let floor_is_ampere = swarmllm::daemon::gpu_support::MIN_COMPUTE_CAP >= (8, 0);
    let has_flash = cuda_line.contains("flash-attn");

    assert_eq!(
        has_flash,
        floor_is_ampere,
        "the `cuda` feature {} flash-attn but MIN_COMPUTE_CAP is {:?}.\n\
         flash-attn REQUIRES 8.0 (its kernels are all `_sm80`), and a floor of \
         8.0 is only worth paying for BECAUSE of flash-attn. Change both or \
         neither.\n  cuda = {cuda_line}",
        if has_flash { "includes" } else { "omits" },
        swarmllm::daemon::gpu_support::MIN_COMPUTE_CAP,
    );
}

/// C/CUDA/Rust source with `//` and `/* */` comments removed, so a guard over
/// code cannot be satisfied — or tripped — by prose QUOTING the code, which the
/// flash-attn patch's own comment does.
fn strip_c_comments(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    while !rest.is_empty() {
        if let Some(after) = rest.strip_prefix("//") {
            rest = after.find('\n').map_or("", |i| &after[i..]);
        } else if let Some(after) = rest.strip_prefix("/*") {
            rest = after.find("*/").map_or("", |i| &after[i + 2..]);
        } else {
            let c = rest.chars().next().expect("non-empty");
            out.push(c);
            rest = &rest[c.len_utf8()..];
        }
    }
    out
}

fn without_whitespace(src: &str) -> String {
    src.chars().filter(|c| !c.is_whitespace()).collect()
}

/// What stops a vendored attention kernel launching on a stream of its own
/// choosing. Returns one line per violation; empty means the patch holds.
///
/// `api_cu`/`ffi_rs`/`lib_rs` are candle-flash-attn's `flash_api.cu`,
/// `src/ffi.rs` and `src/lib.rs`; `paged` is `Some(kernels)` only when
/// `candle-paged-attention` is actually a dependency.
fn attention_stream_violations(
    api_cu: &str,
    ffi_rs: &str,
    lib_rs: &str,
    paged: Option<&[(String, String)]>,
) -> Vec<String> {
    let mut v = Vec::new();
    let api = without_whitespace(&strip_c_comments(api_cu));
    if api.contains("cudaStream_tstream=0;") {
        v.push("flash_api.cu hardcodes `cudaStream_t stream = 0`".to_string());
    }
    if !api.contains("reinterpret_cast<cudaStream_t>(stream_ptr)") {
        v.push("flash_api.cu does not launch on the caller's `stream_ptr`".to_string());
    }
    if !without_whitespace(&strip_c_comments(ffi_rs)).contains("stream_ptr:*mutc_void") {
        v.push("ffi.rs's `run_mha` no longer takes `stream_ptr: *mut c_void`".to_string());
    }
    let lib = without_whitespace(&strip_c_comments(lib_rs));
    let calls = lib.matches("ffi::run_mha(").count();
    let passing = lib
        .matches("stream.cu_stream()as*mutcore::ffi::c_void")
        .count();
    if calls == 0 {
        v.push("lib.rs has no `ffi::run_mha(` call — renamed? update this guard".to_string());
    } else if passing < calls {
        v.push(format!(
            "lib.rs calls `ffi::run_mha` {calls} time(s) but passes the device's \
             stream in only {passing}"
        ));
    }
    for (name, cu) in paged.unwrap_or_default() {
        if without_whitespace(&strip_c_comments(cu)).contains("cudaStream_tstream=0;") {
            v.push(format!(
                "candle-paged-attention is now a dependency and {name} still hardcodes stream 0"
            ));
        }
    }
    v
}

/// The vendored flash-attention kernel launches on the DEVICE's stream.
///
/// Upstream candle-flash-attn 0.10.x hardcoded `cudaStream_t stream = 0`.
/// That is harmless while candle runs on the legacy NULL stream and a data
/// race the moment a device owns a stream: cudarc's `new_stream()` is
/// `CU_STREAM_NON_BLOCKING`, which does not synchronise with stream 0, so the
/// kernel read Q/K/V before they were written. v0.3.199-alpha shipped exactly
/// that — every model emitted garbage on GPU (gotcha #683) — and upstream hit
/// the same race (huggingface/candle PR #3596, fixed in 0.11.0 by #3655).
///
/// The runtime test, `flash_launches_on_the_devices_own_stream`, needs a CUDA
/// build AND a card, so no CI job can run it. This one reads the source, so a
/// re-vendor that drops the patch goes red on every push.
///
/// `candle-paged-attention` hardcodes stream 0 in three places too, and is
/// deliberately exempt while nothing depends on it (`docs/ARCHITECTURE.md`,
/// #257) — the moment something does, its kernels are checked as well.
#[test]
fn the_vendored_attention_kernels_launch_on_the_devices_stream() {
    let root = repo_root();
    let read =
        |p: &str| std::fs::read_to_string(root.join(p)).unwrap_or_else(|e| panic!("read {p}: {e}"));
    let manifest = read("Cargo.toml");
    let paged_is_a_dependency = manifest
        .lines()
        .any(|l| l.trim_start().starts_with("candle-paged-attention") && l.contains('='));
    let paged: Vec<(String, String)> = if paged_is_a_dependency {
        let dir = root.join("vendor/candle-paged-attention/kernels");
        std::fs::read_dir(&dir)
            .unwrap_or_else(|e| panic!("read {}: {e}", dir.display()))
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "cu"))
            .map(|p| {
                let body = std::fs::read_to_string(&p).expect("read .cu");
                (p.file_name().unwrap().to_string_lossy().into_owned(), body)
            })
            .collect()
    } else {
        Vec::new()
    };

    let violations = attention_stream_violations(
        &read("vendor/candle-flash-attn/kernels/flash_api.cu"),
        &read("vendor/candle-flash-attn/src/ffi.rs"),
        &read("vendor/candle-flash-attn/src/lib.rs"),
        paged_is_a_dependency.then_some(paged.as_slice()),
    );
    assert!(
        violations.is_empty(),
        "a vendored attention kernel no longer launches on the device's own \
         stream:\n  {}\nOn a device with its own stream that is a data race and \
         a GARBAGE reply, not an error (v0.3.199-alpha, gotcha #683). Keep the \
         SwarmLLM patch in vendor/candle-flash-attn.",
        violations.join("\n  ")
    );
}

/// The guard above catches the pre-fix source, in each of the forms it could
/// come back in — planted, because a scan that finds nothing is otherwise
/// indistinguishable from one that cannot find anything (gotcha #413).
#[test]
fn the_attention_stream_guard_catches_the_pre_fix_source() {
    let fixed_cu = "void run_mha(float softcap, void *stream_ptr) {\n\
                    // upstream: cudaStream_t stream = 0; // Use the default stream.\n\
                    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);\n}";
    let fixed_ffi = "fn run_mha(softcap: f32,\n    stream_ptr: *mut c_void,\n);";
    let fixed_lib = "ffi::run_mha(q_ptr,\n    /* stream_ptr */ stream.cu_stream() as *mut core::ffi::c_void,\n)";
    assert!(
        attention_stream_violations(fixed_cu, fixed_ffi, fixed_lib, None).is_empty(),
        "the fixed shape — including a comment QUOTING the old line — must pass"
    );

    let old_cu =
        "void run_mha(float softcap) {\n    cudaStream_t stream = 0; // Use the default stream.\n}";
    assert!(!attention_stream_violations(old_cu, fixed_ffi, fixed_lib, None).is_empty());

    let null_lib = "ffi::run_mha(q_ptr,\n    /* stream_ptr */ std::ptr::null_mut(),\n)";
    assert!(!attention_stream_violations(fixed_cu, fixed_ffi, null_lib, None).is_empty());

    let two_calls_one_fixed = format!("{fixed_lib}\n{null_lib}");
    assert!(
        !attention_stream_violations(fixed_cu, fixed_ffi, &two_calls_one_fixed, None).is_empty(),
        "the varlen call site is the one most easily missed"
    );

    let paged = vec![("attention_kernels.cu".to_string(), old_cu.to_string())];
    assert!(
        !attention_stream_violations(fixed_cu, fixed_ffi, fixed_lib, Some(&paged)).is_empty(),
        "once paged-attention is wired in, its stream-0 kernels are a violation"
    );
}

/// What is wrong with a `moe_wmma_gguf.cu`'s k loop, if anything: after the
/// last `mma_sync` of a k step, before the loop closes, there must be a live
/// (uncommented) `__syncthreads()` — or the next step refills the input tile
/// under a warp still reading it.
fn moe_prompt_kernel_barrier_violation(src: &str) -> Option<String> {
    let Some(end) = src.find("} // end k_base loop") else {
        return Some("no `} // end k_base loop` — the kernel's shape changed, re-read it".into());
    };
    let Some(last_mma) = src[..end].rfind("mma_sync(") else {
        return Some("no `mma_sync(` inside the k loop — the kernel's shape changed".into());
    };
    let live_barrier = src[last_mma..end]
        .lines()
        .map(|l| l.split("//").next().unwrap_or(""))
        .any(|code| code.contains("__syncthreads()"));
    (!live_barrier).then(|| {
        "no `__syncthreads()` between the k step's last `mma_sync` and the end of the k loop"
            .to_string()
    })
}

/// candle-kernels' GGUF mixture-of-experts prompt kernel loaded the next k
/// step's input tile into shared memory with no barrier after the tensor-core
/// products of the step before, so a fast warp overwrote the tile a slower one
/// was still reading. A MoE model's reply on a card differed run to run
/// (Qwen3-30B-A3B, three runs, three replies, 2026-10-11, FUTURE_WORK #138).
/// Upstream added this barrier to the non-GGUF copy (`moe_wmma.cu`, "Fix shared
/// memory mismatch on V100") but not to this one. A CUDA run is needed to SEE
/// the race and no CI job has a card, so the source is what is checked: a
/// re-vendor that drops the patch goes red on every push.
#[test]
fn the_vendored_moe_prompt_kernel_keeps_its_barrier() {
    let path = "vendor/candle/candle-kernels/src/moe/moe_wmma_gguf.cu";
    let src = std::fs::read_to_string(repo_root().join(path))
        .unwrap_or_else(|e| panic!("read {path}: {e}"));
    if let Some(why) = moe_prompt_kernel_barrier_violation(&src) {
        panic!(
            "{path}: {why}. Without it a MoE model's prompt on a card is a data race \
             and its reply changes run to run. Keep the SwarmLLM patch."
        );
    }
}

/// The barrier guard catches the pre-fix loop, and a barrier that is only a
/// comment (gotcha #413: a scan that finds nothing must be shown it CAN).
#[test]
fn the_moe_prompt_kernel_guard_catches_the_pre_fix_loop() {
    let fixed = "for (int k_base = 0; k_base < size_k; k_base += qk) {\n\
                 for (int k_tile = 0; k_tile < qk; k_tile += WMMA_K) {\n\
                     mma_sync(c_frag, a_frag, b_frag, c_frag);\n\
                 }\n\
                 __syncthreads();\n\
                 } // end k_base loop";
    assert_eq!(moe_prompt_kernel_barrier_violation(fixed), None);
    let upstream = "for (int k_base = 0; k_base < size_k; k_base += qk) {\n\
                    __syncthreads();\n\
                    for (int k_tile = 0; k_tile < qk; k_tile += WMMA_K) {\n\
                        mma_sync(c_frag, a_frag, b_frag, c_frag);\n\
                    }\n\
                    } // end k_base loop";
    assert!(
        moe_prompt_kernel_barrier_violation(upstream).is_some(),
        "a barrier BEFORE the products protects nothing the next step's load overwrites"
    );
    let commented = fixed.replace("__syncthreads();", "// __syncthreads();");
    assert!(moe_prompt_kernel_barrier_violation(&commented).is_some());
    assert!(moe_prompt_kernel_barrier_violation("no loop here").is_some());
}

/// Where a file of the vendored llama.cpp MMQ (`candle-kernels/src/ggml_mmq/`)
/// puts llama.cpp code outside `namespace swarm_ggml`, or where `swarm_mmq.cuh`
/// stops renaming `ggml_abort` before the namespace opens.
fn mmq_namespace_violation(name: &str, src: &str) -> Option<String> {
    let code: Vec<&str> = src
        .lines()
        .map(|l| l.split("//").next().unwrap_or("").trim())
        .collect();
    let opened = code
        .iter()
        .position(|l| l.starts_with("namespace swarm_ggml {"));
    for (i, l) in code.iter().enumerate() {
        let llama_cpp_code = (l.starts_with("#include \"") && !l.contains("\"swarm_mmq.cuh\""))
            || l.starts_with("SWARM_MMQ_DECL(")
            || l.starts_with("extern SWARM_MMQ_DECL(");
        if llama_cpp_code && opened.is_none_or(|o| i < o) {
            return Some(format!(
                "line {}: `{l}` is outside `namespace swarm_ggml`",
                i + 1
            ));
        }
    }
    if name == "swarm_mmq.cuh" {
        let renamed = code
            .iter()
            .position(|l| *l == "#define ggml_abort swarm_ggml_abort");
        if renamed.is_none_or(|r| opened.is_none_or(|o| r > o)) {
            return Some(
                "`ggml_abort` is not renamed before the namespace opens — C linkage \
                 ignores namespaces"
                    .into(),
            );
        }
    }
    None
}

/// A `cuda` build links llama.cpp's ggml-cuda TWICE: llama-cpp-sys-2's (the
/// `llama` feature) and the MMQ copy candle-kernels carries (#325), from
/// different llama.cpp commits. Outside a namespace of its own the copy's
/// quantizers and `ggml_abort` collide as strong symbols (the 2026-10-21 link
/// failure) and its kernel templates as WEAK ones, which the linker merges
/// without a word — one copy's launch could then run the other's device code.
/// No CI job links a card build, so the source is what is checked.
#[test]
fn the_vendored_mmq_keeps_its_own_namespace() {
    let dir = repo_root().join("vendor/candle/candle-kernels/src/ggml_mmq");
    let mut files = 0;
    for entry in std::fs::read_dir(&dir).unwrap_or_else(|e| panic!("read {dir:?}: {e}")) {
        let path = entry.expect("dir entry").path();
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        if !(name.ends_with(".cu") || name.ends_with(".cuh")) {
            continue;
        }
        files += 1;
        let src = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {name}: {e}"));
        if let Some(why) = mmq_namespace_violation(&name, &src) {
            panic!(
                "ggml_mmq/{name}: {why}. Two llama.cpp copies share this binary; \
                 keep this one in `swarm_ggml`."
            );
        }
    }
    // swarm_mmq.cuh, mmq_entry.cu and one file per type.
    assert!(files >= 12, "found {files} MMQ sources in {dir:?}");
}

/// The namespace guard sees a header outside it, an instantiation outside it
/// and a missing rename (gotcha #413).
#[test]
fn the_mmq_namespace_guard_catches_code_outside_it() {
    let header = "#pragma once\n#define ggml_abort swarm_ggml_abort\n\
                  namespace swarm_ggml {\n#include \"ggml-cuda/mmq.cuh\"\n}\n";
    assert_eq!(mmq_namespace_violation("swarm_mmq.cuh", header), None);
    let before = "#pragma once\n#include \"ggml-cuda/mmq.cuh\"\n\
                  #define ggml_abort swarm_ggml_abort\nnamespace swarm_ggml {\n}\n";
    assert!(mmq_namespace_violation("swarm_mmq.cuh", before).is_some());
    let unrenamed = header.replace("#define ggml_abort swarm_ggml_abort\n", "");
    assert!(mmq_namespace_violation("swarm_mmq.cuh", &unrenamed).is_some());
    let commented = header.replace("#define ggml_abort", "// #define ggml_abort");
    assert!(mmq_namespace_violation("swarm_mmq.cuh", &commented).is_some());
    let typed = "#include \"swarm_mmq.cuh\"\n\nnamespace swarm_ggml {\n\
                 SWARM_MMQ_DECL(GGML_TYPE_Q4_K);\n}\n";
    assert_eq!(mmq_namespace_violation("mmq_type_q4_k.cu", typed), None);
    let bare = "#include \"swarm_mmq.cuh\"\n\nSWARM_MMQ_DECL(GGML_TYPE_Q4_K);\n";
    assert!(mmq_namespace_violation("mmq_type_q4_k.cu", bare).is_some());
}

/// Where a build script builds a CUDA kernel LIBRARY (cudaforge `build_lib`)
/// with a builder never given the floor's PTX (`.arg(&ptx_beside)`), or
/// where `ptx_beside` is not `code=compute_…` PTX. Per library, not per file:
/// candle-kernels builds two.
fn kernel_library_without_ptx(src: &str) -> Option<String> {
    let stmts = statements(src);
    let defined = stmts
        .iter()
        .any(|(_, s)| s.starts_with("let ptx_beside = "))
        && join_statement(src).contains("code=compute_{compute_cap}");
    let mut libraries = 0;
    for (line, s) in &stmts {
        let Some(at) = s.find(".build_lib(") else {
            continue;
        };
        libraries += 1;
        let receiver: String = s[..at]
            .chars()
            .rev()
            .take_while(|c| c.is_alphanumeric() || *c == '_')
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        let given = stmts.iter().any(|(_, t)| {
            t.contains(".arg(&ptx_beside)")
                && [
                    format!("{receiver} = "),
                    format!("let mut {receiver} = "),
                    format!("let {receiver} = "),
                ]
                .iter()
                .any(|p| t.starts_with(p.as_str()))
        });
        if !defined || !given {
            return Some(format!(
                "line {line}: `{receiver}` builds a kernel library without the floor's PTX"
            ));
        }
    }
    (libraries == 0).then(|| "no `build_lib` call found".to_string())
}

/// cudaforge's `build_lib` compiles machine code for ONE major version
/// (`code=sm_80`), and a release is built at 80: a Hopper or Blackwell card
/// had no image of a vendored kernel library, and its launches failed without
/// a word — the MoE kernels and flash attention check nothing (gotcha #928).
/// Every library carries the floor's PTX, which a newer card compiles on
/// first use. Any vendored build script that builds a library is checked, so
/// a new one is covered.
#[test]
fn every_vendored_kernel_library_carries_ptx() {
    let root = repo_root();
    let mut checked = Vec::new();
    for parent in ["vendor", "vendor/candle"] {
        let dir = root.join(parent);
        for entry in std::fs::read_dir(&dir).unwrap_or_else(|e| panic!("read {dir:?}: {e}")) {
            let script = entry.expect("dir entry").path().join("build.rs");
            let Ok(src) = std::fs::read_to_string(&script) else {
                continue;
            };
            if !src.contains(".build_lib(") {
                continue;
            }
            if let Some(why) = kernel_library_without_ptx(&src) {
                panic!(
                    "{}: {why}. Give the builder `.arg(&ptx_beside)` (see \
                     vendor/candle/candle-kernels/build.rs), or a Hopper/Blackwell card \
                     gets no image of it.",
                    script.strip_prefix(&root).unwrap_or(&script).display()
                );
            }
            checked.push(script);
        }
    }
    // candle-kernels (MoE + MMQ) and candle-flash-attn.
    assert!(
        checked.len() >= 2,
        "found {} build scripts building a kernel library: {checked:?}",
        checked.len()
    );
}

/// The PTX guard sees a library built without it, ONE of two libraries built
/// without it, a commented-out argument and machine code posing as PTX
/// (gotcha #413).
#[test]
fn the_kernel_library_ptx_guard_catches_a_library_without_it() {
    let def = "    let ptx_beside = format!(\"-gencode=arch=compute_{compute_cap},code=compute_{compute_cap}\");\n";
    let good = format!(
        "fn main() {{\n{def}    let mut moe_builder = KernelBuilder::default()\n        \
         .arg(\"-O3\");\n    moe_builder = moe_builder.arg(&ptx_beside);\n    \
         moe_builder.build_lib(out_dir.join(\"libmoe.a\"))?;\n    \
         let mut mmq_builder = KernelBuilder::default()\n        .arg(\"-O3\")\n        \
         .arg(&ptx_beside);\n    mmq_builder.build_lib(out_dir.join(\"libggml_mmq.a\"))?;\n}}\n"
    );
    assert_eq!(kernel_library_without_ptx(&good), None);
    let one_bare = good.replace(
        "        .arg(\"-O3\")\n        .arg(&ptx_beside);",
        "        .arg(\"-O3\");",
    );
    assert_ne!(one_bare, good);
    assert!(kernel_library_without_ptx(&one_bare).is_some());
    let commented = good.replace(
        "    moe_builder = moe_builder.arg(&ptx_beside);",
        "    // moe_builder = moe_builder.arg(&ptx_beside);",
    );
    assert_ne!(commented, good);
    assert!(kernel_library_without_ptx(&commented).is_some());
    let sass = good.replace("code=compute_{compute_cap}", "code=sm_{compute_cap}");
    assert!(kernel_library_without_ptx(&sass).is_some());
    let undefined = good.replace(def, "");
    assert!(kernel_library_without_ptx(&undefined).is_some());
    assert!(kernel_library_without_ptx("fn main() {}").is_some());
}

/// The numbers `pattern` (`"case "`, `"gguf_type == "`) is followed by in the
/// live code of `region` — `//` comments dropped.
fn kernel_ids_after(region: &str, pattern: &str) -> std::collections::BTreeSet<i32> {
    region
        .lines()
        .map(|l| l.split("//").next().unwrap_or(""))
        .flat_map(|code| {
            code.match_indices(pattern)
                .map(|(at, _)| &code[at + pattern.len()..])
        })
        .filter_map(|rest| {
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            digits.parse().ok()
        })
        .collect()
}

/// Each id `kernel_type` (`src/inference/layers/moe_card.rs`) hands the card's
/// grouped MoE kernels that some part of them does not launch, as
/// `"<part>: <id>"`. The prompt kernel needs three: a dequantize case, a launch
/// branch, and a block size (Q6_K's, 5, is the size it starts from).
fn card_moe_ids_unlaunched(rust: &str, one_row_cu: &str, prompt_cu: &str) -> Vec<String> {
    let region =
        |src: &str, start: &str| -> String { fn_body(src, start).unwrap_or_default().to_string() };
    let handed: Vec<i32> = region(rust, "pub(crate) fn kernel_type(")
        .split("=> Some(")
        .skip(1)
        .filter_map(|rest| rest.split(')').next()?.trim().parse().ok())
        .collect();
    let macro_text = prompt_cu
        .find("#define LAUNCH_MOE_GGUF_PREFILL(DTYPE)")
        .map(|at| {
            let rest = &prompt_cu[at..];
            rest[..rest.find("\n\n").unwrap_or(rest.len())].to_string()
        })
        .unwrap_or_default();
    let mut sized = kernel_ids_after(
        &region(prompt_cu, "extern \"C\" void moe_gemm_gguf_prefill("),
        "gguf_type == ",
    );
    sized.insert(5);
    let parts = [
        (
            "one-row kernel `case`",
            kernel_ids_after(
                // The launcher with the switch; `moe_gemm_gguf` itself is a thin
                // wrapper keeping candle-nn's signature (#366 (5)).
                &region(one_row_cu, "extern \"C\" void moe_gemm_gguf_where("),
                "case ",
            ),
        ),
        (
            "prompt kernel dequantize `case`",
            kernel_ids_after(
                &region(
                    prompt_cu,
                    "__forceinline__ __device__ void dequantize_block_warp(",
                ),
                "case ",
            ),
        ),
        (
            "prompt kernel launch branch",
            kernel_ids_after(&macro_text, "gguf_type == "),
        ),
        ("prompt kernel block size", sized),
    ];
    // The fused gate/up/SiLU and down+sum launchers take every type the
    // one-row kernel does (`moe_card::gate_and_up`, `down_and_sum` hand them
    // the same ids); checked where the file has them, so the self-test's
    // planted sources need not.
    let fused = fn_body(one_row_cu, "extern \"C\" void moe_gemm_gguf_silu_where(")
        .map(|body| ("fused gate/up/SiLU `case`", kernel_ids_after(body, "case ")));
    let summed = fn_body(one_row_cu, "extern \"C\" void moe_gemm_gguf_sum_where(")
        .map(|body| ("fused down+sum `case`", kernel_ids_after(body, "case ")));
    let parts: Vec<_> = parts.into_iter().chain(fused).chain(summed).collect();
    let mut missing = Vec::new();
    if handed.is_empty() {
        missing.push("kernel_type maps no type — its shape changed, re-read it".to_string());
    }
    for id in &handed {
        for (part, ids) in &parts {
            if !ids.contains(id) {
                missing.push(format!("{part}: {id}"));
            }
        }
    }
    missing
}

/// A type id the card's grouped mixture-of-experts kernels do not know falls
/// to their `default: break` — no launch, no error — and the layer answers
/// with whatever memory its output was given (it is not zeroed). Every id
/// `moe_card::kernel_type` hands them must be launched by the one-row kernel
/// and by the prompt kernel's three parts; the 32-block types are a SwarmLLM
/// patch (FUTURE_WORK #292), so a re-vendor that drops it goes red here.
#[test]
fn every_type_the_card_moe_kernels_are_handed_is_launched() {
    let read = |path: &str| {
        std::fs::read_to_string(repo_root().join(path))
            .unwrap_or_else(|e| panic!("read {path}: {e}"))
    };
    let missing = card_moe_ids_unlaunched(
        &read("src/inference/layers/moe_card.rs"),
        &read("vendor/candle/candle-kernels/src/moe/moe_gguf.cu"),
        &read("vendor/candle/candle-kernels/src/moe/moe_wmma_gguf.cu"),
    );
    assert!(
        missing.is_empty(),
        "types `kernel_type` hands the card's MoE kernels that they never launch \
         (the output would be uninitialised memory): {missing:?}"
    );
}

/// The launch guard sees a dropped case, a commented-out one, and a block size
/// the prompt kernel lost (gotcha #413).
#[test]
fn the_card_moe_launch_guard_catches_a_dropped_type() {
    let rust = "pub(crate) fn kernel_type(d: G) -> Option<i32> {\n    match d {\n        \
                G::Q8_0 => Some(0),\n        G::Q4_0 => Some(15),\n        _ => None,\n    }\n}\n";
    let one_row =
        "extern \"C\" void moe_gemm_gguf_where(int quant_type) {\n    switch (quant_type) {\n        \
                   case 0: { L(); break; }\n        case 15: { L(); break; }\n    }\n}\n";
    let prompt = "__forceinline__ __device__ void dequantize_block_warp(int t) {\n    switch (t) {\n        \
                  case 0: { D(); break; }\n        case 15: { D(); break; }\n    }\n}\n\
                  #define LAUNCH_MOE_GGUF_PREFILL(DTYPE) \\\n    if (gguf_type == 0) {\\\n    \
                  } else if (gguf_type == 15) {\\\n    }\n\n\
                  extern \"C\" void moe_gemm_gguf_prefill(int gguf_type) {\n    \
                  if (gguf_type == 0) { s = 34; } else if (gguf_type == 15) { s = 18; }\n}\n";
    assert_eq!(
        card_moe_ids_unlaunched(rust, one_row, prompt),
        Vec::<String>::new()
    );
    let dropped = one_row.replace("case 15: { L(); break; }", "");
    assert_eq!(
        card_moe_ids_unlaunched(rust, &dropped, prompt),
        vec!["one-row kernel `case`: 15".to_string()]
    );
    let commented = prompt.replace("case 15:", "// case 15:");
    assert_eq!(
        card_moe_ids_unlaunched(rust, one_row, &commented),
        vec!["prompt kernel dequantize `case`: 15".to_string()]
    );
    let no_size = prompt.replace("else if (gguf_type == 15) { s = 18; }", "");
    assert_eq!(
        card_moe_ids_unlaunched(rust, one_row, &no_size),
        vec!["prompt kernel block size: 15".to_string()]
    );
    assert!(!card_moe_ids_unlaunched("no map", one_row, prompt).is_empty());
}

/// Each `Flash_fwd_kernel_traits<Headdim, kBlockM, kBlockN, kNWarps` in `src`
/// whose block is shorter than its warps compute (16 query rows a warp), as
/// `(line, kBlockM, kNWarps)`.
fn flash_blocks_shorter_than_their_warps(src: &str) -> Vec<(usize, u32, u32)> {
    let mut short = Vec::new();
    for (i, line) in src.lines().enumerate() {
        let Some(at) = line.find("Flash_fwd_kernel_traits<Headdim,") else {
            continue;
        };
        let args: Vec<u32> = line[at..]
            .split(['<', '>'])
            .nth(1)
            .unwrap_or("")
            .split(',')
            .skip(1)
            .take(3)
            .filter_map(|a| a.trim().parse().ok())
            .collect();
        if let [block_m, _, warps] = args[..] {
            if block_m % (16 * warps) != 0 {
                short.push((i + 1, block_m, warps));
            }
        }
    }
    short
}

/// The vendored flash kernel's hdim-512 block on an sm86 card was 32 query
/// rows on 4 warps — 64 rows of work — and attended WRONGLY at every shape:
/// Gemma 4's global layers on a card, all-NaN logits past ~1.5K tokens
/// (FUTURE_WORK #115 (3), measured by `examples/flash_reference_check.rs`).
/// `kernel_traits.h` now refuses such a block at compile time, but only the
/// cache-warm and release workflows compile the kernels, so the source is
/// checked on every push too.
#[test]
fn every_vendored_flash_block_is_a_whole_number_of_warps_tall() {
    let read = |path: &str| {
        std::fs::read_to_string(repo_root().join(path))
            .unwrap_or_else(|e| panic!("read {path}: {e}"))
    };
    let launch = "vendor/candle-flash-attn/kernels/flash_fwd_launch_template.h";
    let src = read(launch);
    assert!(
        src.matches("Flash_fwd_kernel_traits<Headdim,").count() > 40,
        "{launch}: the scan no longer sees the kernel configurations"
    );
    let short = flash_blocks_shorter_than_their_warps(&src);
    assert!(
        short.is_empty(),
        "{launch}: (line, kBlockM, kNWarps) {short:?} — each warp computes 16 query rows, \
         so these blocks attend wrongly. Use a taller block or fewer warps."
    );
    let traits = "vendor/candle-flash-attn/kernels/kernel_traits.h";
    assert!(
        read(traits).contains("static_assert(kBlockM % (16 * kNWarps) == 0"),
        "{traits}: keep the SwarmLLM static_assert that refuses a block shorter than its warps"
    );
}

/// cudaforge rebuilds a kernel object when its `.cu` file, the nvcc arguments
/// or a WATCHED path changes. Neither vendored kernel build watched a header,
/// so the hdim-512 fix — two header edits — printed "All library kernels
/// up-to-date" and linked the broken objects again (gotcha #868). Every warm
/// kernel cache, CI's included, would have kept them.
#[test]
fn the_vendored_kernel_builds_rebuild_when_a_header_changes() {
    for path in [
        "vendor/candle-flash-attn/build.rs",
        "vendor/candle/candle-kernels/build.rs",
    ] {
        let src = std::fs::read_to_string(repo_root().join(path))
            .unwrap_or_else(|e| panic!("read {path}: {e}"));
        let builders = src.matches("KernelBuilder::").count();
        let watched = src.matches(".watch(&").count();
        assert!(
            builders > 0 && watched >= builders,
            "{path}: {builders} kernel builder(s), {watched} `.watch(&headers)` — a builder that \
             watches no header never recompiles for a header patch. Keep the SwarmLLM patch."
        );
    }
}

/// The scan sees the shipped defect (gotcha #413).
#[test]
fn the_flash_block_guard_catches_the_old_hdim512_block() {
    let old = "run_flash_fwd<Flash_fwd_kernel_traits<Headdim, 32, 32, 4, false, false, T>, \
               Is_dropout, Is_causal>(params, stream);";
    assert_eq!(flash_blocks_shorter_than_their_warps(old), vec![(1, 32, 4)]);
    let fixed = old.replace("32, 32, 4", "32, 32, 2");
    assert!(flash_blocks_shorter_than_their_warps(&fixed).is_empty());
}

/// Every `[[example]]` in the root manifest must declare an explicit `path`.
///
/// Without one, cargo resolves the example by scanning `examples/` and **fails
/// to parse the manifest entirely** when that directory is absent. The
/// Dockerfile's build context is exactly that case: it copies `src/`,
/// `crates/`, `frontend/` and `config/`, and nothing else. So an example
/// declared without a path breaks the container image while `cargo build`,
/// `cargo clippy --all-targets`, the whole test suite and every CI job stay
/// green — the Docker workflow only runs on a tag, so it surfaces at release.
///
/// That happened on 2026-08-08 and cost v0.3.83-alpha its container images.
/// Declaring the path defers the existence check to the point of building that
/// target, which the image build never does.
#[test]
fn every_declared_example_has_an_explicit_path() {
    let manifest = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"))
        .expect("read root Cargo.toml");

    let mut offenders = Vec::new();
    let mut in_example = false;
    let mut name = String::new();
    let mut saw_path = false;
    // Section-scanned rather than TOML-parsed so the test needs no new
    // dependency; `[[example]]` blocks are flat and end at the next header.
    for line in manifest.lines().map(str::trim) {
        if line.starts_with('[') {
            if in_example && !saw_path {
                offenders.push(name.clone());
            }
            in_example = line == "[[example]]";
            name.clear();
            saw_path = false;
            continue;
        }
        if !in_example {
            continue;
        }
        if let Some(v) = line.strip_prefix("name") {
            name = v
                .trim_start_matches([' ', '='])
                .trim()
                .trim_matches('"')
                .to_string();
        } else if line.starts_with("path") {
            saw_path = true;
        }
    }
    if in_example && !saw_path {
        offenders.push(name);
    }

    assert!(
        offenders.is_empty(),
        "these [[example]] entries have no explicit `path`, which breaks the Docker image \
         build (its context has no examples/ directory) while every other check passes: {offenders:?}"
    );
}

/// The scriptlet keys `cargo-generate-rpm` reads (0.21.1, `src/config/mod.rs`).
const RPM_SCRIPTLET_KEYS: [&str; 8] = [
    "pre_install_script",
    "pre_uninstall_script",
    "pre_trans_script",
    "pre_untrans_script",
    "post_install_script",
    "post_uninstall_script",
    "post_trans_script",
    "post_untrans_script",
];

/// What is wrong with the .rpm's scriptlets in `manifest`, read against `root`.
fn rpm_scriptlet_faults(manifest: &str, root: &std::path::Path) -> Vec<String> {
    let table: toml::Table = manifest.parse().expect("Cargo.toml parses");
    let Some(rpm) = table
        .get("package")
        .and_then(|p| p.get("metadata"))
        .and_then(|m| m.get("generate-rpm"))
        .and_then(|g| g.as_table())
    else {
        return vec!["no [package.metadata.generate-rpm]".into()];
    };
    let mut faults = Vec::new();
    for (key, value) in rpm {
        let is_scriptlet_setting = key.contains("script")
            && !key.ends_with("_script_flags")
            && !key.ends_with("_script_prog");
        if !is_scriptlet_setting {
            continue;
        }
        if !RPM_SCRIPTLET_KEYS.contains(&key.as_str()) {
            faults.push(format!("`{key}` is not a key cargo-generate-rpm reads"));
            continue;
        }
        match value.as_str() {
            Some(path) if root.join(path).is_file() => {}
            Some(path) => faults.push(format!("`{key}` names `{path}`, which is not a file")),
            None => faults.push(format!("`{key}` is not a string")),
        }
    }
    faults
}

/// **Every .rpm scriptlet names a file that exists** (#163). cargo-generate-rpm
/// reads a scriptlet value as a path when that file exists and otherwise
/// packages the value ITSELF as the script, silently — a mistyped
/// `packaging/rpm/pre` would ship a `%pre` that runs `packaging/rpm/pre` as a
/// command, fail, and abort every install, with nothing to see at build time.
/// A misspelt key is ignored just as silently, so the service's user would
/// never be made again.
#[test]
fn every_rpm_scriptlet_names_a_file() {
    let root = repo_root();
    let manifest = std::fs::read_to_string(root.join("Cargo.toml")).expect("read Cargo.toml");
    let faults = rpm_scriptlet_faults(&manifest, &root);
    assert!(faults.is_empty(), "the .rpm's scriptlets: {faults:?}");
    // The user the service runs as is made by one of them.
    assert!(
        manifest.contains("pre_install_script = \"packaging/rpm/pre\""),
        "the .rpm must create the service's user before it is installed (#163)"
    );
}

#[test]
fn the_rpm_scriptlet_check_catches_a_missing_file_and_a_misspelt_key() {
    let root = repo_root();
    let planted = "[package]\nname = \"x\"\n[package.metadata.generate-rpm]\n\
                   assets = []\n\
                   pre_install_script = \"packaging/rpm/pre\"\n\
                   post_install_script = \"packaging/rpm/postt\"\n\
                   post_install_scripts = \"packaging/rpm/post\"\n\
                   pre_install_script_flags = 0\n";
    let faults = rpm_scriptlet_faults(planted, &root);
    assert_eq!(faults.len(), 2, "{faults:?}");
    assert!(faults[0].contains("packaging/rpm/postt"), "{faults:?}");
    assert!(faults[1].contains("post_install_scripts"), "{faults:?}");
}

/// The advertised minimum Rust version must be the real one.
///
/// **This was wrong by nine minor versions and nothing noticed.** The repo
/// promised Rust 1.80 in seven places — including a README badge, the first
/// thing anyone evaluating the project sees — while `redb` in the locked
/// dependency tree requires 1.89. CI only ever builds `stable`, so no job on
/// the push path could have caught it: the claim was pure prose with no
/// compiler behind it, which is the exact situation this file exists for.
///
/// A wrong floor is not harmless in either direction. Too low sends someone on
/// a distro toolchain into a dependency error instead of a clear "upgrade
/// Rust"; too high turns people away who could have built it fine.
///
/// Derived from `cargo metadata`, so it tracks reality rather than a second
/// hand-maintained number. When a dependency bump raises the floor, this fails
/// and names the crate responsible.
#[test]
fn msrv_claim_matches_the_dependency_tree() {
    fn parse(v: &str) -> (u64, u64, u64) {
        let mut it = v.split('.').map(|p| p.parse::<u64>().unwrap_or(0));
        (
            it.next().unwrap_or(0),
            it.next().unwrap_or(0),
            it.next().unwrap_or(0),
        )
    }

    let out = std::process::Command::new(env!("CARGO"))
        .args(["metadata", "--format-version", "1"])
        .current_dir(repo_root())
        .output()
        .expect("cargo metadata");
    assert!(out.status.success(), "cargo metadata failed");
    let meta: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("cargo metadata is not JSON");

    // The floor is the highest `rust-version` anywhere in the resolved tree.
    let mut floor = (0, 0, 0);
    let mut blamed = String::new();
    for pkg in meta["packages"].as_array().expect("packages") {
        let Some(rv) = pkg["rust_version"].as_str() else {
            continue;
        };
        let v = parse(rv);
        if v > floor {
            floor = v;
            blamed = format!(
                "{} {} needs {rv}",
                pkg["name"].as_str().unwrap_or("?"),
                pkg["version"].as_str().unwrap_or("?")
            );
        }
    }
    let declared = parse(env!("CARGO_PKG_RUST_VERSION"));
    assert!(
        declared >= floor,
        "Cargo.toml declares rust-version {}.{}.{} but the dependency tree needs \
         {}.{}.{} ({blamed}). Raise rust-version in Cargo.toml AND both crates/*/Cargo.toml, \
         then update the README badge, README install note, CONTRIBUTING.md, \
         docs/book/src/getting-started/installation.md and CLAUDE.md.",
        declared.0,
        declared.1,
        declared.2,
        floor.0,
        floor.1,
        floor.2,
    );

    // Every place the number is written by hand must agree with Cargo.toml.
    let want = env!("CARGO_PKG_RUST_VERSION");
    let claims: [(&str, String); 6] = [
        ("README.md", format!("rust-{want}%2B")),
        ("README.md", format!("# Requires Rust {want}+")),
        ("CONTRIBUTING.md", format!("Requires Rust {want}+")),
        (
            "docs/book/src/getting-started/installation.md",
            format!("Requires Rust {want}+"),
        ),
        ("CLAUDE.md", format!("Minimum Rust Version**: {want}+")),
        ("crates/swarmllm-types/Cargo.toml", format!("\"{want}\"")),
    ];
    for (file, needle) in claims {
        let text = std::fs::read_to_string(repo_root().join(file))
            .unwrap_or_else(|e| panic!("read {file}: {e}"));
        assert!(
            text.contains(&needle),
            "{file} does not state the MSRV as {want} (looked for {needle:?}). \
             Cargo.toml and the docs must agree, or the badge lies to people \
             deciding whether they can build this."
        );
    }
}

/// Every HTTP route the server registers must appear in the architecture doc.
///
/// `docs/ARCHITECTURE.md` calls itself the canonical HTTP API reference, and a
/// reference that silently omits endpoints is worse than one that admits a gap:
/// people conclude the endpoint does not exist. Seven had drifted out of it —
/// the five long-lived Claude-session routes, `enable-privacy`, and
/// `reference-models` — none of which any check could have noticed, because a
/// route works perfectly whether or not anyone wrote it down.
///
/// Matching is on the path with its parameter names normalised, since the doc
/// writes `{model_id}` where the router writes `{id}` and both are correct for
/// a reader. Only `/api/*` paths are covered: the OpenAI and Anthropic surfaces
/// are specified by those vendors and documented as compatibility statements
/// rather than route-by-route.
#[test]
fn every_api_route_is_in_the_architecture_doc() {
    /// `/api/admin/models/{id}/shards/{index}` -> `/api/admin/models/{}/shards/{}`
    fn normalise(path: &str) -> String {
        let mut out = String::with_capacity(path.len());
        let mut in_param = false;
        for c in path.chars() {
            match c {
                '{' => {
                    in_param = true;
                    out.push_str("{}");
                }
                '}' => in_param = false,
                _ if in_param => {}
                _ => out.push(c),
            }
        }
        out.trim_end_matches('/').to_string()
    }

    let server = std::fs::read_to_string(repo_root().join("src/api/server.rs"))
        .expect("read src/api/server.rs");
    let doc = std::fs::read_to_string(repo_root().join("docs/ARCHITECTURE.md"))
        .expect("read docs/ARCHITECTURE.md");

    // Every path REGISTERED as a route, which is not the same as every
    // "/api/..." literal in the file — `unknown_route` matches `"/api/"` as a
    // prefix to decide whether a 404 is a person or a client, and its test
    // names paths that are deliberately not served. Both read as undocumented
    // routes to a scan for bare literals, so the extraction keys on the
    // registration itself. Whitespace is skipped because several routes are
    // registered across two lines.
    let mut routes: BTreeSet<String> = BTreeSet::new();
    for (i, _) in server.match_indices(".route(") {
        let rest = &server[i + ".route(".len()..];
        let Some(open) = rest.find('"') else { continue };
        // Only a literal that follows the paren directly, so `.route(VAR, ..)`
        // cannot pick up a string from the handler expression after it.
        if rest[..open].trim().is_empty() {
            if let Some(end) = rest[open + 1..].find('"') {
                let path = &rest[open + 1..open + 1 + end];
                if path.starts_with("/api/") {
                    routes.insert(normalise(path));
                }
            }
        }
    }
    assert!(
        routes.len() > 40,
        "only found {} routes — the extraction broke, not the docs",
        routes.len()
    );

    // Every "/api/..." mention anywhere in the doc, normalised the same way.
    let mut documented: BTreeSet<String> = BTreeSet::new();
    for (i, _) in doc.match_indices("/api/") {
        let rest = &doc[i..];
        let end = rest
            .find(|c: char| !(c.is_ascii_alphanumeric() || "/_{}-".contains(c)))
            .unwrap_or(rest.len());
        documented.insert(normalise(&rest[..end]));
    }

    let missing: Vec<&String> = routes.difference(&documented).collect();
    assert!(
        missing.is_empty(),
        "these routes are served but absent from docs/ARCHITECTURE.md, which \
         presents itself as the canonical HTTP API reference — a reader \
         concludes they do not exist: {missing:#?}"
    );
}

/// Every translation key the frontend asks for must exist in `en.json`.
///
/// The two i18n checks above compare locales against each other and catch a
/// key that is missing from *some* languages. Neither notices a key that is
/// missing from **all** of them, which is what a typo produces — and the
/// failure mode is visible to exactly the people this project is aimed at: a
/// missing key renders as its own raw name, so a non-technical user reads
/// `dashboard.peer_cont` where a sentence should be.
///
/// Three shapes are deliberately not treated as references:
///
/// - **Concatenation.** `I18n.t('reference.tier_' + m.tier)` builds the key at
///   runtime; the literal is a prefix, not a key. Detected by the `+` that
///   follows the closing quote.
/// - **`i18n.js` itself**, whose header comment documents usage as
///   `I18n.t('key')`. Scanning the implementation for calls finds its own
///   documentation.
/// - **Plurals.** `I18n.t('dashboard.peer_count', {count: n})` resolves through
///   `pluralKey` to `_one` / `_other`, so the bare name is correct precisely
///   when the two suffixed forms exist.
#[test]
fn every_translation_key_the_frontend_uses_exists() {
    let root = repo_root();
    let en: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(root.join("frontend/i18n/en.json")).expect("read en.json"),
    )
    .expect("en.json is not JSON");
    let defined: BTreeSet<String> = en
        .as_object()
        .expect("en.json is not an object")
        .keys()
        .cloned()
        .collect();

    /// Pull `I18n.t('...')` keys, skipping any whose literal is concatenated.
    fn js_keys(src: &str, out: &mut BTreeSet<String>) {
        const CALL: &str = "I18n.t(";
        let mut rest = src;
        while let Some(i) = rest.find(CALL) {
            rest = &rest[i + CALL.len()..];
            let after_ws = rest.trim_start();
            let Some(quote) = after_ws.chars().next() else {
                continue;
            };
            if quote != '\'' && quote != '"' {
                continue; // a variable, nothing literal to check
            }
            let body = &after_ws[1..];
            let Some(end) = body.find(quote) else {
                continue;
            };
            let key = &body[..end];
            // A `+` after the closing quote means the literal is a prefix.
            if body[end + 1..].trim_start().starts_with('+') {
                continue;
            }
            out.insert(key.to_string());
        }
    }

    /// Pull `data-i18n`, `data-i18n-placeholder`, `data-i18n-title`, … values.
    fn html_keys(src: &str, out: &mut BTreeSet<String>) {
        let mut rest = src;
        while let Some(i) = rest.find("data-i18n") {
            rest = &rest[i + "data-i18n".len()..];
            let Some(eq) = rest.find('=') else { break };
            // Only an attribute-name suffix may sit between; a space means this
            // was a different attribute entirely.
            if rest[..eq].contains(' ') {
                continue;
            }
            let after = rest[eq + 1..].trim_start();
            if !after.starts_with('"') {
                continue;
            }
            let body = &after[1..];
            let Some(end) = body.find('"') else { continue };
            out.insert(body[..end].to_string());
        }
    }

    let mut used: BTreeSet<String> = BTreeSet::new();
    let mut walk = |dir: &str, ext: &str, f: &dyn Fn(&str, &mut BTreeSet<String>)| {
        let mut stack = vec![root.join(dir)];
        while let Some(d) = stack.pop() {
            let Ok(entries) = std::fs::read_dir(&d) else {
                continue;
            };
            for e in entries.flatten() {
                let p = e.path();
                if p.is_dir() {
                    stack.push(p);
                } else if p.extension().and_then(|s| s.to_str()) == Some(ext) {
                    // The implementation's own usage comment is not a call.
                    if p.file_name().and_then(|s| s.to_str()) == Some("i18n.js") {
                        continue;
                    }
                    if let Ok(t) = std::fs::read_to_string(&p) {
                        f(&t, &mut used);
                    }
                }
            }
        }
    };
    walk("frontend/js", "js", &js_keys);
    walk("frontend", "html", &html_keys);

    assert!(
        used.len() > 500,
        "only found {} referenced keys — the scan broke, not the translations",
        used.len()
    );

    let missing: Vec<&String> = used
        .iter()
        .filter(|k| {
            !defined.contains(*k)
                // Plural form: correct when both suffixed variants exist.
                && !(defined.contains(&format!("{k}_one")) && defined.contains(&format!("{k}_other")))
        })
        .collect();
    assert!(
        missing.is_empty(),
        "the frontend asks for translation keys that do not exist in en.json, so these \
         render to the user as their own raw names: {missing:#?}"
    );
}

/// Every asset name the updater can ask for must be one the release actually
/// publishes.
///
/// `update.rs` builds the name it downloads from the host's platform, the build
/// variant, and — for a processor without AVX2 — a `-baseline` redirect.
/// `.github/workflows/release.yml` declares the names it uploads in a matrix.
/// These are two hand-maintained lists that must agree exactly, and **nothing
/// compared them**: `update.rs` has unit tests, but they assert its output
/// against constants written in the same file, so a rename in the workflow
/// leaves them green.
///
/// The consequence is silent and permanent. A node asks for an asset that does
/// not exist, finds nothing, and stops updating — with no error a user would
/// see, because "no matching asset" is indistinguishable from "no new version".
/// The `-baseline` names are the sharp end: they exist for pre-2013 processors,
/// which are precisely the machines nobody is testing on.
///
/// Same shape as `compute_cap_matches_release_workflow` — a constant in the
/// source pinned against the workflow that has to honour it.
#[test]
fn every_asset_the_updater_can_request_is_published_by_the_release_workflow() {
    let workflow = std::fs::read_to_string(repo_root().join(".github/workflows/release.yml"))
        .expect("read release.yml");

    // `bare_asset: swarmllm-linux-x86_64` — the un-archived binary the updater
    // downloads. (The `.tar.gz` / `.zip` archives are for humans.)
    // `legacy_alias:` publishes a build again under a name older builds asked
    // for (#768) — published, and so counted here.
    let published: BTreeSet<String> = workflow
        .lines()
        .filter_map(|l| {
            let l = l.trim();
            l.strip_prefix("bare_asset:")
                .or_else(|| l.strip_prefix("legacy_alias:"))
        })
        .map(|v| v.trim().to_string())
        .collect();
    assert!(
        published.len() >= 5,
        "found only {} bare_asset entries in release.yml — the parse broke, not the workflow",
        published.len()
    );

    // Every (os, arch, variant) combination `update.rs` can resolve to, and for
    // x86-64 the `-baseline` sibling a pre-AVX2 host is redirected to.
    let mut wanted: BTreeSet<String> = BTreeSet::new();
    for (os, arch, variant, windows) in [
        ("linux", "x86_64", "", false),
        ("linux", "x86_64", "-cuda", false),
        ("macos", "aarch64", "", false),
        ("macos", "x86_64", "", false),
        ("windows", "x86_64", "", true),
        ("windows", "x86_64", "-gpu", true),
    ] {
        let ext = if windows { ".exe" } else { "" };
        let name = format!("swarmllm-{os}-{arch}{variant}{ext}");
        // Only the plain x86-64 Linux and Windows builds have a baseline
        // sibling: a GPU build already requires far newer hardware, macOS
        // aarch64 has AVX2's equivalent in its baseline, and an Intel Mac
        // without AVX2 predates 2013 — its updater asks for
        // `swarmllm-macos-x86_64-baseline`, finds none and says "no download
        // for this type of computer" (#557, release.yml's comment on the cell).
        if arch == "x86_64" && variant.is_empty() && os != "macos" {
            wanted.insert(match name.rsplit_once('.') {
                Some((stem, e)) => format!("{stem}-baseline.{e}"),
                None => format!("{name}-baseline"),
            });
        }
        wanted.insert(name);
    }

    // Asked for by every Windows GPU build up to v0.3.216 (#768) — they cannot
    // reach a fixed build unless a release carries this name.
    wanted.insert("swarmllm-windows-x86_64-cuda.exe".to_string());

    let missing: Vec<&String> = wanted.difference(&published).collect();
    assert!(
        missing.is_empty(),
        "the updater can ask for these assets and the release workflow does not publish them, \
         so a node on that platform would silently stop updating: {missing:#?}\n\
         published: {published:#?}"
    );
}

/// Logical statements, each paired with the 1-indexed line it starts on, with
/// interior newlines collapsed to spaces.
///
/// Line-by-line matching cannot see a method chain that rustfmt has wrapped,
/// and wrapping is the ordinary shape for the writes the two guards below
/// forbid: `self.shared_state.metrics.node_stats.requests_served_atomic
/// .fetch_add(1, Ordering::Relaxed);` is 99 characters at two levels of
/// indentation, so one more nesting level splits it across four lines and the
/// field name no longer shares a line with `fetch_add`. Both guards were
/// verified blind to exactly that, which mattered because the architecture
/// notes say each of them "fails the build" on a stray write.
///
/// Full-line comments are dropped before joining, so a comment inside a
/// statement's span cannot inject a false match.
/// Collapse a statement's whitespace, closing the gap a wrapped method chain
/// leaves before its `.` — `s.metrics\n    .node_stats` must read back as
/// `s.metrics.node_stats`, or a guard looking for `field.remove(` still misses
/// it and the whole exercise is pointless.
fn join_statement(raw: &str) -> String {
    raw.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .replace(" .", ".")
}

fn statements(text: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut start = 0usize;
    let mut started = false;
    for (i, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.starts_with("//") {
            continue;
        }
        for ch in line.chars() {
            if !started && !ch.is_whitespace() {
                start = i + 1;
                started = true;
            }
            cur.push(ch);
            if matches!(ch, ';' | '{' | '}') {
                if started {
                    out.push((start, join_statement(&cur)));
                }
                cur.clear();
                started = false;
            }
        }
        cur.push(' ');
    }
    if started {
        out.push((start, join_statement(&cur)));
    }
    out
}

/// The scanner both "exactly one place" guards depend on must see a wrapped
/// chain, or those guards assert far less than they claim.
#[test]
fn the_statement_scanner_sees_a_chain_rustfmt_has_wrapped() {
    let src = "fn f() {\n    s.metrics\n        .node_stats\n        .requests_served_atomic\n        .fetch_add(1, Ordering::Relaxed);\n}\n";
    let sts = statements(src);
    let hit = sts
        .iter()
        .find(|(_, t)| t.contains("requests_served_atomic") && t.contains("fetch_add"))
        .expect("a wrapped chain must arrive as one statement");
    assert_eq!(
        hit.0, 2,
        "reported line should be where the statement starts"
    );

    // The same for a wrapped `.remove(` on a guarded map.
    let src2 = "fn f() {\n    s.active_traces\n        .remove(&id);\n}\n";
    assert!(statements(src2)
        .iter()
        .any(|(_, t)| t.contains("active_traces.remove(")));

    // A full-line comment inside the span must not inject a match.
    let src3 = "fn f() {\n    let a = 1;\n    // s.active_traces.remove(&id);\n    let b = 2;\n}\n";
    assert!(!statements(src3)
        .iter()
        .any(|(_, t)| t.contains("active_traces.remove(")));
}

/// Serving must be counted and paid in exactly one place, reached only from the
/// two inbound paths that do work for a peer.
///
/// This is pinned rather than documented because the failure it prevents is
/// silent and was live for several releases. `forwards_served_atomic` and the
/// credit earn used to be bumped by a helper only the multi-segment path
/// called, while the remote-generate fast path — how a machine holding a whole
/// model answers a peer, i.e. the common case — recorded nothing. A node doing
/// real work reported `requests_served = 0` and was paid nothing while the
/// requester was still debited. The mirror-image mistake was equally live: the
/// router's own completion hook and the local-segment path bumped the same
/// counters for work the node did for *itself*, so a user whose only traffic
/// was their own chat was told they had served the swarm.
///
/// So: the two `*_served_atomic` counters and `pending_credit_earn` may be
/// written only inside `record_peer_serve`. Everywhere else reads them.
/// A model's tensor geometry is read through one accessor, which learns it on
/// a miss.
///
/// `SharedState.gguf_meta` was filled at startup, by the admin HuggingFace
/// shard download and by local manifest generation — and by nothing at all on
/// the path a model takes when its shards arrive from the swarm while the
/// daemon is running. Its one reader is the scheduler's per-peer capacity
/// bound, which charges a peer for what the prompt's KV cache will cost per
/// layer and treats an absent geometry as "charge nothing". So the bound was
/// silently inert on the one case it was written for: a model being
/// distributed for the first time. A 6 GB card was handed 28 layers of an
/// 11.2 k-token prompt, four attempts in a row (gotcha #451).
///
/// `SharedState::gguf_meta_for` is now the only read, and reads the local
/// shard header on a miss. `insert` / `remove` / `contains_key` remain open:
/// those are the writers and their idempotence guards, and the accessor is
/// built out of one of them.
#[test]
fn the_model_geometry_is_read_through_one_accessor() {
    let root = repo_root();
    let mut stack = vec![root.join("src")];
    let mut offenders: Vec<String> = Vec::new();
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for e in rd.filter_map(|e| e.ok()) {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
                continue;
            }
            if !p.extension().is_some_and(|x| x == "rs") {
                continue;
            }
            let rel = p
                .strip_prefix(&root)
                .unwrap_or(&p)
                .to_string_lossy()
                .replace('\\', "/");
            // The accessor itself lives here, and is the only legitimate read
            // — beside `architecture_known_to_be`, the network loop's, which
            // may not wait for a disk and answers "not known" as no.
            if rel == "src/daemon/state/mod.rs" {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&p) else {
                continue;
            };
            // Statements, not lines: a chain rustfmt has wrapped across
            // `shared_state` / `.gguf_meta` / `.get(..)` is the ordinary shape
            // here, and a line scan cannot see it.
            for (line_no, l) in statements(&text) {
                if l.contains("gguf_meta.get(") {
                    offenders.push(format!("{rel}:{line_no}: {}", l.trim()));
                }
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "read the model's geometry through SharedState::gguf_meta_for, which \
         learns it from the local shard header on a miss — a bare `gguf_meta.get` \
         reports \"unknown\" for every model acquired since the last restart:\n{}",
        offenders.join("\n")
    );
}

/// The scan above must see the wrapped form, or it asserts nothing.
#[test]
fn the_geometry_accessor_guard_catches_a_wrapped_read() {
    let src =
        "fn f() {\n    let m = self.shared_state\n        .gguf_meta\n        .get(&id);\n}\n";
    assert!(
        statements(src)
            .iter()
            .any(|(_, l)| l.contains("gguf_meta.get(")),
        "a chain rustfmt has wrapped must still be caught"
    );
}

/// Report #007: on a narrow screen the chat's model picker is
/// `#mobile-model-select`, and only the model-list refresh set it — after
/// switching to an older chat it named the last model picked while the chat's
/// own model answered. `selectDropdown` is where every selection passes, so it
/// sets both pickers.
#[test]
fn every_model_selection_sets_both_pickers() {
    let src = std::fs::read_to_string(repo_root().join("frontend/js/components/models.js"))
        .expect("models.js");
    let start = src
        .find("selectDropdown: function(")
        .expect("selectDropdown");
    let body = &src[start..];
    let body = &body[..body.find("\n    },\n").expect("end of selectDropdown")];
    for picker in ["'model-select'", "'mobile-model-select'"] {
        assert!(
            body.contains(picker),
            "selectDropdown must set {picker} — every selection passes there"
        );
    }
}

/// Report #007: a model is named from its id on the chat's surfaces. A file's
/// own `name` is whatever its uploader wrote — four quantisations of one model
/// shared one, a Q8_0 file called itself "AWQ" — and the header and reply tag
/// already used the id, so the picker and the badge named one model two ways.
#[test]
fn a_local_model_is_named_from_its_id() {
    for file in [
        "frontend/js/components/models.js",
        "frontend/js/components/dashboard.js",
    ] {
        let src = std::fs::read_to_string(repo_root().join(file)).expect(file);
        assert!(
            !src.contains("formatModelDisplayName(m.name"),
            "{file}: name a model with formatModelDisplayName(m.id), not the file's own name"
        );
    }
}

/// Statements in `text`'s production code (before the first `#[cfg(test)]`)
/// that parse a whole `Config` with a bare `toml::from_str`.
fn bare_config_parses(text: &str) -> Vec<(usize, String)> {
    let prod = text.split("#[cfg(test)]").next().unwrap_or(text);
    statements(prod)
        .into_iter()
        .filter(|(_, l)| {
            l.contains("toml::from_str")
                && (l.contains("::<Config>")
                    || l.contains("::<crate::config::Config>")
                    || l.contains(": Config =")
                    || l.contains(": crate::config::Config ="))
        })
        .collect()
}

/// #242: config.toml is read by the loader, a dashboard save, a reload and the
/// settings read, and only the loader repaired a value a past release had
/// stored in place of the user's choice — every save put it back. All of them
/// go through `config::parse_config_file`, which applies the repairs.
#[test]
fn the_config_file_is_read_through_one_parser() {
    let root = repo_root();
    let mut stack = vec![root.join("src")];
    let mut offenders: Vec<String> = Vec::new();
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for e in rd.filter_map(|e| e.ok()) {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
                continue;
            }
            if !p.extension().is_some_and(|x| x == "rs") {
                continue;
            }
            let rel = p
                .strip_prefix(&root)
                .unwrap_or(&p)
                .to_string_lossy()
                .replace('\\', "/");
            let Ok(text) = std::fs::read_to_string(&p) else {
                continue;
            };
            for (line_no, l) in bare_config_parses(&text) {
                // The parser itself, and the unknown-key check, which only
                // round-trips the document to learn its schema.
                let allowed = rel == "src/config/mod.rs"
                    && (l.contains("let mut config: Config = toml::from_str(text)?")
                        || l.contains("let Ok(parsed) = toml::from_str::<Config>(contents)"));
                if !allowed {
                    offenders.push(format!("{rel}:{line_no}: {}", l.trim()));
                }
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "read config.toml through config::parse_config_file — a bare parse skips \
         the repair of values a past release stored in place of the user's choice:\n{}",
        offenders.join("\n")
    );
}

/// The scan above must see the shape that shipped (`base_for_partial_update`).
#[test]
fn the_config_parser_guard_catches_a_bare_parse() {
    let src = "fn f(text: &str) {\n    match toml::from_str::<crate::config::Config>(text) {\n        _ => {}\n    }\n}\n";
    assert_eq!(bare_config_parses(src).len(), 1);
}

/// Statements that decide to hand a request to the singleton executor on the
/// bare `model_loaded` flag, in a file that hands requests to it. Production
/// code only (cut at the first `#[cfg(test)]`, where tests SET the flag).
fn bare_executor_gates(text: &str) -> Vec<usize> {
    let prod = text.split("#[cfg(test)]").next().unwrap_or(text);
    // Statements on both halves: rustfmt wraps `shared_state\n.executor\n.lock()`
    // as readily as the flag read.
    let stmts = statements(prod);
    let hands_work_over = stmts.iter().any(|(_, l)| {
        l.contains("execute_local_batch(")
            || l.contains("execute_local()")
            || l.contains("executor.lock()")
    });
    if !hands_work_over {
        return Vec::new();
    }
    stmts
        .into_iter()
        .filter(|(_, l)| l.contains("model_loaded.load("))
        .map(|(n, _)| n)
        .collect()
}

/// The singleton executor (a whole GGUF, the legacy path) applies no LoRA
/// adapter and generates from whatever model it holds, so ONE predicate —
/// `SharedState::local_executor_serves`, which takes the whole REQUEST — says
/// whether it may answer one. Three gates hand it work; two asked that
/// predicate with a bare model id (so a LoRA request was answered by the base
/// model) and the third read the bare flag and served any model from the
/// resident one (#110, and the bug `e9806ded` fixed at the other two).
#[test]
fn the_singleton_executor_is_handed_a_request_only_through_one_predicate() {
    let root = repo_root();
    let mut stack = vec![root.join("src/inference")];
    let mut offenders: Vec<String> = Vec::new();
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for e in rd.filter_map(|e| e.ok()) {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
                continue;
            }
            if !p.extension().is_some_and(|x| x == "rs") {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&p) else {
                continue;
            };
            let rel = p.strip_prefix(&root).unwrap_or(&p).display().to_string();
            for line in bare_executor_gates(&text) {
                offenders.push(format!("{rel}:{line}"));
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "ask `SharedState::local_executor_serves(&request)` before handing a \
         request to the singleton executor — the bare `model_loaded` flag says \
         neither WHICH model it holds nor that it cannot apply the request's \
         LoRA adapter:\n{}",
        offenders.join("\n")
    );
}

/// The scan above must catch the shape `execute_request` had — a wrapped flag
/// read beside the executor lock — or it asserts nothing.
#[test]
fn the_executor_gate_guard_catches_the_pre_fix_shape() {
    let pre_fix = "fn f() {\n    if shared_state\n        .model_loaded\n        .load(Ordering::Acquire)\n        && !is_split_mode\n    {\n        let mut executor = shared_state\n            .executor\n            .lock()\n            .await;\n    }\n}\n";
    assert_eq!(bare_executor_gates(pre_fix).len(), 1);
    // A file that never hands work to the executor may ask whether a model
    // is loaded (the router's model-exists check does).
    let existence_check = "fn g() {\n    let loaded = s.model_loaded.load(Ordering::Relaxed);\n}\n";
    assert!(bare_executor_gates(existence_check).is_empty());
}

#[test]
fn serving_is_counted_and_paid_in_exactly_one_place() {
    let root = repo_root();
    let mut sources: Vec<(PathBuf, String)> = Vec::new();
    let mut stack = vec![root.join("src")];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for e in rd.filter_map(|e| e.ok()) {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|x| x == "rs") {
                if let Ok(t) = std::fs::read_to_string(&p) {
                    sources.push((p, t));
                }
            }
        }
    }

    // The single writer. Everything else must only read.
    let writer = "src/daemon/state/relay.rs";
    let guarded = [
        "requests_served_atomic",
        "forwards_served_atomic",
        "pending_credit_earn",
    ];

    let mut offenders: Vec<String> = Vec::new();
    for (path, text) in &sources {
        let rel = path
            .strip_prefix(&root)
            .unwrap_or(path)
            .to_string_lossy()
            .replace('\\', "/");
        if rel == writer {
            continue;
        }
        // The ledger owns the flush — it drains `pending_credit_earn` into the
        // persisted balance and restores it if that write fails, which is the
        // other half of the same mechanism, not a competing writer.
        let is_ledger = rel == "src/credit/ledger.rs";
        // Construction of the zeroed initial state is not a write.
        let is_ctor = rel == "src/daemon/state/mod.rs" || rel == "src/daemon/state/credits.rs";
        // Statements, not lines: rustfmt wraps these chains, and a wrapped
        // write was invisible to this guard.
        for (line_no, l) in statements(text) {
            for name in guarded {
                if !l.contains(name) {
                    continue;
                }
                let mutates = l.contains("fetch_add")
                    || l.contains("fetch_sub")
                    || l.contains(".store(")
                    || l.contains(".swap(")
                    || l.contains("compare_exchange");
                if !mutates {
                    continue;
                }
                if (is_ledger || is_ctor) && name == "pending_credit_earn" {
                    continue;
                }
                offenders.push(format!("{rel}:{line_no}: {l}"));
            }
        }
    }

    assert!(
        offenders.is_empty(),
        "serving counters/credits are written outside `SharedState::record_peer_serve`.\n\
         Work done FOR A PEER must go through that helper (it counts and bills in one place);\n\
         work the node does for ITSELF must not be counted as serving at all.\n{}",
        offenders.join("\n")
    );

    // And the helper must still be reachable from both serving paths, or the
    // consolidation has quietly lost one of them again.
    for expected in [
        "src/daemon/dispatch/layer_forward.rs",
        "src/daemon/dispatch/remote_generate.rs",
    ] {
        let text = std::fs::read_to_string(root.join(expected)).expect("readable serving path");
        assert!(
            text.contains("record_peer_serve"),
            "{expected} serves peers but no longer records it — that work would be \
             invisible and unpaid"
        );
    }
}

/// A setting the user can change must be READ from the live config, not the
/// boot-time snapshot — otherwise it saves, reports success, shows its new
/// value, and changes nothing until restart.
///
/// Verified on the released v0.3.87: switching contribution to Maximum left the
/// storage target at 6250 MB. The VRAM, disk, bandwidth, shard-size, batch-
/// timeout and auto-manage storage caps all had the same fault, and
/// `OperationalParams` — whose own doc comment says "can be changed without
/// restart" — carried five fields nothing consumed.
///
/// Whole SECTIONS are checked rather than field names, because the frozen value
/// is just as often reached through a method: `config.resources
/// .shard_upload_mbps(..)` never mentions `max_bandwidth_mbps`, and that is
/// exactly how that one survived a first pass.
#[test]
fn user_settable_config_is_read_live_not_from_the_boot_snapshot() {
    let root = repo_root();

    // Sections the Settings panel can change.
    // Whole sections where every field is a resource cap the user can move...
    let mutable = [
        ".config.resources.",
        // Only the auto-manage fields the Settings panel actually exposes.
        // This was the whole `.config.auto_manage.` section, which contradicted
        // the principle stated for `inference` just below: a field the panel
        // does not offer is config-file/CLI only, and reading its boot value is
        // CORRECT. Thirteen of the seventeen fields in that section are in that
        // category — `max_concurrent_downloads` among them, which sizes a
        // semaphore once at construction and appears nowhere in the dashboard.
        // The contradiction was invisible while the scan was line-based,
        // because the one read it would have flagged is a wrapped chain.
        ".config.auto_manage.enabled",
        ".config.auto_manage.max_storage_mb",
        ".config.auto_manage.prune_enabled",
        ".config.node.contribution",
        // ...and the three `inference` fields the Settings panel exposes. The
        // rest of that section (gpu_layers, shard_range) is config-file/CLI
        // only, so reading the boot value there is CORRECT — `shard_range` in
        // particular is meant to be fixed for the process.
        ".config.inference.max_concurrent_requests",
        ".config.inference.max_batch_size",
        ".config.inference.batch_timeout_ms",
        // ...and the two prompt-privacy switches (this pattern also matches
        // `encrypted_pipeline_auto`). Config-file only, but a config reload
        // promises every setting the node consults takes effect at once and
        // lists neither as needing a restart, and a privacy switch that a
        // reload silently ignores is #281 at its worst. The resolver and the
        // per-model status read the boot snapshot until 2026-10-15.
        ".config.inference.encrypted_pipeline",
        // ...and relay donation (this pattern also matches
        // `relay_forwarding_auto`, which the Settings panel exposes). The
        // relay decision read the boot snapshot until 2026-10-15, so turning
        // donation off showed "off" and changed nothing until a restart.
        ".config.network.relay_forwarding",
        // ...and the routing switches and dashboard-trust settings
        // reference.md says apply without a restart. Tensor parallelism and
        // the parallax router read the boot snapshot until 2026-11-17 (the
        // scheduler's seven sites), overlay trust and `/metrics` auth until
        // the same day — so switching overlay trust OFF, the escape hatch for
        // a shared tailnet, kept handing the key out until a restart.
        ".config.inference.tensor_parallel",
        ".config.inference.tp_max_latency_ms",
        ".config.inference.parallax_",
        ".config.api.dashboard_trust_",
        ".config.api.metrics_auth_required",
    ];

    // Startup-only readers: each builds something that cannot be rebuilt live
    // (the swarm's connection limits, the dispatch semaphores), reads or writes
    // the persisted file, or initialises the live config itself.
    let allowed = [
        "src/network/manager/mod.rs",
        "src/daemon/dispatch/mod.rs",
        "src/daemon/state/mod.rs",
        "src/api/admin.rs",
        "src/daemon/mod.rs",
    ];

    let mut offenders: Vec<String> = Vec::new();
    let mut stack = vec![root.join("src")];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for e in rd.filter_map(|e| e.ok()) {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
                continue;
            }
            if !p.extension().is_some_and(|x| x == "rs") {
                continue;
            }
            let rel = p
                .strip_prefix(&root)
                .unwrap_or(&p)
                .to_string_lossy()
                .replace('\\', "/");
            // Test code builds Config values directly; that is not a runtime read.
            if allowed.contains(&rel.as_str())
                || rel.starts_with("src/config/")
                || rel.ends_with("/tests.rs")
                || rel.contains("/tests/")
            {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&p) else {
                continue;
            };
            // Everything behind a `#[cfg(test)]` is test code — blanked, lines
            // kept. It cut the file at the FIRST `#[cfg(test)]`, which in 60
            // files is an attribute on a field or a helper long before the
            // test module (2026-11-20).
            let production = production_code(&text);
            // Statements, not lines. Every pattern here is a contiguous dotted
            // path, and rustfmt breaks a long chain across lines — so
            // `shared\n    .config\n    .resources\n    .max_gpu_vram_mb`
            // matched nothing at all, which is this guard's own defect wearing
            // the shape of the bug it exists to catch (gotcha #281, three
            // recurrences).
            for (line_no, l) in statements(&production) {
                if mutable.iter().any(|m| l.contains(m)) {
                    offenders.push(format!("{rel}:{line_no}: {l}"));
                }
            }
        }
    }

    assert!(
        offenders.is_empty(),
        "these read a user-settable value from the boot-time config.\n\
         Use `shared_state.cfg()` so a change in Settings applies without a restart.\n{}",
        offenders.join("\n")
    );
}

/// The three per-request maps are cleared together, in one place.
///
/// `active_pipelines`, `active_traces` and `request_holder_blacklist` are keyed
/// by request id and share a lifetime. Five call sites used to remove all three
/// by hand, with the invariant held only by three adjacent lines and a comment
/// asserting it. Dropping one is silent and unbounded — `active_traces` is the
/// oracle behind `model_is_in_use`, so a stranded entry refuses to delete that
/// model for the daemon's lifetime.
/// Every long per-request wait in the pipeline watches the cancel flag.
///
/// `inference::cancel`'s module doc has now been wrong about being complete
/// TWICE — it named two waits when there were three (gotcha #459, the model
/// load), and three when there were five (#468: the peer fast path's
/// first-token wait, up to ten minutes, and the remote vision encode's two).
/// A doc comment cannot enforce this and a helper nobody is obliged to call
/// will eventually not be called, so the rule is checked instead.
///
/// The shape it forbids: `tokio::time::timeout(...)` awaiting a channel in
/// `src/inference/pipeline/`, not wrapped in `unless_cancelled`. Those are the
/// waits that can run for minutes with a client on the other end.
#[test]
fn every_long_pipeline_wait_watches_the_cancel_flag() {
    let root = repo_root();
    let dir = root.join("src/inference/pipeline");
    let mut offenders: Vec<String> = Vec::new();
    let mut stack = vec![dir];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else {
            continue;
        };
        for e in rd.filter_map(|e| e.ok()) {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
                continue;
            }
            if !p.extension().is_some_and(|x| x == "rs") {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&p) else {
                continue;
            };
            // Test code sets its own deadlines and has no client to abandon it.
            let production = production_code(&text);
            let src = production.as_str();
            for line_no in unwatched_pipeline_waits(src)
                .into_iter()
                .chain(unwatched_pool_generations(src))
            {
                offenders.push(format!(
                    "{}:{}",
                    p.strip_prefix(&root).unwrap_or(&p).display(),
                    line_no
                ));
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "long pipeline wait(s) that do not watch the request's cancel flag:\n  {}\n\
         Wrap the wait in `inference::cancel::unless_cancelled(async {{ Ok(..) }}, \
         self.request.cancel.as_ref())`. Checking the flag BEFORE the wait is not \
         enough — that is what left a ten-minute first-token wait unnoticed \
         (gotcha #468).",
        offenders.join("\n  ")
    );
}

/// The generation half must see the shape it forbids, in the form rustfmt
/// actually produces — the call it was written for is eight lines long.
#[test]
fn the_cancel_watch_guard_catches_an_unwatched_generation() {
    // One line.
    assert_eq!(
        unwatched_pool_generations("let out = pool.generate(&m, r, p, s, id, None, tx).await?;\n"),
        vec![1]
    );
    // Wrapped, which is how it is really written.
    let wrapped = "let out = self\n    .shared_state\n    .model_process_pool\n    .generate(\n                           &model_id,\n        layer_range,\n        prompt,\n    )\n    .await?;\n";
    assert_eq!(unwatched_pool_generations(wrapped), vec![1]);
    // Watched: the fix, and it must not be reported.
    let watched = "let out = crate::inference::cancel::unless_cancelled(\n                           pool.generate(&model_id, layer_range, prompt),\n                           self.request.cancel.as_ref(),\n    )\n    .await?;\n";
    assert!(unwatched_pool_generations(watched).is_empty());
    // The in-process executor blocks rather than awaits.
    assert!(unwatched_pool_generations(
        "let (c, g) = without_starving_the_runtime(|| executor.generate(&p, &s))?;\n"
    )
    .is_empty());
}

/// The guard is only worth having if it can see the shape it forbids.
#[test]
fn the_cancel_watch_guard_catches_an_unwatched_wait() {
    let planted = r#"
        let maybe = tokio::time::timeout(timeout_dur, stream_rx.recv()).await;
    "#;
    assert_eq!(
        unwatched_pipeline_waits(planted).len(),
        1,
        "a bare timeout on a channel must be caught"
    );
    let watched = r#"
            let maybe = match crate::inference::cancel::unless_cancelled(
                async { Ok(tokio::time::timeout(timeout_dur, stream_rx.recv()).await) },
                self.request.cancel.as_ref(),
            )
    "#;
    assert!(
        unwatched_pipeline_waits(watched).is_empty(),
        "the wrapped form is the sanctioned one"
    );
}

/// Lines awaiting a channel under `tokio::time::timeout` without
/// `unless_cancelled` on the same line.
/// A whole-reply generation awaited in the pipeline without watching the flag.
///
/// `unwatched_pipeline_waits` above matches `tokio::time::timeout(` — a wait
/// with a deadline on it. This one has none and is the LONGEST wait in a
/// request's life: `ModelProcessPool::generate` returns when the worker has
/// finished the whole reply, which on a processor is minutes. It does not read
/// the cancel flag itself, and a closed token channel does not end it
/// (`let _ = tx.send(..)`), so an unwatched `.await` on it keeps a worker
/// generating for a client that has gone — the exact failure gotchas #441/#445
/// were about.
///
/// Added 2026-09-12, when `pipeline::local_generate` introduced the first such
/// call and the timeout-shaped guard could not see it. Statement-joined,
/// because rustfmt splits a seven-argument call across eight lines.
fn unwatched_pool_generations(src: &str) -> Vec<usize> {
    statements(src)
        .into_iter()
        .filter(|(_, stmt)| {
            stmt.contains(".generate(")
                && stmt.contains(".await")
                && !stmt.contains("unless_cancelled")
                // The in-process executor's synchronous generate, which blocks
                // rather than awaits and carries its own cancellation.
                && !stmt.contains("without_starving_the_runtime")
        })
        .map(|(line, _)| line)
        .collect()
}

fn unwatched_pipeline_waits(src: &str) -> Vec<usize> {
    src.lines()
        .enumerate()
        .filter(|(_, l)| {
            let t = l.trim();
            !t.starts_with("//")
                && t.contains("tokio::time::timeout(")
                && !t.contains("unless_cancelled")
                // `Ok(tokio::time::timeout(..))` is the body of the async block
                // handed to `unless_cancelled` on the line above it.
                && !t.starts_with("async { Ok(tokio::time::timeout(")
        })
        .map(|(i, _)| i + 1)
        .collect()
}

/// A worker leaves the pool in exactly two places, and both release what it
/// held.
///
/// Gotcha #461 fixed three sites that removed a dead worker and released
/// nothing — and there were NINE. The other six are the paths a worker actually
/// dies on: a failed IPC send, a closed reader channel on forward /
/// batch-forward / generate, and `classify_worker_error`'s fatal arm, which is
/// the CUDA-OOM path. The health-tick reap cannot cover them, because it scans
/// `workers` and they have already removed the entry — so the memory charge
/// leaked for the daemon's lifetime and refused every later model (#467).
#[test]
fn a_worker_only_leaves_the_pool_where_its_memory_is_released() {
    let root = repo_root();
    let path = root.join("src/inference/process_pool.rs");
    let text = std::fs::read_to_string(&path).expect("read process_pool.rs");
    // Blanked, not cut: the first `#[cfg(test)]` is a field's, ~1,000 lines into
    // 25,000, so cutting there scanned none of the pool (2026-11-20).
    let production = production_code(&text);
    let src = production.as_str();

    let offenders: Vec<usize> = worker_removal_lines(src);
    assert!(
        offenders.is_empty(),
        "`self.workers.remove(...)` outside the two sanctioned paths, at line(s) {offenders:?}.\n         Removing a worker without releasing its RAM/VRAM charge leaves a phantom \
         reservation that refuses every later model until the daemon restarts \
         (gotchas #461, #467). Go through `evict_this_worker` / \
         `evict_worker_where`, or — if you must drain first, as `unload_model` \
         does — end in `after_worker_gone`."
    );
}

/// The guard above is only worth having if it can see the shape it forbids.
#[test]
fn the_worker_removal_guard_catches_a_bare_remove() {
    let planted = r#"
        fn some_new_path(&self) {
            self.workers.remove(&model_id);
        }
    "#;
    assert_eq!(
        worker_removal_lines(planted).len(),
        1,
        "a bare `workers.remove` must be caught"
    );
    // And the two sanctioned forms are not offenders.
    let ok = r#"
        let Some((_, handle)) = self.workers.remove_if(model_id, |_, cur| pred(cur)) else {
            return false;
        };
        // unload_model drains first, then ends in after_worker_gone.
        if let Some((_, handle)) = self.workers.remove(model_id) {
            self.after_worker_gone(model_id, freed_gpu_memory, "stopped");
        }
    "#;
    assert!(
        worker_removal_lines(ok).is_empty(),
        "remove_if and the drain-then-release form are the sanctioned paths"
    );
}

/// Lines doing a bare `self.workers.remove(` that are not the `unload_model`
/// drain form. `remove_if` is the helper's own call and is always fine.
fn worker_removal_lines(src: &str) -> Vec<usize> {
    src.lines()
        .enumerate()
        .filter(|(_, l)| {
            let t = l.trim();
            !t.starts_with("//")
                && t.contains("self.workers.remove(")
                // `unload_model` binds the handle so it can drain before
                // killing; it ends in `after_worker_gone` like everything else.
                && !t.contains("if let Some((_, handle)) = self.workers.remove(")
        })
        .map(|(i, _)| i + 1)
        .collect()
}

#[test]
fn per_request_state_is_released_in_one_place() {
    let root = repo_root();
    let guarded = [
        "active_pipelines",
        "active_traces",
        "request_holder_blacklist",
        "peer_vram_commitments",
        "salvaged_replies",
        // Released with `.release(`, not `.remove(` — it owns its own store
        // rather than being a bare map. Both spellings are matched below, so
        // adding a name here does not silently produce a guard that cannot
        // fire (gotcha #413).
        "retained_activations",
    ];
    // The ways a caller clears one of these directly. A name is only guarded
    // as well as the spellings listed here.
    let operations = [".remove(", ".release("];
    let allowed = [
        // Owns the helper.
        "src/daemon/state/relay.rs",
        // `TraceGuard` registers a trace for the split fast path, which bypasses
        // the router and never creates a pipeline or a blacklist entry. Its
        // insert and remove are a balanced pair on one map; calling the helper
        // would have it clear state it never owned.
        "src/api/openai/streaming.rs",
    ];

    let mut offenders: Vec<String> = Vec::new();
    let mut stack = vec![root.join("src")];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for e in rd.filter_map(|e| e.ok()) {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
                continue;
            }
            if !p.extension().is_some_and(|x| x == "rs") {
                continue;
            }
            let rel = p
                .strip_prefix(&root)
                .unwrap_or(&p)
                .to_string_lossy()
                .replace('\\', "/");
            if allowed.contains(&rel.as_str()) {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&p) else {
                continue;
            };
            // Everything behind a `#[cfg(test)]` is test code — blanked, lines
            // kept. It cut the file at the FIRST `#[cfg(test)]`, which in 60
            // files is an attribute on a field or a helper long before the
            // test module (2026-11-20).
            let production = production_code(&text);
            // Statements, not lines — see `statements`.
            for (line_no, l) in statements(&production) {
                for name in guarded {
                    for op in operations {
                        if l.contains(&format!("{name}{op}")) {
                            offenders.push(format!("{rel}:{line_no}: {l}"));
                        }
                    }
                }
            }
        }
    }

    assert!(
        offenders.is_empty(),
        "per-request state is removed outside `SharedState::release_request_state`.\n\
         A path that owns a pipeline must clear them together — clearing a \
         subset strands the rest.\n{}",
        offenders.join("\n")
    );
}

/// Every `DIAG:` line the diagnostics guide tells you to grep for must exist.
///
/// `docs/DIAGNOSTICS.md` is a list of greppable markers; its whole value is that
/// searching for one finds something. 30 of 147 had been renamed or deleted out
/// of the code (measured 2026-08-09), so one lookup in five sent the reader
/// hunting for a string that was not there — and silently, because a failed
/// grep looks exactly like the thing not happening (gotcha #228).
///
/// A `start/done` pair in the doc means two lines in the source; both are
/// checked.
#[test]
fn every_documented_diag_line_exists_in_the_source() {
    let root = repo_root();
    let doc = std::fs::read_to_string(root.join("docs/DIAGNOSTICS.md")).expect("read DIAGNOSTICS");

    let mut src = String::new();
    let mut stack = vec![root.join("src")];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for e in rd.filter_map(|e| e.ok()) {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|x| x == "rs") {
                if let Ok(t) = std::fs::read_to_string(&p) {
                    src.push_str(&t);
                }
            }
        }
    }

    // Pull `DIAG: ...` out of backticks.
    let mut claims: Vec<String> = Vec::new();
    for (i, _) in doc.match_indices("`DIAG: ") {
        let rest = &doc[i + 1..];
        if let Some(end) = rest.find('`') {
            claims.push(rest[..end].to_string());
        }
    }
    // ...and the sample log lines in fenced blocks, which this scan skipped
    // until 2026-10-02 — when a fenced `DIAG: gossip decryption failed,
    // plaintext fallback succeeded`, a line that never existed, described a
    // plaintext fallback the code does not have. A sample line ends where its
    // structured fields (`key=value`) begin.
    claims.extend(fenced_diag_lines(&doc));
    claims.sort();
    claims.dedup();
    assert!(
        claims.len() > 50,
        "parsed only {} DIAG markers — the doc format moved and this checks nothing",
        claims.len()
    );

    let mut missing: Vec<String> = Vec::new();
    for claim in &claims {
        // Drop the prose the doc appends after an em dash.
        let core = claim.split('—').next().unwrap_or(claim).trim();
        // `foo start/done` documents two source lines.
        let probes: Vec<String> = match core.rsplit_once(" start/done") {
            Some((head, _)) => vec![format!("{head} start"), format!("{head} done")],
            None => vec![core.to_string()],
        };
        for probe in probes {
            if !probe.is_empty() && !src.contains(&probe) {
                missing.push(probe);
            }
        }
    }

    assert!(
        missing.is_empty(),
        "docs/DIAGNOSTICS.md points at {} log line(s) that no longer exist.\n\
         A guide whose greps come back empty is worse than no guide — rename or \
         remove the entry when the line changes.\n  {}",
        missing.len(),
        missing.join("\n  ")
    );
}

/// The `DIAG:` lines a markdown document shows as sample output inside fenced
/// code blocks, each cut where its `key=value` fields begin. A line that only
/// MENTIONS `DIAG:` (a `grep "DIAG:..."` command) does not start with it and is
/// not a claim.
fn fenced_diag_lines(doc: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut in_fence = false;
    for line in doc.lines() {
        let t = line.trim();
        if t.starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence && t.starts_with("DIAG: ") {
            let words: Vec<&str> = t
                .split_whitespace()
                .take_while(|w| !w.contains('='))
                .collect();
            out.push(words.join(" "));
        }
    }
    out
}

#[test]
fn the_diag_guard_reads_sample_lines_in_fenced_blocks() {
    let doc = "text `DIAG: inline` text\n```\nDIAG: sample line request_id=abc ms=3\n\
               cargo dev-run -- run -v 2>&1 | grep \"DIAG: not a claim\"\n```\n\
               DIAG: outside any fence\n";
    assert_eq!(
        fenced_diag_lines(doc),
        vec!["DIAG: sample line".to_string()]
    );
}

/// A frontend component that uses `U.` must bind `U` first.
///
/// `U` is the conventional local alias for `App.utils`, established by the
/// boilerplate every component copies. Forgetting the binding is not caught by
/// anything at load time — the file parses, registers, and throws
/// `ReferenceError: U is not defined` the first time that code path renders.
/// The R111 swarm tab shipped that way and only surfaced when a user opened the
/// Capacity Plan view.
#[test]
fn frontend_components_bind_the_utils_alias_they_use() {
    let dir = repo_root().join("frontend/js/components");
    let rd = std::fs::read_dir(&dir).expect("components dir");

    let mut offenders: Vec<String> = Vec::new();
    let mut checked = 0;
    for e in rd.filter_map(|e| e.ok()) {
        let p = e.path();
        if !p.extension().is_some_and(|x| x == "js") {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&p) else {
            continue;
        };
        checked += 1;

        let declares = text.contains("var U = App.utils") || text.contains("const U = App.utils");
        if declares {
            continue;
        }
        // `U.` preceded by an identifier char is something else (e.g. `App.U.`).
        let uses = text.match_indices("U.").any(|(i, _)| {
            let prev = text[..i].chars().next_back();
            !matches!(prev, Some(c) if c.is_alphanumeric() || c == '_' || c == '.')
        });
        if uses {
            offenders.push(
                p.file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .to_string(),
            );
        }
    }

    assert!(
        checked >= 15,
        "only {checked} components scanned — the directory moved and this checks nothing"
    );
    assert!(
        offenders.is_empty(),
        "these components use `U.` without binding it, and will throw \
         `ReferenceError: U is not defined` the first time that code renders:\n  {}\n\
         Add `var U = App.utils;` inside the IIFE, as the sibling components do.",
        offenders.join("\n  ")
    );
}

/// The frontend payload has a budget, and it is measured rather than hoped for.
///
/// `*` stays inside one folder, `**` crosses them: the two forms a rules file's
/// `paths:` use (code.claude.com/docs/en/memory).
fn rule_glob_matches(pattern: &[u8], path: &[u8]) -> bool {
    if let Some(rest) = pattern.strip_prefix(b"**") {
        return (0..=path.len()).any(|i| rule_glob_matches(rest, &path[i..]));
    }
    match pattern.split_first() {
        None => path.is_empty(),
        Some((b'*', rest)) => (0..=path.len())
            .take_while(|&i| !path[..i].contains(&b'/'))
            .any(|i| rule_glob_matches(rest, &path[i..])),
        Some((c, rest)) => path
            .split_first()
            .is_some_and(|(p, tail)| p == c && rule_glob_matches(rest, tail)),
    }
}

/// A rules file loads when a file its `paths:` name is opened, and
/// `research-gate.sh` asks the same globs. A source file only `arch-errors.md`
/// names loads no subsystem rule and is never gated: 17 files stood so on
/// 2026-12-22, `model/canonical.rs` among them, each added after the globs were
/// written. The reverse is as quiet: a glob that matches nothing never loads.
#[test]
fn every_source_file_has_a_subsystem_rule_and_every_glob_a_file() {
    for (pattern, path, want) in [
        ("src/a/**", "src/a/b/c.rs", true),
        ("src/a/*_x.rs", "src/a/b_x.rs", true),
        ("src/a/*.rs", "src/a/b/c.rs", false),
        ("vendor/candle*/**", "vendor/candle-core/x.rs", true),
        ("src/ab.rs", "src/a.rs", false),
    ] {
        let got = rule_glob_matches(pattern.as_bytes(), path.as_bytes());
        assert_eq!(got, want, "{pattern} on {path}");
    }

    fn walk(dir: &std::path::Path, visit: &mut dyn FnMut(&std::path::Path)) {
        for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let p = e.path();
            if !p.is_dir() {
                visit(&p);
            } else if !matches!(
                p.file_name().and_then(|n| n.to_str()),
                Some("target" | "node_modules")
            ) {
                walk(&p, visit);
            }
        }
    }
    let root = repo_root();
    let relative = |p: &std::path::Path| -> String {
        let p = p.strip_prefix(&root).expect("under the root");
        p.to_string_lossy().replace('\\', "/")
    };

    // (rules file, glob)
    let mut globs: Vec<(String, String)> = Vec::new();
    for e in std::fs::read_dir(root.join(".claude/rules")).expect(".claude/rules") {
        let p = e.expect("dir entry").path();
        let text = std::fs::read_to_string(&p).expect("rules file");
        let Some((frontmatter, _)) = text
            .strip_prefix("---\n")
            .and_then(|r| r.split_once("\n---"))
        else {
            continue;
        };
        for line in frontmatter.lines() {
            if let Some(g) = line
                .trim()
                .strip_prefix("- \"")
                .and_then(|g| g.strip_suffix('"'))
            {
                globs.push((relative(&p), g.to_string()));
            }
        }
    }
    assert!(globs.len() > 80, "only {} globs read", globs.len());

    let mut dead = Vec::new();
    for (rule, glob) in &globs {
        let fixed = &glob[..glob.find('*').unwrap_or(glob.len())];
        let from = root.join(&fixed[..fixed.rfind('/').map_or(0, |i| i + 1)]);
        let mut hit = false;
        walk(&from, &mut |p| {
            hit = hit || rule_glob_matches(glob.as_bytes(), relative(p).as_bytes());
        });
        if !hit {
            dead.push(format!("{rule}: {glob}"));
        }
    }
    assert!(
        dead.is_empty(),
        "globs that match no file, so never load:\n{}",
        dead.join("\n")
    );

    let mut ungoverned = Vec::new();
    walk(&root.join("src"), &mut |p| {
        let path = relative(p);
        let governed = globs.iter().any(|(rule, g)| {
            rule.contains("/arch-")
                && !rule.ends_with("arch-errors.md")
                && rule_glob_matches(g.as_bytes(), path.as_bytes())
        });
        if path.ends_with(".rs") && !governed {
            ungoverned.push(path);
        }
    });
    assert!(
        ungoverned.is_empty(),
        "no subsystem rule loads for these: add each to the `paths:` of the \
         .claude/rules/arch-*.md that names it (or its neighbours):\n{}",
        ungoverned.join("\n")
    );
}

/// `CLAUDE.md` carried "Total frontend size target: < 200KB" for a long time
/// while the real figure was ~1044 KB — 5.6x out, and nothing ever compared the
/// two. A number nobody checks stops being a budget and becomes decoration.
///
/// This is a regression budget with headroom, not a goal: it should fail when
/// something large is added (a vendored library, an inlined asset), not on
/// ordinary growth. Raise it deliberately, with the new figure in `CLAUDE.md`.
#[test]
fn frontend_payload_stays_within_budget() {
    // What a browser fetches on first paint. Locales are excluded: English is
    // loaded as the fallback and the reader's own beside it, never the other 19.
    const PAYLOAD_BUDGET_KB: u64 = 1400;
    // 120 until 2026-12-24: 1,619 short texts, all in use, stood at 122.
    const LOCALE_BUDGET_KB: u64 = 135;

    let root = repo_root().join("frontend");
    let mut payload: u64 = 0;
    let mut stack = vec![root.clone()];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for e in rd.filter_map(|e| e.ok()) {
            let p = e.path();
            if p.is_dir() {
                // i18n is measured separately — one file is fetched, not all 21.
                if p.file_name().is_some_and(|n| n == "i18n") {
                    continue;
                }
                stack.push(p);
                continue;
            }
            let is_payload = p
                .extension()
                .and_then(|x| x.to_str())
                .is_some_and(|x| matches!(x, "js" | "css" | "html"));
            if is_payload {
                payload += std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
            }
        }
    }
    let payload_kb = payload / 1024;
    assert!(
        payload_kb > 200,
        "measured only {payload_kb} KB — the layout moved and this checks nothing"
    );
    assert!(
        payload_kb <= PAYLOAD_BUDGET_KB,
        "frontend payload is {payload_kb} KB, over the {PAYLOAD_BUDGET_KB} KB budget.\n\
         Something large was added — check for a vendored library or an inlined asset.\n\
         If the growth is intended, raise the budget here AND update the figure in CLAUDE.md."
    );

    let en = root.join("i18n/en.json");
    let locale_kb = std::fs::metadata(&en).map(|m| m.len()).unwrap_or(0) / 1024;
    assert!(
        locale_kb <= LOCALE_BUDGET_KB,
        "en.json is {locale_kb} KB, over the {LOCALE_BUDGET_KB} KB budget — \
         English is fetched on every page load as the fallback, so this is payload too."
    );
}

/// What `future_work_shape_problems` allows. An open entry is its current state
/// (heading, `P` line, what remains, the next step); a closed item is a line.
const FUTURE_WORK_ENTRY_MOST_LINES: usize = 90;
const FUTURE_WORK_CLOSED_LINES_PER_ITEM: usize = 3;
const FUTURE_WORK_PRIORITIES_MOST_CHARS: usize = 6_000;

/// Every way `docs/FUTURE_WORK.md` has outgrown being a ranked list, as one
/// message each. Empty when the file keeps its shape.
fn future_work_shape_problems(text: &str) -> Vec<String> {
    let lines: Vec<&str> = text.lines().collect();
    let find = |h: &str| lines.iter().position(|l| *l == h);
    let (Some(prio), Some(open), Some(decided), Some(closed)) = (
        find("## ▶ PRIORITIES — read this first"),
        find("## Open items"),
        find("## Decided — not doing"),
        find("## Closed"),
    ) else {
        return vec!["a section heading changed: PRIORITIES, Open items, Decided or Closed".into()];
    };
    let mut problems = Vec::new();
    let prio_chars: usize = lines[prio..open]
        .iter()
        .map(|l| l.chars().count() + 1)
        .sum();
    if prio_chars > FUTURE_WORK_PRIORITIES_MOST_CHARS {
        problems.push(format!(
            "§ PRIORITIES is {prio_chars} characters (most {FUTURE_WORK_PRIORITIES_MOST_CHARS}): \
             rewrite the ONE ranked list in place and move the old text to the archive"
        ));
    }
    let mut i = open;
    while i < decided {
        if !lines[i].starts_with("#### ") {
            i += 1;
            continue;
        }
        let mut end = i + 1;
        while end < decided && !lines[end].starts_with("#### ") && !lines[end].starts_with("### ") {
            end += 1;
        }
        let mut last = end;
        while last > i + 1 && lines[last - 1].trim().is_empty() {
            last -= 1;
        }
        let status = lines.get(i + 1).copied().unwrap_or("");
        if !(status.starts_with("`P") && status[2..].starts_with(|c: char| c.is_ascii_digit())) {
            problems.push(format!(
                "{}: no `P<n>` status line under the heading",
                lines[i]
            ));
        }
        if last - i > FUTURE_WORK_ENTRY_MOST_LINES {
            problems.push(format!(
                "{}: {} lines (most {FUTURE_WORK_ENTRY_MOST_LINES}) — keep its current state, \
                 move the history to the archive",
                lines[i],
                last - i
            ));
        }
        i = end;
    }
    let mut i = closed;
    while i < lines.len() {
        if !lines[i].starts_with("- ") {
            i += 1;
            continue;
        }
        let mut end = i + 1;
        while end < lines.len() && lines[end].starts_with("  ") {
            end += 1;
        }
        let items = lines[i..end]
            .iter()
            .map(|l| l.matches(" · ").count())
            .sum::<usize>()
            + 1;
        if end - i > FUTURE_WORK_CLOSED_LINES_PER_ITEM * items {
            problems.push(format!(
                "§ Closed, line {}: {} lines for {items} item(s) — one line each; the entry's \
                 history goes to the archive",
                i + 1,
                end - i
            ));
        }
        i = end;
    }
    problems
}

/// `docs/FUTURE_WORK.md` stays a ranked list, not a history.
///
/// It was rebuilt on 2026-10-02 from a 1.2 MB document and had grown back to
/// 1.8 MB by 2026-12-21: § PRIORITIES was 58 KB of stacked dated orders, 22
/// open entries ran 150-450 lines, and § Closed — "one line" by the file's own
/// rule — averaged 14 lines an item. Sessions read entries by number, so every
/// line of history is context paid on every later turn. The bodies moved word
/// for word to the archive; this keeps them there.
#[test]
fn future_work_stays_a_ranked_list_not_a_history() {
    let text = std::fs::read_to_string(repo_root().join("docs/FUTURE_WORK.md"))
        .expect("docs/FUTURE_WORK.md");
    let problems = future_work_shape_problems(&text);
    assert!(
        problems.is_empty(),
        "docs/FUTURE_WORK.md:\n  {}",
        problems.join("\n  ")
    );
}

/// The shape check sees each way the file has grown before.
#[test]
fn the_future_work_shape_check_catches_each_kind_of_growth() {
    let entry = |n: usize, body: usize| {
        format!(
            "#### #{n} — t\n`P2` · a · **OPEN** — 12-21\n{}\n",
            "x\n".repeat(body)
        )
    };
    let doc = |prio: &str, open: &str, closed: &str| {
        format!(
            "## ▶ PRIORITIES — read this first\n{prio}\n## Open items\n### S\n{open}\n\
             ## Decided — not doing\n- d\n## Closed\n{closed}\n"
        )
    };
    let good = doc(
        "ranked",
        &entry(1, 10),
        "- #2 — fixed\n- #3 a · #4 b · #5 c\n  d\n  e\n  f\n",
    );
    assert!(
        future_work_shape_problems(&good).is_empty(),
        "{:?}",
        future_work_shape_problems(&good)
    );

    let long_entry = doc(
        "ranked",
        &entry(1, FUTURE_WORK_ENTRY_MOST_LINES),
        "- #2 — fixed\n",
    );
    assert_eq!(
        future_work_shape_problems(&long_entry).len(),
        1,
        "a history-length entry"
    );

    let no_status = doc("ranked", "#### #1 — t\nbody\n", "- #2 — fixed\n");
    assert_eq!(
        future_work_shape_problems(&no_status).len(),
        1,
        "an entry without its P line"
    );

    let long_closed = doc(
        "ranked",
        &entry(1, 3),
        &format!("- #2 — fixed\n{}", "  more\n".repeat(5)),
    );
    assert_eq!(
        future_work_shape_problems(&long_closed).len(),
        1,
        "a closed item's paragraph"
    );

    let stacked = doc(
        &"an older order\n".repeat(500),
        &entry(1, 3),
        "- #2 — fixed\n",
    );
    assert_eq!(
        future_work_shape_problems(&stacked).len(),
        1,
        "stacked dated orders"
    );
}

/// The instructions Claude Code loads are measured, like the frontend payload.
///
/// A path-scoped rules file (`paths:` frontmatter) loads into the session AND
/// every subagent the moment one file it governs is read, and Claude Code
/// passes only the first 40,000 characters of one to a 200K-context model
/// (code.claude.com/docs/en/memory). By 2026-11-29 four had grown to 58-81K
/// characters of evidence that belongs in `docs/invariants/`, and a median
/// session loaded 332 KB of them (`.claude/logs/instructions-loaded.jsonl`).
/// A file is a heading, a short statement and a pointer per rule
/// (`.claude/rules/learn.md` § "Where a rule lives"); this keeps it so.
#[test]
fn every_rules_file_stays_within_its_budget() {
    // Under the 40,000-character cap with room to spare, so no model sees a cut
    // copy; raise it only by moving evidence out first.
    const PATH_SCOPED_BUDGET_CHARS: usize = 25_000;
    // CLAUDE.md plus every unscoped rules file: loaded by every session and
    // every subagent that does not omit CLAUDE.md.
    const ALWAYS_ON_BUDGET_CHARS: usize = 55_000;

    let root = repo_root();
    let mut scoped = Vec::new();
    let mut always_on = std::fs::read_to_string(root.join("CLAUDE.md"))
        .expect("CLAUDE.md")
        .chars()
        .count();
    let mut over = Vec::new();
    for e in std::fs::read_dir(root.join(".claude/rules")).expect(".claude/rules") {
        let p = e.expect("dir entry").path();
        if p.extension().and_then(|x| x.to_str()) != Some("md") {
            continue;
        }
        let text = std::fs::read_to_string(&p).expect("rules file");
        let chars = text.chars().count();
        let frontmatter = text
            .strip_prefix("---\n")
            .and_then(|rest| rest.split_once("\n---"))
            .map(|(fm, _)| fm)
            .unwrap_or("");
        if frontmatter
            .lines()
            .any(|l| l.trim_start().starts_with("paths:"))
        {
            scoped.push(p.clone());
            if chars > PATH_SCOPED_BUDGET_CHARS {
                over.push(format!("{} ({chars} chars)", p.display()));
            }
        } else {
            always_on += chars;
        }
    }
    assert!(
        scoped.len() >= 9,
        "only {} path-scoped rules files found — the frontmatter test no longer matches \
         and this budget checks nothing",
        scoped.len()
    );
    assert!(
        over.is_empty(),
        "path-scoped rules files over {PATH_SCOPED_BUDGET_CHARS} characters:\n  {}\n\
         Keep each rule to its heading, a short statement and its `→ docs/invariants/…` \
         pointer; move measurements and history into the invariants file.",
        over.join("\n  ")
    );
    assert!(
        always_on <= ALWAYS_ON_BUDGET_CHARS,
        "CLAUDE.md plus the unscoped rules files are {always_on} characters, over the \
         {ALWAYS_ON_BUDGET_CHARS} budget. Move what only one subsystem or one procedure \
         needs into a path-scoped rule, a skill or a document it points to."
    );
}

/// Every setting a user can put in `config.toml` appears in the reference.
///
/// 16 were missing when this was first measured (2026-08-09) — reachability
/// controls, the idle-unload timer, the cross-pool sharing flags, anchor mode.
/// A settings reference is only useful if a reader can conclude that a setting
/// they cannot find does not exist, and that conclusion was wrong for one option
/// in nine.
///
/// Only leaf scalars are checked: section structs are documented as headings,
/// and `OperationalParams` is a derived view rather than something anyone writes
/// in a file. A field marked `#[serde(skip)]` is not a setting either — no file
/// can hold it (`UpdateConfig::off_for_this_process`, the `--no-update-check`
/// flag, is the example) — so it is skipped, and listing it in a table of
/// file options would tell a reader to write something that is ignored.
#[test]
fn every_config_setting_is_documented() {
    let root = repo_root();
    let doc = std::fs::read_to_string(root.join("docs/book/src/configuration/reference.md"))
        .expect("read config reference");

    // Structs that are not written by hand into config.toml. `StartOverrides`
    // records what the command line and environment set above the file, each
    // already documented under the setting it overrides.
    let skip_structs = ["OperationalParams", "CustomProvider", "StartOverrides"];

    let mut missing: Vec<String> = Vec::new();
    let mut checked = 0;
    let cfg_dir = root.join("src/config");
    let Ok(rd) = std::fs::read_dir(&cfg_dir) else {
        panic!("src/config unreadable");
    };
    for e in rd.filter_map(|e| e.ok()) {
        let p = e.path();
        if !p.extension().is_some_and(|x| x == "rs") {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&p) else {
            continue;
        };
        let mut current = String::new();
        let mut in_tests = false;
        // Set by a `#[serde(skip)]` above the next field: not a file setting.
        let mut not_in_files = false;
        for line in text.lines() {
            let l = line.trim();
            if l.starts_with("#[cfg(test)]") {
                in_tests = true;
            }
            if in_tests {
                continue;
            }
            if let Some(attr) = l.strip_prefix("#[serde(") {
                // Exact arguments: `skip_serializing_if` still reads the file.
                if attr
                    .trim_end_matches(")]")
                    .split(',')
                    .any(|a| matches!(a.trim(), "skip" | "skip_deserializing"))
                {
                    not_in_files = true;
                }
                continue;
            }
            if let Some(rest) = l.strip_prefix("pub struct ") {
                current = rest
                    .split(|c: char| !c.is_alphanumeric() && c != '_')
                    .next()
                    .unwrap_or("")
                    .to_string();
                continue;
            }
            let Some(rest) = l.strip_prefix("pub ") else {
                continue;
            };
            let Some((name, ty)) = rest.split_once(':') else {
                continue;
            };
            let name = name.trim();
            let ty = ty.trim().trim_end_matches(',');
            if std::mem::take(&mut not_in_files) {
                continue;
            }
            if current.is_empty() || skip_structs.contains(&current.as_str()) {
                continue;
            }
            // Leaf scalars only — a struct-typed field is a section heading.
            let core = ty
                .replace("Option<", "")
                .replace("Vec<", "")
                .replace('>', "");
            let is_scalar = matches!(
                core.as_str(),
                "bool"
                    | "String"
                    | "PathBuf"
                    | "usize"
                    | "u8"
                    | "u16"
                    | "u32"
                    | "u64"
                    | "i32"
                    | "i64"
                    | "f32"
                    | "f64"
            );
            if !is_scalar {
                continue;
            }
            checked += 1;
            if !doc.contains(&format!("`{name}`")) {
                missing.push(format!("{current}.{name}"));
            }
        }
    }

    assert!(
        checked > 100,
        "only {checked} settings scanned — the config layout moved and this checks nothing"
    );
    missing.sort();
    missing.dedup();
    assert!(
        missing.is_empty(),
        "{} config setting(s) are not in docs/book/src/configuration/reference.md:\n  {}\n\
         A reference is only useful if a setting a reader cannot find does not exist.",
        missing.len(),
        missing.join("\n  ")
    );
}

/// The async Python client exposes everything the sync one does.
///
/// Two of them drifted: `generate-code` and `join` — the `swarmpool://` invite
/// flow — shipped in the sync client and never reached the async one, so an
/// async user simply could not use invite codes (logged as deferred in the sweep
/// log, found still open 2026-08-09).
///
/// Only parity is checked. Which endpoints the SDK wraps at all is a product
/// decision; the two clients disagreeing is always a mistake.
#[test]
fn the_two_python_clients_wrap_the_same_endpoints() {
    let root = repo_root().join("python/swarmllm_client");
    let Ok(rd) = std::fs::read_dir(&root) else {
        panic!("python client dir unreadable");
    };

    let mut sync = String::new();
    let mut asyncc = String::new();
    for e in rd.filter_map(|e| e.ok()) {
        let p = e.path();
        if !p.extension().is_some_and(|x| x == "py") {
            continue;
        }
        let Ok(t) = std::fs::read_to_string(&p) else {
            continue;
        };
        if p.file_name().is_some_and(|n| n == "async_client.py") {
            asyncc.push_str(&t);
        } else {
            sync.push_str(&t);
        }
    }

    // Endpoint path literals, as the clients write them.
    let paths = |txt: &str| -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        for (i, _) in txt.match_indices("\"/api/") {
            let rest = &txt[i + 1..];
            if let Some(end) = rest.find('"') {
                out.insert(rest[..end].to_string());
            }
        }
        out
    };
    let s = paths(&sync);
    let a = paths(&asyncc);
    assert!(
        s.len() > 20,
        "parsed only {} endpoints from the sync client — the layout moved",
        s.len()
    );

    let only_sync: Vec<&String> = s.difference(&a).collect();
    let only_async: Vec<&String> = a.difference(&s).collect();
    assert!(
        only_sync.is_empty() && only_async.is_empty(),
        "the Python clients have drifted.\n  only in sync:  {:?}\n  only in async: {:?}\n\
         Whichever gained an endpoint, the other needs it too.",
        only_sync,
        only_async
    );
}

/// Every way of sending a message to a model counts it.
///
/// `requests_made` backs a dashboard tile reading "messages you've sent to AI
/// models". It was incremented by the chat and Anthropic endpoints only, so the
/// Responses API and MCP — both first-class ways in, and MCP is how the node is
/// driven from Claude Code — left it at zero forever.
///
/// A middleware over the generation routes would be the obvious choke point and
/// is wrong: `/mcp` also carries the SSE channel and `tools/list` handshakes,
/// none of which is a message to a model. So the call belongs at each real
/// entry, and this checks they all have it.
#[test]
fn every_model_facing_entry_point_counts_the_request() {
    let root = repo_root();
    let entries = [
        ("src/api/openai/mod.rs", "chat completions"),
        ("src/api/anthropic/mod.rs", "Anthropic messages"),
        ("src/api/openai/responses/mod.rs", "Responses API"),
        ("src/api/mcp/tools.rs", "MCP tools"),
    ];
    let mut missing: Vec<String> = Vec::new();
    for (rel, what) in entries {
        let Ok(text) = std::fs::read_to_string(root.join(rel)) else {
            missing.push(format!("{rel} ({what}) — unreadable"));
            continue;
        };
        if !text.contains("increment_requests_made") {
            missing.push(format!("{rel} ({what})"));
        }
    }
    assert!(
        missing.is_empty(),
        "these send messages to a model without counting them, so the dashboard \
         under-reports for anyone using them:\n  {}",
        missing.join("\n  ")
    );
}

/// Find database calls that run INLINE in a dispatch-loop body.
///
/// Spawned regions are masked out first: work handed to `tokio::spawn` or
/// `spawn_blocking` does not hold the loop, which is the whole point. Anything
/// left is a call the single consumer of `network_out` waits for.
///
/// Fail-closed on the method name — only `clone` (an `Arc` bump, not I/O) is
/// allowed — so a database method added later is caught without anyone
/// remembering to extend a list.
fn inline_db_calls(body: &str) -> Vec<String> {
    // Mask `tokio::spawn(..)` / `spawn_blocking(..)` argument spans, keeping
    // byte offsets and line count stable so `statements()` still lines up.
    let bytes: Vec<char> = body.chars().collect();
    let mut masked: Vec<char> = bytes.clone();
    let mut i = 0usize;
    while i < bytes.len() {
        let rest: String = bytes[i..(i + 24).min(bytes.len())].iter().collect();
        if rest.starts_with("tokio::spawn(")
            || rest.starts_with("spawn_blocking(")
            || rest.starts_with("tokio::task::spawn_blocking(")
        {
            let open = i + rest.find('(').unwrap();
            let (mut depth, mut j) = (0i32, open);
            while j < bytes.len() {
                match bytes[j] {
                    '(' => depth += 1,
                    ')' => {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                    _ => {}
                }
                j += 1;
            }
            for c in masked.iter_mut().take(j.min(bytes.len())).skip(i) {
                if *c != '\n' {
                    *c = ' ';
                }
            }
            i = j;
            continue;
        }
        i += 1;
    }
    let masked: String = masked.into_iter().collect();

    let mut hits = Vec::new();
    for (line, stmt) in statements(&masked) {
        // `statements` joins rustfmt-wrapped chains, so `shared_state\n.db\n
        // .put_json(..)` reads back as one string — the wrapped form is the
        // ordinary one at this indentation depth.
        let flat = stmt.replace(char::is_whitespace, "");
        let mut from = 0usize;
        while let Some(k) = flat[from..].find(".db.") {
            let at = from + k + ".db.".len();
            let method: String = flat[at..]
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            if !method.is_empty() && method != "clone" {
                hits.push(format!("line {line}: .db.{method}(…)"));
            }
            from = at;
        }
        // A store wrapped around the database is database I/O too: its only
        // methods are reads and writes. `NicknameStore::new(shared_state.db
        // .clone())` then `store.put_record(..)` ran inline for months because
        // the `.db.` scan above sees only `clone` in it (2026-09-24).
        if flat.contains("Store::new(") && flat.contains(".db.clone()") {
            hits.push(format!("line {line}: a database-backed store used inline"));
        }
    }
    hits
}

/// The dispatch loop must never wait on the database.
///
/// `dispatch_network_messages` is the ONLY consumer of `network_out`, which
/// carries gossip and every inbound `LayerForward` / `LayerResult` /
/// `StreamingToken` / `RemoteGenerateRequest`. redb permits one write
/// transaction at a time, and a blocking call does not even yield to the
/// runtime — so a `db.put_json(..)` here stops the node receiving *anything*
/// for as long as another subsystem holds the write lock.
///
/// That is gotcha #74's contract ("blocking it kills the node's
/// responsiveness") and `docs/FUTURE_WORK.md` #90 is what it looks like in the
/// field: 33-45 minutes of total inbound silence, twice, on a node reporting
/// itself healthy. Three such calls were found on 2026-09-19 and moved off the
/// loop. An `.await` audit does not catch these — that is why this scans for
/// the call rather than for the wait.
#[test]
fn the_dispatch_loop_never_waits_on_the_database() {
    let src =
        std::fs::read_to_string("src/daemon/dispatch/mod.rs").expect("dispatch/mod.rs is missing");
    let body = fn_body(&src, "pub(crate) async fn dispatch_network_messages(")
        .expect("dispatch_network_messages not found — did the signature change?");

    let hits = inline_db_calls(body);
    assert!(
        hits.is_empty(),
        "these database calls run inline in the dispatch loop, so the node stops \
         receiving every inbound message while they wait:\n  {}\n\nHand the work \
         to a spawned task (see `record_peer_credit_transaction`), or to \
         `spawn_blocking` when it is pure I/O the loop does not need the result \
         of.",
        hits.join("\n  ")
    );
}

/// `verify_shard` calls in `src` that do not sit inside a `spawn_blocking`
/// closure. Works on whitespace-flattened text, so a call rustfmt wrapped onto
/// its own line (`self.shard_store\n    .verify_shard(`) is still seen.
fn verify_shard_calls_outside_the_blocking_pool(src: &str) -> Vec<String> {
    let flat = src.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut hits = Vec::new();
    let mut from = 0;
    while let Some(at) = flat[from..].find(".verify_shard(") {
        let at = from + at;
        from = at + 1;
        let window = &flat[at.saturating_sub(800)..at];
        if !window.contains("spawn_blocking(") {
            hits.push(flat[at.saturating_sub(80)..(at + 40).min(flat.len())].to_string());
        }
    }
    hits
}

/// Hashing a whole shard is a single-threaded BLAKE3 pass over hundreds of MB.
/// On the network event loop it stalls every ping, gossip message and tensor
/// forward of any split this node serves: 206 ms for a 533 MB part, measured
/// with `examples/split_rig.sh fetch` against v0.3.205 (FUTURE_WORK #108). The
/// network manager hashes on the blocking pool and posts the verdict back.
#[test]
fn the_network_loop_never_hashes_a_shard_inline() {
    let mut hits = Vec::new();
    for path in walk_rs_files("src/network/manager") {
        let src = std::fs::read_to_string(&path).unwrap();
        for hit in verify_shard_calls_outside_the_blocking_pool(&src) {
            hits.push(format!("{path}: …{hit}…"));
        }
    }
    assert!(
        hits.is_empty(),
        "a shard is hashed on the network event loop — move it into \
         `tokio::task::spawn_blocking` and post the verdict back \
         (`requests.rs::finish_p2p_shard`):\n  {}",
        hits.join("\n  ")
    );
}

#[test]
fn the_inline_hash_scan_catches_a_planted_call() {
    let inline =
        "if let Err(e) = self.shard_store.verify_shard(&m, &info, OnMismatch::Quarantine) {";
    assert_eq!(
        verify_shard_calls_outside_the_blocking_pool(inline).len(),
        1
    );
    let wrapped =
        "if let Err(e) = self\n        .shard_store\n        .verify_shard(\n            &m,";
    assert_eq!(
        verify_shard_calls_outside_the_blocking_pool(wrapped).len(),
        1,
        "the rustfmt-wrapped shape must be seen too (gotcha #413)"
    );
    let off_loop = "let outcome = tokio::task::spawn_blocking(move || {\n    store.verify_shard(&m, &info, q)\n});";
    assert!(verify_shard_calls_outside_the_blocking_pool(off_loop).is_empty());
}

/// `.write_chunk(` calls in `src`'s production code outside
/// `fn write_received_chunk` — the one place a part's received chunk is
/// written, on the blocking pool (#619). Whitespace is flattened first, so a
/// call rustfmt wrapped is seen (gotcha #413).
fn chunk_writes_outside_the_one_writer(src: &str) -> Vec<String> {
    let mut text = production_code(src);
    if let Some(start) = text.find("fn write_received_chunk(") {
        let end = text[start..]
            .find("\n    }\n")
            .map_or(text.len(), |i| start + i);
        text.replace_range(start..end, "");
    }
    let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
    flat.match_indices(".write_chunk(")
        .map(|(at, _)| flat[at.saturating_sub(80)..(at + 40).min(flat.len())].to_string())
        .collect()
}

/// A part's chunk written on the network event loop waited 100-400 ms on the
/// disk while the kernel flushed dirty pages, with every ping, gossip message
/// and split token of the node behind it (`DIAG: network event loop stalled
/// arm=…reply:ShardData`, both of this project's nodes, FUTURE_WORK #619). One
/// function writes a received chunk, on the blocking pool, and posts the
/// completion back (`requests.rs::write_received_chunk`).
#[test]
fn the_network_loop_never_writes_a_chunk_inline() {
    let mut hits = Vec::new();
    for path in walk_rs_files("src/network/manager") {
        let src = std::fs::read_to_string(&path).unwrap();
        for hit in chunk_writes_outside_the_one_writer(&src) {
            hits.push(format!("{path}: …{hit}…"));
        }
    }
    assert!(
        hits.is_empty(),
        "a part's chunk is written outside `write_received_chunk` — hand it to \
         that function, which writes it on the blocking pool:\n  {}",
        hits.join("\n  ")
    );
}

#[test]
fn the_inline_chunk_write_scan_catches_a_planted_call() {
    let inline = "impl M {\n    fn arm(&mut self) {\n        self.shard_store.write_chunk(&m, i, o, &d);\n    }\n}\n";
    assert_eq!(chunk_writes_outside_the_one_writer(inline).len(), 1);
    let wrapped = "impl M {\n    fn arm(&mut self) {\n        if let Err(e) = self\n            .shard_store\n            .write_chunk(\n                &m,\n    }\n}\n";
    assert_eq!(
        chunk_writes_outside_the_one_writer(wrapped).len(),
        1,
        "the rustfmt-wrapped shape must be seen too (gotcha #413)"
    );
    let the_writer = "impl M {\n    fn write_received_chunk(&mut self) {\n        store.write_chunk(&m, i, o, &d)\n    }\n    fn after(&mut self) {}\n}\n";
    assert!(chunk_writes_outside_the_one_writer(the_writer).is_empty());
    let after_the_writer = format!("{the_writer}impl N {{\n    fn arm(&mut self) {{\n        s.write_chunk(&m, i, o, &d);\n    }}\n}}\n");
    assert_eq!(
        chunk_writes_outside_the_one_writer(&after_the_writer).len(),
        1,
        "only the writer's own body is excused"
    );
}

/// Each `process::exit` / `.exec()` in `src` whose previous few lines do not
/// write the queued log first (`logging::flush_before_exit`). Line-based on
/// purpose: neither call is a dotted path rustfmt splits before its name, and a
/// wrapped `.exec()` still sits on a line of its own.
fn exits_without_a_log_flush(src: &str) -> Vec<String> {
    let lines: Vec<&str> = src.lines().collect();
    let mut hits = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        let code = line.split("//").next().unwrap_or("");
        if !(code.contains("process::exit(") || code.contains(".exec()")) {
            continue;
        }
        let before = &lines[i.saturating_sub(4)..i];
        if !before.iter().any(|l| l.contains("flush_before_exit()")) {
            hits.push(format!("line {}: {}", i + 1, line.trim()));
        }
    }
    hits
}

/// #619: the daemon's log lines are written by a thread of their own
/// (`swarmllm::logging`), so a runtime thread that logs — the network loop —
/// never waits for the disk; it stalled 181-202 ms on arms that touch the disk
/// only through a log line. Both of the daemon's layers must hand their lines
/// to that thread, and every way the daemon ends or execs must write what it
/// still holds first, or the last lines before an update restart are lost.
#[test]
fn the_daemons_log_is_written_by_its_own_thread_and_flushed_before_it_ends() {
    let main = std::fs::read_to_string("src/main.rs").unwrap();
    let flat = main.split_whitespace().collect::<Vec<_>>().join(" ");
    for needed in [
        "start_writer_thread()",
        ".with_writer(swarmllm::logging::WindowWriter)",
        ".with_writer(swarmllm::logging::FileWriter)",
    ] {
        assert!(
            flat.contains(needed),
            "src/main.rs's `init_tracing` no longer has `{needed}` — the daemon's log \
             lines must go through `swarmllm::logging`'s writer thread"
        );
    }
    let mut hits = Vec::new();
    for path in walk_rs_files("src") {
        // A client command writes where it logs; a model process and the
        // launcher have no writer thread.
        let client = path.starts_with("src/cli/") && path != "src/cli/run.rs";
        if client || path.starts_with("src/bin/") || path.ends_with("model_worker.rs") {
            continue;
        }
        let src = production_code(&std::fs::read_to_string(&path).unwrap());
        for hit in exits_without_a_log_flush(&src) {
            hits.push(format!("{path}: {hit}"));
        }
    }
    assert!(
        hits.is_empty(),
        "the daemon ends or execs without writing its queued log lines — call \
         `crate::logging::flush_before_exit()` just before:\n  {}",
        hits.join("\n  ")
    );
}

#[test]
fn the_log_flush_scan_catches_a_planted_exit() {
    let bare = "fn f() {\n    tracing::info!(\"bye\");\n    std::process::exit(0);\n}\n";
    assert_eq!(exits_without_a_log_flush(bare).len(), 1);
    let exec = "fn f() {\n    close_inherited_at_exec();\n    replacement_command(exe, &args)\n        .exec()\n}\n";
    assert_eq!(
        exits_without_a_log_flush(exec).len(),
        1,
        "a wrapped exec too"
    );
    let flushed = "fn f() {\n    crate::logging::flush_before_exit();\n    close_inherited_at_exec();\n    replacement_command(exe, &args).exec()\n}\n";
    assert!(exits_without_a_log_flush(flushed).is_empty());
    let comment = "fn f() {\n    // std::process::exit(0) would lose the log\n}\n";
    assert!(exits_without_a_log_flush(comment).is_empty());
}

/// The scanner above finds nothing today, which is indistinguishable from a
/// scanner that cannot find anything — so plant the violation it exists to
/// catch, including the rustfmt-wrapped shape that blinded six earlier guards
/// (gotcha #413).
#[test]
fn the_dispatch_db_scan_catches_a_planted_blocking_call() {
    let inline = r#"
    loop {
        match msg {
            SwarmMessage::Thing(t) => {
                let _ = shared_state.db.put_json("tree", &k, &t);
            }
        }
    }
"#;
    assert_eq!(
        inline_db_calls(inline).len(),
        1,
        "a plain inline db call must be caught"
    );

    let wrapped = r#"
    loop {
        if let Err(e) = shared_state
            .db
            .put_json(crate::credit::ledger::TREE_TRANSACTIONS, &key, &tx)
        {
            warn(e);
        }
    }
"#;
    assert_eq!(
        inline_db_calls(wrapped).len(),
        1,
        "a rustfmt-wrapped chain must be caught — this is the shape that has \
         blinded guards before"
    );

    // A store wrapped around the database — the nickname persist's shape,
    // which the `.db.` scan alone read as a harmless `clone`.
    let wrapped_store = r#"
    loop {
        let store = crate::identity::nickname::NicknameStore::new(
            shared_state.db.clone(),
        );
        let _ = store.put_record(record);
    }
"#;
    assert_eq!(
        inline_db_calls(wrapped_store).len(),
        1,
        "a database-backed store built and used inline must be caught"
    );

    // Spawned work is fine, and must NOT be reported.
    let spawned = r#"
    loop {
        let db = shared_state.db.clone();
        tokio::task::spawn_blocking(move || {
            let _ = db.put_json("hf_sources", &key, &source);
        });
        tokio::spawn(async move {
            let _ = st.db.put_json("tree", &k, &v);
        });
    }
"#;
    assert!(
        inline_db_calls(spawned).is_empty(),
        "work handed to a spawned task does not hold the loop: {:?}",
        inline_db_calls(spawned)
    );
}

/// No DashMap guard may be held across an `.await`, and clippy is what enforces
/// it — so the configuration that makes clippy able to must stay in place.
///
/// A DashMap guard is a shard lock that clippy's `await_holding_lock` does not
/// recognise, and dashmap 6's writer PARKS ITS OS THREAD, with no timeout, until
/// every reader of the shard is gone. Nine sites held one across an await
/// (2026-09-24), among them `hf_sources` `Ref`s across HuggingFace calls that
/// retry for minutes while the message dispatcher — the network's only inbound
/// consumer — inserts into that map inline: `docs/FUTURE_WORK.md` #90's
/// signature. `clippy.toml`'s `await-holding-invalid-types` found all nine the
/// moment it was configured (checked by planting a violation, which it
/// reported); CI's clippy runs `-D warnings`, so a tenth fails the build.
#[test]
fn clippy_refuses_a_dashmap_guard_held_across_an_await() {
    let config = std::fs::read_to_string(repo_root().join("clippy.toml"))
        .expect("clippy.toml is gone — the DashMap await lint went with it");
    let listed = config
        .split("await-holding-invalid-types")
        .nth(1)
        .expect("clippy.toml no longer configures await-holding-invalid-types");
    for guard in [
        "dashmap::mapref::one::Ref",
        "dashmap::mapref::one::RefMut",
        "dashmap::mapref::multiple::RefMulti",
        "dashmap::mapref::entry::Entry",
        "dashmap::iter::Iter",
        "dashmap::setref::one::Ref",
    ] {
        assert!(
            listed.contains(&format!("\"{guard}\"")),
            "clippy.toml no longer forbids holding `{guard}` across an await"
        );
    }
    let ci =
        std::fs::read_to_string(repo_root().join(".github/workflows/ci.yml")).expect("read ci.yml");
    assert!(
        ci.contains("cargo clippy") && ci.contains("-D warnings"),
        "CI no longer runs clippy with -D warnings, so clippy.toml's lint enforces nothing"
    );
}

/// The `RUSTFLAGS` every `cargo build` in a Dockerfile runs under, in order.
///
/// Follows the three ways a Dockerfile sets it: `ENV RUSTFLAGS=` (the default
/// for every later `RUN`), `ARG NAME="…"` (expanded where a `RUN` names
/// `$NAME`), and an inline `RUSTFLAGS="…"` prefix on the command itself, which
/// wins. Continuation lines are joined first, so a build split across
/// `\`-continued lines is one statement, and each `&&` segment is judged on its
/// own — one `RUN` can carry two builds with different flags.
fn dockerfile_cargo_build_rustflags(dockerfile: &str) -> Vec<String> {
    let mut statements: Vec<String> = Vec::new();
    let mut current = String::new();
    for line in dockerfile.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('#') {
            continue;
        }
        if let Some(body) = trimmed.strip_suffix('\\') {
            current.push_str(body);
            current.push(' ');
        } else {
            current.push_str(trimmed);
            statements.push(std::mem::take(&mut current));
        }
    }

    let unquote = |v: &str| v.trim().trim_matches('"').to_string();
    let mut args: std::collections::HashMap<String, String> = Default::default();
    let mut env_flags = String::new();
    let mut builds = Vec::new();
    for stmt in statements {
        if let Some(rest) = stmt.strip_prefix("ARG ") {
            if let Some((name, value)) = rest.split_once('=') {
                args.insert(name.trim().to_string(), unquote(value));
            }
        } else if let Some(rest) = stmt.strip_prefix("ENV RUSTFLAGS=") {
            env_flags = unquote(rest);
        } else if let Some(rest) = stmt.strip_prefix("RUN ") {
            for segment in rest.split("&&") {
                if !segment.contains("cargo build") {
                    continue;
                }
                let flags = match segment.split_once("RUSTFLAGS=\"") {
                    Some((_, after)) => {
                        let value = after.split('"').next().unwrap_or_default();
                        match value.strip_prefix('$') {
                            Some(name) => args.get(name).cloned().unwrap_or_default(),
                            None => value.to_string(),
                        }
                    }
                    None => env_flags.clone(),
                };
                builds.push(flags);
            }
        }
    }
    builds
}

/// What is wrong with one Dockerfile's CPU target, measured against the flags
/// release.yml builds its x86-64 binaries with. Empty means nothing.
fn docker_cpu_target_problems(name: &str, dockerfile: &str, release_flags: &str) -> Vec<String> {
    let builds = dockerfile_cargo_build_rustflags(dockerfile);
    let mut problems = Vec::new();
    if builds.is_empty() {
        problems.push(format!(
            "{name}: found no `cargo build` at all — the parser has stopped matching \
             the file, so this guard is no longer checking it"
        ));
        return problems;
    }
    if !builds.iter().any(|f| f == release_flags) {
        problems.push(format!(
            "{name}: no build uses the release's CPU target `{release_flags}` (builds \
             use {builds:?}). Without it candle's quantized kernels, gated on \
             `target_feature = \"avx2\"`, are compiled out and every container runs \
             a scalar fallback — 2.8-3.7x slower per word, 7-8.7x on the prompt"
        ));
    }
    // A second, slower build is only acceptable beside something that chooses
    // between them at start; without it, which one runs is an accident of the
    // COPY line.
    // An INSTALLING line, not a mention: the Dockerfile's own comments name the
    // script, and a file-level `contains` read that as the selector being there.
    let installs_selector = dockerfile.lines().any(|l| {
        l.trim_start()
            .starts_with("COPY deploy/docker/select-cpu-build.sh /usr/local/bin/swarmllm")
    });
    let has_other = builds.iter().any(|f| f != release_flags);
    if has_other && !installs_selector {
        problems.push(format!(
            "{name}: builds with more than one CPU target ({builds:?}) but does not \
             install deploy/docker/select-cpu-build.sh to choose between them"
        ));
    }
    problems
}

/// Every Docker image is built for the CPU target the release binaries are.
///
/// v0.3.79 moved every x86-64 release asset to `-C target-cpu=x86-64-v3`
/// because candle compiles its hand-written quantized kernels only under
/// `target_feature = "avx2"` — measured 3.09x end to end. Both Dockerfiles kept
/// `ENV RUSTFLAGS=""` (set by an earlier fix, to stop them inheriting the build
/// runner's `target-cpu=native`), so from then on every container ran every
/// quantized matmul through the scalar fallback while the release binaries did
/// not. Re-measured 2026-09-24 with `examples/qmatmul_bench` at
/// 3B shapes: 2.8-3.7x slower per generated word, 7-8.7x on the prompt.
///
/// Nothing noticed because a slow build is still a correct build — the same
/// reason `cache_warm_mirrors_the_release_matrix` exists. The CPU image carries
/// a baseline build too, for processors (and emulators) without AVX2, and must
/// then install the selector that picks between them.
#[test]
fn every_docker_image_builds_the_release_cpu_target() {
    let release = workflow_matrix("release.yml");
    let release_flags = release
        .get("Linux x86_64")
        .and_then(|cell| cell.iter().find(|(k, _)| k == "rustflags"))
        .map(|(_, v)| v.clone())
        .expect(
            "release.yml's `Linux x86_64` cell has no `rustflags` — if the release \
             target moved, move the Docker images with it and update this guard",
        );
    assert!(
        release_flags.contains("target-cpu="),
        "unexpected release flags {release_flags:?}"
    );

    // Self-test: the pre-2026-09-24 shape must be caught, or a parser that has
    // stopped matching would read as a pass.
    let planted = "ENV RUSTFLAGS=\"\"\nRUN mkdir -p src && \\\n    cargo build --release 2>/dev/null || true\nRUN cargo build --release\n";
    assert!(
        !docker_cpu_target_problems("planted", planted, &release_flags).is_empty(),
        "the guard no longer notices an image built with no CPU target"
    );
    // And both builds with no selector installed, where a comment still names
    // the script — the shape that first slipped past this guard.
    let two_builds_unselected = format!(
        "ENV RUSTFLAGS=\"\"\nARG FAST_RUSTFLAGS=\"{release_flags}\"\n\
         # deploy/docker/select-cpu-build.sh chooses between them\n\
         RUN RUSTFLAGS=\"$FAST_RUSTFLAGS\" cargo build --release && \\\n    cargo build --release\n\
         COPY --from=builder /build/target/baseline/release/swarmllm /usr/local/bin/swarmllm\n"
    );
    assert!(
        !docker_cpu_target_problems("planted", &two_builds_unselected, &release_flags).is_empty(),
        "the guard no longer notices two builds with nothing choosing between them"
    );

    let mut dockerfiles: Vec<String> = std::fs::read_dir(repo_root())
        .expect("read repo root")
        .flatten()
        .map(|e| e.file_name().to_string_lossy().to_string())
        .filter(|n| n.starts_with("Dockerfile"))
        .collect();
    dockerfiles.sort();
    assert!(
        dockerfiles.len() >= 2,
        "expected Dockerfile and Dockerfile.cuda, found {dockerfiles:?}"
    );

    let mut problems = Vec::new();
    for name in &dockerfiles {
        let text = std::fs::read_to_string(repo_root().join(name))
            .unwrap_or_else(|e| panic!("read {name}: {e}"));
        problems.extend(docker_cpu_target_problems(name, &text, &release_flags));
    }

    // The selector execs `/usr/local/lib/swarmllm/<level>/swarmllm`; every level
    // it can choose must be a path the image actually installs.
    let selector = std::fs::read_to_string(repo_root().join("deploy/docker/select-cpu-build.sh"))
        .expect("read deploy/docker/select-cpu-build.sh");
    let cpu_image =
        std::fs::read_to_string(repo_root().join("Dockerfile")).expect("read Dockerfile");
    for level in ["x86-64-v3", "baseline"] {
        assert!(
            selector.contains(&format!("level={level}")),
            "the selector no longer chooses `{level}` — update this guard with it"
        );
        let installed = format!("/usr/local/lib/swarmllm/{level}/swarmllm");
        if !cpu_image.contains(&installed) {
            problems.push(format!(
                "Dockerfile: the selector can exec {installed}, which the image does not install"
            ));
        }
    }

    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

/// Everything the build compiles IN must exist in the Docker build context.
///
/// `include_str!` / `include_bytes!` read files at compile time, and the
/// Dockerfile copies a deliberately small subset of the repository — `src/`,
/// `crates/`, `frontend/`, `config/`, the manifests and `vendor/`. A path that
/// escapes those is correct in a checkout and fails only inside the image.
///
/// That failure surfaces at the TAG, because the Docker workflow runs on
/// nothing else: `release_pubkey.txt` was added, every test and all 14 CI jobs
/// stayed green, and v0.3.191-alpha's image build died on
/// `couldn't read src/../release_pubkey.txt`. Gotcha #268 is the same shape
/// (a `[[example]]` without a path) and its own lesson — "ask what the
/// Dockerfile actually copies" — is what this makes mechanical.
#[test]
fn everything_the_build_includes_is_in_the_docker_context() {
    // EVERY Dockerfile, not just the default one. Checking only `Dockerfile`
    // is how v0.3.191's CUDA image failed after the CPU image was fixed: the
    // guard passed, because it was looking at the file that had been repaired.
    // The always-on architecture rules call this the repo's most repeated
    // defect - one invariant, N paths.
    let mut dockerfiles: Vec<String> = std::fs::read_dir(".")
        .expect("read repo root")
        .flatten()
        .map(|e| e.file_name().to_string_lossy().to_string())
        .filter(|n| n.starts_with("Dockerfile"))
        .collect();
    dockerfiles.sort();
    assert!(
        dockerfiles.len() >= 2,
        "expected at least Dockerfile and Dockerfile.cuda, found {dockerfiles:?} - \
         if an image was removed, update this guard deliberately"
    );

    let mut missing = Vec::new();
    for dockerfile_name in &dockerfiles {
        let dockerfile = std::fs::read_to_string(dockerfile_name)
            .unwrap_or_else(|e| panic!("cannot read {dockerfile_name}: {e}"));

        // Directories and files the builder stage has before it compiles.
        let copied: Vec<String> = dockerfile
            .lines()
            .map(str::trim)
            .filter(|l| l.starts_with("COPY ") && !l.contains("--from="))
            .flat_map(|l| {
                let mut parts: Vec<&str> = l.split_whitespace().skip(1).collect();
                parts.pop(); // destination
                parts.into_iter().map(str::to_string).collect::<Vec<_>>()
            })
            .collect();

        for entry in walk_rs_files("src") {
            let src = std::fs::read_to_string(&entry).unwrap_or_default();
            for cap in src
                .split("include_str!(\"")
                .skip(1)
                .chain(src.split("include_bytes!(\"").skip(1))
            {
                let Some(rel) = cap.split('"').next() else {
                    continue;
                };
                // Resolve against the including file's directory, as rustc does.
                let base = std::path::Path::new(&entry).parent().unwrap();
                let joined = base.join(rel);
                let norm = normalise(&joined);
                // Anything still under a copied path is fine.
                let covered = copied.iter().any(|c| {
                    let c = c.trim_end_matches('/');
                    norm == c || norm.starts_with(&format!("{c}/"))
                });
                if !covered {
                    missing.push(format!(
                        "{dockerfile_name}: {entry} includes {rel} -> {norm}"
                    ));
                }
            }
        }

        // What the BUILD SCRIPT reads is a build input too, and the
        // `include_str!` scan above cannot see it.
        //
        // The first one of these (`kernels/`, for `nvcc --ptx`) reaches the
        // binary through `include_str!(concat!(env!("OUT_DIR"), ...))`, which
        // begins with `concat!` rather than a literal and so does not match the
        // pattern above at all. A source scan is only as good as the spellings
        // it knows, and this was a spelling it did not know.
        //
        // `cargo:rerun-if-changed=` is the right thing to read because cargo
        // already requires build.rs to declare every path it depends on — so
        // the declaration exists whether or not anyone remembers this guard.
        // Only the ROOT build.rs is scanned: its paths are relative to the
        // docker context root, which is what a COPY line is relative to.
        let build_rs = std::fs::read_to_string("build.rs").expect("read build.rs");
        for norm in build_script_paths(&build_rs) {
            let covered = copied.iter().any(|c| {
                let c = c.trim_end_matches('/');
                norm == c || norm.starts_with(&format!("{c}/"))
            });
            if !covered {
                missing.push(format!("{dockerfile_name}: build.rs reads {norm}"));
            }
        }
    }
    assert!(
        missing.is_empty(),
        "these files are compiled in but are NOT in the Docker build context, so \
         `cargo build` succeeds here and the image build fails at the tag:\n  {}\n\n\
         Add a COPY line to the Dockerfile's builder stage.",
        missing.join("\n  ")
    );
}

/// Every repo path a build script declares a dependency on, normalised.
///
/// `cargo:rerun-if-changed=` is read rather than the `Command`/`Path` calls
/// around it because cargo already obliges build.rs to declare each path it
/// depends on — so the declaration is there whether or not anyone remembers
/// this guard exists.
///
/// A `println!` format string truncates at the first `{`, so
/// `cargo:rerun-if-changed=kernels/{k}` yields `kernels` — the directory
/// prefix, which is exactly the granularity a `COPY` line grants.
/// `cargo:rerun-if-env-changed=` does not contain the key split on, so
/// environment variable names never reach here.
fn build_script_paths(build_rs: &str) -> Vec<String> {
    build_rs
        .split("cargo:rerun-if-changed=")
        .skip(1)
        .filter_map(|cap| {
            let rel = cap
                .split(['"', '\'', '{', '}'])
                .next()?
                .trim()
                .trim_end_matches('/');
            (!rel.is_empty()).then(|| normalise(std::path::Path::new(rel)))
        })
        .collect()
}

/// The scan above finds nothing when it is working and nothing when it is
/// broken, so its reach is pinned here — `.claude/rules/arch-guards-and-tests.md`
/// § "give every scan a self-test that plants the violation".
#[test]
fn the_docker_context_guard_sees_a_path_a_build_script_reads() {
    // The real shape: a path built by a format string, beside an env var that
    // must NOT be mistaken for one.
    let found = build_script_paths(
        r#"
        println!("cargo:rerun-if-env-changed=CUDA_COMPUTE_CAP");
        for k in KERNELS { println!("cargo:rerun-if-changed=kernels/{k}"); }
        println!("cargo:rerun-if-changed=proto/wire.capnp");
        "#,
    );
    assert!(
        found.contains(&"kernels".to_string()),
        "a format-string path must reduce to its directory prefix, got {found:?}"
    );
    assert!(
        found.contains(&"proto/wire.capnp".to_string()),
        "a literal path must survive intact, got {found:?}"
    );
    assert!(
        !found.iter().any(|f| f.contains("CUDA_COMPUTE_CAP")),
        "rerun-if-env-changed is not a path, got {found:?}"
    );

    // And the live build.rs really does declare one, so the guard above is
    // actually exercising this on every run rather than iterating an empty
    // list — which is how a scan comes to be green for months (gotcha #413).
    let live = build_script_paths(&std::fs::read_to_string("build.rs").expect("read build.rs"));
    assert!(
        !live.is_empty(),
        "build.rs declares no path dependencies — if that is deliberate, this \
         guard and its Docker COPY lines need revisiting deliberately"
    );
}

/// Collapse `a/b/../c` to `a/c` without touching the filesystem — the path may
/// legitimately not exist on the machine running the test.
fn normalise(p: &std::path::Path) -> String {
    let mut out: Vec<String> = Vec::new();
    for c in p.components() {
        match c {
            std::path::Component::ParentDir => {
                out.pop();
            }
            std::path::Component::CurDir => {}
            other => out.push(other.as_os_str().to_string_lossy().to_string()),
        }
    }
    out.join("/")
}

fn walk_rs_files(dir: &str) -> Vec<String> {
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir(dir) else {
        return out;
    };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            out.extend(walk_rs_files(&p.to_string_lossy()));
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p.to_string_lossy().to_string());
        }
    }
    out
}

/// Whether a peer is on our LAN is decided ONLY from what we observed.
///
/// `is_lan_peer` is a privacy boundary, not a label: `pool::scope` admits every
/// LAN peer into private mode when `pool.private_mode_allow_lan` is on, and
/// that is the DEFAULT. So the inputs to it are a trust decision.
///
/// `identify::Info` carries two things the PEER controls — `observed_addr` (its
/// claim about what address it sees us on) and `listen_addrs` (its claim about
/// itself). Neither is evidence about where the peer is. Using `observed_addr`
/// let any peer put itself inside private mode by reporting that it observed us
/// at a private address; found in the field on 2026-09-19 as a node 1220 ms away
/// on a public IP reading `is_lan_peer: true`. libp2p reached the same
/// conclusion in go-libp2p#577.
///
/// The legitimate inputs are all our own observations: the connection's remote
/// address, mDNS (link-local multicast cannot be forged from off-link), and a
/// round-trip time we measured.
#[test]
fn lan_membership_is_never_decided_from_what_a_peer_told_us() {
    let src =
        std::fs::read_to_string("src/network/manager/identify.rs").expect("identify.rs is missing");
    let body = fn_body(&src, "fn handle_identify_received(")
        .expect("handle_identify_received not found — did the signature change?");

    let mut offenders = Vec::new();
    let mut saw_decision = false;
    for (line, stmt) in statements(body) {
        let flat = stmt.replace(char::is_whitespace, "");
        // ONLY the statements that COMPUTE the decision. Deliberately not "any
        // statement mentioning is_lan": the `PeerInfo` literal legitimately
        // stores `addresses: info.listen_addrs` for display and dialling in the
        // same statement as `is_lan_peer: is_lan`, and flagging that would be a
        // false positive that gets the guard weakened or deleted.
        let decides_lan = flat.contains("letaddr_is_lan=") || flat.contains("letis_lan=");
        if !decides_lan {
            continue;
        }
        saw_decision = true;
        for peer_claim in ["observed_addr", "listen_addrs"] {
            if flat.contains(peer_claim) {
                offenders.push(format!(
                    "line {line}: `{peer_claim}` feeds the LAN decision"
                ));
            }
        }
    }

    assert!(
        offenders.is_empty(),
        "these decide `is_lan_peer` from something the PEER told us, which puts \
         it inside private mode on its own say-so:\n  {}\n\n\
         Use only what we observed: the connection's remote address, mDNS, or a \
         measured RTT.",
        offenders.join("\n  ")
    );

    // The positive half, twice over — without it the scan above passes for a
    // function that decides nothing, which is the failure mode the guards rules
    // file calls "a scan that finds nothing is indistinguishable from one that
    // cannot find anything".
    assert!(
        saw_decision,
        "no `let addr_is_lan = …` / `let is_lan = …` statement was found in \
         handle_identify_received, so this guard inspected nothing — the \
         decision was renamed or moved and the scan needs updating"
    );
    assert!(
        body.contains("peer_remote_addrs"),
        "handle_identify_received no longer consults the connection's remote \
         address, so it has stopped using the one input we actually observe"
    );
}

/// A build must trust a signing key, or it can never update itself again.
///
/// `release_pubkey.txt` is compiled in with `include_str!`, and every update
/// path fails closed without it. That is the right behaviour at runtime and a
/// terrible thing to discover after shipping: the binary builds, starts, serves
/// and checks for updates perfectly well, and then refuses every one of them —
/// and because the refusal is on the node rather than in the release, no amount
/// of re-cutting the release fixes it. The only way out is a new binary, which
/// is precisely the thing that can no longer install itself.
///
/// So the missing key is caught here, at build time, where it costs nothing.
#[test]
fn a_build_carries_a_usable_release_signing_key() {
    let raw = std::fs::read_to_string("release_pubkey.txt")
        .expect("release_pubkey.txt is missing — every build embeds it");

    let key_line = raw
        .lines()
        .map(str::trim)
        .rev()
        .find(|l| !l.is_empty() && !l.starts_with("untrusted comment:") && !l.starts_with('#'))
        .unwrap_or("");

    assert!(
        !key_line.is_empty(),
        "release_pubkey.txt holds no key, so this build would refuse every \
         update it is ever offered. Generate one (see docs/RELEASE_SIGNING.md) \
         and commit the public half."
    );

    // Shape-check it the way the daemon does, so a truncated paste fails here
    // rather than on every node in the field. A minisign Ed25519 public key is
    // 42 bytes base64-encoded, and the untrusted-comment line is not part of it.
    assert!(
        key_line.starts_with("RW"),
        "release_pubkey.txt does not look like a minisign public key (should \
         start with RW): {key_line:.16}…"
    );
    assert_eq!(
        key_line.len(),
        56,
        "a minisign public key is 56 base64 characters; this is {} — likely a \
         truncated copy/paste, which would be found only by a node refusing an \
         update",
        key_line.len()
    );
}

/// Every asset the updater can ask for is an asset we sign.
///
/// `release_signed_assets.txt` drives both `examples/sign_release.sh` and the
/// `publish` job's refusal to un-draft an unsigned release. If `update.rs`
/// learns to request a name that is not in that file, nothing fails loudly:
/// the release publishes, and every node on that platform refuses the update
/// because it carries no signature — freezing them at their current version
/// with no error anyone sees. That is the same silent-freeze failure the
/// publish job's own comment describes for the baseline builds.
///
/// Built from `asset_name_for`/`baseline_asset_name`'s own matrix rather than
/// a hand-kept list, so adding a platform to the updater fails here until the
/// signing list catches up.
#[test]
fn an_asset_the_updater_can_ask_for_is_an_asset_we_sign() {
    let listed: std::collections::BTreeSet<String> =
        std::fs::read_to_string("release_signed_assets.txt")
            .expect("release_signed_assets.txt is missing")
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .map(str::to_string)
            .collect();

    // The published matrix, in the same shape `asset_name_for` produces. Kept
    // beside `asset_names_match_the_published_release_matrix` in `update.rs`,
    // which pins these spellings against the release itself.
    let mut requestable: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for (os, arch, variant, windows) in [
        ("linux", "x86_64", "", false),
        ("linux", "x86_64", "-cuda", false),
        ("macos", "aarch64", "", false),
        ("macos", "x86_64", "", false),
        ("windows", "x86_64", "", true),
        ("windows", "x86_64", "-gpu", true),
    ] {
        let base = if windows {
            format!("swarmllm-{os}-{arch}{variant}.exe")
        } else {
            format!("swarmllm-{os}-{arch}{variant}")
        };
        requestable.insert(base);
    }
    // The baseline variants a pre-AVX2 host asks for instead. `update.rs`
    // skips the update entirely when these are absent, so an unsigned baseline
    // and a missing one look identical from the field.
    requestable.insert("swarmllm-linux-x86_64-baseline".to_string());
    requestable.insert("swarmllm-windows-x86_64-baseline.exe".to_string());
    // What every Windows GPU build up to v0.3.216 asked for (#768). An unsigned
    // copy would be refused, leaving those nodes exactly where they are.
    requestable.insert("swarmllm-windows-x86_64-cuda.exe".to_string());
    // What a node started from a Linux AppImage asks for (#538): the image
    // itself. No baseline AppImage: both are built for x86-64-v3, so a pre-AVX2
    // processor cannot start one to ask.
    requestable.insert("swarmllm-linux-x86_64.AppImage".to_string());
    requestable.insert("swarmllm-linux-x86_64-cuda.AppImage".to_string());

    let unsigned: Vec<&String> = requestable.difference(&listed).collect();
    assert!(
        unsigned.is_empty(),
        "the updater can download these, but nothing signs them — every node on \
         those platforms would silently stop updating:\n  {}",
        unsigned
            .iter()
            .map(|s| s.as_str())
            .collect::<Vec<_>>()
            .join("\n  ")
    );

    let unused: Vec<&String> = listed.difference(&requestable).collect();
    assert!(
        unused.is_empty(),
        "these are signed but the updater never asks for them — either a \
         platform was dropped from update.rs and not from the signing list, or \
         the list has a typo that is silently signing nothing:\n  {}",
        unused
            .iter()
            .map(|s| s.as_str())
            .collect::<Vec<_>>()
            .join("\n  ")
    );
}

/// What in a release workflow could put a file in front of users by itself.
fn release_publish_violations(yaml: &str) -> Vec<String> {
    let code: Vec<&str> = yaml
        .lines()
        .filter(|l| !l.trim_start().starts_with('#'))
        .collect();
    let on_block: Vec<&str> = code
        .iter()
        .skip_while(|l| l.trim_end() != "on:")
        .skip(1)
        .take_while(|l| l.is_empty() || l.starts_with(' '))
        .copied()
        .collect();
    let mut out = Vec::new();
    if on_block
        .iter()
        .any(|l| l.trim() == "push:" || l.trim() == "release:")
    {
        out.push("starts by itself: publishing makes the tag, and that run would replace the files just published".into());
    }
    if code
        .iter()
        .any(|l| l.contains("--draft=false") || l.contains("draft=false"))
    {
        out.push(
            "un-drafts a release: that is the maintainer's step, after the gate and the signature"
                .into(),
        );
    }
    let text = code.join("\n");
    // One `gh release create` with its continuation lines.
    for call in text.split("gh release create").skip(1) {
        let mut flags = String::new();
        for l in call.lines() {
            flags.push_str(l);
            if !l.trim_end().ends_with('\\') {
                break;
            }
        }
        if !flags.contains("--draft") {
            out.push("creates a release that is not a draft".into());
        }
        if !flags.contains("--target \"$GITHUB_SHA\"") {
            out.push("creates a draft without naming its commit, so its tag would land on whatever main is by then".into());
        }
    }
    out
}

/// The release workflow builds files into a draft and does nothing else in public.
///
/// Nodes refuse an unsigned file, the key is offline, and the gate runs on the draft's
/// files, so publishing belongs to `examples/release.py`, after all three. Until
/// 2026-12-25 this workflow un-drafted a release that already had its signatures, so a
/// repeated Mac job on a signed draft would have published it before its gate passed.
#[test]
fn the_release_workflow_only_ever_makes_a_draft() {
    let read = |path: &str| {
        std::fs::read_to_string(repo_root().join(path)).unwrap_or_else(|e| panic!("{path}: {e}"))
    };
    let wf = read(".github/workflows/release.yml");
    let bad = release_publish_violations(&wf);
    assert!(bad.is_empty(), "release.yml: {}", bad.join("; "));
    assert!(
        wf.matches("gh release create").count() >= 2 && wf.contains("release_signed_assets.txt"),
        "release.yml no longer has the shape this guard reads"
    );

    // One place in the repository un-drafts a release. The signing script did too until
    // 2026-12-25, and v0.3.206 and v0.3.224 went out with their gate still running.
    let mut publishers = Vec::new();
    for dir in [
        "examples",
        ".github/workflows",
        ".githooks",
        ".claude/scripts",
    ] {
        for e in std::fs::read_dir(repo_root().join(dir))
            .unwrap_or_else(|e| panic!("{dir}: {e}"))
            .flatten()
        {
            let path = format!("{dir}/{}", e.file_name().to_string_lossy());
            let Ok(text) = std::fs::read_to_string(e.path()) else {
                continue;
            };
            if text
                .lines()
                .any(|l| !l.trim_start().starts_with('#') && l.contains("draft=false"))
            {
                publishers.push(path);
            }
        }
    }
    assert_eq!(
        publishers,
        ["examples/release.py"],
        "what can publish a release"
    );

    // Each violation planted, and the shape that shipped until v0.3.360.
    let old = "on:\n  push:\n    tags:\n      - \"v*\"\njobs:\n          gh release create \"$TAG\" \\\n            --draft \\\n            --title x\n          gh release edit \"$TAG\" --draft=false\n";
    assert_eq!(release_publish_violations(old).len(), 3);
    let public = "on:\n  workflow_dispatch:\njobs:\n  gh release create \"$TAG\" --target \"$GITHUB_SHA\"\n  # --draft on another line\n";
    assert_eq!(release_publish_violations(public).len(), 1);
}

/// One compiler lints, tests and builds the release: `rust-toolchain.toml`'s.
///
/// CI followed "stable", so Rust 1.101 arrived in the middle of a release
/// (2026-12-24): new lints failed main twice while this machine's 1.100 passed them,
/// and every build cache, keyed by the compiler, went cold on the same day.
#[test]
fn every_build_uses_the_pinned_compiler() {
    let read = |path: &str| {
        std::fs::read_to_string(repo_root().join(path)).unwrap_or_else(|e| panic!("{path}: {e}"))
    };
    let toml = read("rust-toolchain.toml");
    let pinned = toml
        .lines()
        .find_map(|l| l.strip_prefix("channel = "))
        .map(|v| v.trim().trim_matches('"').to_string())
        .expect("rust-toolchain.toml names no channel");
    assert!(
        pinned.split('.').count() == 3 && pinned.split('.').all(|p| p.parse::<u32>().is_ok()),
        "the pin must be an exact version, not {pinned:?}: a channel name moves by itself"
    );

    let mut files = vec![".github/actions/gpu-build-env/action.yml".to_string()];
    for e in std::fs::read_dir(repo_root().join(".github/workflows"))
        .expect("read .github/workflows")
        .flatten()
    {
        files.push(format!(
            ".github/workflows/{}",
            e.file_name().to_string_lossy()
        ));
    }
    let mut seen = 0;
    let mut wrong = Vec::new();
    for file in &files {
        let text = read(file);
        let lines: Vec<&str> = text.lines().collect();
        for (i, l) in lines.iter().enumerate() {
            if !l.contains("uses: dtolnay/rust-toolchain@") {
                continue;
            }
            seen += 1;
            // Its own `with:` block: the next lines, up to the next step.
            let named = lines[i + 1..]
                .iter()
                .take_while(|n| !n.trim_start().starts_with("- "))
                .find_map(|n| n.trim_start().strip_prefix("toolchain:"))
                .map(|v| {
                    v.split('#')
                        .next()
                        .unwrap_or("")
                        .trim()
                        .trim_matches('"')
                        .to_string()
                });
            if named.as_deref() != Some(pinned.as_str()) {
                wrong.push(format!("{file}:{} installs {named:?}", i + 1));
            }
        }
    }
    assert!(
        seen >= 12,
        "found only {seen} compiler installs: the scan broke"
    );
    assert!(
        wrong.is_empty(),
        "these do not install rust-toolchain.toml's {pinned}:\n  {}",
        wrong.join("\n  ")
    );
}

/// What in a Docker workflow would publish an image before the release is.
fn docker_publish_violations(yaml: &str) -> Vec<String> {
    let mut out = Vec::new();
    // The `on:` block: from `on:` to the next top-level key.
    let on_block: String = yaml
        .lines()
        .skip_while(|l| l.trim_end() != "on:")
        .skip(1)
        .take_while(|l| l.is_empty() || l.starts_with(' ') || l.starts_with('#'))
        .filter(|l| !l.trim_start().starts_with('#'))
        .collect::<Vec<_>>()
        .join("\n");
    if !(on_block.contains("release:") && on_block.contains("published")) {
        out.push("not triggered by a PUBLISHED release".into());
    }
    if on_block.contains("push:") {
        out.push("triggered by a push — a tag push is not a release".into());
    }
    for l in yaml.lines().filter(|l| l.contains("value=latest")) {
        if !l.contains("github.event_name == 'release'") {
            out.push(format!(
                "`latest` not gated on the release event: {}",
                l.trim()
            ));
        }
    }
    out
}

/// A Docker image is a release, so it is published when the release is — after
/// the gate and the signature — never when the tag is pushed.
///
/// `docker.yml` ran on `push: tags: v*`, and a tag is step 7a of the gate, not a
/// release. So the WITHDRAWN v0.3.199-alpha (garbage on every GPU model) and the
/// never-signed .202 and .203 were all published as images and each was
/// `latest` until the next tag; a container node that pulled `latest` in the
/// ~10 h between the .203 and .204 tags came up on an unsigned build
/// (2026-09-24). `latest` was also unconditional, so a manual dispatch from
/// `main` would have published unreleased code under it.
#[test]
fn docker_images_are_published_with_the_release_not_the_tag() {
    let wf = std::fs::read_to_string(repo_root().join(".github/workflows/docker.yml"))
        .expect("docker.yml");
    let bad = docker_publish_violations(&wf);
    assert!(bad.is_empty(), "docker.yml: {}", bad.join("; "));

    // The check must see the shape that shipped the incident.
    let old = "on:\n  push:\n    tags:\n      - \"v*\"\n  workflow_dispatch:\n\njobs:\n  x:\n    steps:\n            type=raw,value=latest\n";
    let found = docker_publish_violations(old);
    assert_eq!(
        found.len(),
        3,
        "the tag trigger, the missing release trigger and the unguarded latest: {found:?}"
    );
    let good = "on:\n  release:\n    types: [published]\n  workflow_dispatch:\n\njobs:\n            type=raw,value=latest,enable=${{ github.event_name == 'release' }}\n";
    assert!(docker_publish_violations(good).is_empty());
}

/// What a node REPORTS about updates must be what it DOES.
///
/// `updates.auto_update` is the legacy field. It defaults to `Disabled`, and
/// `UpdateConfig::effective_mode()` deliberately resolves that to `Notify` —
/// because `disabled` was the shipped default rather than anyone's decision,
/// and honouring it literally left nodes on old builds with nothing ever
/// saying so.
///
/// `GET /api/admin/version` read the legacy field directly, so a stock node
/// answered `"channel": "disabled"` while checking on schedule with a
/// populated `last_checked` in the same response (observed on a live node,
/// 2026-08-10). The endpoint built to answer "will this node tell me about a
/// release?" gave the opposite answer, to essentially every node, because
/// `Disabled` is the default.
///
/// The fix is to report `effective_mode()`. This guard exists because the
/// tempting read — the field literally named `auto_update` — is the wrong one,
/// and nothing else would catch a revert: the config-level unit tests pass
/// either way, since the bug was the handler bypassing them.
#[test]
fn update_reporting_uses_the_effective_mode_not_the_legacy_field() {
    let root = repo_root();
    let api = root.join("src/api");
    let mut offenders: Vec<String> = Vec::new();
    let mut stack = vec![api];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for e in rd.filter_map(|e| e.ok()) {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|x| x == "rs") {
                let Ok(src) = std::fs::read_to_string(&p) else {
                    continue;
                };
                // Statements, not lines — a wrapped chain hides a dotted path.
                for (line_no, l) in statements(&src) {
                    // Reading the legacy field anywhere under the HTTP surface
                    // means something user-facing is describing update
                    // behaviour from a value that does not determine it.
                    if l.contains("updates.auto_update") || l.contains("AutoUpdateMode::") {
                        offenders.push(format!(
                            "{}:{}: {}",
                            p.strip_prefix(&root).unwrap_or(&p).display(),
                            line_no,
                            l
                        ));
                    }
                }
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "the API reports update behaviour from the legacy `auto_update` field. \
         Use `cfg().updates.effective_mode()` — `auto_update` defaults to \
         Disabled, which resolves to Notify, so reading it directly tells \
         almost every user their updates are off while the node is checking:\n{}",
        offenders.join("\n")
    );
}

/// A path that renders a chat template must send the stops that template
/// implies, not the caller's params untouched.
///
/// A model ends its turn with a marker (`<|user|>`, `<|im_end|>`, `<|eot_id|>`)
/// rather than only the tokenizer's EOS id. A path that builds a templated
/// prompt but forwards `sampling_params` unchanged lets the model run to
/// `max_tokens` emitting those markers as visible text and then invent the next
/// turn. The serving node cannot rescue it — it only truncates the stop list it
/// is handed, so a marker the coordinator never sends is one nothing matches.
///
/// `with_template_stops` was written for this and its own comment named the
/// three paths needing it, yet the router/remote path went unwired for
/// releases: `remote_generate` is the fast path taken whenever ONE peer holds
/// the whole model — the normal case for a node that stores nothing itself.
/// Observed on TinyLlama over the network:
/// `'Count from six to ten.\n<|user|> Can you give me a summary…'`.
///
/// Pinned at source level because the leak only shows when the model happens to
/// emit a marker, so a behavioural test passes most runs with the bug present.
#[test]
fn templated_prompts_carry_their_template_stops() {
    let root = repo_root();
    let path = root.join("src/inference/pipeline/remote_generate.rs");
    let src = std::fs::read_to_string(&path).expect("remote_generate.rs must exist");

    assert!(
        src.contains("build_prompt_and_stops"),
        "remote_generate builds a chat-templated prompt, so it must obtain its \
         stop strings from the same place — use build_prompt_and_stops"
    );
    assert!(
        !src.contains("sampling: self.request.sampling_params.clone()"),
        "remote_generate must not forward the caller's sampling params untouched: \
         the template's stop markers would never reach the serving node"
    );
}

/// Every failure the API can produce must be readable by the caller, including
/// the ones axum generates itself.
///
/// The router already answers an unrouted path with the standard envelope. The
/// right-path/wrong-method case did not: `POST /api/admin/config` (a PUT
/// endpoint) returned 405 and an EMPTY body. The dashboard parses failures with
/// `await resp.json()` in a try/catch, so an empty body throws, the catch
/// swallows it, and the user sees the generic "action failed" with the real
/// reason discarded — which is precisely what the error-envelope rule exists to
/// prevent.
#[test]
fn the_router_answers_bad_methods_in_the_error_envelope() {
    let root = repo_root();
    let src =
        std::fs::read_to_string(root.join("src/api/server.rs")).expect("api/server.rs must exist");
    assert!(
        src.contains(".method_not_allowed_fallback("),
        "the router must install a method-not-allowed fallback, or a wrong-method \
         request returns 405 with an empty body that no client can read"
    );
    assert!(
        src.contains("async fn wrong_method("),
        "the method-not-allowed fallback handler must exist"
    );

    // ORDER, not just presence. A `.layer()` does not wrap a fallback added
    // after it, so registering this one last put it outside the CORS layer,
    // where it answered the browser's OPTIONS preflight 405 with no
    // `access-control-*` headers — failing the preflight and taking the
    // dashboard's API calls with it. The released binary answers that same
    // preflight 200; the regression was caught only by comparing against it.
    let fallback_at = src
        .find(".method_not_allowed_fallback(")
        .expect("checked above");
    let cors_at = src
        .find(".layer(middleware::cors_layer(")
        .expect("the CORS layer must still be applied");
    assert!(
        fallback_at < cors_at,
        "method_not_allowed_fallback must be registered BEFORE the CORS layer, \
         or OPTIONS preflight bypasses CORS and every browser client breaks"
    );
}

/// Both HuggingFace probe call sites must tell a mistyped repo apart from an
/// upstream fault.
///
/// A wrong repo name is the caller's to fix; a rate limit or an outage is not.
/// `probe.rs` classified them and `shards.rs` did not, so the endpoint people
/// actually use to add a model answered a typo with `502 Bad Gateway` and the
/// generic cloud-provider hint ("The cloud provider returned an error. Try
/// again") — naming the wrong system and advising the one thing that cannot
/// help. The stale comment there even claimed to match probe.rs.
///
/// Since #394 both answer through ONE helper, `admin_hf::probe_failure_error`,
/// which also reports an unreadable file as the caller's (400): each site must
/// call it, and it must take its answer from the shared classifier.
#[test]
fn both_huggingface_probe_sites_treat_a_typo_as_the_callers_mistake() {
    let root = repo_root();
    for rel in ["src/api/admin_hf/probe.rs", "src/api/admin_hf/shards.rs"] {
        let src = std::fs::read_to_string(root.join(rel)).expect("call site must exist");
        assert!(
            src.contains("probe_failure_error("),
            "{rel} probes HuggingFace, so it must answer a failure through \
             `probe_failure_error` — otherwise a typo is reported as a gateway error"
        );
    }
    let helper = std::fs::read_to_string(root.join("src/api/admin_hf/mod.rs"))
        .expect("admin_hf/mod.rs must exist");
    let body = fn_body(&helper, "fn probe_failure_error(")
        .expect("admin_hf/mod.rs must still define `probe_failure_error`");
    for needed in ["probe_failure(", "NotFound", "Validation"] {
        assert!(
            body.contains(needed),
            "`probe_failure_error` must classify with `probe_failure` and answer a \
             wrong name or an unreadable file as the caller's — `{needed}` is missing"
        );
    }
}

/// A streaming error frame must take its type from `classify_error`, never a
/// literal.
///
/// Both SSE encoders used to hardcode one, so every failure a stream reported
/// was typed `server_error` — an over-long prompt, which the non-streaming
/// sibling answers `400 invalid_request_error`, was reported inside a 200 as
/// this server breaking (measured on the released v0.3.95 binary, 2026-08-12).
/// A literal here is invisible: the frame still looks well-formed, and only a
/// client comparing the two surfaces on the same input can tell.
#[test]
fn a_streamed_error_names_the_same_failure_as_its_non_streaming_sibling() {
    let root = repo_root();
    for rel in [
        "src/api/openai/streaming.rs",
        "src/api/anthropic/handlers.rs",
    ] {
        let src =
            std::fs::read_to_string(root.join(rel)).unwrap_or_else(|e| panic!("read {rel}: {e}"));
        // The encoders build the frame from the event's own `error_type`; a
        // quoted type next to `"type":` means someone chose one locally again.
        for literal in [
            "\"type\": \"server_error\"",
            "\"type\":\"server_error\"",
            "\"type\": \"api_error\"",
        ] {
            assert!(
                !src.contains(literal),
                "{rel} hardcodes {literal} in a streamed error frame — take the \
                 type from crate::error::classify_error so the streaming and \
                 non-streaming surfaces cannot disagree about the same failure"
            );
        }
    }

    // `stop_reason` carries only values the Messages API defines, and "error"
    // is not one of them. The split stream used to send it.
    let anthropic = std::fs::read_to_string(root.join("src/api/anthropic/handlers.rs"))
        .expect("read anthropic handlers");
    assert!(
        !anthropic.contains("stop_reason = \"error\""),
        "src/api/anthropic/handlers.rs sets stop_reason to \"error\", which the \
         Anthropic API does not define — report the failure with an `error` SSE \
         event instead, which is terminal and needs no stop_reason"
    );
}

/// A stream that fails must say so — never end with the model "choosing" to
/// stop.
///
/// Measured on the released v0.3.145 (gotcha #433): a streamed request for a
/// model no node held answered `200`, an empty assistant delta,
/// `finish_reason: "stop"`, `[DONE]`. The identical request without `stream`
/// answered 503 with a hint naming the cause. The legacy in-process stream
/// mapped every execution error to `"stop"` with a comment explaining that the
/// caller would surface the error some other way — which nothing did. And the
/// router stream's channel-dropped arm did the same for a pipeline that died.
///
/// The shape this catches: an `Err` arm that, within a few lines, produces the
/// literal `"stop"`. A failure has `StreamEvent::Error` for exactly this.
/// **Both streaming surfaces are scanned.** This checked only the OpenAI one
/// until 2026-09-14, when an audit pointed out the Anthropic sibling was
/// correct by hand-inspection and unguarded — which is how the OpenAI one got
/// this way in the first place. The terminal literal differs: OpenAI ends a
/// natural reply with `finish_reason: "stop"`, Anthropic with
/// `stop_reason: "end_turn"`. Neither means "something went wrong", and the
/// Anthropic surface has `AnthropicSseEvent::Error` for that.
#[test]
fn a_stream_that_fails_never_pretends_the_model_chose_to_stop() {
    let root = repo_root();
    // (file, the literal that means "the model finished normally")
    let surfaces: &[(&str, &str)] = &[
        ("src/api/openai/streaming.rs", "\"stop\""),
        ("src/api/anthropic/sse.rs", "\"end_turn\""),
        ("src/api/anthropic/handlers.rs", "\"end_turn\""),
    ];
    for (rel, natural_end) in surfaces {
        let src =
            std::fs::read_to_string(root.join(rel)).unwrap_or_else(|e| panic!("read {rel}: {e}"));
        let lines: Vec<&str> = src.lines().collect();
        for (i, line) in lines.iter().enumerate() {
            let trimmed = line.trim_start();
            let is_err_arm = trimmed.starts_with("Err(") && trimmed.contains("=>");
            if !is_err_arm {
                continue;
            }
            let window = lines[i..lines.len().min(i + 10)].join("\n");
            assert!(
                !window.contains(natural_end),
                "{rel}:{} — an Err arm ends the stream with {natural_end}, which means the \
                 model chose to stop:\n{window}\n\
                 report the failure as an error event (typed via \
                 crate::error::classify_error) instead, so a streaming client hears the \
                 same failure its non-streaming sibling would",
                i + 1
            );
        }
    }
}

/// Every hint key the backend can emit must have a translation entry.
///
/// The hints are the advice a user acts on when something goes wrong, and until
/// 2026-08-17 they had no translation route at all — the dashboard ships 21
/// locales and showed every one of these paragraphs in English. They travel now
/// as a stable `hint_key` next to the English text, and the frontend looks up
/// `error_hint.<key>`.
///
/// The failure this pins is silent and invisible to anyone testing in English:
/// a new `SwarmError` variant gets a hint in `src/error.rs`, nobody adds the
/// JSON entry, and the lookup falls back to the English the backend sent. It
/// works — in English. Every other locale silently drops back to a language its
/// reader may not speak, and nothing anywhere says so.
///
/// The sibling `all_locales_have_the_same_keys` check then extends this to the
/// other 20 automatically.
#[test]
fn every_backend_hint_key_has_a_translation() {
    let root = repo_root();
    let src = std::fs::read_to_string(root.join("src/error.rs")).expect("read error.rs");

    // The keys are the first element of each `Some((` pair in
    // `error_hint_with_key`, which is the only place they are written.
    let body = src
        .split("pub fn error_hint_with_key")
        .nth(1)
        .expect("error_hint_with_key exists");
    let body = body
        .split("\npub fn error_hint")
        .next()
        .expect("error_hint follows it");

    let mut keys: BTreeSet<String> = BTreeSet::new();
    let mut rest = body;
    while let Some(i) = rest.find("Some((") {
        rest = &rest[i + "Some((".len()..];
        let after = rest.trim_start();
        if !after.starts_with('"') {
            continue;
        }
        let inner = &after[1..];
        let Some(end) = inner.find('"') else { continue };
        keys.insert(inner[..end].to_string());
    }
    assert!(
        keys.len() >= 20,
        "expected the full hint set, found {} — has `error_hint_with_key` \
         changed shape? {keys:?}",
        keys.len()
    );

    let en: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(root.join("frontend/i18n/en.json")).expect("read en.json"),
    )
    .expect("en.json is not JSON");
    let defined = en.as_object().expect("en.json is not an object");

    let missing: Vec<String> = keys
        .iter()
        .map(|k| format!("error_hint.{k}"))
        .filter(|k| !defined.contains_key(k))
        .collect();
    assert!(
        missing.is_empty(),
        "hint keys emitted by src/error.rs with no entry in frontend/i18n/en.json: \
         {missing:?}\nAdd them to en.json and translate across all 21 locales — \
         see .claude/rules/i18n.md."
    );

    // And the converse: an `error_hint.*` entry no backend variant can produce
    // is dead weight carried in 21 files.
    let orphans: Vec<&String> = defined
        .keys()
        .filter(|k| k.starts_with("error_hint."))
        .filter(|k| !keys.contains(k.trim_start_matches("error_hint.")))
        .collect();
    assert!(
        orphans.is_empty(),
        "frontend/i18n/en.json defines error_hint entries that src/error.rs \
         never emits: {orphans:?}"
    );
}

/// While the credit economy is dormant, nothing may publish or act on a balance.
///
/// Three separate places did, and fixing two of them was not enough: the
/// leaderboard's *self* entry is built by different code from its peer entries,
/// so removing the fields from the peer loop left the node still publishing its
/// own. That was caught by calling the endpoint, not by reading the change —
/// this test is what makes the next one cheap to catch.
///
/// See `docs/CREDITS_DESIGN.md` for what has to be true before any of this
/// comes back.
#[test]
fn credits_stay_dormant() {
    let root = repo_root();

    // 1. No balance floor. A remote requester below it was refused outright.
    let ledger = std::fs::read_to_string(root.join("src/credit/ledger.rs")).expect("read ledger");
    assert!(
        ledger.contains("pub const MIN_BALANCE_FOR_INFERENCE: i64 = 0;"),
        "MIN_BALANCE_FOR_INFERENCE is non-zero — a self-minted balance is \
         refusing somebody inference (docs/CREDITS_DESIGN.md § 4)"
    );

    // 2. The tier is the same for everyone, so a balance buys no throughput.
    let priority =
        std::fs::read_to_string(root.join("src/credit/priority.rs")).expect("read priority");
    assert!(
        priority.contains("pub fn calculate_tier(_balance: i64, _network_percentile: f32)"),
        "calculate_tier reads its arguments again — a balance is buying \
         priority (docs/CREDITS_DESIGN.md § 4)"
    );

    // 3. The leaderboard neither ranks by credits nor publishes them. Checked
    //    on the whole file so a NEW entry-construction path is caught too —
    //    that is precisely how this one escaped the first fix.
    let identity =
        std::fs::read_to_string(root.join("src/api/identity.rs")).expect("read api/identity");
    for field in ["\"credits\":", "\"tier\":", "\"balance_known\":"] {
        assert!(
            !identity.contains(field),
            "src/api/identity.rs publishes {field} — the leaderboard must not \
             expose a self-minted balance (docs/CREDITS_DESIGN.md § 4)"
        );
    }

    // 3b. The diagnostics report does not print a balance. It is written to be
    //     PASTED to somebody, so it is a publishing surface — and
    //     `docs/CREDITS_DESIGN.md` names it in its own list of surfaces to
    //     check. The 2026-09-13 CLI pass removed the CLI's own credit printing
    //     and left the section in the report the CLI prints, which is how a
    //     released binary still answered `swarmllm diagnostics` with
    //     "-- credits --  balance: 6397160" (gotcha #569: one builder is not
    //     one surface).
    let admin = std::fs::read_to_string(root.join("src/api/admin.rs")).expect("read api/admin");
    let report = fn_body(&admin, "pub async fn diagnostics(")
        .expect("the diagnostics report builder must be findable, or this guard checks nothing");
    for marker in ["-- credits --", "credit_balance.read()"] {
        assert!(
            !report.contains(marker),
            "the diagnostics report mentions {marker} — it is pasted to \
             strangers, and a self-minted balance that gates nothing must not \
             be published there (docs/CREDITS_DESIGN.md § 4)"
        );
    }

    // 4. And no dashboard code reads a credit figure. The backend half of this
    //    was checked and the frontend half was not, so an unreachable
    //    `sortKey === 'credits'` branch survived the cleanup that removed every
    //    element which rendered the balance — ranking peers by a self-minted
    //    number, one restored column header away from working again, with
    //    nothing to catch it. It sorted on a `credits` field the peer payload
    //    has not carried for releases, which is why nobody noticed.
    //
    //    Comments may discuss the figure — one of them documents exactly why
    //    nothing renders it — so only code is scanned.
    let mut offenders: Vec<String> = Vec::new();
    let mut stack = vec![root.join("frontend/js")];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for e in rd.filter_map(|e| e.ok()) {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
                continue;
            }
            if !p.extension().is_some_and(|x| x == "js") {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&p) else {
                continue;
            };
            for (i, line) in text.lines().enumerate() {
                let l = line.trim();
                if l.starts_with("//") || l.starts_with("*") || l.starts_with("/*") {
                    continue;
                }
                if l.contains("credits") {
                    offenders.push(format!(
                        "{}:{}: {l}",
                        p.strip_prefix(&root).unwrap_or(&p).display(),
                        i + 1
                    ));
                }
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "dashboard code reads a credit figure. Credits are dormant: the balance \
         is self-minted and reconciled with nobody, so nothing may rank, sort or \
         display it (docs/CREDITS_DESIGN.md § 4).\n{}",
        offenders.join("\n")
    );

    // 5. And no COMMAND-LINE output publishes one either.
    //
    //    § 6's exit criteria say credits "do not become visible or enforcing
    //    again" until a credit provably moves between two machines. That was
    //    applied to the dashboard, to the leaderboard API and to the frontend
    //    JS — three surfaces, all reached through a browser — while
    //    `swarmllm pool status` went on printing "Total Credits", a CREDITS
    //    column per device, and, on joining, "All credits earned by this device
    //    will be forwarded to the pool owner": a promise of value transfer
    //    about a figure nobody reconciles. "Every surface" had quietly been
    //    read as "every surface the browser reaches", which is this codebase's
    //    most-repeated defect (`.claude/rules/architecture.md` § "One
    //    invariant, N paths").
    //
    //    Scanned as printed OUTPUT rather than as any mention of the word, so
    //    the flag names, doc comments and the forwarding mechanism itself —
    //    which still runs — are untouched.
    let mut cli_offenders: Vec<String> = Vec::new();
    // `src/main.rs` carries the top-level clap tree, so it is part of the CLI
    // surface even though it is not under `src/cli`. **A single FILE in the
    // stack, which the walk has to handle**: written first as a directory-only
    // walk, `read_dir` on a file simply errored and the entry was skipped, so
    // the guard could not fire on main.rs at all. Caught by planting the
    // violation, which is the only way that shape of hole is ever found
    // (`.claude/rules/arch-guards-and-tests.md` § "A source-scanning guard is only as
    // good as the spellings it knows").
    let mut files: Vec<std::path::PathBuf> = Vec::new();
    let mut stack = vec![root.join("src/cli"), root.join("src/main.rs")];
    while let Some(entry) = stack.pop() {
        if entry.is_file() {
            if entry.extension().is_some_and(|x| x == "rs") {
                files.push(entry);
            }
            continue;
        }
        let Ok(rd) = std::fs::read_dir(&entry) else {
            continue;
        };
        for e in rd.filter_map(|e| e.ok()) {
            stack.push(e.path());
        }
    }
    assert!(
        files.iter().any(|p| p.ends_with("main.rs")),
        "the CLI scan must reach src/main.rs — it holds the top-level clap tree"
    );
    {
        for p in &files {
            let p = p.clone();
            let Ok(text) = std::fs::read_to_string(&p) else {
                continue;
            };
            for (line, stmt) in statements(&text) {
                let printing = stmt.contains("println!") || stmt.contains("print!");
                if printing && stmt.to_lowercase().contains("credit") {
                    cli_offenders.push(format!(
                        "{}:{line}: {stmt}",
                        p.strip_prefix(&root).unwrap_or(&p).display()
                    ));
                }
            }
            // A `///` in a clap-derive tree is not a note to the next reader —
            // it is the help text, printed verbatim by `--help`. `statements`
            // drops comments (rightly, for the scan above), so this is a second
            // pass. It is what the first version of this guard missed: the CLI
            // output was cleaned and `swarmllm pool --help` still opened with
            // "Device pool management (combine credits across your devices)",
            // describing the command's PURPOSE as the dormant thing.
            for (i, l) in text.lines().enumerate() {
                let l = l.trim();
                if l.starts_with("///") && l.to_lowercase().contains("credit") {
                    cli_offenders.push(format!(
                        "{}:{}: {l}  (a doc comment here is printed by --help)",
                        p.strip_prefix(&root).unwrap_or(&p).display(),
                        i + 1
                    ));
                }
            }
        }
    }
    assert!(
        cli_offenders.is_empty(),
        "command-line output publishes a credit figure. Credits are dormant and \
         do not become visible again until the exit criteria in \
         docs/CREDITS_DESIGN.md § 6 hold — and that applies to every surface, \
         not only the ones a browser reaches.\n{}",
        cli_offenders.join("\n")
    );

    // 6. And the MCP `node_info` tool hands an agent no balance (decided
    //    2026-11-18, FUTURE_WORK #188): an agent reasons about what it is
    //    given, and may repeat it to its user.
    let tools = std::fs::read_to_string(root.join("src/api/mcp/tools.rs")).expect("read mcp tools");
    let node_info = fn_body(&tools, "async fn tool_node_info(").expect("tool_node_info");
    for figure in ["credit", "\"tier\"", "balance"] {
        assert!(
            !node_info.to_lowercase().contains(figure)
                || node_info
                    .lines()
                    .filter(|l| l.to_lowercase().contains(figure))
                    .all(|l| l.trim_start().starts_with("//")),
            "MCP node_info publishes a credit figure ({figure}) — credits are dormant \
             (docs/CREDITS_DESIGN.md § 4)"
        );
    }
}

/// The CLI half of the guard above must actually be able to fire, on the shape
/// the real code was written in — a `println!` that rustfmt has wrapped across
/// several lines, with the word in the format string rather than on the
/// `println!` line. Planted violation, per `.claude/rules/arch-guards-and-tests.md` §
/// "A source-scanning guard is only as good as the spellings it knows".
#[test]
fn the_dormant_credits_guard_sees_a_printed_balance_rustfmt_has_wrapped() {
    let planted = "fn f() {\n\
        \x20   println!(\n\
        \x20       \"Total Credits: {}\",\n\
        \x20       body.get(\"total_lifetime_credits\").unwrap()\n\
        \x20   );\n\
        }\n";
    assert!(
        statements(planted).iter().any(|(_, s)| {
            (s.contains("println!") || s.contains("print!")) && s.to_lowercase().contains("credit")
        }),
        "the scanner must see a wrapped println! whose credit mention is on a \
         later line than the macro itself"
    );

    // And it must NOT fire on the mechanism, which still runs and is still
    // named in flags and doc comments.
    let benign = "/// Forward credits to the pool owner.\nfn forward_credits() {}\n";
    assert!(
        !statements(benign).iter().any(|(_, s)| {
            (s.contains("println!") || s.contains("print!")) && s.to_lowercase().contains("credit")
        }),
        "a doc comment naming the mechanism is not a published balance"
    );
}

/// Nothing outside `chat.js` may decide "is the user looking at the empty chat
/// state?" from the session.
///
/// That question is about the DOM — `#chat-empty` is on screen or it is not —
/// and the session-shaped proxy for it (`currentSessionId` set, session exists,
/// `messages.length === 0`) is false in the commonest case there is: the very
/// first render, before any session has been created. Four separate callers
/// asked it that way and all four were blind to a fresh page load, so an empty
/// state built before the first stats arrived stayed on screen: a node with 6
/// peers and 11 ready models sat on "no models available yet · looking for
/// other computers" indefinitely (report #027). One of those callers carried a
/// comment naming that exact failure as the thing it existed to prevent.
///
/// `App.chat.refreshEmptyState` is the one answer; it reads the DOM and no-ops
/// when a conversation is showing. `chat.js` is exempt because `newSession`
/// legitimately asks a session question — whether to reuse an empty session
/// rather than make a second one — which is not about what is rendered.
#[test]
fn the_chat_empty_state_is_not_refreshed_on_a_session_shaped_guard() {
    let root = repo_root();
    let mut offenders: Vec<String> = Vec::new();
    let mut stack = vec![root.join("frontend/js")];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for e in rd.filter_map(|e| e.ok()) {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
                continue;
            }
            if !p.extension().is_some_and(|x| x == "js") {
                continue;
            }
            // `chat.js` owns both the refresher and `newSession`.
            if p.file_name().is_some_and(|n| n == "chat.js") {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&p) else {
                continue;
            };
            // Statement-joined so a guard rustfmt-style-wrapped across lines is
            // still seen as one condition (the trap of gotcha #413).
            for (i, stmt) in js_statements(&text) {
                if stmt.contains("messages.length === 0")
                    && (stmt.contains("renderMessages") || stmt.contains("createEmptyState"))
                {
                    offenders.push(format!(
                        "{}:{}: {stmt}",
                        p.strip_prefix(&root).unwrap_or(&p).display(),
                        i
                    ));
                }
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "the chat empty state is being refreshed on a session-shaped guard, which \
         cannot see the first render — the case it is most needed for (report \
         #027). Call `App.chat.refreshEmptyState()`, which asks the DOM.\n{}",
        offenders.join("\n")
    );
}

/// The scanner above must actually be able to see the defect it forbids —
/// including when the condition is spread over several lines, which is how
/// every real instance of it was written.
#[test]
fn the_chat_empty_state_guard_catches_the_defect_it_forbids() {
    let planted = "if (S.activeTab === 'chat' && S.currentSessionId &&\n    \
                   S.sessions[S.currentSessionId] &&\n    \
                   S.sessions[S.currentSessionId].messages.length === 0 &&\n    \
                   App.chat && App.chat.renderMessages) {\n  App.chat.renderMessages();\n}\n";
    let hit = js_statements(planted)
        .into_iter()
        .any(|(_, s)| s.contains("messages.length === 0") && s.contains("renderMessages"));
    assert!(
        hit,
        "the guard cannot see a multi-line session-shaped refresh — it would pass \
         over the very code it exists to forbid"
    );
    // And the control: the shared refresher must NOT be reported.
    let ok = "if (S.activeTab === 'chat' && App.chat && App.chat.refreshEmptyState) {\n  \
              App.chat.refreshEmptyState();\n}\n";
    assert!(
        !js_statements(ok)
            .into_iter()
            .any(|(_, s)| s.contains("messages.length === 0")),
        "the guard reports the correct form"
    );
}

/// Join a JS source into statements, so a condition rustfmt or a human has
/// wrapped across lines is scanned as the one thing it is. Returns
/// (1-based line of the statement's first line, joined text).
fn js_statements(text: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut start = 1usize;
    for (i, raw) in text.lines().enumerate() {
        let l = raw.trim();
        if l.starts_with("//") || l.starts_with("*") || l.starts_with("/*") {
            continue;
        }
        if cur.is_empty() {
            start = i + 1;
        } else {
            cur.push(' ');
        }
        cur.push_str(l);
        // A statement ends at a terminator or a block open/close.
        if l.ends_with(';') || l.ends_with('{') || l.ends_with('}') {
            out.push((start, std::mem::take(&mut cur)));
        }
    }
    if !cur.is_empty() {
        out.push((start, cur));
    }
    out
}

/// Every `var(--x)` written without a fallback must name a property something
/// actually defines.
///
/// CSS makes this failure silent and total: a `var()` reference to an undefined
/// custom property with no fallback is invalid at computed-value time, so the
/// **whole declaration** is dropped — not just that one value. There is no
/// console warning and no visual clue beyond the styling simply not being there.
///
/// It has now shipped twice. On 2026-08-17 four properties were used and never
/// defined (`--text` 18 times, `--bg-elevated` 12), which is why every Settings
/// toggle knob was invisible and the Swarm tab had never once rendered as
/// designed. On 2026-08-18 `--bg` and `--text` were still being used in four
/// more places: the Master/Linked role badges in the pool list had no text
/// colour, and the auto-manage and private-mode status dots in the header had no
/// ring at all.
///
/// The direction of this check is deliberate. Used-but-undefined is a real bug
/// every time; defined-but-unused is not, and a text search reports live things
/// as orphans (gotcha #332). So this asserts only the safe direction.
///
/// `var(--x, fallback)` is excluded on purpose — it degrades rather than breaks,
/// which is exactly what a fallback is for.
#[test]
fn every_css_custom_property_used_without_a_fallback_is_defined() {
    let root = repo_root();

    fn ident_at(bytes: &[u8], mut i: usize) -> Option<(String, usize)> {
        if bytes.get(i) != Some(&b'-') || bytes.get(i + 1) != Some(&b'-') {
            return None;
        }
        let start = i;
        i += 2;
        while matches!(bytes.get(i), Some(c) if c.is_ascii_alphanumeric() || *c == b'-' || *c == b'_')
        {
            i += 1;
        }
        Some((String::from_utf8_lossy(&bytes[start..i]).into_owned(), i))
    }
    fn skip_ws(bytes: &[u8], mut i: usize) -> usize {
        while matches!(bytes.get(i), Some(c) if c.is_ascii_whitespace()) {
            i += 1;
        }
        i
    }

    let mut defined: BTreeSet<String> = BTreeSet::new();
    let mut used: Vec<(String, String)> = Vec::new();

    let mut stack = vec![root.join("frontend")];
    while let Some(d) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&d) else {
            continue;
        };
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
                continue;
            }
            if !matches!(
                p.extension().and_then(|s| s.to_str()),
                Some("css") | Some("js") | Some("html")
            ) {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&p) else {
                continue;
            };
            let b = text.as_bytes();
            let where_ = p
                .strip_prefix(&root)
                .unwrap_or(&p)
                .to_string_lossy()
                .into_owned();

            for i in 0..b.len() {
                // A definition: `--name:` — in a stylesheet rule or an inline style.
                if let Some((name, after)) = ident_at(b, i) {
                    if b.get(skip_ws(b, after)) == Some(&b':') {
                        defined.insert(name);
                        continue;
                    }
                }
                // A definition set from script: setProperty('--name', ...).
                if b[i..].starts_with(b"setProperty(") {
                    let j = skip_ws(b, i + "setProperty(".len());
                    let j = if matches!(b.get(j), Some(b'\'') | Some(b'"')) {
                        j + 1
                    } else {
                        j
                    };
                    if let Some((name, _)) = ident_at(b, j) {
                        defined.insert(name);
                    }
                    continue;
                }
                // A use with no fallback: `var(--name)` and nothing else.
                if b[i..].starts_with(b"var(") {
                    let j = skip_ws(b, i + "var(".len());
                    if let Some((name, after)) = ident_at(b, j) {
                        if b.get(skip_ws(b, after)) == Some(&b')') {
                            used.push((name, where_.clone()));
                        }
                    }
                }
            }
        }
    }

    assert!(
        !used.is_empty() && !defined.is_empty(),
        "the scan found nothing — the frontend layout must have moved, and a test \
         that scans nothing passes for the wrong reason"
    );

    let missing: Vec<String> = used
        .iter()
        .filter(|(name, _)| !defined.contains(name))
        .map(|(name, where_)| format!("{name} used in {where_}"))
        .collect();
    assert!(
        missing.is_empty(),
        "CSS custom properties used with no fallback and never defined — every \
         declaration referencing one is silently dropped in the browser:\n  {}",
        missing.join("\n  ")
    );
}

/// A node's advertised load must come from `SharedState::active_inference_load`,
/// never from `active_pipelines.len()`.
///
/// `active_pipelines` is the *coordinator's* map. `src/daemon/state/mod.rs`
/// documents this explicitly — "a node answering a peer's `RemoteGenerateRequest`
/// or `LayerForward` never appears in it, so anything that consults only
/// `active_pipelines` believes a pure-server node is doing nothing" — and the
/// health ping, the health pong and the scheduler's own local candidate each did
/// exactly that anyway. The doc comment had been there for weeks.
///
/// The effect was the opposite of load balancing, and worst on the most useful
/// node in a swarm: a machine that only serves advertises a load of zero
/// forever, so every coordinator sees it idle, keeps choosing it, and never
/// observes it saturating. Measured 2026-08-20 with one GPU peer present.
///
/// This is enforced rather than documented because documenting it is precisely
/// what failed.
#[test]
fn advertised_load_counts_every_kind_of_work() {
    let root = repo_root();
    let mut sources: Vec<(PathBuf, String)> = Vec::new();
    let mut stack = vec![root.join("src")];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for e in rd.filter_map(|e| e.ok()) {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|x| x == "rs") {
                if let Ok(t) = std::fs::read_to_string(&p) {
                    sources.push((p, t));
                }
            }
        }
    }

    let mut offenders: Vec<String> = Vec::new();
    for (path, text) in &sources {
        let rel = path
            .strip_prefix(&root)
            .unwrap_or(path)
            .to_string_lossy()
            .replace('\\', "/");
        // The helper itself is allowed to say why it does NOT use this map, and
        // `update_restart` asks a different question — "is anything in flight at
        // all", where either map answering yes is enough to defer a restart.
        if rel == "src/daemon/state/mod.rs" || rel == "src/update_restart.rs" {
            continue;
        }
        // The diagnostics dump prints BOTH maps side by side on purpose, so an
        // operator can see them disagree. Collapsing it into the helper would
        // destroy the comparison it exists to make.
        let raw_comparison_is_the_point =
            rel == "src/api/admin.rs" && text.contains("in_flight: {} traces, {} pipelines");
        // Statements, not lines — a wrapped chain hides a dotted path.
        for (line_no, l) in statements(text) {
            if l.contains("active_pipelines.len()") {
                if raw_comparison_is_the_point && l.contains("ss.active_pipelines.len()") {
                    continue;
                }
                // Reporting the map under its own name is honest and stays
                // allowed — a `tracing` field spelled `active_pipelines = ...`
                // claims to be the coordinator's map and is. What this test
                // forbids is the map standing in for something broader, which
                // is always spelled as a different word: `load`,
                // `active_request_count`, `active_requests`.
                if l.contains("active_pipelines =") {
                    continue;
                }
                offenders.push(format!("{rel}:{line_no}: {l}"));
            }
        }
    }

    assert!(
        offenders.is_empty(),
        "a load figure is being derived from `active_pipelines.len()`, which \
         cannot see work this node does for peers or on its local fast path.\n\
         Use `SharedState::active_inference_load()`.\n{}",
        offenders.join("\n")
    );
}

/// Everything that puts a prompt, or anything derived from one, on the wire
/// Non-comment lines (1-indexed) in `text` mentioning `marker`.
fn marker_lines(text: &str, marker: &str) -> Vec<usize> {
    text.lines()
        .enumerate()
        .filter(|(_, l)| !l.trim_start().starts_with("//") && l.contains(marker))
        .map(|(i, _)| i + 1)
        .collect()
}

/// Is there a `share_prefix_cache_with_peers` read, taken from the LIVE config,
/// close enough to line `at` to be gating it?
///
/// Site-level on purpose. This was a whole-FILE check — "the file mentions the
/// marker somewhere, and the words `share_prefix_cache_with_peers` somewhere,
/// and `.cfg()` somewhere" — and the last of those three is satisfied by any of
/// the unrelated `.cfg()` calls these files already make, so it asserted very
/// nearly nothing. A second, ungated send added to either file would have kept
/// it green. Both files are large and the doc comment above is explicit that
/// nothing but this test connects the two paths.
fn live_sharing_gate_near(text: &str, at: usize) -> bool {
    /// How far from the send a gate can sit and still plausibly guard it. The
    /// gate precedes the announce by 9 lines and follows the fetch marker by
    /// 16, so the window has to reach both ways.
    const GATE_WINDOW: usize = 25;
    /// `cfg()` and the field are on one line at one site and five apart at the
    /// other, where the call is a multi-line method chain.
    const CFG_WINDOW: usize = 6;

    let lines: Vec<&str> = text.lines().collect();
    let is_code = |l: &&str| !l.trim_start().starts_with("//");
    let lo = at.saturating_sub(GATE_WINDOW + 1);
    let hi = (at + GATE_WINDOW).min(lines.len());
    (lo..hi).any(|i| {
        if !is_code(&lines[i]) || !lines[i].contains("share_prefix_cache_with_peers") {
            return false;
        }
        // The field alone is not enough: read from the boot snapshot it is a
        // privacy toggle that needs a restart to take effect.
        let clo = i.saturating_sub(CFG_WINDOW);
        let chi = (i + CFG_WINDOW + 1).min(lines.len());
        lines[clo..chi]
            .iter()
            .any(|l| is_code(l) && l.contains("cfg()"))
    })
}

/// Does code within the sharing gate's window of line `at` ask whether the model
/// is kept on this computer (#251)? Same reach as `live_sharing_gate_near`: the
/// check sits beside the node-wide gate at both sites.
fn kept_gate_near(text: &str, at: usize) -> bool {
    const GATE_WINDOW: usize = 25;
    let lines: Vec<&str> = text.lines().collect();
    let lo = at.saturating_sub(GATE_WINDOW + 1);
    let hi = (at + GATE_WINDOW).min(lines.len());
    lines[lo..hi]
        .iter()
        .any(|l| !l.trim_start().starts_with("//") && l.contains("kept_on_this_computer("))
}

#[test]
fn the_kept_model_sharing_guard_sees_a_missing_check() {
    let gated =
        "if s.kept_on_this_computer(&m) { continue; }\nsend(SwarmMessage::PrefixCacheAnnounce(a));";
    let line = marker_lines(gated, "SwarmMessage::PrefixCacheAnnounce")[0];
    assert!(kept_gate_near(gated, line));
    let ungated = "// s.kept_on_this_computer(&m)\nsend(SwarmMessage::PrefixCacheAnnounce(a));";
    let line = marker_lines(ungated, "SwarmMessage::PrefixCacheAnnounce")[0];
    assert!(
        !kept_gate_near(ungated, line),
        "a commented-out check is no check"
    );
}

/// The guard must catch an ungated send and a send gated on the boot snapshot,
/// and must not fire on the two shapes the codebase actually uses. Without this
/// the check can silently weaken back into the whole-file version it replaced.
#[test]
fn the_prefix_sharing_guard_catches_an_ungated_send() {
    // Gate on one line, send below — the announce site's shape.
    let ok_before = "if !state.cfg().inference.share_prefix_cache_with_peers {\n  return;\n}\nsend(SwarmMessage::PrefixCacheAnnounce(a));";
    // Multi-line cfg() chain above, marker above that — the fetch site's shape.
    let ok_after = "SwarmRequest::PrefixKvFetch(req) => {\nlet on = self\n.shared_state\n.cfg()\n.inference\n.share_prefix_cache_with_peers;\nif !on { return; }";
    assert!(live_sharing_gate_near(ok_before, 4));
    assert!(live_sharing_gate_near(ok_after, 1));

    // No gate at all.
    assert!(!live_sharing_gate_near(
        "send(SwarmMessage::PrefixCacheAnnounce(a));",
        1
    ));
    // Gated, but read from the boot snapshot — the #281 shape. A privacy
    // toggle that needs a restart is the bug, not the fix.
    assert!(!live_sharing_gate_near(
        "if !state.config.inference.share_prefix_cache_with_peers { return; }\nsend(a);",
        2
    ));
    // A gate far away in the same file must not count — this is exactly what
    // the whole-file check got wrong.
    let far = format!(
        "if !state.cfg().inference.share_prefix_cache_with_peers {{ return; }}\n{}send(a);",
        "\n".repeat(60)
    );
    assert!(!live_sharing_gate_near(&far, 62));
    // A commented-out gate is not a gate.
    assert!(!live_sharing_gate_near(
        "// if !state.cfg().inference.share_prefix_cache_with_peers { return; }\nsend(a);",
        2
    ));
}

/// must be gated on `inference.share_prefix_cache_with_peers`.
///
/// There are two such paths and they are easy to fix one at a time. The
/// announce broadcasts BLAKE3 hashes chained over the prompt's token blocks to
/// the whole gossip mesh; the serve hands back `SnapshotHeader.tokens`, which
/// is the prompt itself as token IDs. Gating only one leaves the other, and the
/// two are in different subsystems (`daemon/background.rs` and
/// `network/manager/requests.rs`) so nothing but this test connects them.
///
/// The gate must be read through `cfg()` — the live config — because a user who
/// turns prompt sharing off expects it to stop, not to stop after a restart.
/// That is gotcha #281, and a privacy toggle is the worst possible place for it.
#[test]
fn nothing_leaves_this_node_with_a_prompt_in_it_unless_sharing_is_on() {
    let root = repo_root();
    let sites = [
        (
            "src/daemon/background.rs",
            "PrefixCacheAnnounce broadcast",
            "SwarmMessage::PrefixCacheAnnounce",
        ),
        (
            "src/network/manager/requests.rs",
            "PrefixKvFetch serve",
            "SwarmRequest::PrefixKvFetch",
        ),
    ];

    for (rel, what, marker) in sites {
        let src = std::fs::read_to_string(root.join(rel)).unwrap_or_else(|e| panic!("{rel}: {e}"));
        let uses = marker_lines(&src, marker);
        assert!(
            !uses.is_empty(),
            "{rel}: expected to find {what} ({marker}). If this path moved, move \
             the gate with it and update this test — do not delete the assertion."
        );
        for line_no in uses {
            assert!(
                live_sharing_gate_near(&src, line_no),
                "{rel}:{line_no}: {what} is not gated on \
                 inference.share_prefix_cache_with_peers read through cfg(). This \
                 path puts prompt-derived data on the wire, so it must be opt-in, \
                 and the gate must come from the LIVE config — turning a privacy \
                 setting off has to take effect without a restart (gotcha #281)."
            );
            assert!(
                kept_gate_near(&src, line_no),
                "{rel}:{line_no}: {what} does not ask `kept_on_this_computer` — a model \
                 kept on this computer shares nothing of its prompts, whatever the \
                 node-wide setting says (#251)."
            );
        }
    }

    // The default is the whole point: a node nobody configured must not publish
    // anything derived from its user's prompts.
    let cfg = swarmllm::config::Config::default();
    assert!(
        !cfg.inference.share_prefix_cache_with_peers,
        "prefix-cache sharing must default to OFF — the dashboard tells every user \
         'No peer can read your prompts or outputs', and that has to be true for \
         someone who changed no settings."
    );
}

/// The scheduler must not re-derive the local node's speed from `gpu_info`.
///
/// Two sites did — `.map(|g| …gpu_memory_bandwidth_gbps…).unwrap_or(0.0)` — so
/// a processor-only node reported its OWN speed as zero. Both consumers read
/// zero as *unknown* and substitute a generic constant (`UNKNOWN_COMPUTE_MS`;
/// the parallax allocator documents 0 as "treats as average"), so the one node
/// whose speed we can actually measure was the only one priced with a guess,
/// while every remote peer got a real gossiped figure.
///
/// `vram::node_tokens_per_sec_7b` is the shared derivation. The card lookup is
/// still legitimate elsewhere in this file (pricing a *peer's* advertised
/// card), so the check is for the specific composition that skips the
/// processor arm.
#[test]
fn the_local_nodes_speed_is_not_re_derived_from_the_graphics_card_alone() {
    let src = std::fs::read_to_string("src/inference/scheduler/mod.rs").expect("read scheduler");
    // Statement-joined so a chain rustfmt wrapped is still visible (gotcha #413).
    for (line, stmt) in statements(&src) {
        let flat: String = stmt.chars().filter(|c| !c.is_whitespace()).collect();
        assert!(
            !(flat.contains("gpu_info") && flat.contains("estimate_tokens_per_sec_7b")),
            "src/inference/scheduler/mod.rs:{line} derives the local node's speed from \
             gpu_info, so a processor-only node reports 0 and is priced as unknown. \
             Use vram::node_tokens_per_sec_7b, which asks the processor when there is \
             no card."
        );
    }
    assert!(
        src.contains("node_tokens_per_sec_7b"),
        "the scheduler no longer asks for the local node's speed at all — if that is \
         deliberate, retire this guard"
    );
}

/// No surface may answer "how much room does this node have" from the graphics
/// card alone.
///
/// The sibling guard above covers SPEED in one file. This covers MEMORY across
/// the repo, because the same mistake reappeared somewhere the file-scoped scan
/// could not see: `src/api/admin_hf/search.rs` computed
/// `gpu_info.map(|g| g.vram_free_mb * ...).unwrap_or(0)` and gated every
/// `fits_*` flag on the result being non-zero — so on a processor-only node
/// nothing ever fitted, and the model browser's "only show what fits" filter,
/// on by default, hid **every result of every search** including the node's own
/// wishlist "Set this up" button (gotcha #483).
///
/// `vram::node_model_budget_bytes` is the shared derivation; it asks system RAM
/// when there is no usable card. Reading a peer's advertised card is still
/// legitimate — the check is for the specific composition that turns THIS
/// node's absent card into a zero capacity.
#[test]
fn no_surface_reads_this_nodes_capacity_from_the_graphics_card_alone() {
    // The two places that legitimately own the distinction: the helper itself,
    // and the RAM budget it delegates to.
    // `vram.rs` owns the decision. `gossip.rs` is exempt for a different and
    // better reason: it announces `gpu_vram_available_mb`, a field that MEANS
    // graphics memory, and it announces RAM separately on the next lines — so
    // zero there is honest rather than a conflation.
    const OWNS_THE_DECISION: &[&str] = &[
        "src/model/auto_manage/vram.rs",
        "src/pool/manager/gossip.rs",
    ];
    let root = repo_root();
    let mut offenders = Vec::new();
    let mut stack = vec![root.join("src")];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for e in rd.filter_map(|e| e.ok()) {
            let path = e.path();
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            if path.extension().is_none_or(|x| x != "rs") {
                continue;
            }
            let p = path.to_string_lossy().replace('\\', "/");
            if OWNS_THE_DECISION.iter().any(|o| p.ends_with(o)) {
                continue;
            }
            let Ok(src) = std::fs::read_to_string(&path) else {
                continue;
            };
            for (line, stmt) in statements(&src) {
                let flat: String = stmt.chars().filter(|c| !c.is_whitespace()).collect();
                if flat.starts_with("//") {
                    continue;
                }
                if flat.contains("gpu_info")
                    && (flat.contains("vram_free_mb") || flat.contains("vram_total_mb"))
                    && flat.contains("unwrap_or(0")
                {
                    offenders.push(format!("{p}:{line}"));
                }
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "these sites turn 'this node has no graphics card' into 'this node has no \
         memory', which is a different fact and describes every processor-only \
         machine: {offenders:?}. Use vram::node_model_budget_bytes, which asks \
         system RAM when there is no usable card."
    );
}

/// The scan above must be able to see the defect it exists for — planted
/// verbatim, in the shape `search.rs` actually had (gotcha #413: four of five
/// guards could not see what they guarded).
#[test]
fn the_node_capacity_scan_catches_the_shape_it_was_written_for() {
    let planted = r#"
    let available_vram_bytes: u64 = state
        .shared_state
        .gpu_info
        .as_ref()
        .map(|g| g.vram_free_mb * 1024 * 1024)
        .unwrap_or(0);
"#;
    let mut seen = false;
    for (_, stmt) in statements(planted) {
        let flat: String = stmt.chars().filter(|c| !c.is_whitespace()).collect();
        if flat.contains("gpu_info")
            && flat.contains("vram_free_mb")
            && flat.contains("unwrap_or(0")
        {
            seen = true;
        }
    }
    assert!(
        seen,
        "the scan cannot see a chain rustfmt wrapped across seven lines, which is \
         exactly how the real one was written"
    );
}

/// Both halves of the guard above must actually work.
#[test]
fn the_local_speed_guard_catches_the_shape_it_is_written_for() {
    let planted = "        let local_tps = self
            .shared_state
            .gpu_info
                               .as_ref()
            .map(|g| estimate_tokens_per_sec_7b(bw(&g.name), true))
                               .unwrap_or(0.0);
";
    let hit = statements(planted).into_iter().any(|(_, stmt)| {
        let flat: String = stmt.chars().filter(|c| !c.is_whitespace()).collect();
        flat.contains("gpu_info") && flat.contains("estimate_tokens_per_sec_7b")
    });
    assert!(
        hit,
        "the scanner cannot see the wrapped chain it exists to catch"
    );
}

/// The diagnostics report is written to be pasted somewhere public — the
/// dashboard has a one-click "Copy diagnostics" button and `swarmllm
/// diagnostics` prints the same thing — and the person doing the pasting is
/// explicitly not expected to read it first. It carries this machine's
/// addresses and up to ten remembered peer multiaddrs, which on a live node
/// are other people's home IP addresses.
///
/// The redaction is one call at the end of one handler. Nothing else in the
/// system would notice if it went away, and the button's own hint tells the
/// user the output is safe to share.
#[test]
fn the_diagnostics_report_hides_addresses_unless_full_is_asked_for() {
    let src = std::fs::read_to_string("src/api/admin.rs").expect("read admin.rs");
    let body = fn_body(&src, "pub async fn diagnostics(")
        .expect("the diagnostics handler was renamed — re-point this guard");
    // Whitespace-stripped so the assertion is not pinned to whatever rustfmt
    // produced on the day it was written (gotcha #413).
    let flat: String = body.chars().filter(|c| !c.is_whitespace()).collect();

    assert!(
        flat.contains("redact::redact_addresses(&out)"),
        "GET /api/admin/diagnostics no longer redacts network addresses. Its \
         output is copied by a dashboard button whose hint promises the text is \
         safe to share, and it contains every peer address this node remembers."
    );
    assert!(
        flat.contains("query.wants_full()"),
        "the unredacted report must stay behind an explicit `?full=1`, not \
         become the default"
    );

    // The other half: the two surfaces that hand the report to a person must
    // ask for the safe form. `?full=1` belongs to an operator debugging their
    // own machine.
    let cli = std::fs::read_to_string("src/cli/diagnostics.rs").expect("read cli/diagnostics.rs");
    let cli_flat: String = cli.chars().filter(|c| !c.is_whitespace()).collect();
    assert!(
        cli_flat.contains(r#"iffull{"?full=1"}else{""}"#),
        "`swarmllm diagnostics` must default to the redacted report"
    );
    let js = std::fs::read_to_string("frontend/js/components/reference-models.js")
        .expect("read reference-models.js");
    assert!(
        !js.contains("diagnostics?full"),
        "the dashboard's copy button must not request the unredacted report"
    );
}

/// A function's whole body, from its signature to the closing brace in column
/// zero. `None` if the signature is not present.
///
/// Replaces a fixed 1600-character window, which did not reach the end of the
/// function it was reading. `compute_vram_budget` runs to 1698 characters, so
/// the guard below was blind to its last 100 — and a `shared.config.resources`
/// read planted there passed the test, which is gotcha #281's exact defect and
/// the one that cost a 26x slowdown. The `cfg()` call it asserts on sat at
/// offset 1568, twenty characters inside the cap, so twenty characters of
/// unrelated growth anywhere above it would also have failed the test on
/// correct code. Take the body, not a guess at how long the body is.
fn fn_body<'a>(src: &'a str, signature: &str) -> Option<&'a str> {
    let start = src.find(signature)?;
    let rest = &src[start..];
    let end = rest.find("\n}\n").map(|i| i + 2).unwrap_or(rest.len());
    Some(&rest[..end])
}

/// Does this code read the boot-time config snapshot rather than the live one?
///
/// Whitespace is stripped first, because the check it replaces matched one
/// exact indentation (`"shared\n        .config\n        .resources"`). That
/// string is pinned to whatever rustfmt produced on the day it was written, so
/// nesting the call one level deeper would have silently retired the
/// assertion.
///
/// `.config.` is the whole marker: nothing in these budget functions has any
/// business reading the snapshot, so there is no legitimate use to exclude, and
/// naming the receiver (`shared`, `shared_state`, `self.shared`) would just be
/// the same brittleness in another form.
fn reads_the_boot_snapshot(body: &str) -> bool {
    let flat: String = body.chars().filter(|c| !c.is_whitespace()).collect();
    flat.contains(".config.")
}

/// Both halves of the guard above must actually work, on the real shapes.
#[test]
fn the_boot_snapshot_check_is_not_pinned_to_one_formatting() {
    assert!(reads_the_boot_snapshot(
        "shared.config.resources.max_gpu_vram_mb"
    ));
    // The multi-line chain, at any indentation — the form the old check froze.
    assert!(reads_the_boot_snapshot(
        "shared\n        .config\n        .resources"
    ));
    assert!(reads_the_boot_snapshot("shared\n  .config\n  .resources"));
    // A different receiver is the same defect.
    assert!(reads_the_boot_snapshot("shared_state.config.resources"));
    // The live read must not be mistaken for it.
    assert!(!reads_the_boot_snapshot(
        "shared.cfg().resources.inference_vram_budget_mb(gpu_total)"
    ));

    // And the body must be taken whole, or a read in its tail is invisible.
    let src = "pub fn f(x: u32) -> u32 {\n    let a = 1;\n    shared.config.resources.y\n}\n";
    let body = fn_body(src, "pub fn f").expect("body");
    assert!(body.contains("shared.config.resources"));
    assert!(reads_the_boot_snapshot(body));
    assert!(fn_body(src, "pub fn absent").is_none());
}

/// Does this code decide something from the BOOT snapshot's update mode?
fn reads_the_boot_update_mode(text: &str) -> bool {
    statements(text)
        .iter()
        .any(|(_, s)| s.contains(".config.updates.effective_mode()"))
}

/// #281's shape one level up — not a setting read from the snapshot, but
/// whether the code that READS it exists at all. A daemon started with
/// `[updates] mode = "off"` never spawned the update checker, because the
/// spawn was decided on the boot value; turning updates on in Settings then
/// saved, answered "ok", and nothing existed to act on it — although the
/// checker's own loop re-reads the live mode every pass precisely so that
/// switch works without a restart. Only the command-line flag, which no
/// settings save can change, may decide the spawn.
#[test]
fn the_update_checker_exists_unless_the_command_line_forbids_it() {
    let text =
        std::fs::read_to_string(repo_root().join("src/daemon/mod.rs")).expect("daemon/mod.rs");
    assert!(
        !reads_the_boot_update_mode(&text),
        "src/daemon/mod.rs decides something from the boot snapshot's update \
         mode — the update checker's existence must follow the command line \
         (`off_for_this_process`), never a value Settings can change"
    );
    assert!(
        statements(&text)
            .iter()
            .any(|(_, s)| s.contains(".config.updates.off_for_this_process")),
        "the update checker's spawn must be decided on the process flag"
    );

    // The scan must see the violation it exists for, in the shapes rustfmt
    // produces, and must not fire on a comment.
    assert!(reads_the_boot_update_mode(
        "if self.config.updates.effective_mode() != UpdateMode::Off {"
    ));
    assert!(reads_the_boot_update_mode(
        "if self\n    .config\n    .updates\n    .effective_mode()\n    != UpdateMode::Off\n{"
    ));
    assert!(!reads_the_boot_update_mode(
        "// self.config.updates.effective_mode() was the old test\nlet x = 1;"
    ));
}

/// The VRAM budget decides whether a model runs on the graphics card or crawls
/// on the processor, so it must be read from the LIVE config.
///
/// It was not. `compute_vram_budget` read `shared.config.resources` — the
/// snapshot taken at startup — so raising `max_gpu_vram_mb` in Settings saved,
/// answered "ok", wrote the new value to disk, and changed nothing until the
/// daemon restarted. Measured 2026-08-24 on a machine with 7187 MB of its card
/// free: config on disk said 7000, the running daemon reported a 4095 MB
/// budget, and a 6033 MB model was pushed to the processor at 1.0 tok/s.
///
/// Its sibling `ram_budget_now` was given exactly this treatment in August
/// (gotcha #362). The two must not drift apart again.
#[test]
fn the_vram_budget_is_read_live_like_the_ram_budget_beside_it() {
    let root = repo_root();
    let src = std::fs::read_to_string(root.join("src/model/auto_manage/vram.rs")).expect("vram.rs");

    let entry = fn_body(&src, "pub fn compute_vram_budget")
        .expect("compute_vram_budget must exist — if it moved, move this test with it");
    // Its body is the one the capability's card room shares (#483 (b) D1),
    // handed the free reading that capability already took.
    assert!(
        entry.contains("vram_budget_given_free("),
        "compute_vram_budget must stay the budget `vram_budget_given_free` computes"
    );
    let body = fn_body(&src, "fn vram_budget_given_free")
        .expect("vram_budget_given_free must exist — if it moved, move this test with it");

    assert!(
        body.contains("cfg()"),
        "compute_vram_budget must read the live config via cfg(), not the boot \
         snapshot — raising max_gpu_vram_mb has to take effect without a restart"
    );
    assert!(
        !reads_the_boot_snapshot(body),
        "compute_vram_budget still reads shared.config (the boot snapshot)"
    );
}

/// Every dial that names a peer goes through `NetworkManager::dial_peer`, which
/// holds a relay circuit back until this node is connected to its relay (#576).
/// A circuit dialled sooner makes the relay client dial the relay itself, which
/// is refused while this node's own dial to the relay is in flight — at every
/// start — and the circuit fails with it ("oneshot canceled"). Seven sites built
/// their own `DialOpts::peer_id`; one choke point keeps an eighth from
/// re-opening the race.
#[test]
fn every_dial_by_peer_holds_its_circuits_for_their_relay() {
    let net = repo_root().join("src/network");
    let mut sites: Vec<String> = Vec::new();
    let mut stack = vec![net];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for e in rd.filter_map(|e| e.ok()) {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|x| x == "rs") {
                let Ok(text) = std::fs::read_to_string(&p) else {
                    continue;
                };
                for (line_no, call) in statements(&production_code(&text)) {
                    if call.contains("DialOpts::peer_id(") {
                        sites.push(format!("{}:{}", p.display(), line_no));
                    }
                }
            }
        }
    }
    assert!(
        sites.len() == 1 && sites[0].contains("manager/connections.rs"),
        "a dial naming a peer is built only inside `dial_peer` (#576); found:\n  {}",
        sites.join("\n  ")
    );
    let src = std::fs::read_to_string(repo_root().join("src/network/manager/connections.rs"))
        .expect("connections.rs");
    let body = fn_body(&src, "pub(super) fn dial_peer(").expect("dial_peer exists");
    assert!(
        body.contains("DialOpts::peer_id(") && body.contains("circuits_waiting_for_their_relay"),
        "`dial_peer` builds the by-peer dial, and splits the circuits off first"
    );
}

/// Every outbound dial must go through `NetworkManager::dial_checked`, which
/// refuses a peer Identify has shown does not speak SwarmLLM.
///
/// The per-site version of this check shipped and did not hold: two of six
/// sites had it, and the node still opened 17 connections to three foreign
/// nodes in seven minutes — each disconnected 43 ms later by the Identify gate,
/// then dialled again. Working out *which* of the other four was responsible
/// took a `-vv` capture and still did not settle it, which is the argument for
/// a choke point over a checklist: a guard a caller can forget is one a caller
/// will forget.
#[test]
fn every_dial_goes_through_the_foreign_peer_gate() {
    let net = repo_root().join("src/network");
    let mut sites: Vec<String> = Vec::new();
    let mut stack = vec![net];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for e in rd.filter_map(|e| e.ok()) {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|x| x == "rs") {
                let Ok(text) = std::fs::read_to_string(&p) else {
                    continue;
                };
                // Match the FREE-FUNCTION form too, not just `self.swarm`.
                // This test read `self.swarm.dial(` only, and
                // `discovery::bootstrap_peers` took `&mut Swarm` and called
                // `swarm.dial(addr)` — so the one dial site that mattered was
                // invisible to the audit that added this test, and went on
                // dialling every cached address unconditionally and ungated for
                // another release (gotcha #405).
                //
                // Statements rather than lines, and comments are dropped by the
                // scanner — the doc comments that explain this rule tripped the
                // line-based version the first time round.
                for (line_no, call) in statements(&text) {
                    if call.contains("swarm.dial(") {
                        sites.push(format!("{}:{}", p.display(), line_no));
                    }
                }
            }
        }
    }
    // Two sites are permitted, and each is named: `dial_checked`'s own, and
    // the loopback probe, which dials fixed `127.0.0.1` candidate ports that
    // name no peer — nothing for the gate to check and nothing to dedup
    // against. Excluding the whole FILE instead would re-open the hole this
    // test just had, one directory down.
    let loopback: Vec<String> = sites
        .iter()
        .filter(|s| s.contains("discovery.rs"))
        .cloned()
        .collect();
    assert_eq!(
        loopback.len(),
        1,
        "`discovery.rs` may dial exactly once — the loopback probe. Anything \
         else there must go through `dial_checked`.\nFound:\n  {}",
        loopback.join("\n  ")
    );
    assert!(
        std::fs::read_to_string(repo_root().join("src/network/discovery.rs"))
            .is_ok_and(|t| t.contains("pub fn probe_loopback_peers")),
        "the permitted discovery.rs dial is the loopback probe; that function is gone, \
         so re-check what is dialling there"
    );
    sites.retain(|s| !s.contains("discovery.rs"));
    assert_eq!(
        sites.len(),
        1,
        "`self.swarm.dial` may appear exactly once — inside `dial_checked`. \
         Every other dial goes through that helper, or a foreign peer can be \
         re-dialled for the life of the process.\nFound:\n  {}",
        sites.join("\n  ")
    );
    assert!(
        sites[0].contains("connections.rs"),
        "the one permitted call is `dial_checked`'s own, in connections.rs; found {}",
        sites[0]
    );
}

/// Files this repo authors as TEXT, and therefore expects to be greppable.
/// Extension-based rather than content-sniffing on purpose: a content sniff
/// would call a NUL-carrying file "binary" and skip exactly the file the scan
/// exists to catch. Pinned by `the_nul_scan_looks_at_the_files_it_claims_to`.
fn is_text_source_extension(p: &std::path::Path) -> bool {
    p.extension().and_then(|x| x.to_str()).is_some_and(|x| {
        matches!(
            x,
            "md" | "rs"
                | "js"
                | "css"
                | "html"
                | "json"
                | "toml"
                | "sh"
                | "py"
                | "yml"
                | "yaml"
                | "txt"
        )
    })
}

/// The scan above must look at the file types the defect it exists for actually
/// landed in — a scan that cannot reach a file reports success exactly like a
/// clean tree (`.claude/rules/arch-guards-and-tests.md` § "A source-scanning guard is
/// only as good as the spellings it knows"). Markdown alone is what let
/// gotcha #513 through in a `.rs` file.
#[test]
fn the_nul_scan_looks_at_the_files_it_claims_to() {
    use std::path::Path;
    for name in [
        "docs/DIAGNOSTICS.md",
        "src/inference/split/kv_cache.rs",
        "frontend/js/core/utils.js",
        "frontend/css/main.css",
        "frontend/index.html",
        "frontend/i18n/en.json",
        "Cargo.toml",
        ".githooks/pre-push.sh",
        "python/client.py",
        ".github/workflows/ci.yml",
    ] {
        assert!(
            is_text_source_extension(Path::new(name)),
            "{name} is a text file this repo writes and must be scanned for NUL bytes"
        );
    }
    // Binary assets are not text and must not be flagged.
    for name in [
        "frontend/fonts/IBMPlexSans.woff2",
        "docs/img/diagram.png",
        "model.gguf",
    ] {
        assert!(
            !is_text_source_extension(Path::new(name)),
            "{name} is a binary asset and must not be scanned as text"
        );
    }
}

/// Documentation must be greppable, which means no NUL bytes.
///
/// A single NUL makes `file` report "data", makes GNU grep print
/// "binary file matches" and suppress every hit, and makes any `grep`
/// configured to skip binaries (ugrep `-I`, ripgrep by default) return **no
/// matches at all, silently**. The failure is invisible: an empty result looks
/// exactly like the thing not being there.
///
/// Found 2026-08-29 in `docs/DIAGNOSTICS.md`, which had carried one since
/// 2026-08-15 — a shell snippet had a literal NUL where `tr '\0' ' '` was
/// meant, so the documented command was broken too (a shell cannot pass a NUL
/// in argv). The whole debugging guide had been ungreppable for two weeks, and
/// that file's own header warns that "a guide whose greps come back empty is
/// worse than no guide". It was caught only because a search for a section that
/// *did* exist came back empty.
///
/// Deliberately covers every tracked doc, not just the one that broke: nothing
/// about the mistake was specific to that file, and the Rust-side checks kept
/// passing throughout because a NUL is valid UTF-8.
///
/// **Widened from markdown to every text source on 2026-09-09.** Eleven days
/// after this guard shipped, the same defect landed in
/// `src/inference/split/kv_cache.rs` — one NUL inside a comment, which hid that
/// whole file from every repo-wide search until it was found by accident
/// (gotcha #513). The guard could not see it because it filtered on `.md`.
/// Nothing about a NUL is specific to markdown: it is a property of TEXT, so
/// the scan is scoped by "is this a text file we wrote", not by one extension.
#[test]
fn documentation_contains_no_nul_bytes() {
    let root = repo_root();
    let mut offenders = Vec::new();
    // Just the root: `read_dir` returns hidden entries, so `.claude/` and
    // `docs/` are reached by recursion. Seeding them explicitly as well walked
    // them twice and reported every offender twice.
    let mut stack = vec![root.clone()];

    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for e in rd.filter_map(|e| e.ok()) {
            let p = e.path();
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if p.is_dir() {
                // `book/` holds generated output; target/ and .git are noise.
                // `book/` is generated output and `vendor/` is upstream source:
                // a NUL in either is not ours to fix, and both are large.
                if !matches!(name, "target" | ".git" | "node_modules" | "book" | "vendor") {
                    stack.push(p);
                }
                continue;
            }
            if !is_text_source_extension(&p) {
                continue;
            }
            let Ok(bytes) = std::fs::read(&p) else {
                continue;
            };
            if let Some(idx) = bytes.iter().position(|b| *b == 0) {
                let line = bytes[..idx].iter().filter(|b| **b == b'\n').count() + 1;
                offenders.push(format!(
                    "{} (first NUL at byte {idx}, line {line})",
                    p.strip_prefix(&root).unwrap_or(&p).display()
                ));
            }
        }
    }

    assert!(
        offenders.is_empty(),
        "these text files contain NUL bytes, which makes grep skip them silently:\n  {}\n\
         Write the two-character escape (\\0) rather than a literal NUL.",
        offenders.join("\n  ")
    );
}

/// A GGUF header is parsed through a buffered reader, never straight off a
/// `File`.
///
/// `gguf_file::Content::read` walks the metadata with many tiny reads — for
/// every string, a length and then its bytes — so a bare `File` turns each of
/// those into a syscall. A 7.8 MB header carrying a 128k-token vocabulary and
/// 280k merges is roughly 820k of them.
///
/// Measured on the live node 2026-08-29 (gotcha #410): `GET /api/admin/models`
/// took 11.2 s, of which 9.6 s was KERNEL time, because it parses every local
/// model's header and seven call sites were handing over an unbuffered `File`.
/// Optimisation cannot touch syscall cost, which is why the release binary was
/// no faster than a debug one on that path.
///
/// The check is proximity, not naming: a `File::open` a few lines above a
/// Lines in `text` (1-indexed) where a GGUF header is parsed straight off a
/// file handle that was opened, unbuffered, within `WINDOW` lines above.
///
/// Split out from the test so the guard's own effectiveness can be asserted on
/// planted violations. A repo-wide scan that finds nothing is indistinguishable
/// from a scan that cannot find anything, and this one had already been silently
/// blind twice — once to a `match File::open` form, once to `OpenOptions`.
fn unbuffered_gguf_parse_lines(text: &str) -> Vec<usize> {
    /// How far above the call an `open` still counts as "and then parsed it".
    const WINDOW: usize = 6;
    let lines: Vec<&str> = text.lines().collect();
    let is_code = |l: &&str| !l.trim_start().starts_with("//");
    let mut hits = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        // Skip comments, or this trips over the doc comments that explain the
        // rule — the trap a sibling test here already hit.
        if !is_code(line) || !line.contains("Content::read(") {
            continue;
        }
        let window = &lines[i.saturating_sub(WINDOW)..=i];
        // `OpenOptions` counts as opening a file, and is not a corner case: it
        // is what anyone reaching for specific flags writes, and it yields
        // exactly the same unbuffered `File`.
        let opens_a_file = window
            .iter()
            .any(|l| is_code(l) && (l.contains("File::open") || l.contains("OpenOptions")));
        let buffers_it = window
            .iter()
            .any(|l| is_code(l) && (l.contains("BufReader") || l.contains("Cursor")));
        if opens_a_file && !buffers_it {
            hits.push(i + 1);
        }
    }
    hits
}

/// The guard must actually catch each way of writing the defect, and must not
/// fire on the buffered forms the codebase legitimately uses. Without this the
/// scan above can quietly become a no-op and still report success.
#[test]
fn the_unbuffered_gguf_guard_catches_every_form_of_the_defect() {
    let caught = |src: &str| !unbuffered_gguf_parse_lines(src).is_empty();

    // The plain form, and the `match` form that a naming-based rule missed.
    assert!(caught(
        "let mut f = File::open(p)?;\nContent::read(&mut f)?;"
    ));
    assert!(caught(
        "match File::open(p) {\n  Ok(mut f) => Content::read(&mut f),\n}"
    ));
    // `OpenOptions` — the same unbuffered handle, missed until 2026-08-30.
    assert!(caught(
        "let mut f = OpenOptions::new().read(true).open(p)?;\nContent::read(&mut f)?;"
    ));

    // Buffered handles are correct and must stay quiet, or the guard becomes
    // noise and gets suppressed rather than fixed.
    assert!(!caught(
        "let f = File::open(p)?;\nlet mut r = BufReader::new(f);\nContent::read(&mut r)?;"
    ));
    assert!(!caught(
        "let mut r = Cursor::new(&bytes);\nContent::read(&mut r)?;"
    ));
    // A reader built further up has no open next to it and is not this defect.
    assert!(!caught("Content::read(&mut reader)?;"));
    // A comment describing the defect is not the defect — the trap a sibling
    // test in this file actually hit.
    assert!(!caught(
        "// let mut f = File::open(p)?;\n// Content::read(&mut f)?;"
    ));
}

/// Lines that ask sysinfo to describe the WHOLE machine.
///
/// `System::new_all()` enumerates every process on the box; `refresh_all()`
/// then does the same scan again. Both are whole-machine sweeps, and a caller
/// wanting four numbers pays for all 105 processes twice.
///
/// Comments are skipped by `statements`, so the paragraph above — which names
/// both calls — is not itself an offender.
fn whole_machine_sysinfo_lines(text: &str) -> Vec<usize> {
    statements(text)
        .into_iter()
        .filter(|(_, st)| {
            st.contains("System::new_all()")
                || st.contains(".refresh_all()")
                || asks_for_every_subsystem(st)
        })
        .map(|(line, _)| line)
        .collect()
}

/// `RefreshKind::everything()` is the same whole-machine sweep spelled through
/// `new_with_specifics`, so the guard has to know it — otherwise it forbids two
/// spellings of one idea and waves the third through.
///
/// It must NOT match `CpuRefreshKind::everything()` or
/// `ProcessRefreshKind::everything()`: those are narrow kinds, and the second is
/// exactly right inside a `refresh_processes` scoped to one pid. The check is
/// therefore on the character BEFORE the match — a letter means it is part of a
/// longer type name.
fn asks_for_every_subsystem(st: &str) -> bool {
    const NEEDLE: &str = "RefreshKind::everything()";
    st.match_indices(NEEDLE).any(|(i, _)| {
        i == 0
            || !st[..i]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_alphanumeric() || c == '_')
    })
}

/// No site may ask sysinfo to describe the whole machine.
///
/// `GET /api/admin/stats` did, through `detect_hardware`: `System::new_all()`
/// followed by `refresh_all()`, i.e. a full enumeration of every process on the
/// box, twice, to read four numbers — total RAM, used RAM, this process's RSS,
/// and the CPU name and count. Measured on a 105-process machine: **182 ms**
/// against **0.43 ms** for a targeted refresh, which was essentially the whole
/// cost of the endpoint (273 ms, of which 178 ms was kernel time).
///
/// It was the LONE outlier — `vram.rs`, `health/monitor.rs` and
/// `pool/manager/gossip.rs` all already build a bare `System::new()` and
/// refresh only what they read, one of them commenting that this makes it
/// "cheap enough to call at every admission".
///
/// This is gotcha #410's shape on a second endpoint: the dashboard paying
/// kernel time for data it did not ask for. Splitting utime from stime is what
/// found both.
#[test]
fn sysinfo_is_never_asked_to_describe_the_whole_machine() {
    let root = repo_root();
    let mut offenders: Vec<String> = Vec::new();
    let mut stack = vec![root.join("src")];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for e in rd.filter_map(|e| e.ok()) {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
                continue;
            }
            if !p.extension().is_some_and(|x| x == "rs") {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&p) else {
                continue;
            };
            for line_no in whole_machine_sysinfo_lines(&text) {
                offenders.push(format!(
                    "{}:{}",
                    p.strip_prefix(&root).unwrap_or(&p).display(),
                    line_no
                ));
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "sysinfo is being asked to describe the whole machine:\n  {}\n\
         `System::new_all()` and `refresh_all()` enumerate every process on the \
         box. Build a bare `System::new()` and refresh only what you read \
         (`refresh_memory`, `refresh_cpu_list`, `refresh_processes` scoped to \
         an explicit pid list) — 182 ms against 0.43 ms when this was last \
         measured. Note that scoping NARROWLY is not the same as scoping to \
         our own pid: see `the_node_memory_figure_counts_the_model_workers`.",
        offenders.join("\n  ")
    );
}

/// The node's memory figure must count the model workers, not just the daemon.
///
/// The weights and the KV cache live in `swarmllm model-worker` subprocesses,
/// so a figure built from `std::process::id()` alone is not a low estimate of
/// this node's memory — it is blind to essentially all of it. The dashboard
/// showed a few hundred MB on a machine whose resident 14B held gigabytes, and
/// the "Your contribution" bar read 0% while the node was busy serving peers
/// (report #011).
///
/// The pull the other way is real and is why this is pinned: the sibling guard
/// above forbids a whole-machine scan because one cost 182 ms on a polled
/// endpoint (gotcha #417), and the cheapest way to obey it is to measure one
/// pid. Both rules hold at once only by naming an explicit pid LIST — this
/// daemon plus `worker_pids()`.
#[test]
fn the_node_memory_figure_counts_the_model_workers() {
    let src = std::fs::read_to_string(repo_root().join("src/api/admin.rs"))
        .expect("cannot read src/api/admin.rs");
    let body = fn_body(
        &src,
        "fn detect_hardware(shared_state: &crate::daemon::SharedState)",
    )
    .expect("detect_hardware not found — has it been renamed?");
    let flat = statements(body)
        .into_iter()
        .map(|(_, l)| l)
        .collect::<Vec<_>>()
        .join("\n");

    assert!(
        flat.contains("worker_pids()"),
        "detect_hardware no longer asks the pool for its worker pids, so the \
         memory it reports is the daemon's alone — which excludes the model \
         weights and the KV cache, i.e. nearly all of it (report #011)."
    );
    assert!(
        flat.contains("worker_rss_mb"),
        "detect_hardware must report `worker_rss_mb` beside the total: the \
         dashboard tooltip names the two parts, and a reader who remembers the \
         old daemon-only figure needs to see where the rest came from."
    );
}

/// Self-test for the guard above: it must fail on the shape it forbids.
#[test]
fn the_worker_memory_guard_catches_a_daemon_only_measurement() {
    // The pre-#011 body, verbatim in shape: one pid, no pool involvement.
    let planted =
        "fn detect_hardware(shared_state: &crate::daemon::SharedState) -> serde_json::Value {\n\
         let pid = sysinfo::Pid::from_u32(std::process::id());\n\
         sys.refresh_processes(sysinfo::ProcessesToUpdate::Some(&[pid]), true);\n\
         let process_rss_mb = sys.process(pid).map(|p| p.memory()).unwrap_or(0);\n}\n";
    let body = fn_body(
        planted,
        "fn detect_hardware(shared_state: &crate::daemon::SharedState)",
    )
    .expect("the planted function must be findable");
    assert!(
        !body.contains("worker_pids()"),
        "the guard would not have caught the defect it exists for"
    );
}

/// A download speed is a RATE, so every figure written into
/// `speed_bytes_per_sec` must be a quantity divided by an elapsed time.
///
/// The P2P shard path assigned `chunk_len` — the size of the chunk that had
/// just arrived — straight into the field. At a 32 MiB chunk taking ~26 s the
/// dashboard read 33.5 MB/s for a 1.26 MB/s transfer, and because
/// `admin_models::helpers` derives `eta_secs` by dividing the remaining bytes
/// by this figure, the time remaining was wrong by the same factor and never
/// converged. The two HuggingFace writers had always divided properly, which
/// is exactly why it went unnoticed: only downloads from peers looked wrong.
///
/// Assigning a literal `0` is the documented way to say "not downloading" and
/// is allowed.
#[test]
fn a_download_speed_is_a_rate_not_a_size() {
    let root = repo_root();
    let mut offenders: Vec<String> = Vec::new();
    let mut stack = vec![root.join("src")];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for e in rd.filter_map(|e| e.ok()) {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
                continue;
            }
            if !p.extension().is_some_and(|x| x == "rs") {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&p) else {
                continue;
            };
            let stmts = statements(&text);
            for i in 0..stmts.len() {
                if let Some(bad) = speed_assigned_without_a_division(&stmts, i) {
                    offenders.push(format!(
                        "{}:{} — {bad}",
                        p.strip_prefix(&root).unwrap_or(&p).display(),
                        stmts[i].0
                    ));
                }
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "a byte count is being reported as a speed:\n  {}\n\
         `speed_bytes_per_sec` is read by the dashboard AND divided into the \
         remaining bytes to produce an ETA, so a size here is wrong twice. \
         Divide the bytes moved by the seconds they took (see \
         `model::acquisition`'s rolling window for the reference shape), or \
         assign a literal 0 to mean 'not downloading'.",
        offenders.join("\n  ")
    );
}

/// The right-hand side of a `speed_bytes_per_sec = ...` assignment, when that
/// value is neither a literal zero nor derived from a division.
///
/// `stmts` is the whole file so a bare identifier can be followed back to
/// where it was computed — `progress.rs` divides into a local and then assigns
/// it, which is correct and which a check on the assignment alone reads as a
/// bare size.
fn speed_assigned_without_a_division(stmts: &[(usize, String)], at: usize) -> Option<String> {
    let stmt = &stmts[at].1;
    let idx = stmt.find("speed_bytes_per_sec")?;
    let rest = stmt[idx + "speed_bytes_per_sec".len()..].trim_start();
    // Only an assignment; `==`, `>` and a struct-literal `:` are reads.
    let rhs = rest.strip_prefix('=')?;
    if rhs.starts_with('=') {
        return None;
    }
    let rhs = rhs.split(';').next()?.trim();
    if rhs.is_empty() || rhs == "0" || rhs.contains('/') {
        return None;
    }
    // A bare identifier: accept it if it was computed by a division not far
    // above. Anything else (a field, a call, an arithmetic expression with no
    // division) is a size being passed off as a rate.
    if rhs.chars().all(|c| c.is_alphanumeric() || c == '_') {
        let lo = at.saturating_sub(20);
        let assigns_by_division = stmts[lo..at].iter().any(|(_, prev)| {
            let flat: String = prev.chars().filter(|c| !c.is_whitespace()).collect();
            (flat.contains(&format!("let{rhs}=")) || flat.contains(&format!("{rhs}=")))
                && prev.contains('/')
        });
        if assigns_by_division {
            return None;
        }
    }
    Some(rhs.to_string())
}

/// Self-test: the scan must catch the shape it forbids, and pass the two it allows.
#[test]
fn the_download_speed_guard_catches_a_size_reported_as_a_rate() {
    let one = |l: &str| {
        let v = vec![(1usize, l.to_string())];
        speed_assigned_without_a_division(&v, 0)
    };
    // the defect
    assert!(one("entry.speed_bytes_per_sec = chunk_len;").is_some());
    // the allowed forms
    assert!(one("job.status.speed_bytes_per_sec = 0;").is_none());
    assert!(one("entry.speed_bytes_per_sec = (chunk_len as f64 / chunk_secs) as u64;").is_none());
    // reads, not writes
    assert!(one("if status.speed_bytes_per_sec > 0").is_none());
    assert!(one("\"speed_bytes_per_sec\": entry.speed_bytes_per_sec,").is_none());

    // a bare identifier computed by a division just above is fine …
    let ok = vec![
        (
            1usize,
            "let speed = (moved as f64 / dt) as u64;".to_string(),
        ),
        (2usize, "entry.speed_bytes_per_sec = speed;".to_string()),
    ];
    assert!(speed_assigned_without_a_division(&ok, 1).is_none());
    // … and the same shape without one is not.
    let bad = vec![
        (1usize, "let speed = chunk_len;".to_string()),
        (2usize, "entry.speed_bytes_per_sec = speed;".to_string()),
    ];
    assert!(speed_assigned_without_a_division(&bad, 1).is_some());
}

/// Resolving an API key must not ANNOUNCE a file write it does not perform.
///
/// `resolve_api_key` deliberately does not touch the data directory — only the
/// daemon's own startup calls `publish_api_key_file` — and
/// `tests/api_key_side_effects.rs` guards that behaviour, because the write
/// really did overwrite running nodes' keys twice (2026-07-31, 2026-08-01).
///
/// The BANNER outlived that fix. It kept printing `Saved to: <path>` and
/// `Recover anytime: cat <path>`, so every test that builds a `SharedState`
/// announced, on a developer's machine, that it had just overwritten the
/// api_key of whatever node they had running. The message is indistinguishable
/// from the regression it sits next to, and cost a real investigation on
/// 2026-08-30 before the file's mtime proved nothing had been written.
///
/// A message asserting something the code deliberately stopped doing is a stale
/// comment that the user can see.
#[test]
fn resolving_an_api_key_does_not_announce_a_file_write() {
    let root = repo_root();
    let src = std::fs::read_to_string(root.join("src/daemon/helpers.rs")).expect("helpers.rs");
    let body = fn_body(
        &src,
        "pub(super) fn resolve_api_key(config: &Config, db: &Database) -> String {",
    )
    .expect("resolve_api_key must still exist with this signature");

    // Scan STATEMENTS, not raw text: the comment above the banner quotes both
    // phrases to explain why they were removed, and a raw `contains` trips on
    // its own explanation — the trap a sibling test in this file already hit.
    let code: String = statements(body)
        .into_iter()
        .map(|(_, st)| st)
        .collect::<Vec<_>>()
        .join("\n");
    for claim in ["Saved to", "Recover anytime"] {
        assert!(
            !code.contains(claim),
            "`resolve_api_key` prints {claim:?}, but it does NOT write the api_key \
             file — `publish_api_key_file` does, from daemon startup only. Printing \
             this makes every SharedState-building test look like it just clobbered \
             a running node's key. Say what was actually done, or move the line to \
             where the write happens."
        );
    }
    // The banner must still exist — first-run users need the key, and deleting
    // it to satisfy the assertions above would be the wrong fix.
    assert!(
        code.contains("Generated new API key") && code.contains("KEY:"),
        "the first-run key banner has gone; users need to see the key they were given"
    );
}

/// Every test count the README quotes, as `(count, label)` pairs.
///
/// The README states the figure twice — once in the status banner near the top,
/// once in the disclosure note at the bottom — and nothing tied them together.
fn readme_test_counts(text: &str) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    for (i, _) in text.match_indices(" lib tests + ") {
        let before: String = text[..i]
            .chars()
            .rev()
            .take_while(|c| c.is_ascii_digit())
            .collect();
        let lib: u32 = match before.chars().rev().collect::<String>().parse() {
            Ok(v) => v,
            Err(_) => continue,
        };
        let after = &text[i + " lib tests + ".len()..];
        let integ: u32 = match after
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect::<String>()
            .parse()
        {
            Ok(v) => v,
            Err(_) => continue,
        };
        out.push((lib, integ));
    }
    out
}

/// The README's test counts must agree with each other AND with `CLAUDE.md`.
///
/// The README quoted the figure in two places and they **disagreed** — "1218
/// lib tests + 79 integration" in the status banner, "1169 lib tests + 75
/// integration" in the disclosure note at the bottom — while the real number
/// was 2155. Both had been wrong for months and nothing looked at either.
///
/// It matters more than an ordinary stale number because of where it sits: the
/// disclosure note offers the count as the evidence on which to "judge the
/// project on its technical merits". A figure produced for that purpose has to
/// be right, and one that contradicts itself two screens further up is worse
/// than none.
///
/// `CLAUDE.md` is the single source of truth (it is the file re-measured after
/// a run), so updating it is what this test asks for. Same shape as the MSRV
/// guard above, which exists because one version was promised in seven places.
#[test]
fn the_readme_test_counts_agree_with_each_other_and_with_claude_md() {
    let root = repo_root();
    let readme = std::fs::read_to_string(root.join("README.md")).expect("README.md");
    let claude = std::fs::read_to_string(root.join("CLAUDE.md")).expect("CLAUDE.md");

    let canonical_lib: u32 = claude
        .split("**")
        .find_map(|seg| seg.strip_suffix(" lib").and_then(|n| n.parse().ok()))
        .expect("CLAUDE.md must state the lib-test count as `**<n> lib**`");
    let canonical_integ: u32 = claude
        .split(" integration (")
        .next()
        .and_then(|s| {
            let tail: String = s.chars().rev().take_while(|c| c.is_ascii_digit()).collect();
            tail.chars().rev().collect::<String>().parse().ok()
        })
        .expect("CLAUDE.md must state the integration count as `<n> integration (`");

    let found = readme_test_counts(&readme);
    assert!(
        !found.is_empty(),
        "README.md no longer states a test count in the `<n> lib tests + <n> integration tests`          form this guard reads. Either restore that wording or update the guard."
    );
    for (lib, integ) in &found {
        assert_eq!(
            (*lib, *integ),
            (canonical_lib, canonical_integ),
            "README.md claims {lib} lib + {integ} integration tests; CLAUDE.md says              {canonical_lib} + {canonical_integ}. The README states this figure in more than one              place and they must all match CLAUDE.md, which is the one re-measured after a run.              All README occurrences found: {found:?}"
        );
    }
}

/// The releases `## [x.y.z…] — YYYY-MM-DD` headings name in a changelog,
/// newest first: the version, and its day (days since 1970-01-01) when dated.
fn changelog_releases(changelog: &str) -> Vec<(String, Option<i64>)> {
    changelog
        .lines()
        .filter_map(|l| l.strip_prefix("## ["))
        .filter_map(|l| l.split_once(']'))
        .filter(|(v, _)| v.starts_with(|c: char| c.is_ascii_digit()))
        .map(|(v, rest)| {
            let date = rest.trim_start_matches([' ', '—', '-']);
            (v.to_string(), date.get(..10).and_then(civil_day))
        })
        .collect()
}

/// Days since 1970-01-01 of a `YYYY-MM-DD` date (Howard Hinnant's
/// `days_from_civil`).
fn civil_day(date: &str) -> Option<i64> {
    let mut parts = date.split('-').map(|p| p.parse::<i64>().ok());
    let (y, m, d) = (parts.next()??, parts.next()??, parts.next()??);
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return None;
    }
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * ((m + 9) % 12) + 2) / 5 + d - 1;
    Some(era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719_468)
}

/// `text` as a reader of the rendered page sees it: its HTML comments removed.
fn without_html_comments(text: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some(i) = rest.find("<!--") {
        out.push_str(&rest[..i]);
        rest = rest[i..].find("-->").map_or("", |e| &rest[i + e + 3..]);
    }
    out.push_str(rest);
    out
}

/// How old an across-computer speed may be: measured on a release at most
/// this many days before the newest (user, 2026-11-09: "it should be
/// uptodate numbers only").
const README_SPEED_MAX_AGE_DAYS: i64 = 7;

/// `[package] version` in a Cargo.toml.
fn package_version(cargo_toml: &str) -> String {
    cargo_toml
        .split("[package]")
        .nth(1)
        .and_then(|pkg| {
            pkg.lines()
                .find_map(|l| l.trim().strip_prefix("version = \""))
                .and_then(|v| v.split('"').next())
        })
        .expect("Cargo.toml must state `[package] version = \"…\"`")
        .to_string()
}

/// Every `v<x>.<y>.<z>` a text cites, without the `v`.
fn cited_versions(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for (i, _) in text.match_indices('v') {
        if text[..i]
            .chars()
            .next_back()
            .is_some_and(|c| c.is_ascii_alphanumeric())
        {
            continue;
        }
        let v: String = text[i + 1..]
            .chars()
            .take_while(|c| c.is_ascii_digit() || *c == '.')
            .collect();
        let v = v.trim_end_matches('.');
        if v.split('.').count() == 3 && v.split('.').all(|p| !p.is_empty()) {
            out.push(v.to_string());
        }
    }
    out
}

/// What is wrong with the README's "How fast is it?" section for a tree at
/// `cargo_version` whose changelog names `released` (newest first).
fn readme_speed_problems(
    readme: &str,
    cargo_version: &str,
    released: &[(String, Option<i64>)],
) -> Vec<String> {
    let bare = |v: &str| v.split('-').next().unwrap_or(v).to_string();
    let released_bare: Vec<String> = released.iter().map(|(v, _)| bare(v)).collect();
    let day_of = |v: &str| {
        released
            .iter()
            .find(|(r, _)| bare(r) == v)
            .and_then(|(_, d)| *d)
    };
    let mut problems = Vec::new();
    let (Some(start), Some(end)) = (
        readme.find("<!-- speeds:begin"),
        readme.find("<!-- speeds:end -->"),
    ) else {
        return vec![
            "README.md has lost its `<!-- speeds:begin … -->` / `<!-- speeds:end -->` \
                     markers, which this guard reads. Restore them or update the guard."
                .into(),
        ];
    };
    let section = &readme[start..end];
    let stamp = section
        .split("-->")
        .next()
        .and_then(|marker| marker.split("reviewed for ").nth(1))
        .and_then(|s| s.split_whitespace().next())
        .map(|s| s.trim_end_matches(['.', ',']).to_string());
    if stamp.as_deref() != Some(cargo_version) {
        problems.push(format!(
            "README.md's speed section says `reviewed for {}` but Cargo.toml is {cargo_version}. \
             A release's bump commit refreshes it (.claude/rules/completeness.md § \"README \
             speeds\"): run `python3 -I examples/readme_speeds.py \
             ~/swarmllm-gate/v<previous release>/out/speed.jsonl`, measure again or remove any \
             across-computer row this guard calls too old, then write `reviewed for \
             {cargo_version}`.",
            stamp.as_deref().unwrap_or("<nothing>")
        ));
    }
    // A release check whose absolute speeds describe the MACHINE, not the
    // release — another program on the card, against "a rig shares the machine
    // with nothing" (#708) — is skipped by name and reason in a
    // `<!-- release-check:skipped v<x.y.z> — <why> -->` marker, and the table
    // comes from the newest check before it. A marker stands while the table is
    // OLDER than the release it names — it says why the table is not from that
    // check, and two checks in a row can share the machine (.269 and .270 did)
    // — and goes once the table is from that check or a newer one.
    let block = match (
        section.find("<!-- release-check:begin -->"),
        section.find("<!-- release-check:end -->"),
    ) {
        (Some(b), Some(e)) if b < e => Some(&section[b..e]),
        _ => None,
    };
    let table_check = block.and_then(|b| cited_versions(b).into_iter().next());
    let triple = |v: &str| -> Vec<u64> { v.split('.').map(|p| p.parse().unwrap_or(0)).collect() };
    let mut skipped = Vec::new();
    for (i, _) in section.match_indices("<!-- release-check:skipped") {
        let marker = section[i..].split("-->").next().unwrap_or_default();
        let named = cited_versions(marker);
        let why_words = named
            .first()
            .and_then(|v| marker.split(&format!("v{v}")).nth(1))
            .map(|why| {
                why.trim_start_matches([' ', ':', '—', '-'])
                    .split_whitespace()
                    .count()
            })
            .unwrap_or(0);
        let newer_than_the_table =
            |v: &String| table_check.as_ref().is_none_or(|t| triple(v) > triple(t));
        match named.first() {
            Some(v) if why_words >= 5 && released_bare.contains(v) && newer_than_the_table(v) => {
                skipped.push(v.clone())
            }
            Some(v) if why_words >= 5 => problems.push(format!(
                "README.md skips the v{v} release check, but the table is not older than it \
                 (or v{v} was never released): remove its `release-check:skipped` marker."
            )),
            _ => problems.push(
                "A `release-check:skipped` marker names the release check it skips and says why \
                 in five words or more: `<!-- release-check:skipped v<x.y.z> — <why> -->`."
                    .into(),
            ),
        }
    }
    let newest: Vec<&String> = released_bare
        .iter()
        .filter(|v| !skipped.contains(v))
        .take(2)
        .collect();
    match block {
        Some(b) => match cited_versions(b).first() {
            Some(v) if newest.contains(&v) => {}
            Some(v) => problems.push(format!(
                "README.md's one-computer table is from the v{v} release check, but the newest \
                 releases are {newest:?}: run `python3 -I examples/readme_speeds.py \
                 ~/swarmllm-gate/v<newest checked>/out/speed.jsonl` (it writes that block). \
                 If that check shared the machine with another program, skip it by name \
                 instead: `<!-- release-check:skipped v<x.y.z> — <why> -->`."
            )),
            None => problems.push(
                "README.md's release-check block names no version; regenerate it with \
                 examples/readme_speeds.py."
                    .into(),
            ),
        },
        None => problems.push(
            "README.md's speed section has lost its `<!-- release-check:begin/end -->` \
             markers, which examples/readme_speeds.py writes between."
                .into(),
        ),
    }
    for v in cited_versions(section) {
        if !released_bare.contains(&v) {
            problems.push(format!(
                "README.md's speed section cites v{v}, which no CHANGELOG heading names. The \
                 README shows what users can download: a figure only main has waits for the \
                 release that ships it."
            ));
        }
    }
    // A reader sees current figures and no version or date they were measured
    // on (user, 2026-11-09: "i dont want 'it ran this fast at version x' also,
    // it should be uptodate numbers only"). The version a figure was measured
    // on is kept in an HTML comment, where this guard reads it.
    let visible = without_html_comments(section);
    for v in cited_versions(&visible) {
        problems.push(format!(
            "README.md's speed section shows v{v} to its readers. Keep the version a figure was \
             measured on in an HTML comment (`<!-- measured on v{v} -->`); the reader sees only \
             current figures."
        ));
    }
    const MONTHS: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    let words: Vec<&str> = visible.split(|c: char| !c.is_ascii_alphabetic()).collect();
    for month in MONTHS.iter().filter(|m| words.contains(m)) {
        problems.push(format!(
            "README.md's speed section dates a figure (\"{month}\"). It shows current figures \
             only: measure it again, or remove it."
        ));
    }
    // Every figure outside the release-check block (whose age the rule above
    // bounds) and the skip markers was measured on a release of the last
    // README_SPEED_MAX_AGE_DAYS before the newest.
    let mut rows = section.to_string();
    if let Some(b) = block {
        rows = rows.replace(b, "");
    }
    let rows: String = rows
        .split("<!-- release-check:skipped")
        .enumerate()
        .map(|(i, part)| match i {
            0 => part,
            _ => part.split_once("-->").map_or("", |(_, after)| after),
        })
        .collect();
    let newest_day = released.first().and_then(|(_, d)| *d);
    for v in cited_versions(&rows) {
        match (day_of(&v), newest_day) {
            (Some(day), Some(newest)) => {
                if newest - day > README_SPEED_MAX_AGE_DAYS {
                    problems.push(format!(
                        "README.md's speed section has a figure measured on v{v}, {} days \
                         before the newest release; it shows figures from the last \
                         {README_SPEED_MAX_AGE_DAYS} days only. Measure it again on the \
                         current release, or remove it.",
                        newest - day
                    ))
                }
            }
            // An unreleased version is reported above.
            _ if !released_bare.contains(&v) => {}
            _ => problems.push(format!(
                "CHANGELOG.md's newest heading or v{v}'s has no date (`## [x.y.z] — \
                 YYYY-MM-DD`), which this guard needs to tell a README speed's age."
            )),
        }
    }
    problems
}

/// The README's speed tables are refreshed in every release's bump commit
/// (user, 2026-10-29: "make a rule to keep them updated").
///
/// A figure in a README goes stale silently — the old GPU benchmark there
/// outlived both features it was credited to (gotcha #257). So the section
/// carries the version it was last reviewed for, and a bump that changes
/// `Cargo.toml`'s version without reviewing it fails here; the commit gate
/// runs this file on any commit touching `Cargo.toml` or `README.md`. The
/// one-computer table must come from one of the two newest release checks not
/// skipped by a marker (`examples/readme_speeds.py` writes it from the gate's
/// own records), no row may cite a version that was never released, and
/// (user, 2026-11-09) a reader sees no version or month — each figure's
/// version sits in an HTML comment — and no across-computer figure older than
/// `README_SPEED_MAX_AGE_DAYS`.
#[test]
fn the_readme_speeds_are_reviewed_at_every_release() {
    let root = repo_root();
    let readme = std::fs::read_to_string(root.join("README.md")).expect("README.md");
    let changelog = std::fs::read_to_string(root.join("CHANGELOG.md")).expect("CHANGELOG.md");
    let cargo = std::fs::read_to_string(root.join("Cargo.toml")).expect("Cargo.toml");
    let released = changelog_releases(&changelog);
    assert!(
        released.len() >= 2,
        "CHANGELOG.md names fewer than two releases in `## [x.y.z]` headings: {released:?}"
    );
    let problems = readme_speed_problems(&readme, &package_version(&cargo), &released);
    assert!(problems.is_empty(), "{}", problems.join("\n\n"));
}

/// The guard above fires on each thing it exists to catch.
#[test]
fn the_readme_speeds_guard_catches_a_release_that_did_not_refresh_them() {
    // Twenty releases, one a day.
    let released = |top: u32| -> Vec<(String, Option<i64>)> {
        (top - 19..=top)
            .rev()
            .map(|n| (format!("0.3.{n}-alpha"), Some(i64::from(n))))
            .collect()
    };
    let section = |stamp: &str, check: &str, rows: &str| {
        format!(
            "intro\n<!-- speeds:begin, reviewed for {stamp}. Refreshed at every release -->\n\
             <!-- release-check:begin -->\n<!-- from the v{check} release check -->\n\
             **On one computer**\n<!-- release-check:end -->\n{rows}\n<!-- speeds:end -->\nrest"
        )
    };
    let row = |measured: &str| format!("| 14B | 40 |\n<!-- measured on v{measured} -->");
    let fresh = section("0.3.261-alpha", "0.3.260", &row("0.3.255"));
    assert_eq!(
        readme_speed_problems(&fresh, "0.3.261-alpha", &released(261)),
        Vec::<String>::new()
    );
    // The next bump, nothing refreshed: the stamp and the check table are both stale.
    let missed = readme_speed_problems(&fresh, "0.3.262-alpha", &released(262));
    assert_eq!(missed.len(), 2, "{missed:?}");
    assert!(missed[0].contains("reviewed for 0.3.261-alpha"));
    assert!(missed[1].contains("v0.3.260 release check"));
    // A row citing a build only main has.
    let early = section("0.3.261-alpha", "0.3.260", &row("0.3.262"));
    let cited = readme_speed_problems(&early, "0.3.261-alpha", &released(261));
    assert!(
        cited.len() == 1 && cited[0].contains("v0.3.262"),
        "{cited:?}"
    );
    // A version or a month the reader sees, in a row or in the check's block.
    let shown = section("0.3.261-alpha", "0.3.260", "| 14B | 40 | v0.3.255 |");
    let shown = readme_speed_problems(&shown, "0.3.261-alpha", &released(261));
    assert!(
        shown.len() == 1 && shown[0].contains("shows v0.3.255"),
        "{shown:?}"
    );
    let block_shown = fresh.replace(
        "<!-- from the v0.3.260 release check -->",
        "the v0.3.260 release check",
    );
    let block_shown = readme_speed_problems(&block_shown, "0.3.261-alpha", &released(261));
    assert!(
        block_shown.len() == 1 && block_shown[0].contains("shows v0.3.260"),
        "{block_shown:?}"
    );
    let dated = section(
        "0.3.261-alpha",
        "0.3.260",
        "| 14B | 40, measured in October |\n<!-- v0.3.255 -->",
    );
    let dated = readme_speed_problems(&dated, "0.3.261-alpha", &released(261));
    assert!(
        dated.len() == 1 && dated[0].contains("\"October\""),
        "{dated:?}"
    );
    // An across-computer figure older than README_SPEED_MAX_AGE_DAYS; one
    // exactly that old still stands.
    let old = section("0.3.270-alpha", "0.3.269", &row("0.3.262"));
    let old = readme_speed_problems(&old, "0.3.270-alpha", &released(270));
    assert!(old.len() == 1 && old[0].contains("8 days"), "{old:?}");
    let week = section("0.3.270-alpha", "0.3.269", &row("0.3.263"));
    assert_eq!(
        readme_speed_problems(&week, "0.3.270-alpha", &released(270)),
        Vec::<String>::new()
    );
    // An undated newest heading leaves a figure's age unknown.
    let mut undated = released(261);
    undated[0].1 = None;
    let undated = readme_speed_problems(&fresh, "0.3.261-alpha", &undated);
    assert!(
        undated.len() == 1 && undated[0].contains("has no date"),
        "{undated:?}"
    );
    // A check that shared the machine, skipped by name with its reason: the
    // table may come from the check before it.
    let skip = "<!-- release-check:skipped v0.3.261 — another program held the card through it -->";
    let skipping = section("0.3.262-alpha", "0.3.260", skip);
    assert_eq!(
        readme_speed_problems(&skipping, "0.3.262-alpha", &released(262)),
        Vec::<String>::new()
    );
    // A marker with no reason skips nothing: it and the old table both fail.
    let unexplained = section(
        "0.3.262-alpha",
        "0.3.260",
        "<!-- release-check:skipped v0.3.261 -->",
    );
    let unexplained = readme_speed_problems(&unexplained, "0.3.262-alpha", &released(262));
    assert_eq!(unexplained.len(), 2, "{unexplained:?}");
    // Once the table is from a check as new as the release it names, the marker goes.
    let stale = section("0.3.263-alpha", "0.3.262", skip);
    let stale = readme_speed_problems(&stale, "0.3.263-alpha", &released(263));
    assert!(
        stale.len() == 1 && stale[0].contains("remove its `release-check:skipped` marker"),
        "{stale:?}"
    );
    // Two checks in a row that shared the machine, each skipped with its
    // reason: the table may come from the check before both. With only the
    // newer one skipped, the older one is still owed.
    let skip_262 = "<!-- release-check:skipped v0.3.262 — another program held the card again -->";
    let both = section("0.3.263-alpha", "0.3.260", &format!("{skip}\n{skip_262}"));
    assert_eq!(
        readme_speed_problems(&both, "0.3.263-alpha", &released(263)),
        Vec::<String>::new()
    );
    let one = section("0.3.263-alpha", "0.3.260", skip_262);
    let one = readme_speed_problems(&one, "0.3.263-alpha", &released(263));
    assert!(
        one.len() == 1 && one[0].contains("v0.3.260 release check"),
        "{one:?}"
    );
    // Markers gone.
    assert_eq!(
        readme_speed_problems("no section", "0.3.261-alpha", &released(261)).len(),
        1
    );
    assert_eq!(
        cited_versions("v0.3.260, (v0.3.255) dev0.1.2 v1.2"),
        ["0.3.260", "0.3.255"]
    );
    assert_eq!(without_html_comments("a<!-- b -->c<!-- d"), "ac");
    let day = |d: &str| civil_day(d).expect(d);
    assert_eq!(day("1970-01-01"), 0);
    assert_eq!(day("2026-11-09") - day("2026-11-02"), 7);
    assert_eq!(day("2024-03-01") - day("2024-02-28"), 2);
    assert_eq!(civil_day("2026-13-01"), None);
    assert_eq!(
        changelog_releases("## [0.3.279-alpha] — 2026-11-09\n## [Unreleased]\n## [0.3.1] - 2025-01-02\n## [0.3.0]\n"),
        [
            ("0.3.279-alpha".to_string(), Some(day("2026-11-09"))),
            ("0.3.1".to_string(), Some(day("2025-01-02"))),
            ("0.3.0".to_string(), None),
        ]
    );
}

/// What the README's top claims about speed, and the table in its speed
/// section that measures it. The tables age out (`README_SPEED_MAX_AGE_DAYS`),
/// and a claim left standing after its table went would be a claim nothing
/// measures (2026-12-13, the README rewritten for people who star it to run
/// it). The headline's figures have their own guard below.
const README_CLAIMS_AND_THEIR_TABLES: &[(&str, &str)] = &[
    ("faster than llama.cpp", "**Against llama.cpp.**"),
    ("the speed of llama.cpp", "**Against llama.cpp.**"),
    ("faster than it can alone", "**Across computers.**"),
    ("faster together", "**Across computers.**"),
];

/// Each claim the README makes outside its speed section about speed, with the
/// table inside it that must still be there.
fn readme_claims_without_their_tables(readme: &str) -> Vec<String> {
    let (Some(begin), Some(end)) = (
        readme.find("<!-- speeds:begin"),
        readme.find("<!-- speeds:end -->"),
    ) else {
        return vec![
            "README.md has no `<!-- speeds:begin` … `<!-- speeds:end -->` section.".into(),
        ];
    };
    let outside = format!("{}{}", &readme[..begin], &readme[end..]);
    let inside = &readme[begin..end];
    README_CLAIMS_AND_THEIR_TABLES
        .iter()
        .filter(|(claim, table)| outside.contains(claim) && !inside.contains(table))
        .map(|(claim, table)| {
            format!(
                "README.md says \"{claim}\" outside its speed section, but the speed section has no \
                 {table} table any more: measure it again on the current release, or take the claim \
                 out of the README's top."
            )
        })
        .collect()
}

#[test]
fn the_readmes_speed_claims_keep_their_tables() {
    let readme = std::fs::read_to_string(repo_root().join("README.md")).expect("README.md");
    let problems = readme_claims_without_their_tables(&readme);
    assert!(problems.is_empty(), "{}", problems.join("\n\n"));
}

/// The guard above fires on a claim whose table went, and only then.
#[test]
fn the_readme_claims_guard_catches_a_claim_left_without_its_table() {
    let page = |top: &str, tables: &str| {
        format!("# x\n{top}\n<!-- speeds:begin, reviewed -->\n{tables}\n<!-- speeds:end -->\nmore")
    };
    let both = "**Across computers.** rows\n**Against llama.cpp.** rows";
    let claims = "faster than llama.cpp and faster than it can alone";
    assert!(readme_claims_without_their_tables(&page(claims, both)).is_empty());
    assert!(readme_claims_without_their_tables(&page("no claims", "")).is_empty());
    let one_gone = readme_claims_without_their_tables(&page(claims, "**Across computers.** rows"));
    assert_eq!(one_gone.len(), 1, "{one_gone:?}");
    assert!(one_gone[0].contains("llama.cpp"));
    assert_eq!(
        readme_claims_without_their_tables(&page(claims, "")).len(),
        2,
        "both claims, neither table"
    );
    // A claim INSIDE the speed section is the table's own prose, never checked.
    assert!(readme_claims_without_their_tables(&page("", "faster than llama.cpp")).is_empty());
}

/// Every figure the README's headline gives above its download links is one
/// its speed section shows in visible text (user, 2026-12-13: "HEADLINE CLAIMS
/// at the top … WHY (with stats)"). The top had stayed qualitative because
/// nothing checked a number there (user, 2026-11-09); now each one quotes the
/// section below, which ages out at `README_SPEED_MAX_AGE_DAYS`, so a figure
/// leaves the top when its table leaves the section. Prior art: this README
/// once quoted a 12.9x faster first word that testers could not reproduce.
/// A measurement comment's numbers do not count — a reader cannot see them. A model's size
/// (`14B`) is a name, not a figure, and so is a number joined to a word
/// (`Qwen2.5`).
fn readme_headline_figures_not_in_the_speed_section(readme: &str) -> Vec<String> {
    let block = |begin: &str, end: &str| -> Option<&str> {
        let b = readme.find(begin)?;
        let e = b + readme[b..].find(end)?;
        Some(&readme[b..e])
    };
    let (Some(headline), Some(speeds)) = (
        block("<!-- headline:begin", "<!-- headline:end -->"),
        block("<!-- speeds:begin", "<!-- speeds:end -->"),
    ) else {
        return vec![
            "README.md needs a `<!-- headline:begin` … `<!-- headline:end -->` block above its \
             download links and a `<!-- speeds:begin` … `<!-- speeds:end -->` section."
                .into(),
        ];
    };
    let shown = readme_figures(&without_html_comments(speeds));
    let mut missing: Vec<String> = Vec::new();
    for figure in readme_figures(&without_html_comments(headline)) {
        if !shown.contains(&figure) && !missing.contains(&figure) {
            missing.push(figure);
        }
    }
    missing
        .into_iter()
        .map(|figure| {
            format!(
                "README.md's headline says {figure}, which its speed section does not show: \
                 quote a figure the section's tables or their sentences give, or take it out \
                 of the headline."
            )
        })
        .collect()
}

/// The numbers a reader sees in `text`: `89`, `3.5`, `2,230`. Not a model's
/// size (`70B`) and not a number joined to a word or a version (`Qwen2.5`,
/// `v0.3.343`).
fn readme_figures(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut figures = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let starts = chars[i].is_ascii_digit()
            && (i == 0 || !(chars[i - 1].is_alphanumeric() || matches!(chars[i - 1], '.' | ',')));
        if !starts {
            i += 1;
            continue;
        }
        let mut j = i;
        while j < chars.len()
            && (chars[j].is_ascii_digit()
                || (matches!(chars[j], '.' | ',')
                    && chars.get(j + 1).is_some_and(|c| c.is_ascii_digit())))
        {
            j += 1;
        }
        if chars.get(j) != Some(&'B') {
            figures.push(chars[i..j].iter().collect());
        }
        i = j;
    }
    figures
}

#[test]
fn the_readme_headline_figures_come_from_its_speed_section() {
    let readme = std::fs::read_to_string(repo_root().join("README.md")).expect("README.md");
    let problems = readme_headline_figures_not_in_the_speed_section(&readme);
    assert!(problems.is_empty(), "{}", problems.join("\n\n"));
}

/// The guard above fires on a headline figure the speed section does not show,
/// and only then.
#[test]
fn the_readme_headline_guard_catches_a_figure_the_speed_section_does_not_show() {
    let page = |head: &str, speeds: &str| {
        format!(
            "# x\n<!-- headline:begin. note -->\n{head}\n<!-- headline:end -->\nmid\n\
             <!-- speeds:begin, reviewed -->\n{speeds}\n<!-- speeds:end -->\n"
        )
    };
    let speeds = "| card | 89–91 | 64 |\nabout 1.4× as fast; code 3–3.5× as fast\n\
                  <!-- measured on: 77 -->";
    let check = readme_headline_figures_not_in_the_speed_section;
    assert!(check(&page(
        "**1.4× llama.cpp.** 89–91 to 64; 3–3.5× together.",
        speeds
    ))
    .is_empty());
    // Names, not figures.
    assert!(check(&page("a 14B and a 70B, Qwen2.5 and v0.3.343", speeds)).is_empty());
    // A figure only a measurement comment gives.
    let hidden = check(&page("77 a second", speeds));
    assert_eq!(hidden.len(), 1, "{hidden:?}");
    assert!(hidden[0].contains("77"));
    // Half a range the section does not give.
    assert_eq!(check(&page("3–4× together", speeds)).len(), 1);
    // The same missing figure twice is one problem.
    assert_eq!(check(&page("12 and 12 again", speeds)).len(), 1);
    // No headline at all.
    assert_eq!(
        check("# x\n<!-- speeds:begin -->\n<!-- speeds:end -->").len(),
        1
    );
}

/// The guard above must actually fire on the shape it forbids — including the
/// one rustfmt produces, which is what four guards in this file could not see
/// before 2026-08-30.
#[test]
fn the_whole_machine_sysinfo_guard_catches_the_shape_it_forbids() {
    let caught = |src: &str| !whole_machine_sysinfo_lines(src).is_empty();

    assert!(caught("let mut sys = System::new_all();"));
    assert!(caught("sys.refresh_all();"));
    assert!(caught("let mut sys = sysinfo::System::new_all();"));
    // Wrapped by rustfmt across lines — the form that blinded six guards.
    // A method chain is what rustfmt actually breaks, and `join_statement`
    // closes the " ." gap it leaves; it does NOT split a `::` path, so there
    // is no such shape to test for.
    assert!(caught(
        "self.shared_state\n    .system\n    .refresh_all();"
    ));
    assert!(caught("let mut sys =\n    System::new_all();"));

    // The targeted pattern every other site uses must stay quiet, or the guard
    // is noise and gets suppressed rather than obeyed.
    assert!(!caught(
        "let mut sys = System::new();\nsys.refresh_memory();"
    ));
    assert!(!caught(
        "sys.refresh_processes(ProcessesToUpdate::Some(&[pid]), true);"
    ));
    // The same sweep spelled through `new_with_specifics`.
    assert!(caught(
        "System::new_with_specifics(sysinfo::RefreshKind::everything());"
    ));
    assert!(caught("let k = RefreshKind::everything();"));
    // ...but the NARROW kinds share that suffix and must not be caught. The
    // second is exactly right inside a pid-scoped `refresh_processes`.
    assert!(!caught(
        "sys.refresh_cpu_list(sysinfo::CpuRefreshKind::everything());"
    ));
    assert!(!caught(
        "sys.refresh_processes(ProcessesToUpdate::Some(&[pid]), ProcessRefreshKind::everything());"
    ));
    // The one real `new_with_specifics` in the tree asks for nothing but a CPU
    // list, and must stay quiet.
    assert!(!caught(
        "System::new_with_specifics(RefreshKind::nothing().with_cpu(CpuRefreshKind::nothing()));"
    ));
    // `Disks` genuinely needs its list refreshed and costs ~1 ms.
    assert!(!caught("sysinfo::Disks::new_with_refreshed_list();"));
    // A comment naming the call is not the call.
    assert!(!caught("// System::new_all() enumerates every process"));
}

/// `Content::read` with no `BufReader` or `Cursor` between them is the defect,
/// whatever anything is called. Naming was the first cut and it is only as good
/// as the naming — worse, it silently missed the `match File::open { Ok(mut f)
/// => Content::read(&mut f)` form, which is the shape one of the seven sites
/// actually had. A `Cursor` over a slice or an mmap is already in memory and
/// correctly passes; so does a reader built further up, which no longer has an
/// open file next to it.
///
/// "Opens a file" means `File::open` **or** `OpenOptions` — the second was
/// missing until 2026-08-30 and is the ordinary way to open a file when any
/// flag is wanted, so the guard was mute on a site it exists to catch. Both
/// directions are pinned below: a planted violation of each form must fail this
/// test, or it is only a guard against the one spelling someone happened to
/// think of.
#[test]
fn a_gguf_header_is_never_parsed_straight_off_an_unbuffered_file() {
    let root = repo_root();
    let mut offenders: Vec<String> = Vec::new();
    let mut stack = vec![root.join("src")];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for e in rd.filter_map(|e| e.ok()) {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
                continue;
            }
            if !p.extension().is_some_and(|x| x == "rs") {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&p) else {
                continue;
            };
            for line_no in unbuffered_gguf_parse_lines(&text) {
                offenders.push(format!(
                    "{}:{}",
                    p.strip_prefix(&root).unwrap_or(&p).display(),
                    line_no
                ));
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "a GGUF header is being parsed off an unbuffered File — every tiny read \
         becomes a syscall, which cost 9.6 s of kernel time per \
         /api/admin/models request before this was caught:\n  {}\n\
         Use `inference::split::read_gguf_header(path)`, or wrap the handle in \
         a `BufReader` when the same handle is reused for tensor loads.",
        offenders.join("\n  ")
    );
}

/// Every pipeline coordinator that streams tokens must also send the TERMINAL
/// finish event.
///
/// The SSE encoder treats "no finish event arrived" as "this path never
/// streamed", and falls back to emitting the whole reply from the final
/// `InferenceOutput` — on top of the tokens it already sent. So a path that
/// streams but never finishes does not merely omit a marker, it DUPLICATES the
/// entire response.
///
/// Measured on the live swarm 2026-08-30 against the released v0.3.135:
/// `ngram_only_spec.rs` was the only coordinator missing it, and "Count 1 to 3"
/// came back as `1\n2\n3<|eot_id|>1\n2\n3` from every peer-held model with the
/// default settings. Its five siblings all had it, which is why nothing else
/// showed the fault — the one-invariant-N-paths shape this repo keeps paying
/// for.
#[test]
fn a_streaming_pipeline_path_sends_its_terminal_finish_event() {
    let dir = std::path::Path::new("src/inference/pipeline");
    let mut offenders = Vec::new();
    let mut checked = 0usize;
    for entry in std::fs::read_dir(dir).expect("pipeline dir") {
        let path = entry.expect("entry").path();
        if path.extension().and_then(|e| e.to_str()) != Some("rs") {
            continue;
        }
        let src = std::fs::read_to_string(&path).expect("read");
        let code = statements(&src)
            .into_iter()
            .map(|(_, s)| s)
            .collect::<Vec<_>>()
            .join("\n");
        // Only files that actually stream tokens are in scope. `StreamingTokenEvent`
        // is the one type used to push a token at a waiting client; a guessing
        // coordinator pushes through the shared helpers instead, and the one
        // that owns a reply's stream from its FIRST token is the one that must
        // end it (`dsd_stream` / `dsd_flow` hand theirs back to `dsd.rs`).
        // Read off production code: a test may call a helper on its own.
        let through_the_helpers = production_code(&src).contains("emit_first_streaming_token(");
        if !code.contains("StreamingTokenEvent") && !through_the_helpers {
            continue;
        }
        // `mod.rs` holds the shared emit helpers (`emit_streaming_batch`,
        // `emit_first_streaming_token`, `emit_finish`). They push content
        // tokens by design; ending the stream is the COORDINATOR's job,
        // because only it knows why generation stopped. Excluded on that
        // basis, not to make the scan pass.
        if path.file_name().and_then(|f| f.to_str()) == Some("mod.rs") {
            continue;
        }
        checked += 1;
        // A coordinator streaming through the shared helpers finishes through
        // `emit_finish`, which names the stop the reply ended at (#544); a
        // finish built by hand there names none, and the surfaces release the
        // stop's first pieces they held back (#542).
        if through_the_helpers && !code.contains("emit_finish(") {
            offenders.push(format!(
                "{} streams through the shared emit helpers but does not finish \
                 through `emit_finish` — its finish event names no stop",
                path.display()
            ));
            continue;
        }
        if !through_the_helpers && !code.contains("finish_reason: Some(") {
            offenders.push(format!(
                "{} streams tokens but never sends a terminal finish event — the SSE \
                 encoder will re-emit the whole reply on top of the streamed tokens",
                path.display()
            ));
        }
    }
    assert!(
        checked >= 4,
        "expected to find several streaming pipeline paths, found {checked} — \
         the scan is no longer reaching them"
    );
    assert!(
        offenders.is_empty(),
        "streaming pipeline paths missing their terminal finish event:\n  {}",
        offenders.join("\n  ")
    );
}

/// Reply text reaches a streaming client through the shared emit helpers, never
/// through a hand-rolled `StreamingTokenEvent`.
///
/// Is the statement at `idx` inside an end-of-turn guard?
///
/// Looks back over the preceding statements for `!eos.contains(`, which is the
/// filter an inline decoder applies in place of the shared emit helpers. The
/// window is generous because the guard opens a loop body that does real work
/// (decode, stop-string search) before the send; it is bounded so a guard in a
/// different function cannot vouch for this one.
fn eos_guarded(stmts: &[(usize, String)], idx: usize) -> bool {
    const LOOKBACK: usize = 40;
    let start = idx.saturating_sub(LOOKBACK);
    stmts[start..idx]
        .iter()
        .any(|(_, s)| s.contains("!eos.contains("))
}

/// The end-of-turn lookback must see a guard that opens a loop body doing real
/// work before the send, and must NOT vouch for one too far away to be the same
/// block — otherwise the exclusion it replaces has just moved.
#[test]
fn the_eos_lookback_sees_a_real_guard_and_not_a_distant_one() {
    let stmt = |s: &str| (0usize, s.to_string());

    // The shape in `distributed.rs`: guard, then decode + stop-string work,
    // then the send.
    let mut near = vec![stmt("if !eos.contains(&tid) {")];
    for _ in 0..12 {
        near.push(stmt("let text = decoder.decode_tokens(&[tid]);"));
    }
    near.push(stmt(".send(StreamingTokenEvent {"));
    let idx = near.len() - 1;
    assert!(
        eos_guarded(&near, idx),
        "a guard 12 statements back must count"
    );

    // A guard in some earlier function cannot vouch for this send.
    let mut far = vec![stmt("if !eos.contains(&tid) {")];
    for _ in 0..80 {
        far.push(stmt("let unrelated = 1;"));
    }
    far.push(stmt(".send(StreamingTokenEvent {"));
    let idx = far.len() - 1;
    assert!(
        !eos_guarded(&far, idx),
        "a guard 80 statements away is a different block and must not count"
    );

    // No guard at all.
    let none = vec![stmt("let x = 1;"), stmt(".send(StreamingTokenEvent {")];
    assert!(!eos_guarded(&none, 1));
}

/// Offenders against "a token is turned into reply text through the UTF-8
/// carry": a `decode_tokens(&[…])` call — decoding a single token, or a literal
/// handful, on its own — in the production part of a pipeline source file.
fn single_token_decodes(src: &str) -> Vec<String> {
    let production = production_code(src);
    statements(&production)
        .into_iter()
        .filter(|(_, stmt)| stmt.contains("decode_tokens(&["))
        .map(|(line, stmt)| format!("line {line}: {}", stmt.trim()))
        .collect()
}

/// A token becomes reply text through `CachedDecoder::decode_tokens_streaming`
/// (the coordinator) or the worker's `decode_token`, both of which carry the
/// bytes of a character that the token so far has not finished. Decoding each
/// token on its own turns every byte of a split character into U+FFFD — emoji
/// and most non-Latin scripts reach byte-level vocabularies one byte per
/// token. The worker was fixed on 2026-08-05; the coordinator's standard loop
/// (streamed AND final text) and the shared emit helpers all three speculative
/// coordinators stream through kept doing it until 2026-09-24.
#[test]
fn a_streamed_token_is_decoded_through_the_utf8_carry() {
    assert!(
        !single_token_decodes("fn f() {\n    let t = d.decode_tokens(&[tid]);\n}\n").is_empty(),
        "the scan no longer sees a single-token decode"
    );
    assert!(
        single_token_decodes(
            "fn f() {}\n#[cfg(test)]\nmod t { fn g() { d.decode_tokens(&[1]); } }\n"
        )
        .is_empty(),
        "test code may decode a token alone, to show the defect as a control"
    );
    let mut offenders = Vec::new();
    for entry in std::fs::read_dir("src/inference/pipeline").expect("pipeline dir") {
        let path = entry.expect("entry").path();
        if path.extension().and_then(|e| e.to_str()) != Some("rs") {
            continue;
        }
        let src = std::fs::read_to_string(&path).expect("read");
        for hit in single_token_decodes(&src) {
            offenders.push(format!("{}: {hit}", path.display()));
        }
    }
    assert!(
        offenders.is_empty(),
        "decode streamed tokens with `decode_tokens_streaming` and the reply's carry \
         (or through `emit_streaming_batch`), never one token at a time:\n{}",
        offenders.join("\n")
    );
}

/// `emit_streaming_batch` / `emit_first_streaming_token` own the end-of-turn
/// filter. A coordinator that builds its own event with decoded text bypasses
/// that filter, which is how `<|eot_id|>` reached clients as reply text from
/// all three speculative paths at once (gotcha #414): each had copied the R105
/// truncation, which stops post-EOS junk but keeps EOS itself.
///
/// Terminal events (`text: String::new()`) are fine — they carry no content,
/// and sending one is separately required by
/// `a_streaming_pipeline_path_sends_its_terminal_finish_event`.
#[test]
fn streamed_reply_text_goes_through_the_shared_emit_helpers() {
    let dir = std::path::Path::new("src/inference/pipeline");
    let mut offenders = Vec::new();
    let mut checked = 0usize;
    for entry in std::fs::read_dir(dir).expect("pipeline dir") {
        let path = entry.expect("entry").path();
        if path.extension().and_then(|e| e.to_str()) != Some("rs") {
            continue;
        }
        let name = path.file_name().and_then(|f| f.to_str()).unwrap_or("");
        // `mod.rs` DEFINES the helpers, so it is the one place that may build a
        // content event. `remote_generate.rs` forwards `t.text` verbatim from
        // the serving peer, which produced it through its own local executor —
        // there is no token id here to test, only text someone else decoded.
        // `distributed.rs` decodes inline and does not use the helper pattern
        // at all; it is checked against the guard it actually relies on
        // instead of being skipped — see `eos_guarded` below. This used to be
        // an exclusion with the hole written down beside it ("a NEW content
        // send added to that file outside its guard is not caught here"), and
        // a stated limitation is still a limitation.
        if name == "mod.rs" || name == "remote_generate.rs" {
            continue;
        }
        let decodes_inline = name == "distributed.rs";
        let src = std::fs::read_to_string(&path).expect("read");
        let stmts = statements(&src);
        for (i, (line, stmt)) in stmts.iter().enumerate() {
            if !stmt.contains("StreamingTokenEvent {") {
                continue;
            }
            checked += 1;
            // The `text:` field is within a couple of statements of the literal.
            let window: String = stmts[i..(i + 4).min(stmts.len())]
                .iter()
                .map(|(_, s)| s.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            let text_is_empty = window.contains("text: String::new()");
            if text_is_empty {
                continue;
            }
            // A file that decodes inline may carry reply text, but only from
            // inside the end-of-turn guard that does the filtering the helpers
            // would otherwise have done.
            if decodes_inline && eos_guarded(&stmts, i) {
                continue;
            }
            offenders.push(format!(
                "{}:{} builds a StreamingTokenEvent carrying reply text — \
                 route it through emit_streaming_batch so it inherits the \
                 end-of-turn filter{}",
                path.display(),
                line,
                if decodes_inline {
                    " (or put it inside the `!eos.contains` guard)"
                } else {
                    ""
                }
            ));
        }
    }
    assert!(
        checked >= 3,
        "expected several StreamingTokenEvent sites, found {checked} — scan is not reaching them"
    );
    assert!(
        offenders.is_empty(),
        "hand-rolled streaming content sends:\n  {}",
        offenders.join("\n  ")
    );
}

/// Does this statement compute a storage budget of its own, rather than ask
/// `model::auto_manage::storage_budget`?
///
/// The two spellings the codebase had grown: "half of the disk limit" and
/// "the auto-manage field if it is set". Both are the old rule, and any new
/// site reproducing either is a second accountant.
fn computes_its_own_storage_budget(statement: &str) -> bool {
    statement.contains("max_disk_mb / 2")
        || statement.contains("max_disk_mb/2")
        || statement.contains("max_storage_mb > 0")
}

/// The storage-budget guard must catch both spellings, wrapped or not, and
/// must not fire on the arithmetic-free reads that legitimately remain (the
/// config API clamps the field on write; the shard-storage listing prints it).
#[test]
fn the_storage_budget_guard_catches_a_second_accountant() {
    let half = "let budget_mb = live\n    .resources\n    .max_disk_mb / 2;";
    assert!(statements(half)
        .iter()
        .any(|(_, l)| computes_its_own_storage_budget(l)));
    let if_set =
        "let max = if shared.cfg().auto_manage.max_storage_mb > 0 {\n  x\n} else {\n  y\n};";
    assert!(statements(if_set)
        .iter()
        .any(|(_, l)| computes_its_own_storage_budget(l)));
    let clamp =
        "config.auto_manage.max_storage_mb = max_storage.clamp(1, MAX_AUTO_MANAGE_STORAGE_MB);";
    assert!(!statements(clamp)
        .iter()
        .any(|(_, l)| computes_its_own_storage_budget(l)));
    let print =
        "\"auto_manage_max_storage_mb\": state.shared_state.cfg().auto_manage.max_storage_mb,";
    assert!(!statements(print)
        .iter()
        .any(|(_, l)| computes_its_own_storage_budget(l)));
}

/// How much shard storage this node may hold is decided in ONE place —
/// `model::auto_manage::storage_budget` — and every consumer asks it.
///
/// There were three (gotcha #448). The download pass quartered the figure for
/// Minimal contribution; the prune pass's disk pressure and the pool page's
/// disk bar did not; the settings bar used the download rule but drew the cap
/// as headroom. A node holding 18 GB against a 50 GB setting was therefore OVER
/// budget for downloading and at 36% for pruning: it refused every download
/// and pruned nothing, indefinitely, and every surface a user could consult
/// said 50 GB. A tester built a careful phantom-reservation theory from that.
/// Two accountants for one disk wedge exactly where they disagree; a third
/// spelling of the rule anywhere in `src/` is that bug coming back.
#[test]
fn the_storage_budget_has_one_accountant() {
    let root = repo_root();
    let mut sources: Vec<(PathBuf, String)> = Vec::new();
    let mut stack = vec![root.join("src")];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for e in rd.filter_map(|e| e.ok()) {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|x| x == "rs") {
                if let Ok(t) = std::fs::read_to_string(&p) {
                    sources.push((p, t));
                }
            }
        }
    }

    let mut offenders: Vec<String> = Vec::new();
    let mut helper_seen = false;
    for (path, text) in &sources {
        let rel = path
            .strip_prefix(&root)
            .unwrap_or(path)
            .to_string_lossy()
            .replace('\\', "/");
        if rel == "src/model/auto_manage/mod.rs" {
            helper_seen = text.contains("pub fn storage_budget(");
            continue;
        }
        for (line_no, l) in statements(text) {
            if computes_its_own_storage_budget(&l) {
                offenders.push(format!("{rel}:{line_no}: {l}"));
            }
        }
    }
    assert!(
        helper_seen,
        "the single storage-budget accountant (`storage_budget`) has moved or been renamed; \
         update this guard so it keeps checking the right place"
    );
    assert!(
        offenders.is_empty(),
        "a storage budget is being computed outside `model::auto_manage::storage_budget`. \
         Ask `storage_budget_now(&state)` instead — two figures for one disk wedge the node \
         (gotcha #448).\n{}",
        offenders.join("\n")
    );
}

/// A retry only helps if the routing input has changed by the time it runs.
///
/// `dispatch_single` now re-runs the whole scheduler for an exhausted segment
/// (`should_retry_after` → `segment_ran_out_of_machines`), which is what makes
/// single-peer delegation's deliberate `standbys: vec![]` survivable. Without
/// barring the machines that just failed, that retry re-learns the same holders
/// and produces the identical plan — observed live, a peer that answered
/// `CUDA_ERROR_OUT_OF_MEMORY` was handed the same 34 layers again on the very
/// next attempt (gotcha #454).
///
/// The pairing is stated in `is_transient_remote_failure`'s own doc — *"the
/// blacklist is what makes the retry actually work"* — and a doc comment is
/// what this codebase keeps being caught by, so it is checked instead.
#[test]
fn an_exhausted_segment_bars_the_machines_that_just_failed_it() {
    let root = repo_root();
    let src = std::fs::read_to_string(root.join("src/inference/pipeline/distributed.rs"))
        .expect("read distributed.rs");
    let body = fn_body(&src, "fn failover_segment(").expect(
        "`failover_segment` has moved or been renamed; update this guard so it keeps checking          the right place",
    );
    assert!(
        exhaustion_arm_bars_its_tried_nodes(body),
        "the failover-exhaustion arm returns `SegmentFailoverExhausted` without calling          `blacklist_holder_for_request` for the nodes it tried. The router retries that error          by re-running the scheduler, so without the bar it re-picks the machine that just ran          out of memory (gotcha #454)."
    );
}

/// Is a `blacklist_holder_for_request` call present ahead of the
/// `SegmentFailoverExhausted` return, in the same arm?
///
/// Scanned over whole statements, not raw lines, so rustfmt wrapping the call
/// across four lines cannot retire the check (gotcha #413). The window is the
/// text before the return, since the bar has to happen first to be of any use.
fn exhaustion_arm_bars_its_tried_nodes(body: &str) -> bool {
    let Some(ret) = body.find("SegmentFailoverExhausted") else {
        return false;
    };
    statements(&body[..ret])
        .iter()
        .any(|(_, l)| l.contains("blacklist_holder_for_request("))
}

/// The guard above must be able to SEE the violation it exists to catch — a
/// scan that cannot fire is indistinguishable from one that finds nothing.
#[test]
fn the_exhaustion_guard_catches_a_return_that_bars_nobody() {
    let bad = r#"
            let Some(backup) = standby else {
                tracing::error!(failed_node = %failed_segment.node_id, "no standby");
                return Err(SwarmError::SegmentFailoverExhausted(exhausted_message(
                    failed_idx,
                    last_failure.as_deref(),
                )));
            };
"#;
    assert!(!exhaustion_arm_bars_its_tried_nodes(bad));

    // And it must still see the call when rustfmt has wrapped it.
    let good = r#"
            let Some(backup) = standby else {
                for node in std::iter::once(&failed_segment.node_id).chain(tried.iter()) {
                    self.shared_state
                        .blacklist_holder_for_request(request_id, node);
                }
                return Err(SwarmError::SegmentFailoverExhausted(exhausted_message(
                    failed_idx,
                    last_failure.as_deref(),
                )));
            };
"#;
    assert!(exhaustion_arm_bars_its_tried_nodes(good));
}

/// Lines that construct a `ShardAnnounce` by struct literal.
///
/// Comment lines are excluded: this file and the helper's own doc comment both
/// name the pattern, and a guard that trips over the documentation explaining
/// it is the trap a sibling test in this file already hit once.
fn bare_shard_announce_literals(src: &str) -> Vec<usize> {
    statements(src)
        .into_iter()
        .filter(|(_, s)| {
            let t = s.trim_start();
            !t.starts_with("//") && !t.starts_with("///") && !t.starts_with("*")
        })
        .filter(|(_, s)| s.contains("ShardAnnounce {"))
        .map(|(n, _)| n)
        .collect()
}

/// A shard announcement is built in ONE place (gotcha #406).
///
/// Every announcement must carry a per-shard build tag, so a receiver can tell
/// a holder of THIS GGUF build from a holder of a different one sharing the
/// same model id. Eight sites construct announcements, and a site that forgot
/// the field would send an announcement claiming nothing — indistinguishable
/// on the wire from an older peer, so the omission would be invisible rather
/// than merely wrong.
///
/// `model::manifest::shard_announce` is that place. Adding a field to
/// `ShardAnnounce` extends it, not the call sites — the same contract
/// `build_spec_verify_forward` keeps for `LayerForward`.
#[test]
fn shard_announce_is_built_in_one_place() {
    let root = repo_root();
    let mut stack = vec![root.join("src")];
    let mut offenders: Vec<String> = Vec::new();
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for e in rd.filter_map(|e| e.ok()) {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
                continue;
            }
            if !p.extension().is_some_and(|x| x == "rs") {
                continue;
            }
            let rel = p
                .strip_prefix(&root)
                .unwrap_or(&p)
                .to_string_lossy()
                .replace('\\', "/");
            // The constructor itself.
            if rel == "src/model/manifest.rs" {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&p) else {
                continue;
            };
            for line in bare_shard_announce_literals(&text) {
                offenders.push(format!("{rel}:{line}"));
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "ShardAnnounce must be built via model::manifest::shard_announce so every \
         announcement carries its per-shard build tag (gotcha #406). Bare literals at: {offenders:#?}"
    );
}

/// The guard above must be able to see the violation it exists to catch —
/// including the wrapped form rustfmt produces at depth, which is how four
/// other guards in this file came to be inert (gotcha #413).
#[test]
fn the_shard_announce_guard_catches_a_planted_literal() {
    let caught = |src: &str| !bare_shard_announce_literals(src).is_empty();

    assert!(caught(
        "let a = crate::types::ShardAnnounce { node_id, shards };"
    ));
    // Wrapped across lines by rustfmt at depth — `statements` rejoins it.
    assert!(caught(
        "let a = crate::types::SwarmMessage::ShardAnnounce(\n    crate::types::ShardAnnounce {\n        node_id,\n    },\n);"
    ));
    // The constructor call is the correct form and must stay quiet.
    assert!(!caught(
        "let a = crate::model::manifest::shard_announce(&reg, node_id, shards, vec![]);"
    ));
    // Matching on the enum variant is not construction.
    assert!(!caught("SwarmMessage::ShardAnnounce(announce) => {}"));
    // Prose naming the pattern is not the pattern.
    assert!(!caught(
        "// never write crate::types::ShardAnnounce { .. } here"
    ));
}

/// The frontend's core modules must actually BUILD their exports.
///
/// **v0.3.160 shipped a dashboard that never left "Connecting…"** on every
/// machine that updated (gotcha #488). A helper was added to the
/// `App.utils = { … }` export list while its definition sat inside another
/// function's body, so the name was not in scope when the object literal was
/// evaluated: `ReferenceError`, `App.utils` never assigned AT ALL, and every
/// component reading `App.utils.<anything>` died with it — `bindEvents` threw
/// before finishing, so nothing ever moved the page off its loading skeleton.
///
/// **Two checks could not see it, which is why this one evaluates the code.**
/// `node -c` passes: the file is syntactically perfect. And a source scan that
/// takes "module scope" to mean a particular indentation passes too — the
/// misplaced function was indented exactly like a top-level one, and the first
/// version of this guard was written that way and went GREEN against the
/// broken file. Only running it finds it.
///
/// **2026-09-12 — it now also CALLS a render function, because loading a module
/// cannot see a name that is only missing inside a function body.**
/// `dashboard.js::_renderHardware` read `data.network_traffic` while its
/// parameter was named `hw`: the file loads perfectly and throws
/// `ReferenceError: data is not defined` the first time the dashboard renders,
/// which is every two seconds on every node. Same failure as above, one level
/// deeper — and `node -c` passes on it too.
///
/// Skips (loudly) when `node` is absent so an infrastructure change cannot turn
/// a missing interpreter into a red build; GitHub runners ship one.
#[test]
fn the_frontend_core_modules_build_their_exports() {
    let root = repo_root();
    let script = root.join("examples/check_frontend_modules.js");
    assert!(
        script.exists(),
        "examples/check_frontend_modules.js is the only check that can catch a \
         frontend scope error — it must not be deleted"
    );
    let out = match std::process::Command::new("node").arg(&script).output() {
        Ok(o) => o,
        Err(e) => {
            eprintln!(
                "SKIPPED the_frontend_core_modules_build_their_exports: node not runnable ({e})"
            );
            return;
        }
    };
    assert!(
        out.status.success(),
        "a frontend core module failed to build its exports — the dashboard will \
         not start:\n{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

/// **Both figures a peer ranks this node by must agree about where its models
/// run.** `ram_model_budget_mb` has keyed on `models_go_to_the_card` since
/// report #022 — a node that HAS a card and has been told not to use it still
/// gossips that card, because the card is really there, while its models load
/// into system memory. `est_tokens_per_sec_7b` never had the equivalent, so
/// such a node advertised its card's throughput: measured 35.6 tok/s broadcast
/// against the 4.95 its own scheduler was pricing the local candidate at.
///
/// That figure is GOSSIPED and `delegation_target` on the far side compares
/// against it, so the overstatement decides whether other machines hand it work.
/// The guard is here rather than as a unit test because the failure is the two
/// fields DRIFTING APART, which no single-field test can see.
#[test]
fn the_advertised_speed_and_memory_agree_about_where_models_run() {
    let src = std::fs::read_to_string("src/health/monitor.rs").expect("monitor.rs");
    let window = capability_speed_window(&src).expect(
        "the capability broadcast must still assign est_tokens_per_sec_7b — if this \
         moved, move the guard with it",
    );
    // Either inlined, or via a binding whose name says what it is — both are
    // the expression consulting the answer, which is the thing being pinned.
    assert!(
        window.contains("models_go_to_the_card") || window.contains("models_on_card"),
        "est_tokens_per_sec_7b must be keyed on where models actually run, the same \
         predicate ram_model_budget_mb uses, or a node told to stay off its card \
         advertises the card's speed to every peer.\n---\n{window}\n---"
    );
}

/// The window helper the guard above depends on: from the assignment to the end
/// of the expression that produces it, **with comment lines removed**.
///
/// The comments are not incidental. The first cut of this kept them, and the
/// prose above the assignment explains the rule by name — so the guard matched
/// its own documentation and passed with the code reverted. Caught by the null
/// control below, which is the second time in one session a guard has been
/// found passing for the wrong reason (gotcha #413, and #502).
fn capability_speed_window(src: &str) -> Option<String> {
    // The ASSIGNMENT EXPRESSION ONLY. Backing up to catch a predicate bound
    // just above it was the second wrong version: the binding line itself
    // mentions the predicate, so deleting its USE left the guard still
    // matching. What has to be proved is that the expression consults the
    // answer, not that the answer was computed nearby.
    let at = src.find("let est_tokens_per_sec_7b")?;
    let rest = &src[at..];
    let end = rest.find("\n\n").unwrap_or(rest.len());
    Some(
        rest[..end]
            .lines()
            .filter(|l| !l.trim_start().starts_with("//"))
            .collect::<Vec<_>>()
            .join("\n"),
    )
}

/// The guard is only worth having if it can see the defect it exists for
/// (gotcha #413): a version keyed on the card's mere presence must fail it.
#[test]
fn the_advertised_speed_guard_catches_the_card_presence_form() {
    // The defect's REAL shape: prose that names the rule sitting above code that
    // does not apply it. Anything less than this is not the thing to plant —
    // the first version of the window matched the comment and passed.
    // The defect's REAL shape, and both ways an earlier version of this guard
    // was fooled: a comment that names the rule, AND the predicate computed on
    // the line above without the expression ever consulting it.
    let planted = "fn build() {\n\n    // Keyed on models_go_to_the_card, the same predicate the memory field uses.\n    let models_on_card = vram::models_go_to_the_card(&s);\n    let est_tokens_per_sec_7b = gpu_info\n        .as_ref()\n        .map(|g| estimate(g.memory_bandwidth_gbps, true))\n        .unwrap_or_else(|| estimate(ram_gbps(), false));\n\n}\n";
    let window = capability_speed_window(planted).expect("the planted form is found");
    assert!(
        !window.contains("models_go_to_the_card") && !window.contains("models_on_card"),
        "the scanner must report the pre-fix form as failing even when a comment \
         names the rule and the predicate is computed beside it, or it proves \
         nothing:\n---\n{window}\n---"
    );

    // ...and the real file's form passes, so the window is not simply always empty.
    let real = std::fs::read_to_string("src/health/monitor.rs").expect("monitor.rs");
    let real_window = capability_speed_window(&real).expect("found");
    assert!(
        real_window.contains("models_go_to_the_card") || real_window.contains("models_on_card"),
        "and the real file's form passes, so the window is not simply always \
         empty:\n---\n{real_window}\n---"
    );
}

/// Does this `failover_segment` body ask whether a stand-in could reproduce the
/// failed machine, BEFORE it goes looking for one?
fn failover_checks_state_before_searching(body: &str) -> bool {
    let Some(check) = body.find("failover_can_restore_state(") else {
        return false;
    };
    // The standby search is the thing that must not be reached first.
    match body.find("self\n                .assignment\n                .standbys") {
        Some(search) => check < search,
        // No search found (renamed or reshaped) — the ordering claim cannot be
        // made, so require only that the question is asked at all.
        None => true,
    }
}

/// Is the request's trace registered BEFORE the scheduler is asked for a route?
///
/// The scheduler writes its cost prediction through `active_traces`, keyed by
/// request id, and the write is a no-op when there is no entry. So the insert
/// has to precede the assembly call or every prediction is silently discarded.
fn trace_is_registered_before_scheduling(body: &str) -> bool {
    let insert = body.find("active_traces.insert(");
    let assemble = body
        .find("assemble_awaiting_dht(")
        .into_iter()
        .chain(body.find("assemble_pipeline_for("))
        .min();
    match (insert, assemble) {
        (Some(i), Some(a)) => i < a,
        // No assembly here means nothing to order against; no insert at all is
        // a different defect and the caller asserts on it separately.
        _ => false,
    }
}

/// The scheduler's cost prediction reaches the trace it is written into.
///
/// `note_predicted_route_cost` finds the trace by request id and does nothing
/// when the request is not in `active_traces`. `execute_request` used to insert
/// the trace AFTER assembling the pipeline, so every prediction the scheduler
/// recorded went nowhere — and this instrument had already shipped inert once
/// before (`45d11f56` wired five more of `assemble_pipeline_for`'s six returns,
/// all of which still wrote into a map the request was not yet in).
///
/// Measured on the live node 2026-09-09: v0.3.166, five peers, five hours of
/// uptime, a deliberately remote request that completed normally, and
/// `predicted_ms` absent from its own completion line.
///
/// Asserts on the ORDER in the source, because the unit test beside the
/// scheduler cannot: it inserts the trace itself before calling the scheduler,
/// which manufactures exactly the precondition production was failing to
/// provide (gotcha #502).
#[test]
fn the_route_prediction_reaches_a_trace_that_is_already_registered() {
    let root = repo_root();
    let rel = "src/inference/router/distributed_exec.rs";
    let src = std::fs::read_to_string(root.join(rel)).unwrap_or_else(|e| panic!("read {rel}: {e}"));
    let body = fn_body(&src, "async fn execute_request(")
        .unwrap_or_else(|| panic!("{rel}: execute_request not found — has it been renamed?"));

    assert!(
        body.contains("active_traces.insert("),
        "{rel}: `execute_request` no longer registers the request's trace at all — \
         the completion line and every prediction written into it are lost."
    );
    assert!(
        trace_is_registered_before_scheduling(body),
        "{rel}: `execute_request` registers the trace AFTER asking the scheduler for a \
         route.\n`note_predicted_route_cost` is a no-op for a request that is not in \
         `active_traces`, so every prediction the scheduler records is silently \
         discarded — which is how this instrument shipped inert twice.\nSee \
         docs/FUTURE_WORK.md item 3."
    );
}

/// The guard above must see the violation in the form it really took: the
/// insert present, but after the assembly.
#[test]
fn the_trace_registration_guard_catches_an_insert_after_assembly() {
    let violation = r#"
        let assignment = assemble_awaiting_dht(&scheduler, model_id, &local, request.id).await?;
        shared_state.active_pipelines.insert(request.id, assignment.clone());
        shared_state.active_traces.insert(request.id, trace.clone());
    "#;
    assert!(
        !trace_is_registered_before_scheduling(violation),
        "the guard cannot see a trace registered after the scheduler ran"
    );

    let correct = r#"
        shared_state.active_traces.insert(request.id, trace.clone());
        let assignment = assemble_awaiting_dht(&scheduler, model_id, &local, request.id).await?;
    "#;
    assert!(
        trace_is_registered_before_scheduling(correct),
        "the guard must accept the correct order"
    );
}

/// A reply already under way is never moved to a machine that cannot continue it.
///
/// `failover_segment` re-sends the current step alone, and the KV cache is keyed
/// by `(layer range, request id)` — so a stand-in holds nothing for this segment
/// and nothing rebuilds it. `split::executor` then takes `kv_offset` from the
/// cache rather than from `index_pos`, and no check disagrees, so the
/// replacement answers from the current token alone while the reply carries on.
///
/// Measured in `examples/failover_kv_probe.rs` on llama-3.2-3b: replacing 4 of
/// 28 layers takes the probability of the token the healthy machine would have
/// chosen from 0.997 to 0.119; half the model takes it to 0.005. Nothing errors
/// and nothing warns, which is why only a guard keeps it fixed.
///
/// The unit tests beside the predicate cannot pin this: they would all still
/// pass with the call removed from `failover_segment`, which is the one edit
/// that reintroduces the defect (gotcha #502 — assert the PATH, not the
/// outcome).
#[test]
fn a_reply_under_way_is_never_moved_to_a_machine_that_cannot_continue_it() {
    let root = repo_root();
    let rel = "src/inference/pipeline/distributed.rs";
    let src = std::fs::read_to_string(root.join(rel)).unwrap_or_else(|e| panic!("read {rel}: {e}"));
    let body = fn_body(&src, "    async fn failover_segment(")
        .unwrap_or_else(|| panic!("{rel}: failover_segment not found — has it been renamed?"));

    assert!(
        failover_checks_state_before_searching(body),
        "{rel}: `failover_segment` no longer asks `failover_can_restore_state` before \
         looking for a stand-in.\nA mid-reply takeover computes from the current token \
         alone — measured at P(healthy machine's token) = 0.119 replacing just 4 of 28 \
         layers — and nothing errors or warns.\nSee docs/FUTURE_WORK_ARCHIVE.md § \"A failover \
         after the prompt pass silently loses the failed segment's KV context\"."
    );
}

/// Does this `failover_segment` body send the replayed payload at the replayed
/// position, rather than the bare current step?
///
/// Both must move together. A replay carries every position from 0, so it is a
/// prompt pass to a stand-in with no cache; sending those bytes while still
/// naming the CURRENT `index_pos` would rotate every position wrongly and
/// produce a fluent, wrong continuation with nothing erroring — the same shape
/// of silent defect the replay exists to remove.
fn failover_sends_replay_and_position_together(body: &str) -> bool {
    // Every send of a payload in this function must use the replay-aware
    // binding, never the raw `activations` it was handed.
    //
    // Matched on an identifier BOUNDARY, not as a substring: `activations` is a
    // suffix of `send_activations`, so a plain `contains` can never tell the
    // two apart. The first version of this guard did exactly that and could not
    // fail; its null control is what said so (gotcha #502, and #503 on planting
    // the violation in the form it would really take).
    let raw_send = |hay: &str| -> bool {
        let needle = "activations.to_vec(";
        let bytes = hay.as_bytes();
        let mut from = 0usize;
        while let Some(rel) = hay[from..].find(needle) {
            let at = from + rel;
            let prev = if at == 0 { b' ' } else { bytes[at - 1] };
            // An identifier character before it means this is the tail of a
            // longer name, e.g. `send_activations`; anything else is the bare
            // binding, which is the defect.
            if !(prev == b'_' || prev.is_ascii_alphanumeric()) {
                return true;
            }
            from = at + needle.len();
        }
        false
    };
    !raw_send(body) && body.contains("replay_index_pos")
}

/// The replayed payload and the replayed position move together.
///
/// `assemble_replay` builds a forward covering positions `0..=current`, which is
/// only correct if it is SENT at position 0 — a stand-in holds no cache, so that
/// is what a fresh cache makes it. Sending it while naming the current position
/// instead rotates every position wrongly, and the reply stays fluent while
/// ceasing to be the model's, which is precisely the failure the replay was
/// built to end.
///
/// Asserts on the call site rather than on `assemble_replay`, whose own tests
/// would all still pass with the send left on the old binding (gotcha #502).
#[test]
fn a_replayed_failover_is_sent_from_the_position_it_was_assembled_for() {
    let root = repo_root();
    let rel = "src/inference/pipeline/distributed.rs";
    let src = std::fs::read_to_string(root.join(rel)).unwrap_or_else(|e| panic!("read {rel}: {e}"));
    let body = fn_body(&src, "    async fn failover_segment(")
        .unwrap_or_else(|| panic!("{rel}: failover_segment not found — has it been renamed?"));

    assert!(
        failover_sends_replay_and_position_together(body),
        "{rel}: `failover_segment` sends a payload without the replay-aware binding, \
         or no longer names `replay_index_pos`.\nA replay covers positions 0..=current \
         and is only correct sent at position 0; sending it at the current position \
         rotates every position wrongly and the reply stays fluent while ceasing to be \
         the model's.\nSee `assemble_replay` and docs/invariants/scheduling.md."
    );
}

/// The guard above must SEE the violation, planted in the form it would really
/// take: the replay assembled and then sent on the old binding.
#[test]
fn the_replay_position_guard_catches_a_send_on_the_old_binding() {
    let violation = r#"
        let (replay_payload, replay_index_pos) = match replay_history {
            Some(ref history) => (Some(assemble_replay(history, activations)?), 0u32),
            None => (None, index_pos as u32),
        };
        loop {
            let forward = LayerForward {
                index_pos: index_pos as u32,
                activations: activations.to_vec(),
            };
        }
    "#;
    assert!(
        !failover_sends_replay_and_position_together(violation),
        "the guard cannot see a send left on the raw `activations` binding"
    );

    let correct = r#"
        let (replay_payload, replay_index_pos) = match replay_history {
            Some(ref history) => (Some(assemble_replay(history, activations)?), 0u32),
            None => (None, index_pos as u32),
        };
        let send_activations: &[u8] = replay_payload.as_deref().unwrap_or(activations);
        loop {
            let forward = LayerForward {
                index_pos: replay_index_pos,
                activations: send_activations.to_vec(),
            };
        }
    "#;
    assert!(
        failover_sends_replay_and_position_together(correct),
        "the guard must accept the correct shape"
    );
}

/// The guard above must be able to SEE the violation it exists to catch, in the
/// form it would really take: the check deleted, the search left in place.
#[test]
fn the_mid_reply_failover_guard_catches_a_body_that_searches_first() {
    let violation = r#"
    async fn failover_segment(
        &mut self,
        failed_idx: usize,
    ) -> Result<LayerResult, SwarmError> {
        loop {
            let standby = self
                .assignment
                .standbys
                .iter()
                .find(|s| standby_covers(s, failed_segment.layer_range))
                .cloned();
        }
}
"#;
    assert!(!failover_checks_state_before_searching(violation));

    // And the ordering half: asking only AFTER the search is no guard at all.
    let too_late = r#"
    async fn failover_segment(
        &mut self,
    ) -> Result<LayerResult, SwarmError> {
        loop {
            let standby = self
                .assignment
                .standbys
                .iter()
                .find(|s| standby_covers(s, failed_segment.layer_range))
                .cloned();
            if !failover_can_restore_state(sequence_num) {
                return Err(oops);
            }
        }
}
"#;
    assert!(!failover_checks_state_before_searching(too_late));

    let good = r#"
    async fn failover_segment(
        &mut self,
    ) -> Result<LayerResult, SwarmError> {
        if !failover_can_restore_state(sequence_num) {
            return Err(oops);
        }
        loop {
            let standby = self
                .assignment
                .standbys
                .iter()
                .find(|s| standby_covers(s, failed_segment.layer_range))
                .cloned();
        }
}
"#;
    assert!(failover_checks_state_before_searching(good));
}

/// `CLAUDE.md` states the vendored request-response crate's test count in TWO
/// places, and on 2026-09-09 they disagreed: the repository tree said 9, the
/// Testing section said 11, and the truth was 11.
///
/// That figure has no mechanical guard while the lib and integration counts do,
/// so it drifted silently for however long — and it is not a cosmetic number.
/// A workspace-root `cargo test` does NOT compile this crate; it is run as its
/// own step (`--manifest-path vendor/libp2p-request-response/Cargo.toml --lib`)
/// by CI and by the pre-push hook. A reader who believes there are 9 tests has
/// a wrong idea of what that separate step is protecting — which is the
/// SwarmLLM patch to connection selection, the thing gotcha #356 exists about.
///
/// Counted from the source rather than by running it, so this stays a cheap
/// repo-consistency check. Three things the count has to get right, all of
/// which a bare `text.matches("#[test]")` over `read_dir` gets wrong — the
/// "spellings it knows" rule applies to this guard as much as to the ones it
/// sits beside:
///
/// * **Async tests spell it differently.** `json.rs` and `cbor.rs` already use
///   `#[tokio::test]`, so a literal `#[test]` search undercounts the moment an
///   async test lands in `lib.rs`, and the guard then fails on correct docs.
/// * **`src/` has subdirectories.** `src/handler/protocol.rs` is invisible to a
///   non-recursive `read_dir`.
/// * **`--lib` builds with DEFAULT features.** `cbor` and `json` are opt-in and
///   their modules are `#[cfg(feature = ...)]`-gated in `lib.rs`, so their tests
///   are compiled by neither CI nor the pre-push hook. Counting them would make
///   the guard demand a number nobody can observe.
#[test]
fn the_vendored_request_response_test_count_is_stated_once_and_correctly() {
    let root = repo_root();
    let src = root.join("vendor/libp2p-request-response/src");
    let lib_rs = std::fs::read_to_string(src.join("lib.rs")).expect("vendored lib.rs");
    let gated = feature_gated_modules(&lib_rs);
    assert!(
        !gated.is_empty(),
        "expected `cbor`/`json` to be feature-gated in the vendored lib.rs — if that \
         changed, this guard's default-feature assumption needs re-checking"
    );

    let mut actual = 0usize;
    let mut stack = vec![src.clone()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).expect("vendored crate src/ must exist") {
            let path = entry.expect("read_dir entry").path();
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or_default()
                .to_string();
            // A gated module contributes neither `src/<name>.rs` nor `src/<name>/`.
            if dir == src && gated.contains(&stem) {
                continue;
            }
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            if path.extension().and_then(|e| e.to_str()) != Some("rs") {
                continue;
            }
            let text = std::fs::read_to_string(&path).expect("read vendored source");
            actual += count_test_attributes(&text);
        }
    }
    assert!(
        actual > 0,
        "found no #[test] in vendor/libp2p-request-response/src — the crate or this \
         guard's assumptions have changed"
    );

    // The annotated source tree moved to docs/ARCHITECTURE.md on 2026-09-16 (CLAUDE.md
    // loads every session). The property this guard exists for is unchanged: the count
    // is stated INDEPENDENTLY in two documents, so drift between them is caught.
    //
    // Both needles are matched against WHITESPACE-COLLAPSED text. These are prose files:
    // a markdown reflow that moves a line break into the middle of the phrase changes
    // nothing a reader would notice, and broke this guard the day the tree moved. Same
    // lesson as `statements()` for Rust — scan the statement, not the line.
    let squash = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" ");
    let claude = squash(&std::fs::read_to_string(root.join("CLAUDE.md")).expect("CLAUDE.md"));
    let arch = squash(
        &std::fs::read_to_string(root.join("docs/ARCHITECTURE.md")).expect("docs/ARCHITECTURE.md"),
    );
    let claims: Vec<usize> = [
        // tree line: "libp2p-request-response/ (<n> tests, `--lib`)"
        arch.split("libp2p-request-response/ (")
            .nth(1)
            .and_then(|s| s.split(" tests").next())
            .and_then(|n| n.trim().parse().ok()),
        // Testing section: "<n> in the vendored request-response patch"
        claude
            .split(" in the vendored request-response patch")
            .next()
            .and_then(|s| {
                let tail: String = s.chars().rev().take_while(|c| c.is_ascii_digit()).collect();
                tail.chars().rev().collect::<String>().parse().ok()
            }),
    ]
    .into_iter()
    .flatten()
    .collect();

    assert_eq!(
        claims.len(),
        2,
        "The vendored test count must be stated in BOTH docs/ARCHITECTURE.md's source tree \
         (`libp2p-request-response/ (<n> tests, ...`) and CLAUDE.md's Testing section \
         (`<n> in the vendored request-response patch`). Found: {claims:?}"
    );
    for claimed in &claims {
        assert_eq!(
            *claimed, actual,
            "The docs claim {claimed} tests in the vendored request-response patch; \
             the crate has {actual}. Both occurrences must match the source. All \
             claims found: {claims:?}"
        );
    }
}

/// Every attribute that makes `cargo test --lib` run a function: `#[test]` and
/// the runtime-qualified forms (`#[tokio::test]`, `#[async_std::test]`, …).
/// Pinned by `the_vendored_test_counter_sees_every_spelling_of_a_test`.
fn count_test_attributes(src: &str) -> usize {
    let mut n = 0;
    for line in src.lines() {
        let l = line.trim();
        if !l.starts_with("#[") || !l.ends_with("test]") {
            continue;
        }
        let inner = &l[2..l.len() - 1];
        // `test` itself, or `<path>::test` — but not `#[cfg(test)]`, which does
        // not end in `test]`, nor `#[should_panic]`-style unrelated attributes.
        if inner == "test" || inner.ends_with("::test") {
            n += 1;
        }
    }
    n
}

/// Module names `lib.rs` declares behind a `#[cfg(feature = "…")]`. Their tests
/// are not compiled by a default-feature `--lib` run, so they must not be
/// counted. Pinned by `the_vendored_test_counter_sees_every_spelling_of_a_test`.
fn feature_gated_modules(lib_rs: &str) -> Vec<String> {
    let lines: Vec<&str> = lib_rs.lines().collect();
    let mut out = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        if !line.trim_start().starts_with("#[cfg(feature") {
            continue;
        }
        let Some(next) = lines.get(i + 1) else {
            continue;
        };
        let decl = next.trim();
        let Some(rest) = decl
            .strip_prefix("pub mod ")
            .or_else(|| decl.strip_prefix("mod "))
        else {
            continue;
        };
        if let Some(name) = rest.split([';', ' ', '{']).next() {
            if !name.is_empty() {
                out.push(name.to_string());
            }
        }
    }
    out
}

/// The guard above must fire on the shapes it forbids, planted in the form they
/// would really appear — a scan that finds nothing is indistinguishable from a
/// scan that CANNOT find anything (`.claude/rules/arch-guards-and-tests.md` § "A
/// source-scanning guard is only as good as the spellings it knows").
#[test]
fn the_vendored_test_counter_sees_every_spelling_of_a_test() {
    // The plain form, indented as it really is inside `mod tests`.
    assert_eq!(count_test_attributes("    #[test]\n    fn a() {}\n"), 1);
    // The async form that `json.rs` and `cbor.rs` already use, and which the
    // first version of this guard could not see at all.
    assert_eq!(
        count_test_attributes("    #[tokio::test]\n    async fn a() {}\n"),
        1
    );
    assert_eq!(
        count_test_attributes("    #[async_std::test]\n    async fn a() {}\n"),
        1
    );
    // Things that are NOT a test function must not be counted.
    assert_eq!(count_test_attributes("#[cfg(test)]\nmod tests {}\n"), 0);
    assert_eq!(count_test_attributes("#[should_panic]\nfn a() {}\n"), 0);
    assert_eq!(
        count_test_attributes("// #[test] in a comment is still one\n"),
        0
    );
    // Mixed, the way a real file reads.
    assert_eq!(
        count_test_attributes("#[cfg(test)]\nmod t {\n    #[test]\n    fn a() {}\n    #[tokio::test]\n    async fn b() {}\n}\n"),
        2
    );

    // Feature-gated modules are excluded, in the exact shape the vendored
    // lib.rs writes them.
    let gated = feature_gated_modules(
        "#[cfg(feature = \"cbor\")]\npub mod cbor;\nmod codec;\nmod handler;\n#[cfg(feature = \"json\")]\npub mod json;\n",
    );
    assert_eq!(gated, vec!["cbor".to_string(), "json".to_string()]);
    // An ungated module is not excluded.
    assert!(feature_gated_modules("mod codec;\npub mod handler;\n").is_empty());
}

/// Recursively collect every `.rs` file under a directory.
fn rust_files_under(dir: &std::path::Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&d) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|e| e == "rs") {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

/// A peer earns trust for work that was CHECKED, and only for that.
///
/// Issue #21 (2026-09-10): `distributed_exec` credited `InferenceSuccess` to
/// every remote segment holder the moment the pipeline returned `Ok`, and only
/// then sampled a 5% check. Expected movement for a peer whose output is always
/// degenerate was `+0.01 + 0.05 x (-0.1) = +0.005` a request — it climbed to
/// the 1.0 ceiling, over the bar deciding who may read a plaintext prompt.
///
/// Two ways to bring that back, so the guard checks both: crediting from a NEW
/// path, and hoisting the credit back out of the `WellFormed` arm.
#[test]
fn inference_trust_is_credited_only_behind_the_well_formed_verdict() {
    let root = repo_root();
    const HOME: &str = "src/inference/router/spot_check.rs";

    let mut offenders = Vec::new();
    let mut credit_sites = 0usize;
    for path in rust_files_under(&root.join("src")) {
        let rel = path
            .strip_prefix(&root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        // The variant's own definition and the TrustManager unit tests name it
        // without paying anybody.
        if rel.ends_with("src/credit/trust.rs") {
            continue;
        }
        let src = std::fs::read_to_string(&path).unwrap_or_default();
        for (line, stmt) in statements(&src) {
            if !stmt.contains("TrustEvent::InferenceSuccess") {
                continue;
            }
            credit_sites += 1;
            if !rel.ends_with(HOME) {
                offenders.push(format!("{rel}:{line}  {stmt}"));
            }
        }
    }

    assert!(
        offenders.is_empty(),
        "TrustEvent::InferenceSuccess is credited outside {HOME}:\n  {}\n\n\
         Trust is paid for a result that `check_distributed_result` judged \
         well-formed, through `settle_participant_trust`. A second path that \
         pays for merely not erroring re-creates issue #21, in which a peer \
         returning garbage climbed to the trust ceiling.",
        offenders.join("\n  ")
    );

    // The scanner must be able to see the site it is guarding — a scan that
    // finds nothing is indistinguishable from one that cannot find anything.
    assert!(
        credit_sites >= 1,
        "the scanner found no InferenceSuccess credit anywhere; it has gone \
         blind (renamed variant? statements() no longer joining the chain?)"
    );

    // And the surviving site must sit behind the verdict, not above the match.
    let src = std::fs::read_to_string(root.join(HOME)).expect("read spot_check.rs");
    let body = fn_body(&src, "pub(super) fn settle_participant_trust(")
        .expect("settle_participant_trust must exist");
    let arm = body
        .find("ResultCheck::WellFormed =>")
        .expect("the WellFormed arm must exist");
    let credit = body
        .find("TrustEvent::InferenceSuccess")
        .expect("the credit must exist");
    assert!(
        credit > arm,
        "{HOME} credits InferenceSuccess before the WellFormed arm — that is \
         the pre-fix ordering, in which every participant was paid and the \
         check merely ran afterwards"
    );
}

/// A workflow step never carries both `uses:` and `shell:`, or `uses:` and `run:`.
///
/// GitHub rejects the whole file for either — `Unexpected value 'shell'`, and the
/// action fails to load before a single step runs. **Nothing local catches it.**
/// `actionlint` does not validate composite action files at all (it reads them as
/// workflows and complains that `on:` and `jobs:` are missing), and a YAML parse
/// only checks syntax, not the Actions schema.
///
/// So the only signal is a workflow that actually loads the file — and
/// `.github/actions/gpu-build-env/action.yml` is loaded by `cache-warm.yml` and
/// `release.yml` and by NOTHING in CI. On 2026-09-11 a conversion left a
/// `shell: bash` on a step that had become a `uses:`, CI went green across all
/// 14 jobs, and all three Cache warm jobs died at load. **A release tagged in
/// that window would have failed every GPU build**, which is the same shape as
/// the `cfg`-gated GPU code CLAUDE.md warns about: the path with the least
/// coverage is the one the release depends on.
#[test]
fn no_workflow_step_mixes_uses_with_shell_or_run() {
    let root = repo_root();
    let mut offenders = Vec::new();
    let mut steps_seen = 0usize;
    let mut dirs = vec![root.join(".github")];
    while let Some(d) = dirs.pop() {
        let Ok(entries) = std::fs::read_dir(&d) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                dirs.push(p);
                continue;
            }
            if !p.extension().is_some_and(|e| e == "yml" || e == "yaml") {
                continue;
            }
            let rel = p
                .strip_prefix(&root)
                .unwrap_or(&p)
                .to_string_lossy()
                .replace('\\', "/");
            let src = std::fs::read_to_string(&p).unwrap_or_default();
            let lines: Vec<&str> = src.lines().collect();
            let mut i = 0usize;
            while i < lines.len() {
                let indent = lines[i].len() - lines[i].trim_start().len();
                if !lines[i].trim_start().starts_with("- ") {
                    i += 1;
                    continue;
                }
                // A step block: this `- ` line plus every following line indented
                // deeper than it. A blank line does not end it; a `- ` or a
                // dedent does.
                let start = i;
                let mut j = i + 1;
                while j < lines.len() {
                    let l = lines[j];
                    if l.trim().is_empty() {
                        j += 1;
                        continue;
                    }
                    let ind = l.len() - l.trim_start().len();
                    if ind <= indent {
                        break;
                    }
                    j += 1;
                }
                // Keys at the step's own level: the `- ` line's own key, plus
                // lines indented exactly two further (`  key:`).
                let mut has_uses = false;
                let mut has_shell = false;
                let mut has_run = false;
                for l in &lines[start..j] {
                    let t = l.trim_start();
                    let t = t.strip_prefix("- ").unwrap_or(t);
                    if t.starts_with('#') {
                        continue;
                    }
                    let ind = l.len() - l.trim_start().len();
                    // Only the step's own keys, not keys nested under `with:`.
                    if ind > indent + 2 {
                        continue;
                    }
                    if t.starts_with("uses:") {
                        has_uses = true;
                    }
                    if t.starts_with("shell:") {
                        has_shell = true;
                    }
                    if t.starts_with("run:") {
                        has_run = true;
                    }
                }
                if has_uses {
                    steps_seen += 1;
                    if has_shell {
                        offenders.push(format!(
                            "{rel}:{}  `uses:` step also sets `shell:`",
                            start + 1
                        ));
                    }
                    if has_run {
                        offenders.push(format!(
                            "{rel}:{}  step sets both `uses:` and `run:`",
                            start + 1
                        ));
                    }
                }
                i = j;
            }
        }
    }

    assert!(
        offenders.is_empty(),
        "a step mixes `uses:` with `shell:`/`run:`, which makes GitHub refuse the \
         whole file at load:\n  {}\n\n\
         A `uses:` step runs an action and takes no shell. Drop the `shell:` (and \
         split the step if it also needs a `run:`). Note that neither actionlint \
         nor a YAML parse can see this, and gpu-build-env is loaded only by \
         cache-warm and release — so CI going green means nothing here.",
        offenders.join("\n  ")
    );

    // The scan has to actually reach steps that use actions.
    assert!(
        steps_seen >= 10,
        "the scanner found only {steps_seen} `uses:` steps under .github — \
         it is not parsing step blocks correctly"
    );
}

/// Every apt command in CI goes through a retrying composite action.
///
/// A bare `sudo apt-get update` fails the whole job when ANY repository on the
/// runner image has a bad index — including third-party ones nothing here
/// installs from. On 2026-09-09 all three Linux release jobs died on the
/// runner's Google Chrome index and v0.3.168 published as a DRAFT with 12 of
/// its 25 assets, with nothing wrong with the code. The retry lives in one
/// composite action; this stops the one-liner coming back beside it.
///
/// **`apt-get install` is checked the same way, and was the gap this guard had.**
/// The retry was on `update` only, so six bare installs sat behind it — the half
/// that downloads tens of megabytes, up to ~3 GB for the CUDA toolkit, reaching
/// the same servers that fail the same transient ways (gotcha #544). A guard that
/// covers the cheap command and not the expensive one describes the fix that was
/// made rather than the invariant that was wanted.
#[test]
fn every_apt_command_goes_through_a_retrying_action() {
    let root = repo_root();
    // The two sanctioned homes for a bare apt command: the actions that exist to
    // retry them. Each one necessarily contains the command it wraps.
    // Written on a line that is already inside a retry loop. See the scan below.
    const RETRY_LOOP_MARKER: &str = "apt-retry-loop";
    const HOMES: [&str; 2] = [
        ".github/actions/apt-update/action.yml",
        ".github/actions/apt-install/action.yml",
    ];

    let mut offenders = Vec::new();
    let mut checked_files = 0usize;
    let mut dirs = vec![root.join(".github")];
    while let Some(d) = dirs.pop() {
        let Ok(entries) = std::fs::read_dir(&d) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                dirs.push(p);
                continue;
            }
            if !p.extension().is_some_and(|e| e == "yml" || e == "yaml") {
                continue;
            }
            let rel = p
                .strip_prefix(&root)
                .unwrap_or(&p)
                .to_string_lossy()
                .replace('\\', "/");
            if HOMES.iter().any(|h| rel.ends_with(h)) {
                continue;
            }
            checked_files += 1;
            let src = std::fs::read_to_string(&p).unwrap_or_default();
            for (i, line) in src.lines().enumerate() {
                let l = line.trim();
                if l.starts_with('#') {
                    continue;
                }
                // One sanctioned exception, and it has to be written at the
                // site: a composite action cannot `uses:` another one from
                // inside a `run:` block, and `gpu-build-env` computes its
                // package name, so its CUDA-toolkit install carries its own
                // three-attempt loop. Such a line must say so with the marker
                // below — an EXPLICIT, greppable opt-out rather than this
                // scanner trying to recognise a loop by its shape, which a
                // bare command could accidentally match.
                if l.contains(RETRY_LOOP_MARKER) {
                    continue;
                }
                if l.contains("apt-get update") || l.contains("apt-get install") {
                    offenders.push(format!("{rel}:{}  {l}", i + 1));
                }
            }
        }
    }

    assert!(
        offenders.is_empty(),
        "a bare apt command is back in CI:\n  {}\n\n\
         Use `uses: ./.github/actions/apt-update` to refresh and \
         `uses: ./.github/actions/apt-install` to install. A single bad index on \
         any repository the runner image ships fails the whole job, and that \
         published v0.3.168 as a draft with 12 of 25 assets. Where a composite \
         action cannot be called — inside another composite's `run:` block — wrap \
         the command in the same three-attempt loop instead.",
        offenders.join("\n  ")
    );

    // The scan has to actually reach the workflow files.
    assert!(
        checked_files >= 3,
        "the scanner found only {checked_files} workflow files under .github — \
         it is not looking where the workflows are"
    );
    for home in HOMES {
        assert!(
            root.join(home).is_file(),
            "{home} is missing, so the call sites point at nothing"
        );
    }
}

/// Whether prompt privacy is in force is asked in ONE place, and it is not the
/// per-model map.
///
/// `SharedState::encrypted_pipeline_for` is the single answer. Reading
/// `encrypted_pipeline_models` directly sees only an EXPLICIT per-model toggle
/// and misses both automatic cases — an explicit global `encrypted_pipeline`,
/// and `encrypted_pipeline_auto`, which switches privacy on wherever a node
/// holds both ends of a model (the default from 2026-07-27 to 2026-11-09).
///
/// Auto-manage prune did exactly that. Its skip looked like a guard and read
/// like one; it protected models a user had toggled by hand and silently left
/// unprotected the ones privacy was actually in force for, so prune would delete
/// an end shard and strand the setting — every request for that model then
/// failing at pipeline assembly, which is the state a live node reached on
/// 2026-08-09.
///
/// Two files may touch the map: `daemon/state` owns it, and the admin lifecycle
/// endpoints deliberately expose the EXPLICIT value as distinct from the
/// effective one. Everywhere else asks `encrypted_pipeline_for`, or
/// `privacy_explicitly_enabled_for` where the deliberateness is the point.
#[test]
fn prompt_privacy_is_never_re_derived_from_the_per_model_map() {
    let allowed = [
        // Owns the map: the field, the accessors (`prompt_privacy_status` for
        // the choice itself, `set_prompt_privacy_choice` its one writer), and
        // the startup load. The admin endpoints read and write through those
        // since 2026-10-15, so they are no longer exempt.
        "src/daemon/state/mod.rs",
    ];
    let mut offenders = Vec::new();
    for path in rust_files_under(std::path::Path::new("src")) {
        let rel = path.to_string_lossy().replace('\\', "/");
        if allowed.iter().any(|a| rel.ends_with(a)) {
            continue;
        }
        let Ok(src) = std::fs::read_to_string(&path) else {
            continue;
        };
        for (line, text) in statements(&src) {
            if !text.contains("encrypted_pipeline_models") {
                continue;
            }
            // WRITING the map is not re-deriving the setting — tests set the
            // explicit choice up that way, and that is what the map is for.
            // Only a READ can answer the question wrongly.
            if text.contains(".insert(") || text.contains(".remove(") {
                continue;
            }
            offenders.push(format!("{rel}:{line}: {}", text.trim()));
        }
    }
    assert!(
        offenders.is_empty(),
        "prompt privacy must be read through `SharedState::encrypted_pipeline_for` \
         (or `privacy_explicitly_enabled_for` where a DELIBERATE choice is the \
         question). Reading `encrypted_pipeline_models` directly misses the \
         automatic cases, which are the default:\n{}",
        offenders.join("\n")
    );
}

/// The scan above must actually be able to see the mistake it forbids —
/// including the shape rustfmt produces, which is how the original went
/// unnoticed. Planted here rather than trusted.
#[test]
fn the_privacy_map_guard_catches_the_form_the_defect_took() {
    let wrapped = "fn f() {\n    if self\n        .shared_state\n        .encrypted_pipeline_models\n        .get(&manifest.id)\n        .map(|v| *v)\n        .unwrap_or(false)\n    {\n        continue;\n    }\n}\n";
    assert!(
        statements(wrapped)
            .iter()
            .any(|(_, t)| t.contains("encrypted_pipeline_models")),
        "the guard cannot see a wrapped chain, which is the exact form prune had"
    );
    let inline = "fn f() { let on = s.encrypted_pipeline_models.get(&id); }\n";
    assert!(statements(inline)
        .iter()
        .any(|(_, t)| t.contains("encrypted_pipeline_models")));
    // A commented-out mention is not a violation.
    let commented = "fn f() {\n    // s.encrypted_pipeline_models.get(&id)\n    let a = 1;\n}\n";
    assert!(!statements(commented)
        .iter()
        .any(|(_, t)| t.contains("encrypted_pipeline_models")));
}

/// **Every path a request's data can leave by asks `pool::scope::request_scope`.**
/// Private mode was a node-wide set (`allowed_node_set`) that each path asked on
/// its own, and two did not: an image went to the nearest holder of the image
/// encoder, a prompt prefix to any peer holding its cached blocks (#251). The
/// per-model "Keep on this computer" made the question per REQUEST, so it has
/// one answer and every path asks it.
///
/// Two halves. Each request path below must ask `request_scope`. And
/// `allowed_node_set` itself is read only by shard management, where the data
/// moving is public model weights and keeping a model here does not apply —
/// a new request path asking it would honour private mode and skip the
/// per-model setting, which is the shape both leaks had.
#[test]
fn every_path_a_request_leaves_by_asks_its_scope() {
    let request_paths = [
        // Candidates for every plan: splits, hand-offs, standbys.
        "src/inference/scheduler/mod.rs",
        // An image sent to the holder of the image encoder.
        "src/inference/pipeline/vision.rs",
        // A prompt prefix asked of the peers holding its cached blocks.
        "src/daemon/background.rs",
        // An HTTP request forwarded to a peer that has the model.
        "src/api/openai/resolver.rs",
        // The fast path: whether there is anyone to ask.
        "src/daemon/state/mod.rs",
    ];
    let mut missing = Vec::new();
    for rel in request_paths {
        let src = std::fs::read_to_string(rel).unwrap_or_default();
        if !statements(&src)
            .iter()
            .any(|(_, t)| t.contains("scope::request_scope("))
        {
            missing.push(rel);
        }
    }
    // A hand-off goes to a computer of a plan, and asks whether anything restricts
    // the request at all.
    let hand_off = std::fs::read_to_string("src/inference/pipeline/remote_generate.rs");
    let asks = statements(&hand_off.unwrap_or_default())
        .iter()
        .filter(|(_, t)| t.contains("scope::is_restricted("))
        .count();
    if asks < 2 {
        missing.push("src/inference/pipeline/remote_generate.rs");
    }
    assert!(
        missing.is_empty(),
        "these request paths no longer ask `pool::scope` which nodes the request \
         may reach: {missing:?}"
    );

    let shard_management = [
        // Defines it, and `request_scope` builds on it.
        "src/pool/scope.rs",
        // Which shards to fetch, keep and prune — public weights.
        "src/model/auto_manage/",
    ];
    let mut offenders = Vec::new();
    for path in rust_files_under(std::path::Path::new("src")) {
        let rel = path.to_string_lossy().replace('\\', "/");
        if shard_management.iter().any(|a| rel.contains(a)) {
            continue;
        }
        let Ok(src) = std::fs::read_to_string(&path) else {
            continue;
        };
        let lines: Vec<&str> = src.lines().collect();
        for (line, text) in statements(&src) {
            if !text.contains("allowed_node_set(") {
                continue;
            }
            // `SharedState::select_best_allowed_peer` chooses whom to
            // download a SHARD from, through `permitted_part_sources` (shared
            // with `most_upload_to_spare_kbps`, #517); the file also holds the
            // fast path, so only that one helper is exempt, not the file.
            let enclosing = lines[..line.min(lines.len())].iter().rev().find(|l| {
                let t = l.trim_start();
                (t.starts_with("fn ") || t.starts_with("pub") || t.starts_with("async"))
                    && t.contains("fn ")
                    && !t.starts_with("//")
            });
            if rel.ends_with("src/daemon/state/mod.rs")
                && enclosing.is_some_and(|l| l.contains("fn permitted_part_sources<"))
            {
                continue;
            }
            offenders.push(format!("{rel}:{line}: {}", text.trim()));
        }
    }
    assert!(
        offenders.is_empty(),
        "a request path asks `allowed_node_set`, which honours private mode but \
         not \"Keep on this computer\" — ask `pool::scope::request_scope`:\n{}",
        offenders.join("\n")
    );
}

/// Where "no instruction" is the honest answer because there is no caller's
/// request to read one from (#251 (2b)): the parser itself, an absent body
/// field, `/v1/models` and the dashboard describing a model, and a PEER's
/// request (one its caller kept on their computer never reaches this one), and
/// the owner's load ahead of a question not yet sent (#424 — it only ever loads
/// on this computer, and the question brings its own instruction when it comes),
/// and the route warmed for that question (#516 — asked only by the chat box,
/// which sends no per-request instruction; the owner's per-model "Keep on this
/// computer" still holds it here, through `request_scope`).
const KEEP_UNASKED_IS_THE_ANSWER: &[(&str, &str)] = &[
    (
        "src/inference/pipeline/prompt_admission.rs",
        "warm_the_route_ahead",
    ),
    ("src/api/keep_here.rs", "*"),
    ("src/api/openai/types.rs", "keep_asked"),
    ("src/api/openai/mod.rs", "another_holder_could_take_part"),
    // `/v1/models`' context figure, described to every caller alike (2026-12-12).
    ("src/api/openai/mod.rs", "context_reachable_holders_serve"),
    ("src/api/admin_models/listing.rs", "list_models"),
    // The dashboard's previews and the model a page opens on: no request yet.
    ("src/api/admin_models/listing.rs", "models_outlook"),
    ("src/api/admin_models/listing.rs", "pipeline_plan"),
    ("src/api/openai/resolver.rs", "model_to_start_with"),
    // Is there a model of this name at all, for choosing a provider; and a load
    // or a wake-up the owner's page asks for.
    ("src/api/providers.rs", "is_a_model_of_the_swarm"),
    ("src/api/admin_models/lifecycle.rs", "load_model"),
    ("src/api/admin_models/lifecycle.rs", "expect_prompt"),
    // The picture is read by this computer's own reader or not at all (#743).
    ("src/api/admin_models/lifecycle.rs", "expect_picture"),
    // Whether a computer that reads pictures is in reach at all, asked for the
    // model list and before a reader is fetched; the request that sends one is
    // held to its own instruction (`request_scope`, 2026-12-23).
    ("src/pool/scope.rs", "scope_of_a_picture"),
    // `/v1/models`' and MCP's `owned_by`: is a model answered here, for every
    // caller alike — the list's `runs_here` asked the same way (2026-12-18).
    ("src/api/mod.rs", "model_source_for"),
    (
        "src/api/admin_models/lifecycle.rs",
        "load_ahead_for_the_owner",
    ),
    (
        "src/daemon/dispatch/remote_generate.rs",
        "handle_remote_generate_request",
    ),
    (
        "src/daemon/dispatch/remote_generate.rs",
        "handle_delegated_split",
    ),
];

/// The name of the smallest function whose body holds byte `at`.
fn fn_containing_offset<'a>(src: &'a str, bodies: &[(usize, usize)], at: usize) -> Option<&'a str> {
    let (start, _) = bodies
        .iter()
        .filter(|(s, e)| *s < at && at < *e)
        .min_by_key(|(s, e)| e - s)?;
    let sig = src[..*start].rfind("fn ")? + 3;
    src[sig..]
        .split(|c: char| !(c.is_alphanumeric() || c == '_'))
        .next()
}

/// Every place in `src` (at `rel`) that writes "no instruction" where a
/// request's own instruction belongs, as `file:line: in fn`.
fn keep_unasked_written_for_a_request(rel: &str, src: &str) -> Vec<String> {
    let bodies = fn_bodies(src);
    let tests = cfg_test_spans(src);
    let mut out = Vec::new();
    for spelling in ["KeepAsked::Unasked", "KeepAsked::default()"] {
        let mut from = 0usize;
        while let Some(rel_at) = src[from..].find(spelling) {
            let at = from + rel_at;
            from = at + 1;
            if tests.iter().any(|(s, e)| *s < at && at < *e) {
                continue;
            }
            let line_start = src[..at].rfind('\n').map_or(0, |i| i + 1);
            if src[line_start..at].trim_start().starts_with("//") {
                continue;
            }
            let name = fn_containing_offset(src, &bodies, at).unwrap_or("<no fn>");
            if KEEP_UNASKED_IS_THE_ANSWER
                .iter()
                .any(|(file, f)| rel.ends_with(file) && (*f == "*" || *f == name))
            {
                continue;
            }
            out.push(format!("{rel}:{}: in `{name}`", src[..at].lines().count()));
        }
    }
    out
}

/// **A request's own instruction to stay on this computer reaches every path
/// that places it** (#251 (2b)). `request_scope`, the cloud gate, the
/// scheduler, the worker's prompt cache and the MCP fan-out all take the
/// instruction as a REQUIRED argument, so leaving it out does not compile —
/// but passing "no instruction" in its place does, and that is the request
/// leaving the computer its caller kept it on. So "no instruction" is written
/// only where there is no caller's request to read one from
/// ([`KEEP_UNASKED_IS_THE_ANSWER`]).
#[test]
fn a_requests_keep_instruction_is_never_replaced_by_none() {
    let mut offenders = Vec::new();
    for path in rust_files_under(std::path::Path::new("src")) {
        let rel = path.to_string_lossy().replace('\\', "/");
        if rel.ends_with("/tests.rs") || rel.contains("/tests/") {
            continue;
        }
        let Ok(src) = std::fs::read_to_string(&path) else {
            continue;
        };
        offenders.extend(keep_unasked_written_for_a_request(&rel, &src));
    }
    assert!(
        offenders.is_empty(),
        "a request path passes \"no instruction\" where the caller's own \
         instruction to keep the request on this computer belongs — pass the \
         request's (`InferenceRequest::keep`, `ChatCompletionRequest::keep_asked`), \
         or add the place to `KEEP_UNASKED_IS_THE_ANSWER` with why it has no \
         request:\n{}",
        offenders.join("\n")
    );
}

/// The guard above sees a planted violation, wrapped or not, and nothing else.
#[test]
fn the_keep_instruction_guard_catches_a_path_that_drops_it() {
    let planted = "pub async fn messages(req: R) {\n    let s = request_scope(\n        &state,\n        &m,\n        crate::types::KeepAsked::Unasked,\n    );\n}\n";
    assert_eq!(
        keep_unasked_written_for_a_request("src/api/anthropic/mod.rs", planted).len(),
        1
    );
    let defaulted = "fn tool_chat() {\n    let r = local(m, KeepAsked::default());\n}\n";
    assert_eq!(
        keep_unasked_written_for_a_request("src/api/mcp/tools.rs", defaulted).len(),
        1
    );
    // An allowed function is allowed in its own file only.
    let models = "fn another_holder_could_take_part() {\n    request_scope(&s, &m, KeepAsked::Unasked);\n}\n";
    assert!(keep_unasked_written_for_a_request("src/api/openai/mod.rs", models).is_empty());
    assert_eq!(
        keep_unasked_written_for_a_request("src/api/anthropic/mod.rs", models).len(),
        1
    );
    // A test module and a comment are not violations.
    let test_mod = "#[cfg(test)]\nmod tests {\n    fn t() { f(KeepAsked::Unasked); }\n}\n";
    assert!(keep_unasked_written_for_a_request("src/api/x.rs", test_mod).is_empty());
    let comment = "fn f() {\n    // KeepAsked::Unasked\n    let a = 1;\n}\n";
    assert!(keep_unasked_written_for_a_request("src/api/x.rs", comment).is_empty());
}

/// **A model kept on this computer never goes to a cloud provider either.**
/// Provider routing is by NAME, and a local model's name matches a provider's
/// prefix rule (`mistral…`, `llama-…`, `gemma…`, `deepseek…`) — with that
/// provider's key saved, a kept model the swarm could not finish sent its
/// prompt to the provider (#251). Each cloud entry point asks
/// `providers::cloud_refused_for` BEFORE its first cloud call, and a new file
/// resolving a provider has to be added here, where the question is asked.
#[test]
fn every_cloud_path_asks_whether_the_model_is_kept_here() {
    let cloud_calls = [
        "try_get_claude_subscription(",
        "try_proxy_openai(",
        "proxy_to_anthropic(",
        "cloud_route(",
        "claude_provider(",
        "provider_model_map",
    ];
    let entry_points = [
        ("src/api/openai/mod.rs", "async fn try_cloud_proxy("),
        ("src/api/anthropic/mod.rs", "pub async fn messages("),
        (
            "src/api/providers.rs",
            "pub async fn try_proxy_openai_responses(",
        ),
        (
            "src/api/openai/responses/anthropic_bridge.rs",
            "pub async fn try_proxy_anthropic_responses(",
        ),
    ];
    for (file, signature) in entry_points {
        let src = std::fs::read_to_string(file).unwrap();
        let body = fn_body(&src, signature)
            .unwrap_or_else(|| panic!("{file}: `{signature}` is gone — update this guard"));
        let gate = body.find("cloud_refused_for(").unwrap_or_else(|| {
            panic!("{file}: `{signature}` no longer asks `providers::cloud_refused_for`")
        });
        for call in cloud_calls {
            if let Some(at) = body.find(call) {
                assert!(
                    gate < at,
                    "{file}: `{signature}` reaches `{call}` before asking \
                     `cloud_refused_for` — a kept model's prompt would go out first"
                );
            }
        }
    }

    // Who resolves a provider at all: the module itself, the four entry
    // points' files, and the provider-status listing (it probes a provider,
    // and carries no request).
    let known = [
        "src/api/providers.rs",
        "src/api/openai/mod.rs",
        "src/api/anthropic/mod.rs",
        "src/api/openai/responses/anthropic_bridge.rs",
        "src/api/admin_providers.rs",
    ];
    let mut strangers = Vec::new();
    for path in rust_files_under(std::path::Path::new("src")) {
        let rel = path.to_string_lossy().replace('\\', "/");
        if known.iter().any(|k| rel.ends_with(k)) {
            continue;
        }
        let Ok(src) = std::fs::read_to_string(&path) else {
            continue;
        };
        for (line, text) in statements(&src) {
            if ["cloud_route(", "claude_provider(", "resolve_provider("]
                .iter()
                .any(|call| text.contains(call))
            {
                strangers.push(format!("{rel}:{line}: {}", text.trim()));
            }
        }
    }
    assert!(
        strangers.is_empty(),
        "a new path resolves a cloud provider — ask `providers::cloud_refused_for` \
         before it sends anything, and add it to this guard:\n{}",
        strangers.join("\n")
    );
}

/// **This node's region is auto-detected, and three sites asked for the typed
/// one.** `identity.region` is `None` unless the owner hand-edited config.toml;
/// the IP-geolocated value lives in `SharedState::detected_region`, and
/// `effective_region{,_sync}` is the one accessor that resolves the two — its
/// own doc already warned that reading the config field directly "reports 'no
/// region' on the common auto-detected node".
///
/// Three production sites read it anyway (2026-09-20), so on a normal node:
/// the wishlist could not prefer a shard its own region was missing (every
/// region branch in `compute_wishlist` unreachable), the capacity announcement
/// left this node out of its own region count while counting every peer, and
/// the route preview labelled our segment with no region. `our_region()` in
/// `auto_manage::manager` did it correctly all along, so the two halves of
/// auto-manage disagreed about where this node is.
///
/// This is the input every regional-placement decision reads, so it is the
/// precondition for `docs/plans/regional_pipelines.md`.
///
/// Test code is not scanned: a test sets the field to check that the accessor
/// resolves it (`this_computers_region_is_read_live_and_as_a_country`, #407).
#[test]
fn this_nodes_region_is_read_through_the_accessor_that_knows_it_was_detected() {
    let allowed = [
        // Owns the field and both accessors — the precedence lives here.
        "src/daemon/state/mod.rs",
        // Runs the geolocation and applies the configured value over it.
        "src/daemon/background.rs",
        // Parses and defaults the config itself.
        "src/config/mod.rs",
    ];
    let mut offenders = Vec::new();
    for path in rust_files_under(std::path::Path::new("src")) {
        let rel = path.to_string_lossy().replace('\\', "/");
        if allowed.iter().any(|a| rel.ends_with(a)) {
            continue;
        }
        let Ok(src) = std::fs::read_to_string(&path) else {
            continue;
        };
        for (line, text) in own_region_reads(&src) {
            offenders.push(format!("{rel}:{line}: {}", text.trim()));
        }
    }
    assert!(
        offenders.is_empty(),
        "this node's region must be read through `SharedState::effective_region()` \
         or `effective_region_sync()`. `config.identity.region` is None on every \
         node whose owner did not hand-edit config.toml, so reading it directly \
         silently disables whatever depends on it:\n{}",
        offenders.join("\n")
    );
}

/// Statements of `src`'s production code that name the config's own region
/// field, in any spelling rustfmt leaves.
fn own_region_reads(src: &str) -> Vec<(usize, String)> {
    statements(&production_code(src))
        .into_iter()
        .filter(|(_, text)| text.contains("config.identity.region"))
        .collect()
}

#[test]
fn the_region_guard_sees_a_wrapped_read_and_skips_tests() {
    let planted = "fn f(state: &S) -> Option<String> {\n    state\n        .config\n        \
                   .identity\n        .region\n        .clone()\n}\n\
                   #[cfg(test)]\nmod tests {\n    fn t(config: &mut Config) {\n        \
                   config.identity.region = Some(\"eu-west\".into());\n    }\n}\n";
    let lines: Vec<usize> = own_region_reads(planted)
        .into_iter()
        .map(|(l, _)| l)
        .collect();
    assert_eq!(lines, vec![2]);
}

/// The scan above must see the real shape, and must not fire on the comments
/// the fix left behind naming the field it forbids. Planted, per
/// `.claude/rules/arch-guards-and-tests.md`.
#[test]
fn the_region_accessor_guard_catches_the_form_the_defect_took() {
    let inline = "fn f() { let r = state.config.identity.region.clone(); }\n";
    assert!(
        statements(inline)
            .iter()
            .any(|(_, t)| t.contains("config.identity.region")),
        "the guard must see the plain read — this is exactly what wishlist.rs had"
    );

    // The shape rustfmt produces once the chain is long enough, which is what
    // the capacity and listing sites looked like.
    let wrapped = "fn f() {\n    if let Some(r) = state\n        .shared_state\n        .config\n        .identity\n        .region\n        .as_ref()\n    {\n        go(r);\n    }\n}\n";
    assert!(
        statements(wrapped)
            .iter()
            .any(|(_, t)| t.contains("config.identity.region")),
        "a wrapped chain must rejoin, or the guard is blind to the common form"
    );

    // Null control, and not a hypothetical one: all three fixes carry a comment
    // naming the field, so a guard that read comments would fail on the fix.
    let commented =
        "fn f() {\n    // never `config.identity.region` — use the accessor\n    let a = 1;\n}\n";
    assert!(
        !statements(commented)
            .iter()
            .any(|(_, t)| t.contains("config.identity.region")),
        "a comment naming the field is how the fix explains itself and must not fire"
    );
}

/// Is this `remove_session` call gated on the peer serving an active pipeline?
///
/// The whole guard, kept as its own function so its reach can be tested by
/// planting the violation rather than assumed — a scan that finds nothing and a
/// scan that *cannot* find anything read identically (gotcha #413).
fn session_removal_is_gated_on_an_active_pipeline(body: &str) -> bool {
    let mut saw_gate = false;
    for (_, stmt) in statements(body) {
        if stmt.contains("in_active_pipeline") && stmt.contains("remove_session") {
            return true;
        }
        // The gate and the call on separate statements: `if … in_active_pipeline
        // {` opening a block that contains the call.
        if stmt.starts_with("if ") && stmt.contains("in_active_pipeline") {
            saw_gate = true;
            continue;
        }
        if saw_gate && stmt.contains("session_manager.remove_session") {
            return true;
        }
        if stmt == "}" {
            saw_gate = false;
        }
    }
    false
}

/// **A disconnect retires the session, whether or not this node was
/// coordinating a request through the peer.**
///
/// It did not, and the exemption cost 29 consecutive undecryptable forwards to
/// one peer with zero successes (report #016). The peer SERVING the request
/// retires its own session on the same disconnect — `active_pipelines` is the
/// coordinator's map and holds nothing for work a node does for someone else
/// (gotcha #194) — and returns on a fresh static key, so a coordinator that
/// kept an ephemeral key seals what nothing can open, for as long as it holds
/// it. `establish_session` is idempotent, so the reconnect does not repair it.
///
/// The comment that stood here asserted the opposite ("reconnection will
/// refresh it"), which was true in April 2026 and stopped being true when
/// `establish_session` became idempotent. That is why this is a test and not a
/// comment: a claim about another function's behaviour goes stale silently.
#[test]
fn a_disconnect_retires_the_session_even_mid_pipeline() {
    let src = std::fs::read_to_string("src/network/manager/connections.rs").unwrap();
    let body = fn_body(&src, "fn handle_connection_closed")
        .expect("handle_connection_closed must exist — rename it and update this guard");
    assert!(
        body.contains("session_manager.remove_session"),
        "the disconnect must still retire the session"
    );
    assert!(
        !session_removal_is_gated_on_an_active_pipeline(body),
        "an active pipeline must not exempt a peer from the session being \
         retired — the peer retires its own either way (report #016)"
    );
}

/// The guard above must see the defect in the shape it actually had.
#[test]
fn the_active_pipeline_session_guard_catches_the_shape_it_replaced() {
    // The exact line this replaced.
    assert!(session_removal_is_gated_on_an_active_pipeline(
        "if !self.swarm.is_connected(&peer_id) && !in_active_pipeline {\n\
         self.shared_state.session_manager.remove_session(&node_id);\n}\n"
    ));
    // The gate as a separate enclosing block.
    assert!(session_removal_is_gated_on_an_active_pipeline(
        "if !in_active_pipeline {\n\
         self.shared_state.session_manager.remove_session(&node_id);\n\
         }\n"
    ));
    // Wrapped by rustfmt, which is the form that has blinded six guards.
    assert!(session_removal_is_gated_on_an_active_pipeline(
        "if !self.swarm.is_connected(&peer_id)\n    && !in_active_pipeline\n{\n\
         self.shared_state\n    .session_manager\n    .remove_session(&node_id);\n}\n"
    ));
    // The shape that is correct now must not trip it.
    assert!(!session_removal_is_gated_on_an_active_pipeline(
        "if !self.swarm.is_connected(&peer_id) {\n\
         self.shared_state.session_manager.remove_session(&node_id);\n\
         }\n\
         if !in_active_pipeline {\n    self.peer_to_node.remove(&peer_id);\n}\n"
    ));
}

/// **Send/Stop belong to the chat on screen, and so does the cancel behind
/// them** (report #015).
///
/// `send-btn` and `stop-btn` exist once in the document and every session
/// shares them, so a page-level "a reply is in flight" flag showed Stop in a
/// chat that had sent nothing — and the single page-level `AbortController`
/// meant pressing it cancelled a DIFFERENT chat's reply. Sending was blocked
/// there too, by the same flag.
///
/// Both now hang off `S.streaming[sessionId]`. The three things that change
/// which session is on screen must move the buttons with it, and nothing may
/// keep a controller of its own again.
#[test]
fn the_chat_send_and_stop_buttons_follow_the_session_on_screen() {
    let src = std::fs::read_to_string(repo_root().join("frontend/js/components/chat.js")).unwrap();

    // One writer of the flag, inside the refresher that reads the current
    // session. Anything else setting it is the page-level state coming back.
    let writes: Vec<&str> = src
        .lines()
        .filter(|l| l.contains("S.isStreaming =") || l.contains("S.isStreaming="))
        .collect();
    assert_eq!(
        writes.len(),
        1,
        "exactly one place may set the on-screen streaming flag, found: {writes:?}"
    );

    // A cancel must reach the session being looked at, never "the" reply.
    let stop = fn_body(&src, "stopGeneration: function()")
        .expect("stopGeneration must exist — rename it and update this guard");
    assert!(
        stop.contains("S.streaming[S.currentSessionId]"),
        "Stop must abort the reply in the session on screen, not a page-level one"
    );
    assert!(
        !src.contains("App.chat._abort"),
        "the page-level AbortController is what cancelled the wrong chat's reply"
    );

    // Everything that changes the session on screen refreshes the buttons.
    for f in [
        "switchSession: function(id)",
        "newSession: function()",
        "deleteSession: function(id, e)",
    ] {
        let body = fn_body(&src, f).unwrap_or_else(|| panic!("{f} must exist"));
        assert!(
            body.contains("_refreshStreamingUI"),
            "{f} changes which session is on screen and must move Send/Stop with it"
        );
    }
}

/// **Every stats surface that promises the traffic figure carries it.**
///
/// There are THREE, and they are separate payloads built in separate files:
/// `/api/admin/stats` (the dashboard's initial load), the WebSocket
/// `stats_update` tick, and `/v1/status` — which is what `swarmllm status`
/// reads, and the one a user is told to run when they are working out whether
/// this program is saturating their connection.
///
/// The figure reached the first two and not the third, and nothing noticed:
/// `describe_traffic` was tested against a hand-made JSON object, so the
/// CLI printed no Traffic line at all while the API served the numbers
/// (2026-09-12). One builder is not one surface — `network_traffic_json`
/// existed and was simply not called from the third place.
#[test]
fn every_stats_surface_carries_the_traffic_figure() {
    let root = repo_root();
    for (file, what) in [
        ("src/api/admin.rs", "GET /api/admin/stats"),
        ("src/api/websocket.rs", "the WebSocket stats_update tick"),
        (
            "src/api/openai/mod.rs",
            "GET /v1/status, which `swarmllm status` reads",
        ),
    ] {
        let src = std::fs::read_to_string(root.join(file)).unwrap();
        let joined: Vec<String> = statements(&src).into_iter().map(|(_, s)| s).collect();
        assert!(
            joined
                .iter()
                .any(|s| s.contains("\"network_traffic\"") && s.contains("network_traffic_json")),
            "{what} ({file}) must carry \"network_traffic\" from \
             `api::metrics::network_traffic_json` — a stats surface that omits it \
             reports no traffic at all, which reads as a silent node"
        );
    }
}

/// The dashboard tells the owner of a computer reached only through a relay
/// what to change (UPnP at the router, a second router, WSL's networking) from
/// `reachability`, and paints from whichever stats surface answered last — so
/// every one carries it (`SharedState::reachability_json`).
#[test]
fn every_stats_surface_carries_the_reachability_reading() {
    let root = repo_root();
    for file in [
        "src/api/admin.rs",
        "src/api/websocket.rs",
        "src/api/openai/mod.rs",
    ] {
        let src = std::fs::read_to_string(root.join(file)).unwrap();
        let joined: Vec<String> = statements(&src).into_iter().map(|(_, s)| s).collect();
        assert!(
            joined
                .iter()
                .any(|s| s.contains("\"reachability\"") && s.contains("reachability_json")),
            "{file} must carry \"reachability\" from `SharedState::reachability_json` — \
             without it the dashboard cannot say why other computers reach this one \
             only through a relay"
        );
    }
}

/// A method's body, brace-balanced from its signature.
///
/// [`fn_body`] stops at the first closing brace in column zero, which for a
/// method inside an `impl` is the impl's own — so it returns every method
/// below the one asked for. That is safe for a presence check and wrong for an
/// absence one, and the guard below is an absence check.
fn method_body<'a>(src: &'a str, signature: &str) -> Option<&'a str> {
    let start = src.find(signature)?;
    let rest = &src[start..];
    let open = rest.find('{')?;
    let mut depth = 0usize;
    for (i, ch) in rest.char_indices().skip(open) {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&rest[..=i]);
                }
            }
            _ => {}
        }
    }
    None
}

/// **Which budget a live worker's growth is weighed against is the budget its
/// spawn charged — never a fact re-derived from placement.**
///
/// `WorkerHandle::placed_on_cpu_because` records why a model was DEMOTED. On a
/// machine with no graphics card nothing was demoted, so it reads `None`
/// exactly as it does for a worker holding a card, while `charges_ram` — which
/// knows "no card detected" and "this build has no CUDA" — put that worker on
/// the RAM budget. `charge_additional_segment` read placement, so every later
/// layer-range growth of a live worker on a GPU-less node was weighed by
/// `admit_to_gpu`, which returns `true` unconditionally when `vram_budget_mb`
/// is 0. Reported live 2026-09-13 (report #030) from a 16 GB Mac mini: 470 MB
/// through the real RAM gate at spawn, then ~11.5 GB waved through the
/// graphics gate across four growths of the same worker, and the machine
/// swapped. The anti-swap check was working and was simply never asked again.
///
/// Growth is the COMMON case on a swarm node — coverage is reassigned by
/// scheduling, failover and re-plans — so this is not a rare path.
#[test]
fn a_live_workers_growth_is_weighed_by_the_budget_its_spawn_charged() {
    let src =
        std::fs::read_to_string("src/inference/process_pool.rs").expect("read process_pool.rs");
    let body = method_body(&src, "    async fn charge_additional_segment(")
        .expect("charge_additional_segment was renamed — re-point this guard");

    assert!(
        body.contains("handle.holds_gpu_memory()"),
        "charge_additional_segment must ask `WorkerHandle::holds_gpu_memory`, \
         which reads `charged_against_ram` — the budget the spawn actually \
         charged"
    );
    for (line, stmt) in statements(body) {
        assert!(
            !stmt.contains("placed_on_cpu_because"),
            "line {line}: charge_additional_segment must not re-derive placement \
             — `placed_on_cpu_because` is `None` on a node with NO card, so this \
             sends every growth to the graphics gate, which has no ceiling to \
             check there. Ask `handle.holds_gpu_memory()`.\n  {stmt}"
        );
    }
}

/// The guard above must actually be able to fire, on the shape rustfmt
/// produces. Planted violation, per `.claude/rules/arch-guards-and-tests.md` §
/// "A source-scanning guard is only as good as the spellings it knows".
#[test]
fn the_growth_accountant_guard_catches_a_re_derived_placement() {
    let planted = "impl ModelProcessPool {\n\
        \x20   async fn charge_additional_segment(\n\
        \x20       &self,\n\
        \x20   ) -> Result<(), SwarmError> {\n\
        \x20       let on_gpu = handle\n\
        \x20           .placed_on_cpu_because\n\
        \x20           .is_none();\n\
        \x20       if on_gpu {\n\
        \x20           self.admit_to_gpu(model_id, delta_mb);\n\
        \x20       }\n\
        \x20   }\n\
        \x20   fn something_else(&self) {\n\
        \x20       let _ = self.holds_gpu_memory();\n\
        \x20   }\n\
        }\n";
    let body = method_body(planted, "    async fn charge_additional_segment(")
        .expect("the extractor must find the method");

    assert!(
        !body.contains("holds_gpu_memory"),
        "the extractor must stop at the method's OWN closing brace — reaching \
         the next method makes the presence half of the guard pass on any file"
    );
    assert!(
        statements(body)
            .iter()
            .any(|(_, s)| s.contains(".placed_on_cpu_because.is_none()")),
        "the scanner must see the chain rustfmt has wrapped across three lines, \
         which is the shape the real code was written in"
    );
}

/// Production statements of `process_pool.rs` that decide "is this worker in
/// use?" from `responses` directly, i.e. anywhere but `WorkerHandle::in_use`.
fn bare_worker_in_use_reads(src: &str) -> Vec<(usize, String)> {
    // Everything behind a `#[cfg(test)]` blanked, lines kept. It cut the file at
    // the FIRST `#[cfg(test)]` until 2026-11-20 — an indented field attribute at
    // line ~1010 of 25,000, so the guard scanned the struct definitions and
    // none of the pool (found writing the hand-out guard below, #483 (a) F2).
    let production = production_code(src);
    let production = production.as_str();
    let the_one_place = method_body(production, "    fn in_use(").unwrap_or("");
    // `working_now` asks the other question — is a step running NOW — for the
    // clock hold alone (#489); the guard below pins that it has no other reader.
    let running_now = method_body(production, "    fn working_now(").unwrap_or("");
    let scanned = production
        .replacen(the_one_place, "", 1)
        .replacen(running_now, "", 1);
    statements(&scanned)
        .into_iter()
        .filter(|(_, stmt)| stmt.contains("responses.is_empty()"))
        .collect()
}

/// **"Is this worker in use?" is answered in ONE place** —
/// `WorkerHandle::in_use`, which counts a reply's conversation held between
/// two forwards as well as a response in flight.
///
/// Five sites each read `!worker.responses.is_empty()`, and all five shared
/// the blind spot: a split reply reaches its worker one forward per token, so
/// between tokens nothing is in flight. Promotion to the card retired such a
/// worker 14 times in one 96-token reply and every token after the first was
/// decoded from an empty cache (`docs/FUTURE_WORK.md` #93, gotcha #690). The
/// two reclaims and auto-manage's in-use set had the same hole. A sixth site
/// reading `responses` would have it again.
#[test]
fn whether_a_worker_is_in_use_is_decided_in_one_place() {
    let src =
        std::fs::read_to_string("src/inference/process_pool.rs").expect("read process_pool.rs");
    let body = method_body(&src, "    fn in_use(")
        .expect("WorkerHandle::in_use was renamed — re-point this guard");
    assert!(
        body.contains("holds_live_conversation"),
        "`WorkerHandle::in_use` must count a conversation held between forwards, \
         not only a response in flight — that gap is the whole defect"
    );
    let bare = bare_worker_in_use_reads(&src);
    assert!(
        bare.is_empty(),
        "decide whether a worker is in use with `WorkerHandle::in_use(window)`, \
         never `responses` alone — a reply between two forwards has nothing in \
         flight and is not finished:\n{bare:#?}"
    );
    // `WorkerHandle::working_now` (a step running NOW) is the clock hold's
    // question and nobody else's — whether another worker's step pauses a hold
    // (#489), whether an idle card is woken for a prompt being typed (#699):
    // asked where a worker may be retired, reclaimed or promoted it would
    // reopen #93.
    let production = production_code(&src);
    let the_clock_holds: usize = [
        "    pub async fn tell_cards_who_is_busy(",
        "    pub(crate) async fn expect_a_prompt(",
    ]
    .into_iter()
    .map(|signature| {
        let asked = method_body(&production, signature)
            .unwrap_or_else(|| panic!("{signature} was renamed — re-point this guard"))
            .matches(".working_now()")
            .count();
        assert_eq!(asked, 1, "{signature} asks it once");
        asked
    })
    .sum();
    assert_eq!(
        production.matches(".working_now()").count(),
        the_clock_holds,
        "`WorkerHandle::working_now` is asked only for the card's clock hold; \
         whether a worker is in use is `WorkerHandle::in_use`"
    );
}

/// The guard above must be able to fire, on a wrapped chain as well as a
/// one-liner, and must not fire on the one place the read belongs.
#[test]
fn the_worker_in_use_guard_catches_a_bare_read() {
    let planted = "impl WorkerHandle {\n\
        \x20   fn in_use(&self, window: Duration) -> bool {\n\
        \x20       !self.responses.is_empty() || self.holds_live_conversation(window)\n\
        \x20   }\n\
        }\n\
        impl ModelProcessPool {\n\
        \x20   fn reclaim(&self) {\n\
        \x20       let busy = !worker\n\
        \x20           .responses\n\
        \x20           .is_empty();\n\
        \x20   }\n\
        }\n\
        #[cfg(test)]\n\
        mod tests {\n\
        \x20   fn t() { assert!(h.responses.is_empty()); }\n\
        }\n";
    let found = bare_worker_in_use_reads(planted);
    assert_eq!(
        found.len(),
        1,
        "exactly the wrapped read in `reclaim` — not `in_use` itself, and not \
         the test module: {found:#?}"
    );
}

/// Functions of `process_pool.rs` that read a worker out of the `workers` map
/// and send it NO work: a reading (a bool, one field), a bookkeeping note, the
/// reclaim's candidate list, and the two retirement checks that ask whether the
/// handle is still the map's. Their retirements go through `unload_model`,
/// which waits for hand-outs, not for its own reads. Every other reader hands
/// the worker to a caller, and stamps it.
const WORKER_MAP_READERS_THAT_SEND_NO_WORK: &[&str] = &[
    "whole_model_on_card",
    "planning_on_card",
    "vram_reclaim_candidates",
    "make_room_for_a_longer_prompt",
    "retirement_decision",
    "give_way_to_a_fresh_slice",
    "holds_range",
    "live_worker_spawned_at",
    "live_worker_has_loaded",
    "note_decode_step",
    "classify_worker_error",
    "context_fits",
    "card_split_of",
    "others_on_card_when_placed_mb",
    "card_room_for_a_sibling",
    "room_a_fetched_sibling_must_fit",
    "sibling_sits_on_the_processor",
    "charge_what_its_guessers_hold",
    "block_drafter_of_live_worker",
    "unload_once_unused",
    "is_the_live_worker",
];

/// How far below the read a hand-out's stamp may sit: `live_worker` reaches it
/// through a wrapped `filter`/`map` chain and a comment, `get_or_spawn_once`'s
/// locked re-check through the dead-worker arm.
const HAND_OUT_STAMP_WITHIN_LINES: usize = 16;

/// Production reads of the `workers` map in `src` that hand a worker out with
/// no `note_handed_out()` close below them, as (line, enclosing fn).
fn unstamped_worker_hand_outs(src: &str) -> Vec<(usize, String)> {
    let production = production_code(src);
    let production = production.as_str();
    let sts = statements(production);
    let stamps: Vec<usize> = sts
        .iter()
        .filter(|(_, st)| st.contains(".note_handed_out()"))
        .map(|(line, _)| *line)
        .collect();
    sts.iter()
        .filter(|(_, st)| st.contains("workers.get("))
        .filter_map(|(line, _)| {
            let name = enclosing_fn_name(production, *line).unwrap_or_default();
            if WORKER_MAP_READERS_THAT_SEND_NO_WORK.contains(&name.as_str()) {
                return None;
            }
            let stamped = stamps.iter().any(|stamp| {
                *stamp >= *line
                    && *stamp <= *line + HAND_OUT_STAMP_WITHIN_LINES
                    && enclosing_fn_name(production, *stamp).as_deref() == Some(name.as_str())
            });
            (!stamped).then_some((*line, name))
        })
        .collect()
}

/// **A worker handed out of the pool's map is stamped while the map's read
/// guard is held** (#483 (a) F2) — `WorkerHandle::note_handed_out`, which
/// `unload_model` waits `HAND_OUT_GRACE` past before its drain. A request
/// takes the handle, then registers its reply on its own thread; a retirement
/// on another thread that drained between the two found nothing in flight and
/// shut the worker under the reply. HikariCP closes the same race by making a
/// borrow and an idle eviction contend on one compare-and-set. A new way to
/// take a worker out of the map that skips the stamp reopens it, and nothing
/// else would notice: the window is microseconds.
#[test]
fn every_worker_handed_out_of_the_pool_is_stamped() {
    let src =
        std::fs::read_to_string("src/inference/process_pool.rs").expect("read process_pool.rs");
    let found = unstamped_worker_hand_outs(&src);
    assert!(
        found.is_empty(),
        "stamp the hand-out with `note_handed_out()` under the map's read guard, \
         or — if the function sends the worker no work — name it in \
         `WORKER_MAP_READERS_THAT_SEND_NO_WORK`:\n{found:#?}"
    );
    let production = production_code(&src);
    let production = production.as_str();
    let reads: std::collections::HashSet<String> = statements(production)
        .iter()
        .filter(|(_, st)| st.contains("workers.get("))
        .filter_map(|(line, _)| enclosing_fn_name(production, *line))
        .collect();
    for reader in WORKER_MAP_READERS_THAT_SEND_NO_WORK {
        assert!(
            reads.contains(*reader),
            "`{reader}` no longer reads the workers map — drop it from the list, \
             so the list names only what it exempts"
        );
    }
}

/// The guard above must fire on a wrapped read with no stamp, and must not fire
/// on a stamped one, a listed reader, or the test module.
#[test]
fn the_hand_out_guard_catches_an_unstamped_read() {
    let planted = "impl ModelProcessPool {\n\
        \x20   fn live_worker(&self, m: &ModelId) -> Option<Arc<WorkerHandle>> {\n\
        \x20       self.workers\n\
        \x20           .get(m)\n\
        \x20           .map(|r| {\n\
        \x20               r.note_handed_out();\n\
        \x20               r.clone()\n\
        \x20           })\n\
        \x20   }\n\
        \x20   fn holds_range(&self, m: &ModelId) -> bool {\n\
        \x20       self.workers.get(m).is_some()\n\
        \x20   }\n\
        \x20   fn send_it_something(&self, m: &ModelId) {\n\
        \x20       let h = self\n\
        \x20           .workers\n\
        \x20           .get(m)\n\
        \x20           .map(|r| r.clone());\n\
        \x20   }\n\
        }\n\
        #[cfg(test)]\n\
        mod tests {\n\
        \x20   fn t() { let h = p.workers.get(&m).map(|r| r.clone()); }\n\
        }\n";
    let found = unstamped_worker_hand_outs(planted);
    assert_eq!(
        found.iter().map(|(_, f)| f.as_str()).collect::<Vec<_>>(),
        vec!["send_it_something"],
        "exactly the wrapped, unstamped read: {found:#?}"
    );
}

/// Name of the function containing a given 1-based line: the nearest `fn` at or
/// above it. Used to exempt a specific call site rather than a whole file.
fn enclosing_fn_name(src: &str, line: usize) -> Option<String> {
    let above: Vec<&str> = src.lines().take(line).collect();
    for raw in above.iter().rev() {
        let mut t = raw.trim_start();
        for prefix in [
            "pub(crate) ",
            "pub(super) ",
            "pub ",
            "async ",
            "const ",
            "unsafe ",
        ] {
            t = t.strip_prefix(prefix).unwrap_or(t);
        }
        let Some(name) = t.strip_prefix("fn ") else {
            continue;
        };
        let end = name
            .find(|c: char| !c.is_alphanumeric() && c != '_')
            .unwrap_or(name.len());
        if end > 0 {
            return Some(name[..end].to_string());
        }
    }
    None
}

#[test]
fn the_enclosing_fn_helper_names_the_function_a_line_sits_in() {
    let src = "fn outer() {\n    let a = 1;\n}\n\npub async fn inner_one(&self) {\n    x.remove(&k);\n}\n";
    assert_eq!(enclosing_fn_name(src, 2).as_deref(), Some("outer"));
    assert_eq!(enclosing_fn_name(src, 6).as_deref(), Some("inner_one"));
}

/// A download's progress entry is not a progress bar — it is the state that
/// identifies a shard already being fetched.
///
/// `acquisition_progress` carries the per-shard `Downloading` marks
/// `is_shard_in_progress` reads, and that predicate is the only thing stopping
/// a second task appending to the same `shard_NNN.bin.tmp`. Removing a model's
/// entry is therefore a claim that nothing is in flight for it, and it was
/// being made unconditionally by every caller — including the per-shard
/// completion paths, which know only about their own shard.
///
/// Field report, 2026-09-13: an eleven-shard model auto-replicating three
/// shards at a time (`max_concurrent_downloads`) lost the whole entry five
/// seconds after the first shard landed, so the next auto-manage tick started
/// duplicate downloads of the two still running. Each duplicate discarded the
/// partial `.tmp` and restarted from byte zero — the same ~512 MB shard
/// re-downloading every five minutes for hours, on two machines, never landing.
///
/// So: `SharedState::remove_acquisition_if_idle` is the one place an entry is
/// removed for tidiness, and it asks first. The only sanctioned bare remove is
/// `delete_model`, where the user has deleted the model outright and there is
/// nothing left for a download to land in.
#[test]
fn a_finished_download_does_not_delete_the_progress_of_one_still_running() {
    let root = repo_root();
    let sanctioned: &[(&str, &str)] = &[
        // The helper itself.
        ("src/daemon/state/mod.rs", "remove_acquisition_if_idle"),
        // The user deleted the whole model; the guard above it is the
        // active-pipeline check, not this one.
        ("src/api/admin_models/lifecycle.rs", "delete_model"),
    ];

    let mut offenders: Vec<String> = Vec::new();
    for path in rust_files_under(&root.join("src")) {
        let Ok(src) = std::fs::read_to_string(&path) else {
            continue;
        };
        if !src.contains("acquisition_progress") {
            continue;
        }
        let rel = path
            .strip_prefix(&root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        for (line, stmt) in statements(&src) {
            if !stmt.contains("acquisition_progress.remove(") {
                continue;
            }
            let enclosing = enclosing_fn_name(&src, line);
            let allowed = sanctioned
                .iter()
                .any(|(f, func)| *f == rel && Some(*func) == enclosing.as_deref());
            if !allowed {
                offenders.push(format!(
                    "{rel}:{line} (in {}): {stmt}",
                    enclosing.as_deref().unwrap_or("?")
                ));
            }
        }
    }

    assert!(
        offenders.is_empty(),
        "acquisition_progress must be removed through \
         SharedState::remove_acquisition_if_idle, which refuses while a shard \
         of the model is still being written. Removing it un-guards those \
         downloads and a later cycle starts duplicates of them:\n  {}",
        offenders.join("\n  ")
    );
}

/// Null control for the scan above: plant the violation it exists to catch and
/// confirm the scanner can see it, through the line-wrapping rustfmt produces
/// at this nesting depth.
#[test]
fn the_acquisition_removal_scan_sees_a_chain_rustfmt_has_wrapped() {
    let planted = r#"
fn tidy_up(&self) {
    self.shared_state
        .models
        .acquisition_progress
        .remove(&model_id);
}
"#;
    let found = statements(planted)
        .into_iter()
        .any(|(_, s)| s.contains("acquisition_progress.remove("));
    assert!(
        found,
        "the statement scanner must join a wrapped chain back together, or the \
         guard above passes on code it cannot read"
    );
}

/// Stopping something is not the same as it breaking.
///
/// A download the user cancelled, or one the daemon stopped on its way down,
/// was recorded as `AcquisitionState::Failed { reason: "Cancelled by …" }` —
/// in three separate places, one of which logged "Download cancelled" on the
/// line directly above. `downloads.js` renders any `failed` state in red as
/// "Download failed — check Activity log for details", so somebody who pressed
/// Cancel was told something had gone wrong with the thing they had just
/// deliberately done, and sent to a log with nothing in it.
///
/// `AcquisitionState::Cancelled` exists for this. The reason (user vs
/// shutdown) still goes in the acquisition log, which is where the detail
/// belongs; the STATE must stop claiming failure.
///
/// Found by cancelling a real download and reading the screen, after the unit
/// tests for the same commit had all passed.
#[test]
fn a_cancelled_download_is_not_recorded_as_a_failed_one() {
    let root = repo_root();
    let mut offenders: Vec<String> = Vec::new();
    for path in rust_files_under(&root.join("src")) {
        let Ok(src) = std::fs::read_to_string(&path) else {
            continue;
        };
        if !src.contains("AcquisitionState::Failed") {
            continue;
        }
        let rel = path
            .strip_prefix(&root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        let lines: Vec<&str> = src.lines().collect();
        for (i, line) in lines.iter().enumerate() {
            if !line.contains("AcquisitionState::Failed") {
                continue;
            }
            // The reason literal may sit a line or two below the variant.
            let window = lines[i..lines.len().min(i + 4)].join("\n").to_lowercase();
            // Only a CONSTRUCTION carries a `reason:`. A match arm reads
            // `Failed { .. }` and may legitimately sit next to a `Cancelled`
            // arm — which is exactly what the first version of this guard
            // flagged, in the health monitor's cleanup.
            if window.contains("cancel") && window.contains("reason:") {
                offenders.push(format!("{rel}:{}: {}", i + 1, line.trim()));
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "a cancellation is recorded as a failure — use \
         `AcquisitionState::Cancelled`, which the dashboard renders neutrally, \
         and keep the reason in the acquisition log:\n  {}",
        offenders.join("\n  ")
    );
}

/// `I18n.translatePage` does `el.textContent = t(key)` for every `[data-i18n]`
/// element. Setting `textContent` REPLACES everything inside the element — so
/// a translated element that WRAPS a control deletes that control on every page
/// load, in every language, including English.
///
/// This is not hypothetical. `<label data-i18n="settings.key_source_label">`
/// wrapped the `provider-key-source` `<select>`, so the Cloud Providers "Key
/// source" setting did not exist in the DOM for any user: `init.js` bound its
/// change handler to `null`, `settings.js` guarded its write with `if (sel)`,
/// and three translated options in 21 locales were strings nobody could ever
/// see. Nothing went red — the markup is valid, the translation is correct, and
/// the control simply is not there.
///
/// The failure is invisible by construction, which is exactly what a scan is
/// for. Text that must sit next to a control goes in a `<span data-i18n=…>`
/// beside it, never on the element that contains it.
#[test]
fn a_translated_element_never_wraps_a_control_it_would_delete() {
    let html = std::fs::read_to_string(repo_root().join("frontend/index.html"))
        .expect("cannot read frontend/index.html");

    let offenders = translated_elements_wrapping_a_control(&html);
    assert!(
        offenders.is_empty(),
        "these elements carry data-i18n AND contain a control, which \
         `translatePage`'s `textContent` write deletes on every page load:\n  {}\n\
         Move the text into a <span data-i18n=\"…\"> beside the control instead.",
        offenders.join("\n  ")
    );
}

/// Returns `tag@line -> contained control` for every element that carries
/// `data-i18n` and contains an interactive descendant.
///
/// Deliberately scans the WHOLE element body rather than a character window,
/// and reports the line so the offender is findable (see
/// `.claude/rules/arch-guards-and-tests.md` § "A source-scanning guard is only as good
/// as the spellings it knows").
fn translated_elements_wrapping_a_control(html: &str) -> Vec<String> {
    const CONTAINERS: [&str; 6] = ["label", "span", "div", "p", "button", "summary"];
    const CONTROLS: [&str; 4] = ["<input", "<select", "<textarea", "<button"];

    let mut offenders = Vec::new();
    for tag in CONTAINERS {
        let open = format!("<{tag}");
        let close = format!("</{tag}>");
        let mut from = 0usize;
        while let Some(rel) = html[from..].find(&open) {
            let start = from + rel;
            from = start + open.len();
            // The opening tag's own attributes, up to its '>'.
            let Some(gt) = html[start..].find('>') else {
                break;
            };
            let attrs = &html[start..start + gt];
            if !attrs.contains("data-i18n=") {
                continue;
            }
            // Body from after '>' to the matching close, honouring nesting.
            let body_start = start + gt + 1;
            let mut depth = 1usize;
            let mut cursor = body_start;
            let body_end = loop {
                let next_open = html[cursor..].find(&open).map(|i| cursor + i);
                let next_close = html[cursor..].find(&close).map(|i| cursor + i);
                match (next_open, next_close) {
                    (_, None) => break html.len(),
                    (Some(o), Some(c)) if o < c => {
                        depth += 1;
                        cursor = o + open.len();
                    }
                    (_, Some(c)) => {
                        depth -= 1;
                        if depth == 0 {
                            break c;
                        }
                        cursor = c + close.len();
                    }
                }
            };
            let body = &html[body_start..body_end.min(html.len())];
            let found: Vec<&str> = CONTROLS
                .iter()
                .copied()
                .filter(|c| body.contains(c))
                .collect();
            if !found.is_empty() {
                let line = html[..start].matches('\n').count() + 1;
                let key = attrs
                    .split("data-i18n=\"")
                    .nth(1)
                    .and_then(|s| s.split('"').next())
                    .unwrap_or("?");
                offenders.push(format!(
                    "frontend/index.html:{line} <{tag} data-i18n=\"{key}\"> contains {}",
                    found.join(", ")
                ));
            }
        }
    }
    offenders
}

/// The scan above finds nothing today, and a scan that finds nothing is
/// indistinguishable from one that CANNOT find anything. Plant the exact defect
/// it exists to catch and require it to fire.
#[test]
fn the_translated_wrapper_scan_catches_the_defect_it_is_for() {
    let planted = r#"
        <div class="row">
          <label class="text-sm" data-i18n="settings.key_source_label">Key source:
            <select id="provider-key-source"><option value="auto">Auto</option></select>
          </label>
        </div>
    "#;
    let hits = translated_elements_wrapping_a_control(planted);
    assert_eq!(
        hits.len(),
        1,
        "the scan missed a planted <label data-i18n> wrapping a <select>: {hits:?}"
    );
    assert!(
        hits[0].contains("<select"),
        "wrong control reported: {hits:?}"
    );

    // And the corrected shape must NOT trip it, or the guard is unusable.
    let fixed = r#"
        <label class="text-sm">
          <span data-i18n="settings.key_source_label">Key source:</span>
          <select id="provider-key-source"><option value="auto">Auto</option></select>
        </label>
    "#;
    assert!(
        translated_elements_wrapping_a_control(fixed).is_empty(),
        "the guard fires on the correct markup"
    );
}

/// **A streamed failure the daemon NAMED must reach the user, and must not be
/// retried.**
///
/// The daemon already sends `{"error": {message, type}}` as an ordinary SSE
/// frame — the same shape the non-streaming path parses — but `onChunk` read
/// only `chunk.choices` and `chunk.usage`, so the frame matched no branch and
/// was dropped. The user was then shown "the model might still be loading"
/// for a request the daemon had explicitly refused, closed and refunded
/// (report #002). Gotcha #300 is the same defect one layer down, and its own
/// lesson was that the fix "landed where the report came from and nowhere
/// else": the backend learned to send a proper error frame, and the dashboard
/// was never taught to read it.
///
/// Two terms are load-bearing and pinned here:
///   * `onChunk` must look at `chunk.error` at all;
///   * the silent retry must be gated on NOT having one — the commonest such
///     refusal is "not enough memory right now", where re-sending is the last
///     thing the node needs.
#[test]
fn a_streamed_failure_is_shown_to_the_user_and_never_silently_retried() {
    let src = std::fs::read_to_string(repo_root().join("frontend/js/components/chat.js"))
        .expect("cannot read chat.js");

    assert!(
        src.contains("chunk.error"),
        "chat.js's stream handler never inspects `chunk.error`, so a terminal \
         failure frame from the daemon is dropped and reported to the user as \
         \"the model might still be loading\" (report #002)."
    );

    let retry_gate = src
        .lines()
        .find(|l| {
            l.contains("!fullContent") && l.contains("!reasoningContent") && l.contains("if ")
        })
        .unwrap_or_else(|| {
            panic!("could not find chat.js's silent-retry condition — if it moved, move this guard")
        });
    assert!(
        retry_gate.contains("!streamError"),
        "chat.js retries a request silently without excluding one the daemon \
         already refused:\n  {}\n\
         A terminal error frame is a final answer; re-sending it doubles the \
         load on a node that has just said it has none to spare.",
        retry_gate.trim()
    );
}

/// **An element that starts with the `hidden` CLASS can only be revealed by
/// removing that class.** `.hidden` is `display: none !important`, and no
/// inline `style.display` can beat an `!important` declaration, whatever value
/// it is set to.
///
/// This was FIVE dead surfaces at once, found from one report (#037): both pool
/// entry buttons — the only way into the My Devices feature for a node not yet
/// in a pool — plus the Claude subscription card in Settings and the chat image
/// preview, none of which could ever appear. The JS ran, threw nothing, and
/// logged nothing; only the computed style showed it.
///
/// It is a MIGRATION hazard, not a coding mistake: the handlers were written
/// against markup that used an inline `display`, and the elements were later
/// moved to the `hidden` utility class without the JS being brought along —
/// `pool-create-form` on 2026-04-07, `pool-join-form` on 2026-05-20, each
/// breaking its button on a different day. Gotcha #469 is the mirror image, and
/// its own note says this had "been hit and patched locally twice without
/// anyone naming the general rule". This is the rule, named.
#[test]
fn an_element_hidden_by_class_is_never_revealed_by_an_inline_display() {
    let html = std::fs::read_to_string(repo_root().join("frontend/index.html"))
        .expect("cannot read frontend/index.html");
    let js = read_frontend_js();

    let offenders = hidden_class_elements_driven_by_inline_display(&html, &js);
    assert!(
        offenders.is_empty(),
        "these elements carry the `hidden` class in the markup but are shown or \
         hidden with `style.display`, which `.hidden`'s `!important` always \
         beats — so they can never appear:\n  {}\n\
         Use `classList.add('hidden')` / `classList.remove('hidden')` instead, \
         as the other show/hide sites in this frontend do.",
        offenders.join("\n  ")
    );
}

/// **The dashboard carries no inline event handler** — its CSP
/// (`script-src 'self'`, `api/middleware.rs`) blocks every one, so a button
/// wired `onclick="…"` does nothing and logs a violation on each load (field
/// report 2026-12-18: the linked-device banner's Manage button). Bind in the
/// JS (`init.js`'s `on(id, 'click', …)`), in the page or in HTML a script
/// builds.
#[test]
fn the_dashboard_has_no_inline_event_handler_its_csp_would_block() {
    fn inline_handlers(source: &str) -> Vec<String> {
        let bytes = source.as_bytes();
        let mut found = Vec::new();
        for (at, _) in source.match_indices(" on") {
            let name_start = at + 3;
            let name_len = bytes[name_start..]
                .iter()
                .take_while(|b| b.is_ascii_lowercase())
                .count();
            let rest = &source[name_start + name_len..];
            if name_len >= 3 && (rest.starts_with("=\"") || rest.starts_with("='")) {
                found.push(source[at + 1..name_start + name_len].to_string());
            }
        }
        found
    }
    let mut offenders = Vec::new();
    let page = std::fs::read_to_string(repo_root().join("frontend/index.html")).unwrap();
    for handler in inline_handlers(&without_html_comments(&page)) {
        offenders.push(format!("frontend/index.html: {handler}"));
    }
    for (path, source) in read_frontend_js() {
        for handler in inline_handlers(&source) {
            offenders.push(format!("{path}: {handler}"));
        }
    }
    assert!(
        offenders.is_empty(),
        "inline event handlers the dashboard's CSP blocks — bind them in the JS:\n  {}",
        offenders.join("\n  ")
    );
}

/// Every `frontend/js/**/*.js` as `(path, source)`.
fn read_frontend_js() -> Vec<(String, String)> {
    fn walk(dir: &std::path::Path, out: &mut Vec<(String, String)>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() {
                walk(&p, out);
            } else if p.extension().is_some_and(|x| x == "js") {
                if let Ok(s) = std::fs::read_to_string(&p) {
                    out.push((p.display().to_string(), s));
                }
            }
        }
    }
    let mut out = Vec::new();
    walk(&repo_root().join("frontend/js"), &mut out);
    out
}

/// Returns one entry per element that carries the bare `hidden` class in the
/// markup AND is reached by a `style.display` write in the frontend JS.
///
/// Two shapes are recognised, both taken from the real defects rather than
/// imagined: the direct chain `getElementById('x').style.display = …`, and the
/// far commoner `var el = document.getElementById('x'); … el.style.display = …`.
///
/// The second needs a proximity window, because a generic variable name (`card`,
/// `area`, `detail` — all three appeared) is reused across functions and
/// matching it file-wide would report unrelated code. 40 lines is sized from the
/// real cases, whose widest gap was 7 (`chat.js` 28 → 35).
fn hidden_class_elements_driven_by_inline_display(
    html: &str,
    js: &[(String, String)],
) -> Vec<String> {
    // ids whose markup class list contains `hidden` as a whole token
    let mut hidden_ids: Vec<String> = Vec::new();
    for tag in html.split('<') {
        let Some(gt) = tag.find('>') else { continue };
        let attrs = &tag[..gt];
        let Some(class) = attr_value(attrs, "class") else {
            continue;
        };
        if !class.split_whitespace().any(|c| c == "hidden") {
            continue;
        }
        if let Some(id) = attr_value(attrs, "id") {
            hidden_ids.push(id.to_string());
        }
    }

    let mut offenders = Vec::new();
    for id in &hidden_ids {
        let needle = format!("getElementById('{id}')");
        for (path, src) in js {
            let lines: Vec<&str> = src.lines().collect();
            for (i, line) in lines.iter().enumerate() {
                if !line.contains(&needle) {
                    continue;
                }
                // (a) direct chain on this very line
                if line.contains(".style.display") {
                    offenders.push(format!("{path}:{} #{id} (direct)", i + 1));
                    continue;
                }
                // (b) captured into a variable, then written to nearby
                let Some(var) = line
                    .split('=')
                    .next()
                    .and_then(|lhs| lhs.split_whitespace().last())
                else {
                    continue;
                };
                if var.is_empty() {
                    continue;
                }
                let probe = format!("{var}.style.display");
                let end = (i + 40).min(lines.len());
                if let Some(off) = lines[i..end].iter().position(|l| l.contains(&probe)) {
                    offenders.push(format!("{path}:{} #{id} (via `{var}`)", i + off + 1));
                }
            }
        }
    }
    offenders.sort();
    offenders.dedup();
    offenders
}

/// Value of `name="…"` in an opening tag's attribute text.
fn attr_value<'a>(attrs: &'a str, name: &str) -> Option<&'a str> {
    let pat = format!("{name}=\"");
    let at = attrs.find(&pat)? + pat.len();
    let rest = &attrs[at..];
    Some(&rest[..rest.find('"')?])
}

/// The scan above finds nothing today, and a scan that finds nothing is
/// indistinguishable from one that CANNOT find anything (gotcha #413). Plant
/// both real shapes and require each to fire — and require the corrected shape
/// not to.
#[test]
fn the_hidden_class_scan_catches_both_shapes_of_the_defect() {
    let html = r#"
        <div id="pool-create-form" class="mt-2 hidden mx-auto"></div>
        <div id="image-preview-area" class="hidden bg-surface"></div>
        <div id="pool-active" style="display:none"></div>
    "#;

    let direct = vec![(
        "pool.js".to_string(),
        "document.getElementById('pool-create-form').style.display = '';".to_string(),
    )];
    let hits = hidden_class_elements_driven_by_inline_display(html, &direct);
    assert_eq!(hits.len(), 1, "missed the direct-chain shape: {hits:?}");
    assert!(hits[0].contains("pool-create-form"), "{hits:?}");

    let via_var = vec![(
        "chat.js".to_string(),
        "var area = document.getElementById('image-preview-area');\n\
         if (!area) return;\n\
         area.innerHTML = '';\n\
         area.style.display = 'flex';"
            .to_string(),
    )];
    let hits = hidden_class_elements_driven_by_inline_display(html, &via_var);
    assert_eq!(hits.len(), 1, "missed the via-variable shape: {hits:?}");
    assert!(hits[0].contains("image-preview-area"), "{hits:?}");

    // An element that does NOT carry the class is not this defect — `pool-active`
    // uses an inline display deliberately, and reporting it would make the guard
    // unusable.
    let inline_ok = vec![(
        "pool.js".to_string(),
        "var active = document.getElementById('pool-active');\n\
         active.style.display = 'none';"
            .to_string(),
    )];
    assert!(
        hidden_class_elements_driven_by_inline_display(html, &inline_ok).is_empty(),
        "the guard fires on an element that legitimately uses an inline display"
    );

    // And the corrected shape must not trip it.
    let fixed = vec![(
        "pool.js".to_string(),
        "document.getElementById('pool-create-form').classList.remove('hidden');".to_string(),
    )];
    assert!(
        hidden_class_elements_driven_by_inline_display(html, &fixed).is_empty(),
        "the guard fires on the corrected markup"
    );
}

/// A reasoning model's scratchpad is removed by `StreamingToolText::push`, and
/// whether a reply has one has nothing to do with whether the caller passed
/// `tools`. All four streaming surfaces nevertheless wrapped that call in
/// `if tools_requested { … } else { send the raw token }`, so an ordinary chat
/// message — no tools, which is nearly all real traffic — never reached the
/// filter and streamed the model's whole `<think>` block to the user as the
/// answer. Reproduced on v0.3.179 against qwen3-1.7b (report #032).
///
/// The type-level half of the fix is that `StreamingToolText` has no `Default`,
/// so a caller must state which kind of reply it is reading — the compiler
/// enforces that. This is the other half: the mode belongs in the CONSTRUCTOR,
/// never as a condition around `push`.
#[test]
fn the_scratchpad_filter_is_never_gated_on_whether_tools_were_requested() {
    let mut offenders = Vec::new();
    for rel in [
        "src/api/openai/streaming.rs",
        "src/api/anthropic/handlers.rs",
    ] {
        let src = std::fs::read_to_string(repo_root().join(rel))
            .unwrap_or_else(|e| panic!("cannot read {rel}: {e}"));
        for (line, body) in blocks_guarded_by(&src, "tools_requested") {
            if body.contains("buffered.push(") || body.contains(".push(&event.text)") {
                offenders.push(format!("{rel}:{line}"));
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "a streamed token reaches `StreamingToolText::push` only when tools were \
         requested, at:\n  {}\n\
         The buffer also strips a reasoning model's `<think>` preamble, so gating \
         it this way leaks the whole scratchpad on an ordinary chat message \
         (report #032). Pass the mode to `StreamingToolText::new` instead.",
        offenders.join("\n  ")
    );
}

/// Bodies of every `if <cond> {` block in `src`, as `(1-indexed line, body)`.
///
/// Brace-matched over the whole block, not a character window — a guard pinned
/// to a fixed lookahead goes blind the moment the block grows (see
/// `.claude/rules/arch-guards-and-tests.md` § "A source-scanning guard is only as good as
/// the spellings it knows").
fn blocks_guarded_by(src: &str, cond: &str) -> Vec<(usize, String)> {
    let needle = format!("if {cond}");
    let bytes: Vec<char> = src.chars().collect();
    let mut out = Vec::new();
    let mut from = 0usize;
    while let Some(rel) = src[from..].find(&needle) {
        let at = from + rel;
        from = at + needle.len();
        // Char index of the match, and the `{` that opens its block.
        let start_chars = src[..at].chars().count();
        let Some(open_rel) = bytes[start_chars..].iter().position(|c| *c == '{') else {
            continue;
        };
        // A `{` further away than the condition itself is a different construct.
        if open_rel > 120 {
            continue;
        }
        let open = start_chars + open_rel;
        let mut depth = 0usize;
        let mut end = open;
        for (i, c) in bytes.iter().enumerate().skip(open) {
            match c {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        end = i;
                        break;
                    }
                }
                _ => {}
            }
        }
        let line = src[..at].matches('\n').count() + 1;
        out.push((line, bytes[open..=end].iter().collect::<String>()));
    }
    out
}

/// The scan finds nothing today, so pin its reach by planting the exact defect —
/// and require the corrected shape not to trip it.
#[test]
fn the_tools_gate_scan_catches_the_defect_it_is_for() {
    let planted = r#"
        fn stream() {
            let mut buffered = StreamingToolText::default();
            if tools_requested {
                if let Some(safe) = buffered.push(&event.text) { send(safe); }
                continue;
            }
            send(event.text);
        }
    "#;
    let hits = blocks_guarded_by(planted, "tools_requested");
    assert_eq!(hits.len(), 1, "the scan did not find the planted block");
    assert!(
        hits[0].1.contains("buffered.push("),
        "the scan took the wrong block body: {:?}",
        hits[0].1
    );

    let fixed = r#"
        fn stream() {
            let mut buffered = StreamingToolText::new(tools_requested);
            if let Some(safe) = buffered.push(&event.text) { send(safe); }
        }
    "#;
    assert!(
        blocks_guarded_by(fixed, "tools_requested")
            .iter()
            .all(|(_, body)| !body.contains("buffered.push(")),
        "the guard fires on the corrected shape"
    );
}

/// A Windows GPU node updates itself by swapping the bare `.exe`, which leaves
/// the CUDA redist DLLs beside it at whatever version the user's original zip
/// install shipped (gotcha #162). That is safe for as long as the toolkit stays
/// within CUDA 12: `cudart64_12.dll` serves every 12.x. It is silently fatal
/// across a major bump — the new binary would `LoadLibraryW("cudart64_13.dll")`
/// against a folder holding only `cudart64_12.dll`, and every auto-updated
/// Windows GPU node would die at CUDA init with no fallback.
///
/// This never mattered before 2026-09-14, because `apply_update_with_version`
/// refused to install anything on Windows at all — the hazard had two locks on
/// it and one was load-bearing by accident. Now that Windows installs updates
/// like everywhere else, the pin is the only lock left, so it gets a guard
/// rather than a paragraph in a gotchas file.
///
/// If you are here because this test went red: bumping the Windows CUDA toolkit
/// means teaching `update.rs` to fetch the `-gpu` **zip** (which carries the
/// DLLs) instead of the bare exe, or gating the release so those users are sent
/// a fresh installer. `docs/FUTURE_WORK_ARCHIVE.md` § "Windows-GPU auto-update carries
/// stale CUDA redist DLLs" has the detail.
#[test]
fn the_windows_gpu_update_swaps_one_file_and_the_cuda_pin_still_allows_that() {
    let path = repo_root().join(".github/actions/gpu-build-env/action.yml");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));

    // The `default:` on the line after the `cuda-windows-version:` block.
    let block = text
        .split_once("cuda-windows-version:")
        .unwrap_or_else(|| panic!("{} no longer declares cuda-windows-version", path.display()))
        .1;
    let default_line = block
        .lines()
        .find(|l| l.trim_start().starts_with("default:"))
        .unwrap_or_else(|| panic!("cuda-windows-version has no default in {}", path.display()));
    let pinned = default_line
        .trim()
        .trim_start_matches("default:")
        .trim()
        .trim_matches('\'')
        .trim_matches('"')
        .to_string();

    assert!(
        pinned.starts_with("12."),
        "the Windows CUDA toolkit is pinned to {pinned}, but the Windows updater still installs \
         the bare .exe and never refreshes the CUDA redist DLLs beside it. Crossing a CUDA major \
         strands every auto-updated Windows GPU node at CUDA init. Ship the -gpu zip from \
         update.rs, or gate the release, before changing this pin."
    );

    // The other half of the claim: that the updater really does swap a single
    // file. A guard that derives the state it checks from one side only would
    // keep passing if the swap grew to carry the DLLs and the pin then moved.
    let update =
        std::fs::read_to_string(repo_root().join("src/update.rs")).expect("read update.rs");
    assert!(
        update.contains("swap_by_moving_aside"),
        "src/update.rs no longer installs by swapping a single binary — if the -gpu path now \
         unpacks the zip, this guard and the CUDA pin comment above it are both stale"
    );
}

/// Every outline the Network map draws is named by a two-letter code, has a
/// shape, and every code it can name has a marker — in every border view the
/// outlines carry.
///
/// The map read world-atlas's outlines through a numeric-id table typed by hand
/// in `network-map.js`, which lacked nine — Slovenia, Serbia, Armenia,
/// Azerbaijan, North Macedonia, Montenegro, Kosovo, Eswatini, Puerto Rico — so
/// computers there never lit the map (2026-11-13). `frontend/data/countries.json`
/// (built by `examples/build_map_data.sh` from Natural Earth, already projected)
/// carries each outline's code itself, in two views: `default` (de facto
/// borders) and `IN` (India's official boundaries, for a viewer in India); each
/// code's label point is in its `points` object, where the dot and the route arcs
/// start, never at an outline's middle (Russia's and Fiji's middles were 0°). An
/// outline with NO shape (Vatican City, too small for the quantization) once made
/// the drawing throw and every outline after it — Australia, Japan, Iceland and
/// 30 more — went undrawn; the build drops it, and the country is a dot.
///
/// A code names ONE outline — the dashboard lights `region-<code>` by id, which
/// finds the first of two — and a place an address lookup names on its own is
/// an outline of its own: French Guiana sat inside France's, so two computers in
/// France lit South America too (user report, 2026-12-02).
#[test]
fn every_country_the_map_draws_has_a_code_and_a_marker() {
    let p = repo_root().join("frontend/data/countries.json");
    let topo: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&p).expect("read the map data"))
            .expect("countries.json is JSON");
    let objects = topo["objects"].as_object().expect("a TopoJSON topology");
    for drawn in ["frame", "grid", "equator"] {
        assert!(
            objects.contains_key(drawn),
            "no `{drawn}` object in countries.json"
        );
    }
    let mut at = BTreeSet::new();
    for g in objects["points"]["geometries"]
        .as_array()
        .expect("a `points` object of label points")
    {
        assert_eq!(g["type"], "Point", "a label point that is not a point: {g}");
        at.insert(
            g["properties"]["c"]
                .as_str()
                .expect("a label point names its country")
                .to_string(),
        );
    }
    let mut india = std::collections::BTreeMap::new();
    for view in ["default", "IN"] {
        let geometries = objects
            .get(view)
            .and_then(|o| o["geometries"].as_array())
            .unwrap_or_else(|| panic!("no `{view}` border view in countries.json"));
        assert!(
            geometries.len() > 150,
            "the `{view}` view has only {} outlines — the build changed and this checks nothing",
            geometries.len()
        );
        let mut codes = BTreeSet::new();
        for g in geometries {
            assert!(
                matches!(g["type"].as_str(), Some("Polygon" | "MultiPolygon")),
                "an outline in `{view}` has no shape ({g}) — topojson-client hands it back as \
                 `geometry: null`; drop it in the build and draw the country from its point"
            );
            match &g["properties"]["c"] {
                serde_json::Value::Null => {}
                serde_json::Value::String(c)
                    if c.len() == 2 && c.bytes().all(|b| b.is_ascii_uppercase()) =>
                {
                    if c == "IN" {
                        india.insert(view, g["arcs"].clone());
                    }
                    assert!(
                        codes.insert(c.clone()),
                        "two outlines in `{view}` carry {c}; the map lights only the first"
                    );
                }
                other => {
                    panic!("an outline in `{view}` has code {other} — two capital letters or null")
                }
            }
        }
        let no_marker: Vec<&String> = codes.iter().filter(|c| !at.contains(*c)).collect();
        assert!(
            no_marker.is_empty(),
            "in the `{view}` view these countries have an outline but no label point, so \
             their dot and route arcs have nowhere to go: {no_marker:?}"
        );
        for once_missing in [
            "SI", "RS", "AM", "AZ", "MK", "ME", "SZ", "PR", "IN", "PK", "CN", "AU", "JP", "IS",
            "NZ",
        ] {
            assert!(
                codes.contains(once_missing),
                "the `{view}` view has no outline for {once_missing}"
            );
        }
        assert!(
            codes.contains("GF"),
            "the `{view}` view draws French Guiana inside another country's outline"
        );
    }
    assert_ne!(
        india.get("default"),
        india.get("IN"),
        "India's outline is the same in both views — the India edition was not built in"
    );
    // A computer in a country too small for the outlines is still drawn.
    for small in ["SG", "HK", "MT", "BH", "XK", "VA"] {
        assert!(at.contains(small), "no marker for {small}");
    }
}

/// Every `vh` length in the stylesheets is paired with a `dvh` one.
///
/// `100vh` on iOS Safari means the viewport with the browser chrome COLLAPSED,
/// which is taller than what is on screen. Sizing the app shell from it made
/// the whole page scroll as one block on iPad — sidebar, chat header and
/// message list drifting together, with the input reachable only by scrolling
/// past everything above it (report #034, 2026-09-14). `dvh` tracks the
/// viewport actually visible.
///
/// The pattern is a `vh` declaration immediately followed by its `dvh` sibling:
/// a browser that does not know `dvh` drops the second and keeps today's
/// behaviour, and one that does takes the second. Which means a NEW `vh` added
/// on its own is invisible — it works everywhere the author can test and is
/// wrong on the one engine they cannot. That is what this catches.
///
/// If you are here because this went red: add `<same-property>: <n>dvh;`
/// directly after the `vh` line, or on the same line for a compact rule.
#[test]
fn every_viewport_height_in_css_has_a_dynamic_fallback_beside_it() {
    // Block comments hold prose about `100vh` and must not be scanned.
    fn strip_comments(src: &str) -> String {
        let mut out = String::with_capacity(src.len());
        let b = src.as_bytes();
        let mut i = 0;
        while i < b.len() {
            if b[i] == b'/' && i + 1 < b.len() && b[i + 1] == b'*' {
                // Keep newlines so line numbers survive.
                let mut j = i + 2;
                while j + 1 < b.len() && !(b[j] == b'*' && b[j + 1] == b'/') {
                    if b[j] == b'\n' {
                        out.push('\n');
                    }
                    j += 1;
                }
                i = (j + 2).min(b.len());
            } else {
                out.push(b[i] as char);
                i += 1;
            }
        }
        out
    }

    // A `vh` length, but never `dvh`/`svh`/`lvh` (the `\D` guard) and never
    // `vw`.
    fn has_bare_vh(line: &str) -> bool {
        let bytes = line.as_bytes();
        let mut idx = 0;
        while let Some(found) = line[idx..].find("vh") {
            let at = idx + found;
            let prev = if at == 0 { b' ' } else { bytes[at - 1] };
            let after_ok = bytes.get(at + 2).is_none_or(|c| !c.is_ascii_alphanumeric());
            // A digit before `vh` is a length; a letter (d/s/l) is another unit.
            if prev.is_ascii_digit() && after_ok {
                return true;
            }
            idx = at + 2;
        }
        false
    }

    let dir = repo_root().join("frontend/css");
    let mut offenders = Vec::new();
    let mut paired = 0usize;

    for entry in std::fs::read_dir(&dir).expect("read frontend/css") {
        let path = entry.expect("dir entry").path();
        if path.extension().is_none_or(|e| e != "css") {
            continue;
        }
        let raw = std::fs::read_to_string(&path).expect("read css");
        let text = strip_comments(&raw);
        let lines: Vec<&str> = text.lines().collect();
        for (i, line) in lines.iter().enumerate() {
            if !has_bare_vh(line) {
                continue;
            }
            let next = lines.get(i + 1).copied().unwrap_or("");
            if line.contains("dvh") || next.contains("dvh") {
                paired += 1;
                continue;
            }
            offenders.push(format!(
                "{}:{}: {}",
                path.file_name().unwrap().to_string_lossy(),
                i + 1,
                line.trim()
            ));
        }
    }

    assert!(
        offenders.is_empty(),
        "a `vh` length with no `dvh` beside it sizes the layout from iOS \
         Safari's chrome-collapsed viewport, which is taller than the screen \
         (report #034). Add the `dvh` sibling directly after each:\n  {}",
        offenders.join("\n  ")
    );

    // The scanner must be able to SEE the pairs, or it passes by finding
    // nothing — the failure mode of every guard in this file (gotcha #413).
    assert!(
        paired >= 6,
        "expected to find the shell and modal `vh`/`dvh` pairs; found {paired}. \
         Either they were removed or this scanner stopped matching them."
    );
}

/// The UI calls a piece of a model a "part" and a machine a "computer",
/// in English, everywhere.
///
/// It used to call it three things at once — "shard", "part" and "piece" — and
/// not by area: `dashboard.info_shards` read "Parts" while the tip beside it
/// read "All shards available", and one activity feed contained both spellings
/// two lines apart. Every locale had inherited the same split, several with a
/// third word of their own. That is the kind of thing a reader does not report
/// as a bug; they just quietly conclude the thing is for someone else.
///
/// The rename is only worth anything if it stays done, and a new string using
/// the old word is invisible — it reads fine on its own, and nothing compares
/// it with its neighbours. Hence this.
///
/// Scope is deliberately the ENGLISH source only. The translations were brought
/// in line in the same change, but a locale is prose in another language and
/// pinning its vocabulary from here would be guessing.
///
/// If you are here because this went red: say "part". `{shard}` and `{shards}`
/// as PLACEHOLDER names are fine and are ignored — they are wire field names,
/// not words anybody reads.
#[test]
fn the_english_ui_uses_one_word_for_a_model_part_and_one_for_a_machine() {
    let path = repo_root().join("frontend/i18n/en.json");
    let raw = std::fs::read_to_string(&path).expect("read en.json");
    let map: serde_json::Map<String, serde_json::Value> =
        serde_json::from_str(&raw).expect("en.json is an object");

    // "pieces of work" and "pieces of other people's requests" are units of
    // WORK, not parts of a model — a different thing that keeps its own word.
    const NOT_ABOUT_MODELS: &[&str] = &["perf.served_detail", "dashboard.stat_forwards_tip"];

    // The machine a model runs on is a "computer", not a peer or a node.
    //
    // The pool feature is the ONE exception and keeps "device": machines you
    // own and manage in a pool are a different thing from anyone's machine on
    // the swarm, and "My Devices" is a nav destination with its own name. So
    // this forbids peer/node and deliberately says nothing about "device".
    const MACHINE_WORDS: &[&str] = &["peer", "peers", "node", "nodes"];

    let word = regex_lite_word;
    let mut offenders = Vec::new();
    let mut machines = Vec::new();
    for (key, value) in &map {
        let Some(text) = value.as_str() else { continue };
        if NOT_ABOUT_MODELS.contains(&key.as_str()) {
            continue;
        }
        // Placeholder names are wire identifiers, not prose.
        let prose = strip_placeholders(text);
        for banned in ["shard", "shards", "piece", "pieces"] {
            if word(&prose, banned) {
                offenders.push(format!("{key}: …{}…", prose.trim()));
                break;
            }
        }
        for banned in MACHINE_WORDS {
            if word(&prose, banned) {
                machines.push(format!("{key}: …{}…", prose.trim()));
                break;
            }
        }
    }

    assert!(
        offenders.is_empty(),
        "the English UI must call a piece of a model a \"part\" — these say \
         something else:\n  {}",
        offenders.join("\n  ")
    );
    assert!(
        machines.is_empty(),
        "the English UI must call a machine a \"computer\" — \"peer\" and \"node\" \
         are the words this replaced. (The pool feature keeps \"device\" and is \
         not checked here.)\n  {}",
        machines.join("\n  ")
    );

    // The scan must be able to SEE the word it forbids, or it passes by being
    // blind (gotcha #413).
    assert!(
        regex_lite_word("a shard of the model", "shard"),
        "the word scanner stopped matching; it would pass on anything"
    );
    assert!(
        !regex_lite_word("shard_progress_label", "shard"),
        "must not match inside an identifier"
    );
}

/// The Models tab is called "Models" in every language, not "the swarm".
///
/// Its key is `nav.swarm` — the tab's old name — and twenty of the twenty-one
/// locales had translated the KEY ("Der Schwarm", "L'essaim", "群组") rather
/// than the English text, so everyone outside English was told to look for a
/// tab called "the swarm" that English users knew as "Models", and instructions
/// naming the tab pointed at the wrong word (2026-09-24). The page title
/// (`swarm.title`) followed it. Both must read exactly what the locale already
/// calls models on the Dashboard (`dashboard.models_title`).
#[test]
fn the_models_tab_is_called_models_in_every_language() {
    let dir = repo_root().join("frontend/i18n");
    let mut wrong = Vec::new();
    let mut seen = 0;
    for entry in std::fs::read_dir(&dir).expect("read i18n dir") {
        let path = entry.expect("dir entry").path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        seen += 1;
        let map: serde_json::Map<String, serde_json::Value> =
            serde_json::from_str(&std::fs::read_to_string(&path).expect("read locale"))
                .expect("locale is an object");
        let get = |k: &str| {
            map.get(k)
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string()
        };
        let models = get("dashboard.models_title");
        for key in ["nav.swarm", "swarm.title"] {
            if get(key) != models {
                wrong.push(format!(
                    "{}: {key} = {:?}, but models are {:?}",
                    path.file_name().unwrap().to_string_lossy(),
                    get(key),
                    models
                ));
            }
        }
    }
    assert_eq!(seen, 21, "expected 21 locales in {}", dir.display());
    assert!(
        wrong.is_empty(),
        "the Models tab has another name:\n{}",
        wrong.join("\n")
    );
}

/// Whole-word match without pulling in a regex engine: the surrounding bytes
/// must not be alphanumeric, so `shard` does not match inside `shard_label`.
fn regex_lite_word(haystack: &str, needle: &str) -> bool {
    let lower = haystack.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let mut from = 0;
    while let Some(at) = lower[from..].find(needle).map(|i| i + from) {
        let before_ok = at == 0 || !bytes[at - 1].is_ascii_alphanumeric() && bytes[at - 1] != b'_';
        let end = at + needle.len();
        let after_ok =
            end >= bytes.len() || (!bytes[end].is_ascii_alphanumeric() && bytes[end] != b'_');
        if before_ok && after_ok {
            return true;
        }
        from = at + 1;
    }
    false
}

/// A router learns the model's geometry BEFORE it prices anyone's memory.
///
/// `max_hostable_layers` charges a peer for the prompt's KV cache from
/// `head_count_kv` / `head_dim`, which live in `gguf_header.bin`, and
/// `gguf_meta_for` reads only the LOCAL one. A coordinator planning a model it
/// holds no part of therefore charged nothing for KV — the bound went
/// weights-only, and on the `WarmAmountUnknown` branch vanished outright. A
/// warm 6 GB card was handed 24 layers of an 8,111-token prompt and died in
/// attention 22 s in with no standby (gotcha #447; field report 2026-09-21).
///
/// The ordering is the whole fix, and it is invisible at the call site: both
/// lines are one statement each and swapping them compiles, runs, and quietly
/// restores the defect for the first request on every model.
///
/// **Only this path needs it.** The admin `pipeline_plan` preview passes
/// `prompt_tokens: None`, so its KV term is `(0, 0)` whatever the geometry —
/// and it fires once per visible model card on every shard-total change, so
/// warming there would put a HuggingFace fetch on a dashboard refresh.
#[test]
fn a_route_learns_the_model_geometry_before_it_prices_peer_memory() {
    let path = "src/inference/router/distributed_exec.rs";
    let src = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let body = fn_body(&src, "async fn assemble_awaiting_dht(")
        .unwrap_or_else(|| panic!("{path}: assemble_awaiting_dht not found"));
    assert!(
        warms_geometry_before_planning(body),
        "{path}: `assemble_awaiting_dht` prices a plan without first calling \
         `ensure_model_geometry`. Without it a coordinator that holds no part \
         of the model charges peers nothing for the prompt's KV cache — see \
         gotcha #447."
    );
}

/// Both orderings compile, so the scan has to distinguish them. A guard that
/// only checked both names were present would pass on the broken order, which
/// is the shape `arch-guards-and-tests.md` exists to stop.
///
/// ⚠ **Comments are stripped first.** The first version of this compared raw
/// offsets and failed on correct code: the explanation above the call names
/// `assemble_pipeline_for` in prose, several lines BEFORE the call it is
/// explaining, so the planner appeared to come first. A scan that reads
/// comments is reading the wrong document — and this one failed in the safe
/// direction only by luck.
fn warms_geometry_before_planning(body: &str) -> bool {
    let code: String = body
        .lines()
        .map(|l| match l.find("//") {
            Some(at) => &l[..at],
            None => l,
        })
        .collect::<Vec<_>>()
        .join("\n");
    match (
        code.find("ensure_model_geometry"),
        code.find("assemble_pipeline_for"),
    ) {
        (Some(warm), Some(plan)) => warm < plan,
        _ => false,
    }
}

#[test]
fn the_geometry_ordering_guard_catches_the_swapped_order() {
    let right = "scheduler.ensure_model_geometry(m).await;\nlet p = s.assemble_pipeline_for(m);";
    let swapped = "let p = s.assemble_pipeline_for(m);\nscheduler.ensure_model_geometry(m).await;";
    let missing = "let p = s.assemble_pipeline_for(m);";
    assert!(warms_geometry_before_planning(right));
    assert!(
        !warms_geometry_before_planning(swapped),
        "a warm AFTER the plan is the defect, not the fix — it compiles and \
         runs and leaves the first request on every model unbounded"
    );
    assert!(!warms_geometry_before_planning(missing));
    // The real shape that broke the first version of this scan: the planner is
    // named in the comment ABOVE the warm, so raw offsets read it as first.
    let commented = "// `assemble_pipeline_for` is synchronous, so we warm here\n\
                     scheduler.ensure_model_geometry(m).await;\n\
                     let p = s.assemble_pipeline_for(m);";
    assert!(
        warms_geometry_before_planning(commented),
        "a mention in a comment is not a call — this scan must read code"
    );
}

/// Does this listing body report both halves of the holder question, close
/// enough together that a reader meets them as a pair?
///
/// A proximity window rather than two file-level `contains`: the file mentions
/// plenty of things, and "both words appear somewhere" would stay green if the
/// second moved to an unrelated handler. Sized from the real emission, where
/// the two sit a comment apart.
fn reports_partial_and_complete_together(body: &str) -> bool {
    let Some(at) = body.find("\"peers_hosting\"") else {
        return false;
    };
    let window_end = (at + 1200).min(body.len());
    body[at..window_end].contains("\"peers_complete\"")
}

/// "Has a part of it" and "could serve it alone" are two counts, and the
/// listing must never report one without the other.
///
/// `peers_hosting` counts a peer that holds ANY part. That is the right answer
/// for "who contributes" — a split pipeline runs on partial holders — and the
/// wrong one for the question a reader actually asks it. A plan reported four
/// holders beside `total_standbys=0` and both were true: `find_standbys` needs
/// a candidate covering the WHOLE segment, and two of those four held 7/9 and
/// 4/9 (field report, 2026-09-21).
///
/// Measured on the live node that day: **13 of 15 models** had more any-part
/// holders than complete ones, and `thudm-glm-4-9b-0414-q4-k-m` read five
/// holders against exactly **one** complete copy. A reader given only the first
/// number cannot tell a well-replicated model from a single point of failure.
///
/// Fourth time a count has been read as an answer it cannot give — gotcha #451
/// (as coverage), #464 (as capacity), #465 (as per-segment availability). The
/// rule those left behind is *print the answer, not the count*.
#[test]
fn a_model_listing_reports_who_has_a_part_and_who_has_all_of_it() {
    let path = "src/api/admin_models/listing.rs";
    let src = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let body = fn_body(&src, "pub async fn list_models(")
        .unwrap_or_else(|| panic!("{path}: list_models not found"));
    assert!(
        reports_partial_and_complete_together(body),
        "{path}: the listing reports `peers_hosting` without `peers_complete` \
         beside it. The first counts peers holding ANY part; only the second \
         says whether anyone could serve this model alone or stand in for it. \
         Reporting the first on its own is what let a plan log four holders \
         next to no standby at all — see ModelPeerCounts, and gotcha #451's \
         family."
    );
    // Built together as well as reported together. `for_model` takes all three
    // maps so the counts cannot come from different walks of the registry and
    // disagree about the same peer — the failure the struct exists to make
    // unrepresentable.
    assert!(
        statements(&src)
            .iter()
            .any(|(_, s)| s.contains("complete: complete.get(key)")),
        "{path}: `ModelPeerCounts::complete` is no longer looked up under the \
         same key as `servable`."
    );
}

/// The scan above finds nothing on a body that omits the second count — a
/// guard that cannot fail is the thing `arch-guards-and-tests.md` was written
/// about, and four of five guards here once had exactly that shape (#413).
#[test]
fn the_holder_pair_guard_catches_a_listing_that_reports_only_one_count() {
    let paired = r#"
            "local": hosted_shards > 0,
            "peers_hosting": peers.servable,
            // a comment sitting between them, as in the real emission
            "peers_complete": peers.complete,
            "peers_other_build": peers.other_build,
    "#;
    let lone = r#"
            "local": hosted_shards > 0,
            "peers_hosting": peers.servable,
            "peers_other_build": peers.other_build,
    "#;
    assert!(
        reports_partial_and_complete_together(paired),
        "the pair must read as satisfied when both counts are emitted together"
    );
    assert!(
        !reports_partial_and_complete_together(lone),
        "the planted violation went unnoticed — this guard cannot fail, so it \
         has never been telling us anything"
    );
    // And far apart is not together: the window is the point.
    let far = format!(
        "\"peers_hosting\": peers.servable,{}\"peers_complete\": peers.complete,",
        " ".repeat(2000)
    );
    assert!(
        !reports_partial_and_complete_together(&far),
        "a count 2 KB away from its pair is not reported beside it"
    );
}

/// A holder count a person reads is the count that could actually serve them.
///
/// `ModelRegistry::shard_holders` drops holders that positively claim a
/// different GGUF build — their bytes would fail our hash — while
/// `all_shard_entries` hands back the map RAW. Both of the functions scanned
/// here build a holder count that lands in the SAME dashboard row, so an
/// unfiltered one does not merely overstate: the number changes depending on
/// which writer touched the row last.
///
/// Measured on the live node 2026-09-14, before the fix: two peers announced
/// parts of `qwen2.5-coder-7b-instruct-q4-k-m`, neither could serve one, and
/// the card said three computers had it. That count picks the model health
/// sentence a non-technical user reads to decide whether the model keeps
/// working.
///
/// Deliberately NOT scanned: `api::admin_hf::count_unique_shard_holders`, which
/// answers a different question — "how many copies of this exist in the swarm",
/// for an HF search result the user has not downloaded yet. There the raw count
/// is the honest one, and for a model this node does not hold the filter is a
/// no-op anyway (an absent manifest means `BUILD_TAG_UNKNOWN`, which never
/// conflicts). See the comment at that helper.
#[test]
fn a_holder_count_shown_to_a_person_is_the_count_that_can_serve() {
    let sites = [
        (
            "src/api/admin_models/listing.rs",
            "pub async fn list_models(",
        ),
        ("src/api/websocket.rs", "async fn build_stats_message("),
    ];
    for (path, signature) in sites {
        let src = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
        let body = fn_body(&src, signature)
            .unwrap_or_else(|| panic!("{path}: signature not found: {signature}"));
        assert!(
            counts_holders_through_the_filter(body),
            "{path}: {signature} builds a holder count from the RAW `all_shard_entries` list. \
             Ask `shard_holders(&shard_id)` for anything a person will read or a decision \
             will use — see docs/invariants/network.md § \"A holder record names a BUILD\"."
        );
    }
}

/// Does this function body take its holder count from the filtered accessor?
///
/// The shape scanned is the one both defects had: a `for` loop destructuring
/// `all_shard_entries()` into `(shard_id, holders)` and then counting the raw
/// `holders` binding. A binding that is deliberately unused (`_raw_holders`)
/// cannot be counted at all, which is why the fix renames it rather than
/// merely not calling `.len()` on it.
///
/// Statement-joined, so a chain rustfmt has wrapped across lines still reads
/// back as one expression (the trap that blinded six earlier guards).
fn counts_holders_through_the_filter(body: &str) -> bool {
    let stmts = statements(body);
    let Some(at) = stmts
        .iter()
        .position(|(_, s)| s.contains("all_shard_entries()"))
    else {
        // No raw iteration at all: nothing to get wrong.
        return true;
    };
    let binding = raw_holder_binding(&stmts[at].1);
    // The loop bodies here are 4-8 statements; 16 covers them with room and
    // stops before the next unrelated block.
    let window = &stmts[at..stmts.len().min(at + 16)];
    let counts_raw = binding.is_some_and(|name| {
        window
            .iter()
            .any(|(_, s)| s.contains(&format!("{name}.len()")))
    });
    let asks_filter = window.iter().any(|(_, s)| s.contains("shard_holders("));
    !counts_raw && asks_filter
}

/// The name a `for (.., holders) in .. all_shard_entries()` statement binds the
/// holder list to, or `None` when it is discarded (`_`, `_raw_holders`).
fn raw_holder_binding(stmt: &str) -> Option<String> {
    let open = stmt.find('(')? + 1;
    let close = stmt[open..].find(')')? + open;
    let name = stmt[open..close].split(',').nth(1)?.trim();
    if name.is_empty() || name.starts_with('_') {
        return None;
    }
    Some(name.to_string())
}

/// The scan above must fire on the real defect, not merely pass on the fix.
///
/// A guard that goes green the first time it is written has told you nothing
/// (gotchas #413/#503/#517), so both shapes of the defect are planted here.
#[test]
fn the_holder_count_guard_catches_both_shapes_of_the_defect() {
    let fixed = "
        for (shard_id, _raw) in registry.all_shard_entries() {
            let servable = registry.shard_holders(&shard_id).len();
            push(servable);
        }
    ";
    assert!(
        counts_holders_through_the_filter(fixed),
        "the fixed shape must pass"
    );

    // Shape 1: the count taken straight off the raw binding.
    let raw_count = "
        for (shard_id, holders) in registry.all_shard_entries() {
            push(holders.len());
        }
    ";
    assert!(
        !counts_holders_through_the_filter(raw_count),
        "a count off the raw holder list must fail"
    );

    // Shape 2: rustfmt has wrapped the chain, which is how six earlier guards
    // were blinded.
    let wrapped = "
        for (shard_id, holders) in registry
            .all_shard_entries()
        {
            push(
                holders
                    .len(),
            );
        }
    ";
    assert!(
        !counts_holders_through_the_filter(wrapped),
        "a wrapped chain must not hide the raw count"
    );

    // Shape 3: raw binding unused but the filtered accessor never asked.
    let neither = "
        for (shard_id, _raw) in registry.all_shard_entries() {
            push(guess());
        }
    ";
    assert!(
        !counts_holders_through_the_filter(neither),
        "discarding the raw list is not enough — the filtered count must be asked for"
    );
}

/// A node that KEEPS disagreeing bytes says so, on every path that decides to.
///
/// `ModelRegistry::mismatch_policy` answers "may we destroy our own copy?" and
/// `OnMismatch::KeepBytes` is the answer that means "no — keep serving these
/// bytes, the hash condemning them has no origin backing". `disputed_shards`
/// exists solely so that state is countable from OUTSIDE the log, because how
/// often it happens in the field is the open question that decides what to
/// build next (`docs/FUTURE_WORK.md` § "A disputed shard is kept but the
/// disagreement is never settled").
///
/// Three paths compute that policy and can land on `KeepBytes`. Until
/// 2026-09-14 only two recorded it, and the third was reached by exactly the
/// nodes most likely to be in this state — ones whose manifests came from peers
/// rather than from an origin. An isolated node logged the warning twice while
/// its own diagnostics reported "shards kept despite disagreeing (0) — none,
/// every checked shard matches its expected hash".
///
/// A count that reads zero while the thing it counts is happening is worse than
/// no count: it is read as evidence. The reading taken from the live node
/// earlier the same day had to be discarded because of this.
///
/// Sites that pass `KeepBytes` as a CONSTANT are deliberately not scanned —
/// `model::acquisition` and `auto_manage::download` use it to ask whether a
/// file is already there, which is a question, not an acceptance. The scan keys
/// on computing the policy, which is what distinguishes them.
#[test]
fn every_path_that_keeps_disagreeing_bytes_records_the_dispute() {
    for (path, signature) in SITES_THAT_CHECK_HELD_BYTES {
        let src = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
        let body = fn_body(&src, signature)
            .unwrap_or_else(|| panic!("{path}: signature not found: {signature}"));
        assert!(
            records_the_dispute_it_keeps(body),
            "{path}: {signature} decides to KEEP bytes that disagree with the swarm's \
             hash and never calls `note_shard_disputed`. The diagnostics report then \
             says zero while it is happening — see docs/invariants/network.md."
        );
    }
}

/// The three places that hash bytes this node ALREADY holds against its
/// manifest: the startup sweep, the rescan, and the re-check gossip queues.
const SITES_THAT_CHECK_HELD_BYTES: [(&str, &str); 3] = [
    (
        "src/daemon/background.rs",
        "pub(super) fn spawn_shard_verification(",
    ),
    (
        "src/model/auto_manage/scan.rs",
        "pub async fn rescan_local_shards(",
    ),
    (
        "src/model/auto_manage/manager.rs",
        "async fn verify_pending_shards(",
    ),
];

/// **A check that passed ends a dispute only against the hash the manifest
/// names NOW** (FUTURE_WORK #224).
///
/// Each of these checks hashes against the hash it read when it began, and
/// gossip can replace that hash while it hashes — the startup sweep reads every
/// manifest once and then hashes for seconds. A bare `clear_shard_dispute` on
/// its pass wiped the dispute the newer hash had just recorded (the .234 gate,
/// 310 ms apart): the node went back to announcing the swarm's build for bytes
/// that were not it, and its heal saw nothing to settle. A pass goes through
/// `note_shard_verified(shard, hash_checked_against)`, which compares under the
/// manifest's lock (`ModelRegistry::note_bytes_checked`).
#[test]
fn a_passing_check_of_held_bytes_is_judged_against_the_hash_named_now() {
    for (path, signature) in SITES_THAT_CHECK_HELD_BYTES {
        let src = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
        let body = fn_body(&src, signature)
            .unwrap_or_else(|| panic!("{path}: signature not found: {signature}"));
        assert!(
            ends_a_dispute_against_the_hash_named_now(body),
            "{path}: {signature} checks bytes this node holds and never calls \
             `note_shard_verified` — a pass that clears the dispute outright undoes \
             one a newer hash recorded while it hashed (#224)."
        );
    }
}

/// Does a body that verifies held bytes end a dispute through
/// `note_shard_verified`? `clear_shard_dispute` stays legitimate in the same
/// bodies — on a quarantine, the bytes are gone — so the scan asks for the
/// judged call, not the absence of the bare one.
fn ends_a_dispute_against_the_hash_named_now(body: &str) -> bool {
    let stmts = statements(body);
    let verifies = stmts.iter().any(|(_, s)| s.contains("verify_shard("));
    !verifies
        || stmts
            .iter()
            .any(|(_, s)| s.contains("note_shard_verified("))
}

#[test]
fn the_judged_clear_guard_catches_a_bare_clear_on_a_pass() {
    let fixed = "
        let result = store.verify_shard(&mid, &si, policy);
        match result {
            Ok(Ok(())) => {
                shared_state
                    .note_shard_verified(&sid, &shard_info.hash);
            }
            Ok(Err(_)) => shared_state.clear_shard_dispute(&sid),
        }
    ";
    assert!(ends_a_dispute_against_the_hash_named_now(fixed));
    // The .234 shape: the pass clears outright.
    let bare = "
        let result = store.verify_shard(&mid, &si, policy);
        match result {
            Ok(Ok(())) => shared_state.clear_shard_dispute(&sid),
            Ok(Err(_)) => shared_state.clear_shard_dispute(&sid),
        }
    ";
    assert!(!ends_a_dispute_against_the_hash_named_now(bare));
}

/// Does a body that can land on `KeepBytes` also record the dispute?
///
/// Keyed on COMPUTING the policy (`mismatch_policy(`), not on the enum name:
/// two call sites pass `KeepBytes` as a constant to ask whether a file is
/// already present, and recording a dispute there would be wrong.
fn records_the_dispute_it_keeps(body: &str) -> bool {
    let stmts = statements(body);
    let computes = stmts.iter().any(|(_, s)| s.contains("mismatch_policy("));
    if !computes {
        return true;
    }
    stmts
        .iter()
        .any(|(_, s)| s.contains("note_shard_disputed("))
}

/// The scan must fire on the real shape of the defect, not merely pass on the fix.
#[test]
fn the_dispute_recording_guard_catches_a_path_that_stays_silent() {
    let fixed = "
        let policy = registry.mismatch_policy(&sid, &info.hash);
        if policy == OnMismatch::KeepBytes {
            warn!(\"keeping our bytes\");
            self.shared_state.note_shard_disputed(&sid);
        }
    ";
    assert!(
        records_the_dispute_it_keeps(fixed),
        "the fixed shape must pass"
    );

    // The real defect: warns, keeps, records nothing.
    let silent = "
        let policy = registry.mismatch_policy(&sid, &info.hash);
        if policy == OnMismatch::KeepBytes {
            warn!(\"keeping our bytes\");
        }
    ";
    assert!(
        !records_the_dispute_it_keeps(silent),
        "a path that keeps disagreeing bytes silently must fail"
    );

    // rustfmt wraps the call across lines — the trap that blinded six guards.
    let wrapped = "
        let policy = registry
            .mismatch_policy(&sid, &info.hash);
        if policy == OnMismatch::KeepBytes {
            self.shared_state
                .note_shard_disputed(&sid);
        }
    ";
    assert!(
        records_the_dispute_it_keeps(wrapped),
        "a wrapped chain must still be seen as recording"
    );

    // A body that never computes the policy is out of scope, not a violation:
    // passing KeepBytes as a constant is how two call sites ask a question.
    let asks_a_question = "
        let ok = store.verify_shard(&mid, &info, OnMismatch::KeepBytes).is_ok();
    ";
    assert!(
        records_the_dispute_it_keeps(asks_a_question),
        "passing KeepBytes as a constant is a question, not an acceptance"
    );
}

/// A peer-connected entry in the user's activity list marks a TRANSITION.
///
/// libp2p re-pushes Identify constantly — `handle_identify_received` says so in
/// as many words at the top, where the foreign-peer INFO is gated on a set
/// insert for exactly that reason, and again 350 lines later where the "Peer
/// connected" log is gated on `connected_node_ids.insert`. The activity event
/// used to sit BETWEEN those two gates, ungated, so a peer that stayed
/// connected re-announced itself into the activity list indefinitely: three
/// consecutive identical "Computer connected: …" entries for one computer was
/// an ordinary sight, in a 100-entry ring that is also the replay a dashboard
/// opens on and the "recent activity" of the pasteable report.
///
/// This is the third time the same lesson has been learned for a log and not
/// carried to the surface a person reads (see `note_build_tag` and the shard
/// announcement feed, both 2026-09-14). The check is positional because that is
/// what the fix is: the emit must live INSIDE the transition gate.
#[test]
fn a_peer_connected_activity_entry_is_emitted_only_on_the_transition() {
    let src = std::fs::read_to_string("src/network/manager/identify.rs")
        .expect("identify.rs must be readable");
    let body = fn_body(&src, "pub(super) fn handle_identify_received(")
        .expect("handle_identify_received signature not found");
    let stmts = statements(body);
    let gate = stmts
        .iter()
        .position(|(_, s)| s.contains("connected_node_ids.insert("))
        .expect("the connected_node_ids transition gate must exist");
    let emit = stmts
        .iter()
        .position(|(_, s)| s.contains("\"peer_connected\""))
        .expect("the peer_connected activity event must exist");
    assert!(
        emit > gate,
        "src/network/manager/identify.rs: the `peer_connected` activity event is emitted \
         before the `connected_node_ids.insert` transition gate, so it fires on every \
         Identify rather than once per connection. Identify re-pushes constantly — see \
         docs/invariants/network.md."
    );
}

/// A failed fetch never destroys what the frontend already knew.
///
/// `frontend/js/core/data.js` is the single data-fetch choke point every
/// component is told to use, and `App.data.cache.*` is read DIRECTLY by a dozen
/// of them — the header status strip, the swarm tab, the network map, the
/// encryption toggle, the model-name helpers — as their source of truth between
/// loads. `fetch` does not reject on an HTTP error status, so a 401 from a
/// rotated key or a 503 during a restart arrives looking exactly like "this node
/// has nothing", and assigning that to the cache turned one transient failure
/// into "0 peers, no models" everywhere at once.
///
/// The `load*` helpers return the cache, so a failed load answers with the last
/// good value and `loadReachedDaemon` says it failed (#69). That holds only
/// while nothing else writes the cache: inside `data.js` every write sits on a
/// statement that asks `loadReachedDaemon` (the one writer, `remember`), and no
/// other file writes it at all — a value the WebSocket pushes goes through
/// `App.data.acceptPushed`. The scan this replaced read `data.js` alone, line by
/// line, and only lines starting with `cache.`; it could not see
/// `App.data.cache.cloudModels = []` in `notifications.js`, which emptied the
/// cloud list before every reload.
#[test]
fn a_failed_fetch_never_overwrites_the_frontend_cache() {
    let offenders = unguarded_frontend_cache_writes(&read_frontend_js());
    assert!(
        offenders.is_empty(),
        "the frontend data cache is written where a failed load could reach it:\n  {}\n\
         Inside core/data.js, write through `remember(key, value)` (it asks \
         `loadReachedDaemon`); anywhere else, hand a pushed value to \
         `App.data.acceptPushed(key, value, merge)`.",
        offenders.join("\n  ")
    );
}

/// Every statement in `files` that writes the frontend data cache unguarded.
fn unguarded_frontend_cache_writes(files: &[(String, String)]) -> Vec<String> {
    let mut out = Vec::new();
    for (path, src) in files {
        let in_data_js = std::path::Path::new(path).ends_with("core/data.js");
        // `data.js` holds the cache in a local; everyone else reaches it
        // through the namespace, and may not write it at all.
        let root = if in_data_js {
            "cache"
        } else {
            "App.data.cache"
        };
        for (line, st) in statements(src) {
            if !writes_cache(&st, root, !in_data_js) {
                continue;
            }
            if in_data_js && st.contains("loadReachedDaemon(") {
                continue;
            }
            out.push(format!("{path}:{line}: {st}"));
        }
    }
    out
}

/// Does `st` write `root` or anything under it? A plain or compound
/// assignment, `delete`, an in-place `Object.assign`, or an array method that
/// mutates. `bare` admits an assignment to `root` itself
/// (`App.data.cache = …`); in `data.js` the bare name is the declaration.
fn writes_cache(st: &str, root: &str, bare: bool) -> bool {
    const MUTATORS: [&str; 6] = ["push", "pop", "shift", "unshift", "splice", "sort"];
    let b = st.as_bytes();
    let mut from = 0;
    while let Some(rel) = st[from..].find(root) {
        let at = from + rel;
        from = at + root.len();
        let before = st[..at].trim_end();
        let starts_token = at == 0 || {
            let c = b[at - 1] as char;
            !(c.is_ascii_alphanumeric() || c == '_' || c == '$') && (c != '.' || root.contains('.'))
        };
        if !starts_token {
            continue;
        }
        // Walk the accessor chain: `.name` or `[...]`, any number.
        let mut i = at + root.len();
        let mut accessors = 0;
        let mut last = "";
        loop {
            if b.get(i) == Some(&b'.') {
                let s = i + 1;
                let mut e = s;
                while e < b.len()
                    && ((b[e] as char).is_ascii_alphanumeric() || b[e] == b'_' || b[e] == b'$')
                {
                    e += 1;
                }
                if e == s {
                    break;
                }
                last = &st[s..e];
                i = e;
                accessors += 1;
            } else if b.get(i) == Some(&b'[') {
                let Some(close) = st[i..].find(']') else {
                    break;
                };
                i += close + 1;
                last = "";
                accessors += 1;
            } else {
                break;
            }
        }
        if accessors == 0 && !bare {
            continue;
        }
        let rest = st[i..].trim_start();
        let assigns = (rest.starts_with('=') && !rest.starts_with("=="))
            || [
                "||=", "&&=", "??=", "+=", "-=", "*=", "/=", "%=", "|=", "&=", "^=",
            ]
            .iter()
            .any(|op| rest.starts_with(op));
        let mutates = MUTATORS.contains(&last) && rest.starts_with('(');
        let deletes = before.ends_with("delete");
        let merges_in_place = before.ends_with("Object.assign(");
        if assigns || mutates || deletes || merges_in_place {
            return true;
        }
    }
    false
}

/// The cache guard is a source scan, so it is shown every form of the write it
/// exists to catch — and the reads and the guarded write it must leave alone.
#[test]
fn the_frontend_cache_guard_sees_every_form_of_a_write() {
    let data_js = "frontend/js/core/data.js".to_string();
    let component = "frontend/js/components/notifications.js".to_string();
    let caught = [
        (&data_js, "cache.stats = stats;"),
        (&data_js, "cache['peers'] = [];"),
        (&data_js, "cache\n      .stats = stats;"),
        (&data_js, "cache.models.push(m);"),
        (&data_js, "Object.assign(cache.stats, partial);"),
        (&data_js, "delete cache.config;"),
        (&data_js, "cache.providers ||= {};"),
        (&component, "App.data.cache.cloudModels = [];"),
        (&component, "App.data.cache = App.data.cache || {};"),
        (
            &component,
            "App.data.cache.stats = Object.assign(App.data.cache.stats || {}, msg.data);",
        ),
        (
            &component,
            "if (App.data.loadReachedDaemon('x')) App.data.cache.x = 1;",
        ),
    ];
    for (path, src) in caught {
        let found = unguarded_frontend_cache_writes(&[(path.clone(), src.to_string())]);
        assert_eq!(
            found.len(),
            1,
            "the guard missed a write in {path}: {src:?}"
        );
    }
    let left_alone = [
        (&data_js, "var cache = { models: [], stats: null };"),
        (&data_js, "if (loadReachedDaemon(key)) cache[key] = value;"),
        (
            &data_js,
            "return { models: cache.models, cloudModels: cache.cloudModels };",
        ),
        (&data_js, "if (cache.stats == null) return null;"),
        (
            &data_js,
            "var merged = Object.assign({}, cache[key], value);",
        ),
        (&data_js, "var mycache = {}; mycache.x = 1;"),
        (&component, "var s = App.data.cache.stats;"),
        (&component, "if (App.data.cache.stats === null) return;"),
        (
            &component,
            "App.data.acceptPushed('stats', msg.data, true);",
        ),
    ];
    for (path, src) in left_alone {
        let found = unguarded_frontend_cache_writes(&[(path.clone(), src.to_string())]);
        assert!(
            found.is_empty(),
            "the guard flagged a non-write in {path}: {found:?}"
        );
    }
}

/// The byte span of every `fn` body in `src`. Used to ask "does the function
/// containing this line also call X?", which a proximity window cannot answer
/// here: the widest real gap between a `finalize_reply_text` call and the
/// `InferenceOutput` it finalises is ~30 lines (`pipeline/distributed.rs`),
/// and a window that generous reaches into neighbouring functions. Taking the
/// whole body is the rule `arch-guards-and-tests.md` states, for the reason
/// the VRAM guard proved: a character window is brittle in both directions.
fn fn_bodies(src: &str) -> Vec<(usize, usize)> {
    let bytes = src.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while let Some(rel) = src[i..].find("fn ") {
        let at = i + rel;
        i = at + 3;
        // `fn` must begin a token, or `transfn (`-style names would match.
        if at > 0 && !bytes[at - 1].is_ascii_whitespace() {
            continue;
        }
        // Walk the signature to its opening brace. `;` first means a trait
        // method or an extern declaration, which has no body.
        let mut j = at;
        let mut parens = 0i32;
        let mut body_start = None;
        while j < bytes.len() {
            match bytes[j] {
                b'(' => parens += 1,
                b')' => parens -= 1,
                b'{' if parens <= 0 => {
                    body_start = Some(j);
                    break;
                }
                b';' if parens <= 0 => break,
                _ => {}
            }
            j += 1;
        }
        let Some(start) = body_start else { continue };
        if let Some(end) = closing_brace(bytes, start) {
            out.push((start, end));
        }
    }
    out
}

/// The index of the `}` that closes the `{` at `open`, skipping what is not
/// code: string literals (raw and byte ones too), character literals and
/// comments. Counting every brace byte, one `Some("{".into())` in
/// `api/openai/mod.rs`'s tests left each span opened before it unclosed, so
/// `cfg_test_spans` found no test module in that file and its tests read as
/// production code (2026-10-17, found by the keep-instruction guard).
fn closing_brace(bytes: &[u8], open: usize) -> Option<usize> {
    let ident = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let mut depth = 0i32;
    let mut k = open;
    while k < bytes.len() {
        match bytes[k] {
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(k);
                }
            }
            b'/' if bytes.get(k + 1) == Some(&b'/') => {
                while k < bytes.len() && bytes[k] != b'\n' {
                    k += 1;
                }
                continue;
            }
            b'/' if bytes.get(k + 1) == Some(&b'*') => {
                k += 2;
                while k + 1 < bytes.len() && !(bytes[k] == b'*' && bytes[k + 1] == b'/') {
                    k += 1;
                }
                k += 2;
                continue;
            }
            // `r"…"`, `r#"…"#`, `br#"…"#` — not a raw identifier (`r#type`).
            b'r' if matches!(bytes.get(k + 1), Some(b'"' | b'#'))
                && (k == 0
                    || !ident(bytes[k - 1])
                    || (bytes[k - 1] == b'b' && (k == 1 || !ident(bytes[k - 2])))) =>
            {
                let mut j = k + 1;
                let mut hashes = 0usize;
                while bytes.get(j) == Some(&b'#') {
                    hashes += 1;
                    j += 1;
                }
                if bytes.get(j) == Some(&b'"') {
                    j += 1;
                    while j < bytes.len()
                        && !(bytes[j] == b'"'
                            && bytes.len() - (j + 1) >= hashes
                            && bytes[j + 1..j + 1 + hashes].iter().all(|&c| c == b'#'))
                    {
                        j += 1;
                    }
                    k = j + 1 + hashes;
                    continue;
                }
            }
            b'"' => {
                let mut j = k + 1;
                while j < bytes.len() && bytes[j] != b'"' {
                    j += if bytes[j] == b'\\' { 2 } else { 1 };
                }
                k = j + 1;
                continue;
            }
            // A character literal (`'{'`, `'\''`); a lifetime has no closing
            // quote two bytes on.
            b'\'' if bytes.get(k + 1) == Some(&b'\\') => {
                let mut j = k + 2;
                while j < bytes.len() && bytes[j] != b'\'' {
                    j += 1;
                }
                k = j + 1;
                continue;
            }
            b'\'' if bytes.get(k + 2) == Some(&b'\'') => {
                k += 3;
                continue;
            }
            _ => {}
        }
        k += 1;
    }
    None
}

#[test]
fn a_brace_inside_a_literal_does_not_end_a_span() {
    let src = r##"
fn before() {
    let s = "{";
    let c = '}';
    let r = r#"{ "a": "}" }"#;
    let e = "\"{";
    // a stray } in prose
    /* and { here */
}

#[cfg(test)]
mod tests {
    fn fixture() -> Option<String> {
        Some("{".into())
    }
}
"##;
    let bodies = fn_bodies(src);
    let before = &src[bodies[0].0..=bodies[0].1];
    assert!(before.starts_with('{') && before.trim_end().ends_with('}'));
    assert!(before.contains("and { here"), "{before}");
    assert!(!before.contains("cfg(test)"), "{before}");
    let tests = cfg_test_spans(src);
    assert_eq!(tests.len(), 1, "the test module was not found: {tests:?}");
    let module = &src[tests[0].0..=tests[0].1];
    assert!(module.contains("fn fixture") && module.trim_end().ends_with('}'));
}

/// `src` with everything behind a `#[cfg(test)]` blanked to spaces, its
/// newlines kept so a statement's line number is still the file's — what a
/// guard about PRODUCTION code scans, where a test may legitimately do the
/// thing the guard forbids (set a field to check the accessor that reads it).
fn production_code(src: &str) -> String {
    // One pass over the text: the guards that walk every source file call this
    // per file, and a file with a `#[cfg(test)]` on each of fifty functions made
    // the old span-by-span pass 50 sweeps of it.
    let mut spans = cfg_test_spans(src);
    spans.sort_unstable();
    let mut spans = spans.into_iter().peekable();
    src.char_indices()
        .map(|(at, c)| {
            while spans.peek().is_some_and(|&(_, end)| end <= at) {
                spans.next();
            }
            let masked = spans
                .peek()
                .is_some_and(|&(start, end)| (start..end).contains(&at));
            if masked && c != '\n' {
                ' '
            } else {
                c
            }
        })
        .collect()
}

/// The byte span of everything behind a `#[cfg(test)]`, whether it guards a
/// `mod` or a single `fn`. Test fixtures build `InferenceOutput`s freely and
/// must not be asked to finalise them — and the attribute sits on the
/// enclosing MODULE, so looking for it inside the function body finds
/// nothing. Four fixtures were reported as offenders before this existed.
fn cfg_test_spans(src: &str) -> Vec<(usize, usize)> {
    let bytes = src.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while let Some(rel) = src[i..].find("#[cfg(test)]") {
        let at = i + rel;
        i = at + 12;
        // A FIELD — of a struct, or of a struct literal — ends at its own comma
        // or at the brace closing the struct. Read as an item, it ran on to the
        // next brace and masked the production item after it whole: 27 field
        // attributes did, up to 307 lines of the scheduler (2026-11-20).
        if let Some(end) = test_field_end(bytes, i) {
            out.push((at, end));
            continue;
        }
        // First brace after the attribute opens the guarded item's body — unless
        // a `;` ends the item first: `#[cfg(test)] mod tests;` declares a test
        // FILE and has no body here, so it is its own span. Taking the next
        // brace instead masked the next production item after each of seven
        // such declarations (2026-11-18). Brackets count with parentheses, so
        // the `;` in `-> [u8; 32] {` is never taken for the item's end.
        let mut j = at;
        let mut depth = 0i32;
        let mut start = None;
        let mut declaration_end = None;
        while j < bytes.len() {
            match bytes[j] {
                b'(' | b'[' => depth += 1,
                b')' | b']' => depth -= 1,
                b'{' if depth <= 0 => {
                    start = Some(j);
                    break;
                }
                b';' if depth <= 0 => {
                    declaration_end = Some(j);
                    break;
                }
                _ => {}
            }
            j += 1;
        }
        if let Some(end) = declaration_end {
            out.push((at, end));
            continue;
        }
        let Some(start) = start else { continue };
        if let Some(end) = closing_brace(bytes, start) {
            out.push((start, end));
        }
    }
    out
}

/// Where the field a `#[cfg(test)]` stands on ends — its comma, or the brace
/// closing the struct — when what follows the attribute (at `from`, past any
/// further attributes and comments) is a field: `name:` (one colon) or
/// `name,` / `name }`, behind an optional `pub` or `pub(…)`. `None` for
/// anything else, which is an item.
fn test_field_end(bytes: &[u8], from: usize) -> Option<usize> {
    let mut k = from;
    loop {
        while k < bytes.len() && bytes[k].is_ascii_whitespace() {
            k += 1;
        }
        if bytes[k..].starts_with(b"//") {
            while k < bytes.len() && bytes[k] != b'\n' {
                k += 1;
            }
        } else if bytes[k..].starts_with(b"#[") {
            let mut depth = 0i32;
            while k < bytes.len() {
                match bytes[k] {
                    b'[' => depth += 1,
                    b']' => {
                        depth -= 1;
                        if depth == 0 {
                            k += 1;
                            break;
                        }
                    }
                    _ => {}
                }
                k += 1;
            }
        } else {
            break;
        }
    }
    if bytes[k..].starts_with(b"pub") {
        k += 3;
        if bytes.get(k) == Some(&b'(') {
            while k < bytes.len() && bytes[k] != b')' {
                k += 1;
            }
            k += 1;
        }
        while k < bytes.len() && bytes[k].is_ascii_whitespace() {
            k += 1;
        }
    }
    let name = k;
    while k < bytes.len() && (bytes[k].is_ascii_alphanumeric() || bytes[k] == b'_') {
        k += 1;
    }
    if k == name || bytes[name].is_ascii_digit() {
        return None;
    }
    let word = &bytes[name..k];
    while k < bytes.len() && bytes[k].is_ascii_whitespace() {
        k += 1;
    }
    let field = match bytes.get(k) {
        Some(b':') => bytes.get(k + 1) != Some(&b':'),
        Some(b',') | Some(b'}') => true,
        _ => false,
    };
    // A keyword followed by a colon is not a field (`r#type:` aside, there is
    // none in the tree); an item never has a colon or comma straight after
    // its first word.
    if !field || word == b"fn" || word == b"mod" || word == b"impl" {
        return None;
    }
    let (mut round, mut angle) = (0i32, 0i32);
    while k < bytes.len() {
        match bytes[k] {
            b'(' | b'[' | b'{' => round += 1,
            b')' | b']' | b'}' => {
                round -= 1;
                if round < 0 {
                    return Some(k);
                }
            }
            b'<' => angle += 1,
            // `->` and `=>` are not closing brackets.
            b'>' if k > 0 && !matches!(bytes[k - 1], b'-' | b'=') => angle -= 1,
            b',' if round == 0 && angle <= 0 => return Some(k),
            b'"' => {
                k += 1;
                while k < bytes.len() && bytes[k] != b'"' {
                    if bytes[k] == b'\\' {
                        k += 1;
                    }
                    k += 1;
                }
            }
            _ => {}
        }
        k += 1;
    }
    None
}

/// **A `#[cfg(test)]` on a field masks the field, not the item after it.**
/// `cfg_test_spans` read the attribute as an item's and took the next brace:
/// past a struct's last field that is the next `impl`, so every guard built on
/// `production_code` was blind to it.
#[test]
fn a_test_only_field_masks_the_field_and_nothing_after_it() {
    let src = "struct Pool {\n\
        \x20   live: u32,\n\
        \x20   #[cfg(test)]\n\
        \x20   pub(crate) test_curve: DashMap<ModelId, (u64, u64)>,\n\
        \x20   #[cfg(test)]\n\
        \x20   test_flag: AtomicBool,\n\
        }\n\
        impl Pool {\n\
        \x20   fn new() -> Self {\n\
        \x20       Self {\n\
        \x20           live: 0,\n\
        \x20           #[cfg(test)]\n\
        \x20           test_curve: DashMap::new(),\n\
        \x20           #[cfg(test)]\n\
        \x20           test_flag: AtomicBool::new(false)\n\
        \x20       }\n\
        \x20   }\n\
        \x20   fn production_after_the_fields(&self) { self.live.fetch_add(1); }\n\
        }\n\
        #[cfg(test)]\n\
        mod tests {\n\
        \x20   fn t() { in_the_test_module(); }\n\
        }\n";
    let production = production_code(src);
    for kept in [
        "live: u32",
        "impl Pool",
        "fn new()",
        "production_after_the_fields",
        "live: 0",
    ] {
        assert!(
            production.contains(kept),
            "{kept} was masked:\n{production}"
        );
    }
    for masked in ["test_curve", "test_flag", "in_the_test_module"] {
        assert!(
            !production.contains(masked),
            "{masked} was kept:\n{production}"
        );
    }
    assert_eq!(production.lines().count(), src.lines().count());
}

/// Whether `parent` (a module file's text) declares `module` only under
/// `#[cfg(test)]` — a module FILE that is fixtures end to end, like a
/// `tests.rs`, but named for what it supports (`api/route_test_support.rs`).
/// Only the attributes and doc comments directly above the declaration count,
/// so a `#[cfg(test)]` on a neighbouring `mod` never vouches for this one.
fn declared_only_for_tests(parent: &str, module: &str) -> bool {
    let lines: Vec<&str> = parent.lines().map(str::trim).collect();
    for (i, line) in lines.iter().enumerate() {
        let decl = line
            .strip_prefix("pub(crate) ")
            .or_else(|| line.strip_prefix("pub(super) "))
            .or_else(|| line.strip_prefix("pub "))
            .unwrap_or(line);
        if decl != format!("mod {module};") {
            continue;
        }
        return lines[..i]
            .iter()
            .rev()
            .take_while(|l| l.starts_with("#[") || l.starts_with("///"))
            .any(|l| *l == "#[cfg(test)]");
    }
    false
}

/// [`declared_only_for_tests`] for a file on disk: asks its parent module
/// (`dir/mod.rs`, or `dir.rs` beside the directory).
fn module_file_is_test_only(path: &std::path::Path) -> bool {
    let (Some(dir), Some(name)) = (path.parent(), path.file_stem()) else {
        return false;
    };
    let name = name.to_string_lossy();
    if name == "mod" {
        return false;
    }
    [dir.join("mod.rs"), dir.with_extension("rs")]
        .iter()
        .filter_map(|p| std::fs::read_to_string(p).ok())
        .any(|parent| declared_only_for_tests(&parent, &name))
}

#[test]
fn a_module_file_declared_for_tests_only_is_a_fixture() {
    assert!(declared_only_for_tests(
        "#[cfg(test)]\npub(crate) mod route_test_support;\n",
        "route_test_support"
    ));
    assert!(declared_only_for_tests(
        "/// Fixtures.\n#[cfg(test)]\nmod x;\n",
        "x"
    ));
    assert!(
        !declared_only_for_tests("#[cfg(test)]\nmod other;\nmod x;\n", "x"),
        "a neighbour's #[cfg(test)] must not vouch for this module"
    );
    assert!(!declared_only_for_tests("pub mod x;\n", "x"));
    assert!(
        !declared_only_for_tests("#[cfg(test)]\nmod x_more;\n", "x"),
        "a longer name is another module"
    );
    // The real one the reply-finalising guard skips for this reason.
    assert!(module_file_is_test_only(
        &repo_root().join("src/api/route_test_support.rs")
    ));
    assert!(!module_file_is_test_only(
        &repo_root().join("src/api/openai/streaming.rs")
    ));
}

/// A `#[cfg(test)] mod tests;` declares a test FILE and masks only itself —
/// never the production item after it (seven such declarations each hid the
/// next item from every guard reading `production_code`, 2026-11-18).
#[test]
fn a_test_module_declared_without_a_body_masks_nothing_after_it() {
    let src =
        "#[cfg(test)]\nmod tests;\n\npub fn served(cap: &Cap) -> usize {\n    cap.parts.len()\n}\n";
    let prod = production_code(src);
    assert!(prod.contains("cap.parts.len()"), "{prod}");
    assert!(!prod.contains("mod tests"), "{prod}");
    // A body still masks to its closing brace, a `;` inside brackets in its
    // signature notwithstanding.
    let src = "#[cfg(test)]\nfn key() -> [u8; 32] {\n    secret()\n}\nfn kept() {}\n";
    let prod = production_code(src);
    assert!(
        !prod.contains("secret()") && prod.contains("fn kept"),
        "{prod}"
    );
}

/// #91 (2j): a peer's parts are read from the registry its `ShardAnnounce`
/// fills (`ModelRegistry::holds_part_of`, `models_held_by`,
/// `parts_credited_to`), never from its capability. Its `hosted_shards` is a
/// `PartsNotListed` — sent empty, its contents never kept — so the compiler
/// refuses a read of the parts; what is left is the COUNT that arrived from a
/// v0.3.298 node, and only the size bound may ask it
/// (`.hosted_shards.arrived()` in `daemon/dispatch/mod.rs`: `capability_fits`
/// and its WARN). Read as "holds parts" it would call every peer of this
/// release empty.
#[test]
fn a_peers_parts_are_read_from_its_parts_lists_never_its_capability() {
    let root = repo_root();
    let reads = |stmt: &str| stmt.contains(".hosted_shards");
    let allowed = |rel: &str, stmt: &str| {
        rel == "src/daemon/dispatch/mod.rs"
            && !stmt
                .replace(".hosted_shards.arrived()", "")
                .contains(".hosted_shards")
    };
    // The scan sees a read rustfmt wrapped, skips one behind a test module
    // declared above it, and lets dispatch read only the count.
    let planted = "#[cfg(test)]\nmod tests;\nfn holds(cap: &Cap) -> bool {\n    cap\n        .hosted_shards\n        .arrived()\n        > 0\n}\n";
    assert!(
        statements(&production_code(planted))
            .iter()
            .any(|(_, s)| reads(s) && !allowed("src/api/admin.rs", s)),
        "the scan cannot see a wrapped read of a peer's parts count"
    );
    let size = "fn fits(cap: &Cap) -> bool {\n    cap.hosted_shards.arrived() <= MAX\n}\n";
    assert!(statements(size)
        .iter()
        .all(|(_, s)| allowed("src/daemon/dispatch/mod.rs", s)));
    assert!(!statements(size)
        .iter()
        .all(|(_, s)| !reads(s) || allowed("src/health/monitor.rs", s)));
    let mut offenders = Vec::new();
    for path in rust_files_under(&root.join("src")) {
        if module_file_is_test_only(&path) {
            continue;
        }
        let rel = path
            .strip_prefix(&root)
            .unwrap_or(&path)
            .display()
            .to_string()
            .replace('\\', "/");
        let text = std::fs::read_to_string(&path).expect("read source");
        for (line, stmt) in statements(&production_code(&text)) {
            if reads(&stmt) && !allowed(&rel, &stmt) {
                offenders.push(format!("{rel}:{line}"));
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "a peer's parts read from its capability's `hosted_shards` (#91 (2j)) — read \
         `ModelRegistry::holds_part_of` / `models_held_by` / `parts_credited_to`, which its \
         parts lists fill; a capability carries none: {offenders:?}"
    );
}

/// Every `verify_shard(` call in `text` that checks bytes already HELD
/// (`Reread::IfChanged` / `IfChangedPaced`) and acts on its failure without
/// its function asking `shard::judged_nothing`, as 1-indexed lines. A mismatch
/// on a part that changed while it was read judges nothing (#477): a
/// quarantine, dispute or re-fetch on it acts on bytes no longer there, and
/// the pending-verification pass and the rescan did exactly that while only
/// the background pass asked (v0.3.298 review). A call answered only as
/// `.is_ok()` / `.is_err()` asks a question ("may this download be skipped",
/// "is it still missing") whose "no" fetches, never destroys or disputes.
fn held_part_checks_that_judge_a_changed_part(text: &str) -> Vec<usize> {
    let bodies = fn_bodies(text);
    let tests = cfg_test_spans(text);
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut from = 0usize;
    while let Some(rel) = text[from..].find("verify_shard(") {
        let at = from + rel;
        from = at + 1;
        let line_start = text[..at].rfind('\n').map_or(0, |i| i + 1);
        let joined = at > 0 && (bytes[at - 1].is_ascii_alphanumeric() || bytes[at - 1] == b'_');
        if joined
            || tests.iter().any(|(s, e)| *s < at && at < *e)
            || text[line_start..at].contains("//")
            || text[line_start..at].trim_end().ends_with("fn")
        {
            continue;
        }
        // The call's own arguments, to its matching `)`.
        let open = at + "verify_shard".len();
        let mut depth = 0i32;
        let mut close = None;
        for (k, &b) in bytes.iter().enumerate().skip(open) {
            match b {
                b'(' => depth += 1,
                b')' => {
                    depth -= 1;
                    if depth == 0 {
                        close = Some(k);
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some(close) = close else { continue };
        if !text[open..close].contains("Reread::IfChanged") {
            continue;
        }
        let after = text[close + 1..].trim_start();
        if after.starts_with(".is_ok()") || after.starts_with(".is_err()") {
            continue;
        }
        let asks = bodies
            .iter()
            .filter(|(s, e)| *s < at && at < *e)
            .min_by_key(|(s, e)| e - s)
            .is_some_and(|&(s, e)| text[s..e].contains("judged_nothing("));
        if !asks {
            out.push(text[..at].matches('\n').count() + 1);
        }
    }
    out
}

/// #477: every check of a part already held that acts on a failure asks
/// `shard::judged_nothing` first, so a part replaced or given back while it
/// was read is checked again later — never quarantined, disputed, struck from
/// what this node announces or re-fetched on a hash of bytes no longer there.
#[test]
fn no_check_of_a_held_part_judges_one_that_changed_while_it_was_read() {
    let planted = "fn pass(s: &Store) {\n    if let Err(e) = s\n        .verify_shard(\n            &m,\n            &i,\n            policy,\n            &checks,\n            crate::model::shard::Reread::IfChangedPaced(&pace),\n        )\n    {\n        quarantine(e);\n    }\n}\n";
    assert_eq!(
        held_part_checks_that_judge_a_changed_part(planted),
        vec![3],
        "the scan cannot see a wrapped check of a held part that skips the question"
    );
    let asked = planted.replace(
        "    {\n        quarantine(e);",
        "    {\n        if judged_nothing(&e) {\n            return;\n        }\n        quarantine(e);",
    );
    assert!(held_part_checks_that_judge_a_changed_part(&asked).is_empty());
    let question = "fn still_here(s: &Store) -> bool {\n    s.verify_shard(&m, &i, KeepBytes, &c, Reread::IfChanged)\n        .is_ok()\n}\n";
    assert!(held_part_checks_that_judge_a_changed_part(question).is_empty());
    let gate = planted.replace("Reread::IfChangedPaced(&pace)", "Reread::Always");
    assert!(held_part_checks_that_judge_a_changed_part(&gate).is_empty());
    let root = repo_root();
    let mut offenders = Vec::new();
    for path in rust_files_under(&root.join("src")) {
        if module_file_is_test_only(&path) {
            continue;
        }
        let rel = path
            .strip_prefix(&root)
            .unwrap_or(&path)
            .display()
            .to_string()
            .replace('\\', "/");
        let text = std::fs::read_to_string(&path).expect("read source");
        for line in held_part_checks_that_judge_a_changed_part(&text) {
            offenders.push(format!("{rel}:{line}"));
        }
    }
    assert!(
        offenders.is_empty(),
        "a check of a held part acts on its failure without asking \
         `crate::model::shard::judged_nothing(&e)` first — a part that changed while it was \
         read (a repair's replacement, a give-back) is not judged, it is checked again at the \
         next pass (#477): {offenders:?}"
    );
}

/// Every site in `text` that builds an `InferenceOutput` carrying content
/// without its enclosing function calling `finalize_reply_text`, as 1-indexed
/// line numbers. Separated from the test so the planted-violation self-test
/// below can drive it on a source string that is not on disk.
fn unfinalised_reply_sites(text: &str) -> Vec<usize> {
    let bodies = fn_bodies(text);
    let tests = cfg_test_spans(text);
    let mut out = Vec::new();
    let mut from = 0usize;
    while let Some(rel) = text[from..].find("InferenceOutput {") {
        let at = from + rel;
        from = at + 1;
        if tests.iter().any(|(s, e)| *s < at && at < *e) {
            continue;
        }
        // The enclosing function is the SMALLEST body containing this offset.
        let Some((start, end)) = bodies
            .iter()
            .filter(|(s, e)| *s < at && at < *e)
            .min_by_key(|(s, e)| e - s)
            .copied()
        else {
            continue;
        };
        let body = &text[start..end];
        let literal_end = text[at..end].find('}').map(|o| at + o).unwrap_or(end);
        let literal = &text[at..literal_end];
        // A cancellation or a zero-`max_tokens` early return has no text to
        // finalise; a site with no `content` field at all is a signature or a
        // return type rather than a construction.
        if literal.contains("content: String::new()") || !literal.contains("content") {
            continue;
        }
        if !body.contains("finalize_reply_text") {
            out.push(text[..at].lines().count());
        }
    }
    out
}

/// **Every source of reply text ends by calling `finalize_reply_text`** — the
/// control-token scrub, the leading `<think>` reasoning block, stop truncation
/// and the newlines a removed marker strands. Its own doc comment has said so
/// since it was written, and saying so was not enough twice:
///
/// - `pipeline::remote_generate` never called it, so a reasoning model asked
///   over the swarm answered with its raw scratchpad while the same request
///   answered locally came back clean (gotcha #634).
/// - `finish_speculative` — the finaliser ALL THREE speculative coordinators
///   share — never called it either. It filtered EOS *ids*, which catches only
///   the markers a GGUF happened to declare, and applied no stops at all, so a
///   caller's `stop` was ignored on the DEFAULT distributed path (gotcha #643).
///
/// Both times the count in the prose was wrong — "three sources", then "five" —
/// and a count in a comment goes stale the moment a path is added. So the
/// property is asserted instead of the census: a function that builds an
/// `InferenceOutput` carrying content must also finalise it.
///
/// Exempt: `content: String::new()` (a cancellation or a zero-`max_tokens`
/// early return has nothing to finalise) and anything built through
/// `from_gen_result`, whose producers finalise before returning.
#[test]
fn every_reply_source_finalises_its_text() {
    let root = repo_root();
    let mut stack = vec![root.join("src")];
    let mut offenders: Vec<String> = Vec::new();
    let mut checked = 0usize;
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for e in rd.filter_map(|e| e.ok()) {
            let path = e.path();
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            if !path.extension().is_some_and(|x| x == "rs") {
                continue;
            }
            let rel = path
                .strip_prefix(&root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            // A `tests.rs` beside its module, or a module file declared only
            // under `#[cfg(test)]`, is fixtures end to end; the
            // `#[cfg(test)]` span check covers in-file test modules.
            if rel.ends_with("/tests.rs")
                || rel.contains("/tests/")
                || module_file_is_test_only(&path)
            {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&path) else {
                continue;
            };
            if !text.contains("InferenceOutput {") {
                continue;
            }
            checked += text.matches("InferenceOutput {").count();
            for line in unfinalised_reply_sites(&text) {
                offenders.push(format!("{rel}:{line}"));
            }
        }
    }
    assert!(
        checked >= 5,
        "only {checked} `InferenceOutput` constructions found anywhere in src/ \
         — the scan has stopped matching, which reads exactly like a rule \
         nobody breaks"
    );
    assert!(
        offenders.is_empty(),
        "these build an InferenceOutput carrying content without their function \
         finalising it — call crate::inference::finalize_reply_text (see \
         docs/invariants/api-surfaces.md § \"A reply is finalised on the \
         coordinator\"): {offenders:?}"
    );
}

/// The planted violation, kept. A repo-wide scan that finds nothing is
/// indistinguishable from one that CANNOT find anything (gotcha #413, where
/// four of five guards had been reporting success for months), so the
/// scanner's reach is pinned the way any other behaviour is.
///
/// The three shapes are the real ones: gotcha #643's actual pre-fix code, the
/// two exemptions, and a second construction added to a function that already
/// finalises elsewhere — which a file-level `contains` would have missed.
#[test]
fn the_finalisation_guard_catches_a_reply_source_that_skips_the_finaliser() {
    // #643's `finish_speculative`, as it actually stood: EOS ids filtered,
    // decoded, returned.
    let unfinalised = r#"
impl PipelineExecutor {
    fn finish_speculative(&self, generated: Vec<u32>) -> InferenceOutput {
        let clean: Vec<u32> = generated.into_iter().filter(|t| !eos.contains(t)).collect();
        let content = decoder.decode_tokens(&clean);
        InferenceOutput {
            request_id,
            content,
            matched_stop_sequence: None,
        }
    }
}
"#;
    assert_eq!(
        unfinalised_reply_sites(unfinalised).len(),
        1,
        "the guard must catch the shape it exists for"
    );

    // The same function, fixed.
    let finalised = unfinalised.replace(
        "let content = decoder.decode_tokens(&clean);",
        "let mut content = decoder.decode_tokens(&clean);\n        \
         crate::inference::finalize_reply_text(&mut content, stops);",
    );
    assert!(
        unfinalised_reply_sites(&finalised).is_empty(),
        "and must accept it once finalised"
    );

    // Exemption: an early return with no text in it.
    let empty = r#"
fn cancelled(&self) -> InferenceOutput {
    InferenceOutput {
        request_id,
        content: String::new(),
        finish_reason: "stop".to_string(),
    }
}
"#;
    assert!(
        unfinalised_reply_sites(empty).is_empty(),
        "a cancellation has nothing to finalise"
    );

    // A SECOND construction in a function that finalises for the first one is
    // still caught, because the check is per site — but a function-wide
    // `contains` cannot tell them apart, which is the limitation this records
    // rather than hides: both sites here sit in one body, so one
    // `finalize_reply_text` covers both. The guard's reach is the FUNCTION.
    let two_in_one = r#"
fn two(&self) -> InferenceOutput {
    crate::inference::finalize_reply_text(&mut a, stops);
    if x {
        return InferenceOutput { request_id, content: a };
    }
    InferenceOutput { request_id, content: b }
}
"#;
    assert!(
        unfinalised_reply_sites(two_in_one).is_empty(),
        "documented reach: one finaliser call covers its whole function — a \
         new reply source belongs in its own function, which is how both real \
         instances were shaped"
    );

    // And the scanner must actually be resolving bodies, not matching the
    // whole file: an unfinalised construction beside a finalising neighbour
    // is the case a file-level check gets wrong.
    let neighbours = format!(
        "fn ok() -> InferenceOutput {{\n    \
         crate::inference::finalize_reply_text(&mut c, stops);\n    \
         InferenceOutput {{ request_id, content: c }}\n}}\n{unfinalised}"
    );
    assert_eq!(
        unfinalised_reply_sites(&neighbours).len(),
        1,
        "a finalising function must not vouch for its neighbour"
    );

    // Test fixtures are exempt, and the attribute sits on the enclosing
    // MODULE — which is why looking for it inside the function body found
    // nothing and reported four of them as offenders.
    let fixture = format!("#[cfg(test)]\nmod t {{\n{unfinalised}\n}}\n");
    assert!(
        unfinalised_reply_sites(&fixture).is_empty(),
        "a #[cfg(test)] module's fixtures must not be asked to finalise"
    );
    // …and the exemption must not leak past the module's closing brace.
    let after = format!("#[cfg(test)]\nmod t {{\n    fn noop() {{}}\n}}\n{unfinalised}");
    assert_eq!(
        unfinalised_reply_sites(&after).len(),
        1,
        "the test exemption must end with the module"
    );
}

/// Every routing line in `src/inference/scheduler/mod.rs` goes through
/// `route_info!`, which is `info!` for a request and `debug!` for a preview.
///
/// **Why the whole set and not a chosen few.** The write-up that prompted this
/// listed eleven line numbers. There were **twenty**, and one of the nine it
/// missed was `Encrypted pipeline active` — which that same write-up had
/// MEASURED as one of the six lines a single preview emits. Acting on the list
/// would have left a sixth of the noise in place while looking finished. A
/// count in prose, again (the reply-finalisation census made the identical
/// mistake twice in one day).
///
/// So the invariant is the absence: no bare `tracing::info!` inside the
/// functions that plan a route. A new routing diagnostic added there is
/// exactly how an idle node goes back to logging ~100 lines a minute for
/// requests nobody made, and it is invisible in review because the line looks
/// like every other `info!` in the daemon.
///
/// Lines outside those functions are untouched — this is scoped to route
/// planning, not to the file.
#[test]
fn every_routing_diagnostic_is_scoped_to_its_purpose() {
    let src = std::fs::read_to_string(repo_root().join("src/inference/scheduler/mod.rs"))
        .expect("scheduler/mod.rs");
    let offenders = bare_info_in_routing_fns(&src);
    // Counted on the macro name and its parenthesis alone. `route_info!(purpose,`
    // was the obvious spelling and rustfmt split one of the twenty across two
    // lines the moment it was written — the exact brittleness
    // `.claude/rules/arch-guards-and-tests.md` warns about: never match a
    // literal carrying the indentation rustfmt happened to produce. The
    // definition spells itself `macro_rules! route_info {`, with no
    // parenthesis, so every match here is a call site.
    let sites = src.matches("route_info!(").count();
    assert!(
        sites >= 20,
        "only {sites} route_info! sites — the routing lines have been moved \
         back to a bare info! or the macro was renamed"
    );
    assert!(
        offenders.is_empty(),
        "these routing lines log at info! even for a preview — use \
         route_info!(purpose, ..) so a dashboard poll does not describe routes \
         nobody asked for (see scheduler::Purpose): {offenders:?}"
    );
}

/// Line numbers of every `tracing::info!` inside a route-planning function.
/// Separated from the test so the self-test below can drive it on a source
/// string that is not on disk.
fn bare_info_in_routing_fns(src: &str) -> Vec<usize> {
    const PLANNERS: &[&str] = &[
        "assemble_pipeline_for",
        "gather_candidates",
        "delegation_target",
        "greedy_assign",
        "greedy_assign_inner",
    ];
    // Which function each line belongs to, by the most recent `fn` above it.
    let mut current = String::new();
    let mut out = Vec::new();
    for (i, line) in src.lines().enumerate() {
        let t = line.trim_start();
        if let Some(rest) = t
            .strip_prefix("pub fn ")
            .or_else(|| t.strip_prefix("pub(crate) fn "))
            .or_else(|| t.strip_prefix("pub(super) fn "))
            .or_else(|| t.strip_prefix("async fn "))
            .or_else(|| t.strip_prefix("fn "))
        {
            current = rest
                .split(|c: char| !(c.is_alphanumeric() || c == '_'))
                .next()
                .unwrap_or("")
                .to_string();
        }
        if line.contains("tracing::info!(") && PLANNERS.contains(&current.as_str()) {
            out.push(i + 1);
        }
    }
    out
}

/// The planted violation, kept — a scan that finds nothing is
/// indistinguishable from one that cannot find anything (gotcha #413).
#[test]
fn the_routing_diagnostic_guard_catches_a_bare_info_line() {
    let planted = r#"
impl PipelineScheduler {
    pub fn assemble_pipeline_for(&self, purpose: Purpose) -> u32 {
        route_info!(purpose, "a properly scoped line");
        tracing::info!(model = %m, "DIAG: a new routing line somebody added");
        0
    }
}
"#;
    assert_eq!(
        bare_info_in_routing_fns(planted),
        vec![5],
        "the guard must name the bare info! line"
    );

    // And must not fire on a line outside a route-planning function — the
    // scope is route planning, not the file.
    let elsewhere = r#"
fn some_other_thing() {
    tracing::info!("this one is nobody's business here");
}
"#;
    assert!(
        bare_info_in_routing_fns(elsewhere).is_empty(),
        "only the planners are in scope"
    );

    // A planner's own `route_info!` lines are fine on their own.
    let clean = r#"
fn gather_candidates(&self, purpose: Purpose) {
    route_info!(purpose, "DIAG: pipeline candidate");
}
"#;
    assert!(bare_info_in_routing_fns(clean).is_empty());
}

/// Every dropped message is either reported or deliberately silenced in one
/// place — never silently discarded at a call site.
///
/// The live node wedged its message dispatcher for 45 minutes on 2026-09-18 and
/// wrote 230,402 identical WARN lines about it — 74% of the whole log — while
/// the fact that mattered (nothing had been accepted since 11:36) appeared
/// nowhere. `ChannelCounters::note_dropped` is now the only way to count a drop
/// and it returns the decision, `#[must_use]`, so a new drop path cannot log
/// per message and cannot stay silent. Two sites WERE silent —
/// `health/monitor.rs` and `health/rebalancer.rs` — and their drops had no
/// symptom at all.
///
/// `#[must_use]` covers the bare-statement form; this covers `let _ =`, which
/// it does not.
#[test]
fn a_dropped_message_is_never_discarded_at_the_call_site() {
    let mut offenders: Vec<String> = Vec::new();
    let mut sites = 0usize;
    for path in rust_sources_under("src") {
        let src = std::fs::read_to_string(&path).expect("read source");
        let (found, discarded) = drop_decision_sites(&src);
        sites += found;
        for line in discarded {
            offenders.push(format!("{}:{}", path.display(), line));
        }
        assert!(
            !src.contains(".record_dropped()"),
            "{}: `record_dropped` bumped a counter without being handed the \
             report/suppress decision — use `note_dropped`",
            path.display()
        );
    }
    assert!(
        sites >= 8,
        "only {sites} `note_dropped` call sites — a drop path has been removed \
         or is counting some other way"
    );
    assert!(
        offenders.is_empty(),
        "these sites throw away the decision about whether to report a dropped \
         message, which is how a stalled channel becomes invisible: {offenders:#?}"
    );
}

/// `(number of `note_dropped` call sites, line numbers of those that throw the
/// decision away)`. Separated from the test so the self-test below can drive it
/// on a source string that is not on disk.
fn drop_decision_sites(src: &str) -> (usize, Vec<usize>) {
    let mut sites = 0usize;
    let mut discarded = Vec::new();
    for (line, stmt) in statements(src) {
        if !stmt.contains(".note_dropped()") {
            continue;
        }
        sites += 1;
        // `let _ = ...` and `let _name = ...` both silence `#[must_use]`.
        if stmt.contains("let _") {
            discarded.push(line);
        }
    }
    (sites, discarded)
}

/// The planted violation, kept — a scan that finds nothing is
/// indistinguishable from one that cannot find anything (gotcha #413).
#[test]
fn the_drop_reporting_guard_catches_a_discarded_decision() {
    let planted = r#"
fn a() {
    if let Err(e) = tx.try_send(m) {
        let _ = state.metrics.channel_metrics.network_out.note_dropped();
    }
}
"#;
    assert_eq!(
        drop_decision_sites(planted),
        (1, vec![4]),
        "the guard must name the discarded decision"
    );

    // rustfmt wraps this chain in the real code, so the scanner has to see it
    // rejoined — the failure mode `arch-guards-and-tests.md` documents.
    let wrapped = r#"
fn a() {
    if let Err(e) = tx.try_send(m) {
        let _ = state
            .metrics
            .channel_metrics
            .network_out
            .note_dropped();
    }
}
"#;
    assert_eq!(
        drop_decision_sites(wrapped).1.len(),
        1,
        "a wrapped chain must still be seen"
    );

    // And the correct shape must not fire.
    let clean = r#"
fn a() {
    if let Err(e) = tx.try_send(m) {
        if let Some(burst) = state
            .metrics
            .channel_metrics
            .network_out
            .note_dropped()
        {
            tracing::warn!(total_dropped = burst.total, "dropped");
        }
    }
}
"#;
    let (sites, discarded) = drop_decision_sites(clean);
    assert_eq!(sites, 1, "the correct shape is still a call site");
    assert!(discarded.is_empty(), "the correct shape must not fire");
}

/// Every `.rs` file under `dir`, relative to the repo root.
fn rust_sources_under(dir: &str) -> Vec<PathBuf> {
    fn walk(dir: &std::path::Path, out: &mut Vec<PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.filter_map(|e| e.ok()) {
            let path = entry.path();
            if path.is_dir() {
                walk(&path, out);
            } else if path.extension().is_some_and(|x| x == "rs") {
                out.push(path);
            }
        }
    }
    let mut out = Vec::new();
    walk(&repo_root().join(dir), &mut out);
    out.sort();
    out
}

/// The dispatcher's liveness marker is written on EVERY path, and read from a
/// different task.
///
/// Both halves are load-bearing and neither is provable by testing the helper:
/// a test that exercises `note_dispatch` cannot tell anyone it is CALLED.
///
/// - **Written before the `match`.** After it, the marker would be missing for
///   whichever arm someone forgot — and the arm nobody thought about is the one
///   that wedges.
/// - **Read by `HealthMonitor`, never by the dispatcher.** A heartbeat emitted
///   from inside the dispatch loop goes silent for exactly the same reason the
///   loop is stuck: it never gets back to the top to emit one. That is why
///   `daemon::supervisor` cannot serve here either — `JoinSet::join_next()`
///   fires on a panic or a clean exit, and a task parked for ever does neither.
///   45 minutes of total silence produced not one supervisor line
///   (`docs/FUTURE_WORK.md` #90).
#[test]
fn the_dispatcher_liveness_marker_is_written_before_the_match_and_watched_elsewhere() {
    let dispatch = std::fs::read_to_string(repo_root().join("src/daemon/dispatch/mod.rs"))
        .expect("dispatch/mod.rs");
    let (recv, note, matched) = marker_positions(&dispatch);
    let recv = recv.expect("the dispatch loop must still receive on network_out_rx");
    let note = note.expect(
        "the dispatch loop must record a liveness marker — without it a stalled          dispatcher is silent and the node reports itself healthy",
    );
    let matched = matched.expect("the dispatch loop must still match on the message");
    assert!(
        recv < note && note < matched,
        "the marker must be written after the receive and BEFORE the match          (recv line {recv}, marker line {note}, match line {matched}) — written          inside an arm it is missing for every arm nobody remembered"
    );

    let monitor = std::fs::read_to_string(repo_root().join("src/health/monitor.rs"))
        .expect("health/monitor.rs");
    assert!(
        monitor.contains("report_dispatcher_stall()"),
        "HealthMonitor must check the marker on its tick — it is the task the          failure cannot reach"
    );
    assert!(
        monitor.contains("dispatch_stalled_for()"),
        "the stall report must read the marker rather than re-derive liveness \
         — and through `dispatch_stalled_for`, which asks whether anything was \
         WAITING: idle time alone fired for 52 minutes on a node whose host had \
         simply lost its network"
    );
    assert!(
        !dispatch.contains("dispatch_idle_for()") && !dispatch.contains("dispatch_stalled_for()"),
        "the dispatcher must not watch itself — a loop parked in one of its own          arms cannot report that it is parked"
    );
}

/// Line numbers of the receive, the liveness marker and the match in the
/// dispatch loop. Separated so the self-test below can drive it on a source
/// string that is not on disk.
fn marker_positions(src: &str) -> (Option<usize>, Option<usize>, Option<usize>) {
    let find = |needle: &str| src.lines().position(|l| l.contains(needle));
    (
        find("network_out_rx.recv()"),
        find(".note_dispatch("),
        find("match msg {"),
    )
}

/// The planted violation, kept — a scan that finds nothing is
/// indistinguishable from one that cannot find anything (gotcha #413).
#[test]
fn the_liveness_marker_guard_catches_a_marker_moved_inside_the_match() {
    let planted = r#"
authed_msg = network_out_rx.recv() => {
    match msg {
        SwarmMessage::LayerResult(r) => {
            shared_state.metrics.note_dispatch(msg.kind_name());
        }
    }
}
"#;
    let (recv, note, matched) = marker_positions(planted);
    assert!(
        !(recv < note && note < matched),
        "a marker written inside an arm must not satisfy the ordering"
    );

    let correct = r#"
authed_msg = network_out_rx.recv() => {
    shared_state.metrics.note_dispatch(msg.kind_name());
    match msg {
        SwarmMessage::LayerResult(r) => {}
    }
}
"#;
    let (recv, note, matched) = marker_positions(correct);
    assert!(recv < note && note < matched, "the correct shape must pass");

    // And a marker deleted altogether is caught, not read as "nothing to check".
    let absent = r#"
authed_msg = network_out_rx.recv() => {
    match msg {}
}
"#;
    assert!(
        marker_positions(absent).1.is_none(),
        "a missing marker must be visible as missing"
    );
}

/// Every failure arm of the distributed decode loop asks whether the reply
/// FINISHED before it reports that it failed.
///
/// The loop has two of them — a peer's `NetworkFinishReason::Error` and a local
/// `Err` — and the one that is easy to forget is the peer's, which is exactly
/// the path `docs/FUTURE_WORK.md` #85 was reported on: a reply that reached the
/// model's context window came back as HTTP 400 blaming the caller's prompt for
/// a length the model chose, and on the non-streaming surface the whole reply
/// was discarded to say so.
///
/// Testing `length_finish_or_error` cannot establish this: a test that
/// exercises a helper cannot tell anyone it is CALLED (gotcha #601).
/// `may_salvage` marks each failure arm, so the counts must match — a scan over
/// the FUNCTION BODY rather than a window of N lines above each arm, because
/// the first version of this guard used 25 lines and the real code sat at 26
/// (`arch-guards-and-tests.md`: take the whole body, never a character window).
#[test]
fn every_failure_arm_of_the_decode_loop_asks_whether_the_reply_finished() {
    let src = std::fs::read_to_string(repo_root().join("src/inference/pipeline/distributed.rs"))
        .expect("distributed.rs");
    let body = fn_body(&src, "pub(super) async fn execute_distributed(")
        .expect("execute_distributed must still exist");
    let (arms, checks) = finish_checks_and_salvage_arms(body);
    assert!(
        arms >= 2,
        "expected both failure arms of the decode loop, found {arms} — the loop \
         was restructured and this guard no longer describes it"
    );
    assert_eq!(
        checks, arms,
        "{arms} failure arms but {checks} asked whether the reply simply reached \
         the context window first. An arm that skips it turns a finished reply \
         into a 400 blaming the caller"
    );

    // The five ALTERNATIVE coordinators are covered at their one choke point,
    // and that is not optional: the default distributed path is one of them
    // (`try_ngram_only_distributed` — a node holding nothing takes it for every
    // request), so a fix written only in the standard loop above left a streamed
    // chat ending on "Validation error: this conversation is 257 tokens" for a
    // 61-token prompt. Measured on a two-node rig before and after.
    let choke = fn_body(&src, "    async fn keeping_the_partial(")
        .expect("keeping_the_partial must still exist");
    assert!(
        choke.contains("length_finish_or_error("),
        "the choke point wrapping the five alternative coordinators must ask \
         whether the reply reached the context window — none of them asks for \
         itself"
    );
    assert!(
        choke.contains("finish_reason: Some(\"length\".to_string())"),
        "a STREAMED reply must get its terminal length event here, or \
         api::openai::streaming reads the missing finish as \"never streamed\" \
         and re-emits the whole reply as one delta (gotcha #414)"
    );

    // And the producer is wired, or the coordinator never sees the variant.
    let executor = std::fs::read_to_string(repo_root().join("src/inference/split/executor.rs"))
        .expect("executor.rs");
    assert!(
        executor.contains("window_overflow_is_a_finished_reply(seq_len, index_pos)")
            && executor.contains("SwarmError::ContextWindowReached"),
        "the context-window pre-flight must tell a finished reply apart from a \
         prompt that never fitted"
    );
}

/// `(failure arms, arms that asked whether the reply finished)` in one function
/// body. Separated so the self-test below can drive it on a source string that
/// is not on disk.
fn finish_checks_and_salvage_arms(body: &str) -> (usize, usize) {
    (
        body.matches("may_salvage(is_streaming").count(),
        body.matches("length_finish_or_error(").count(),
    )
}

/// The planted violation, kept — a scan that finds nothing is
/// indistinguishable from one that cannot find anything (gotcha #413).
#[test]
fn the_finish_check_guard_catches_an_arm_that_skips_it() {
    let one_arm_skips = r#"
    match outcome {
        Ok(r) => {
            let Some(err) = length_finish_or_error(err, produced) else { break; };
            if may_salvage(is_streaming, &generated_tokens) { break; }
        }
        Err(e) => {
            if may_salvage(is_streaming, &generated_tokens) { break; }
            return Err(e);
        }
    }
"#;
    assert_eq!(
        finish_checks_and_salvage_arms(one_arm_skips),
        (2, 1),
        "two arms, one check — the guard must see the difference"
    );

    let both_ask = r#"
    match outcome {
        Ok(r) => {
            let Some(err) = length_finish_or_error(err, produced) else { break; };
            if may_salvage(is_streaming, &generated_tokens) { break; }
        }
        Err(e) => {
            let Some(e) = length_finish_or_error(e, produced) else { break; };
            if may_salvage(is_streaming, &generated_tokens) { break; }
            return Err(e);
        }
    }
"#;
    let (arms, checks) = finish_checks_and_salvage_arms(both_ask);
    assert_eq!(arms, checks, "the correct shape must not fire");
    assert_eq!(arms, 2);
}

/// A hint is chosen by the error's TYPE, never by matching our own prose.
///
/// `error_hint_with_key` had an arm reading
/// `SwarmError::PipelineError(msg) if msg.contains("No node available for layer")`.
/// The scheduler stopped emitting that wording on 2026-08-10 — it says
/// "No reachable node holds …" now, through the typed `ModelIncompleteInSwarm`
/// — so the arm became unreachable and the 21 translations behind it were dead
/// weight. Nothing went red: the orphan guard above only checks that a key
/// APPEARS in `src/error.rs`, not that the arm can be reached, and a test
/// pinned to the phrase passed while no user could ever see the hint
/// (gotcha #295, the same trap that made `is_transient_remote_failure` miss a
/// producer whose words differed).
///
/// Matching an UPSTREAM provider's words is different and allowed: "quota",
/// "billing" and the rest come from OpenAI or Anthropic, are outside this
/// repo's control, and there is no type to read them from. The rule is only
/// that OUR OWN message text must never decide OUR OWN hint.
#[test]
fn a_hint_is_chosen_by_type_never_by_matching_our_own_prose() {
    let src = std::fs::read_to_string(repo_root().join("src/error.rs")).expect("error.rs");
    let body = fn_body(&src, "pub fn error_hint_with_key(").expect("error_hint_with_key");
    let offenders = hint_arms_matching_our_own_prose(body);
    assert!(
        offenders.is_empty(),
        "these hint arms pick a hint by matching a SwarmError's own message \
         text. That text is rewritten without anyone thinking about the hint, \
         and when it is the arm goes unreachable in silence — give the case its \
         own variant instead: {offenders:?}"
    );
}

/// Statements in `error_hint_with_key` that guard a `SwarmError` arm on the
/// contents of its own message. Separated so the self-test below can drive it
/// on a source string that is not on disk.
fn hint_arms_matching_our_own_prose(body: &str) -> Vec<String> {
    // Line-oriented rather than `statements()`: the arms of this match are
    // multi-line `Some((..))` expressions, and the statement joiner swallows
    // the whole match into one entry — the guard still fires, but its message
    // dumps half the function instead of naming the arm. A one-line lookahead
    // covers the only split rustfmt produces here, the guard on its own line.
    let lines: Vec<&str> = body.lines().collect();
    let mut out = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        if !line.contains("SwarmError::") {
            continue;
        }
        let joined = match lines.get(i + 1) {
            Some(next) => format!("{} {}", line.trim(), next.trim()),
            None => line.trim().to_string(),
        };
        // `if <something>.contains(` between the pattern and its `=>`.
        let Some(head) = joined.split("=>").next() else {
            continue;
        };
        if head.contains(" if ") && head.contains(".contains(") {
            let snippet: String = head.trim().chars().take(90).collect();
            out.push(format!("{}: {snippet}", i + 1));
        }
    }
    out
}

/// The planted violation, kept — a scan that finds nothing is
/// indistinguishable from one that cannot find anything (gotcha #413).
#[test]
fn the_hint_prose_guard_catches_an_arm_keyed_on_our_own_wording() {
    let planted = r#"
pub fn error_hint_with_key(err: &SwarmError) -> Option<(&'static str, &'static str)> {
    match err {
        SwarmError::PipelineError(msg) if msg.contains("No node available for layer") => Some((
            "pipeline_missing_layer",
            "...",
        )),
    }
}
"#;
    assert_eq!(
        hint_arms_matching_our_own_prose(planted).len(),
        1,
        "the guard must name an arm keyed on our own wording"
    );

    // An upstream provider's body is not our prose, and must not fire.
    let upstream = r#"
pub fn error_hint_with_key(err: &SwarmError) -> Option<(&'static str, &'static str)> {
    let lower = body.to_lowercase();
    let looks_like_quota = lower.contains("quota") || lower.contains("billing");
    match err {
        SwarmError::ProviderError { .. } if looks_like_quota => Some(("provider_quota", "...")),
    }
}
"#;
    assert!(
        hint_arms_matching_our_own_prose(upstream).is_empty(),
        "matching an upstream provider's words is allowed — there is no type to \
         read them from"
    );
}

/// **A memory budget is charged by the component that owns the memory, never by
/// summing the `split_models` metadata map.**
///
/// `split_models` holds `SplitModelEntry` values built by reading GGUF headers
/// off disk while scanning the models directory. No worker exists behind them
/// and no device memory has been allocated, so `estimated_vram_mb` is a
/// PREDICTION about a model that may never load. `ModelProcessPool` is the one
/// owner of both graphics and system memory — it admits, charges and reclaims —
/// so `vram_committed_mb` / `ram_committed_mb` are the only figures that fall
/// again when a worker unloads.
///
/// Measured on the live node 2026-09-17 (`docs/FUTURE_WORK.md` #55): the
/// auto-load budget reported `loaded_mb=5124` **eighteen seconds after boot
/// with zero workers spawned**, while the card held 2027 MiB and the pool's own
/// admission logged `committed_mb=1044` in the same second. The cap therefore
/// filled permanently in scan order, a node could locally serve only the first
/// card's-worth of models it happened to scan, and the scheduler called even a
/// 0.5B "does not fit our GPU" and delegated it to a peer.
///
/// The distinction was documented the whole time — the deleted helper called
/// itself "a registration figure, not a residency figure" and named
/// `vram_committed_mb` as the residency one — and the budget read the
/// registration figure anyway. A doc comment did not hold it; this does.
#[test]
fn a_memory_budget_is_charged_by_the_pool_never_by_the_metadata_map() {
    let state = std::fs::read_to_string("src/daemon/state/mod.rs").expect("read state/mod.rs");
    let body = method_body(&state, "    pub fn committed_memory_mb(")
        .expect("committed_memory_mb was renamed — re-point this guard");

    for owner in ["vram_committed_mb", "ram_committed_mb"] {
        assert!(
            body.contains(owner),
            "committed_memory_mb must ask `ModelProcessPool::{owner}` — the pool \
             is what actually holds the memory, and its figure comes back down \
             when a worker unloads"
        );
    }

    for path in rust_sources_under("src") {
        let src = std::fs::read_to_string(&path).expect("read source");
        for (line, stmt) in statements(&src) {
            let summed = stmt.contains(".sum()") || stmt.contains(".sum::");
            assert!(
                !(summed && stmt.contains("estimated_vram_mb")),
                "{}:{line}: a budget summed over `estimated_vram_mb` charges \
                 GGUF headers read at scan time for memory nothing holds — it \
                 fills in scan order and never falls (FUTURE_WORK #55). Ask \
                 `SharedState::committed_memory_mb`, which reads the pool.\n  {stmt}",
                path.display()
            );
        }
    }
}

/// The guard above must actually be able to fire, including on the wrapped
/// shape rustfmt produces for a chain this long. Planted violation, per
/// `.claude/rules/arch-guards-and-tests.md` § "A source-scanning guard is only as good
/// as the spellings it knows".
#[test]
fn the_metadata_budget_guard_catches_a_sum_rustfmt_has_wrapped() {
    let planted = "fn committed(&self) -> u64 {\n\
        \x20   self.split_models\n\
        \x20       .iter()\n\
        \x20       .map(|e| e.value().estimated_vram_mb)\n\
        \x20       .sum()\n\
        }\n";

    let caught = statements(planted).into_iter().any(|(_, stmt)| {
        (stmt.contains(".sum()") || stmt.contains(".sum::")) && stmt.contains("estimated_vram_mb")
    });
    assert!(
        caught,
        "the statement scanner must rejoin a wrapped iterator chain — this is \
         exactly the shape the deleted helper had, and a guard that only sees \
         it on one line would never have fired on the real code"
    );

    // Null control: reading ONE entry's estimate is ordinary and must not fire.
    let innocent = "fn one(&self) -> u64 {\n\
        \x20   self.entry.estimated_vram_mb\n\
        }\n";
    let fired = statements(innocent).into_iter().any(|(_, stmt)| {
        (stmt.contains(".sum()") || stmt.contains(".sum::")) && stmt.contains("estimated_vram_mb")
    });
    assert!(
        !fired,
        "a guard that fires on any mention of the field would forbid reading an \
         entry at all"
    );
}

/// Every `if !admitted { … }` block in a source file, with its line number and
/// its whole body — brace-matched, never a character window
/// (`.claude/rules/arch-guards-and-tests.md`).
fn admission_refusal_blocks(src: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    let mut from = 0usize;
    while let Some(hit) = src[from..].find("if !admitted {") {
        let at = from + hit;
        let line = src[..at].matches('\n').count() + 1;
        let open = at + src[at..].find('{').expect("the needle carries its brace");
        let mut depth = 0usize;
        let mut end = open;
        for (i, ch) in src[open..].char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        end = open + i;
                        break;
                    }
                }
                _ => {}
            }
        }
        out.push((line, src[open..=end].to_string()));
        from = end.max(at + 1);
    }
    out
}

/// **Report #019, on the path it was never fixed on.** This node's own memory
/// budget refusing a load is the ONE local failure the router re-plans
/// (`router::local_memory_refused_the_load`), and it can only recognise it by
/// TYPE — `LocalMemoryUnavailable` deliberately shares `ServiceUnavailable`'s
/// wording so a PEER refusing for memory keeps being read as a peer.
///
/// `get_or_spawn`'s refusal was given the variant when it was introduced
/// (`1b99ad14`, v0.3.163). `charge_additional_segment`'s — the GROWTH path, and
/// the common case on a swarm node — was written three days earlier
/// (`0ff4fc30`, v0.3.154) and kept `ServiceUnavailable`. So a node that had
/// served one segment of a model for a peer, and was then asked for the whole
/// model, was refused by its own budget, earned no re-plan, recorded no
/// `note_local_memory_refusal`, and answered 503 for a model the swarm had nine
/// holders for. Measured on the live node 2026-09-20 against v0.3.192.
#[test]
fn an_admission_refusal_is_the_variant_the_router_re_plans() {
    let src =
        std::fs::read_to_string("src/inference/process_pool.rs").expect("read process_pool.rs");
    let blocks = admission_refusal_blocks(&src);
    assert!(
        blocks.len() >= 2,
        "the admission sites are spelled differently now — re-point this guard \
         (found {} `if !admitted` blocks)",
        blocks.len()
    );

    let mut refusals = 0;
    for (line, body) in blocks {
        // The arms that demote to the processor rather than refuse return no
        // error at all, and are not what this guard is about. Matched on
        // `return Err(` alone, not `return Err(SwarmError::`: since 2026-09-27
        // the growth refusal returns the variant inside `GrowthRefused` (so
        // `grow_worker` can reclaim or respawn before giving it up), and a
        // needle naming the old spelling counted one refusal where there are
        // two — the "spellings it knows" trap, caught here only because the
        // count below is exact.
        if !body.contains("return Err(") {
            continue;
        }
        refusals += 1;
        assert!(
            !body.contains("SwarmError::ServiceUnavailable"),
            "process_pool.rs:{line}: this node's own memory budget refusing is \
             `LocalMemoryUnavailable`, never `ServiceUnavailable` — the router \
             re-plans the first and reads the second as a PEER that could not \
             serve, so the request 503s with holders available (report #019)"
        );
        assert!(
            body.contains("SwarmError::LocalMemoryUnavailable"),
            "process_pool.rs:{line}: an admission refusal must name \
             `LocalMemoryUnavailable` so the router can re-plan it"
        );
    }
    assert_eq!(
        refusals, 3,
        "expected the three admission refusals — the spawn-time one, the \
         growth-time one, and a split growth's processor share \
         (`charge_segment_as_split`, #265). A change in that count means this \
         guard is looking at different code than it was written for"
    );
}

/// The guard above must fire on the shape the defect actually had, and must not
/// read a demotion arm as a refusal. Planted violation, per
/// `.claude/rules/arch-guards-and-tests.md` § "A source-scanning guard is only
/// as good as the spellings it knows".
#[test]
fn the_admission_refusal_guard_catches_the_wrong_variant() {
    let planted = "        let admitted = self.admit_to_gpu(model_id, delta_mb);\n\
        \x20       if !admitted {\n\
        \x20           return Err(SwarmError::ServiceUnavailable(format!(\n\
        \x20               \"{} layers of {} need more than this node has left\",\n\
        \x20               layers, model_id.0,\n\
        \x20           )));\n\
        \x20       }\n";
    let blocks = admission_refusal_blocks(planted);
    assert_eq!(
        blocks.len(),
        1,
        "the block finder must see the planted refusal"
    );
    assert!(
        blocks[0].1.contains("SwarmError::ServiceUnavailable"),
        "and must hand the guard the body carrying the wrong variant — a finder \
         that returned an empty body would keep the guard green for ever"
    );

    // Null control: a demotion arm refuses nothing and must not be read as a
    // refusal, or the guard would forbid falling back to the processor.
    let innocent = "        if !admitted {\n\
        \x20           self.place_on_cpu(model_id);\n\
        \x20       }\n";
    let blocks = admission_refusal_blocks(innocent);
    assert_eq!(blocks.len(), 1, "the arm is still found...");
    assert!(
        !blocks[0].1.contains("return Err("),
        "...but carries no refusal, so the guard skips it"
    );

    // The growth path's spelling: the variant travels inside `GrowthRefused`.
    // A wrong variant there must be seen exactly as the bare one is.
    let wrapped = "        if !admitted {\n\
        \x20           return Err(GrowthRefused {\n\
        \x20               needed_mb: net_mb,\n\
        \x20               on_gpu,\n\
        \x20               error: SwarmError::ServiceUnavailable(format!(\"short\")),\n\
        \x20           });\n\
        \x20       }\n";
    let blocks = admission_refusal_blocks(wrapped);
    assert_eq!(blocks.len(), 1);
    assert!(
        blocks[0].1.contains("return Err(")
            && blocks[0].1.contains("SwarmError::ServiceUnavailable"),
        "a wrapped refusal is a refusal, and its wrong variant is in the body the guard reads"
    );
}

/// **Both inference outages withdraw through ONE predicate, and the stall
/// threshold is one constant.**
///
/// Two unrelated failures make this node useless for inference while leaving it
/// answering its own health checks normally: the graphics stack dying under a
/// running daemon (`docs/FUTURE_WORK.md` #89 — no worker of any kind starts,
/// because the binary links `libcuda`), and the message dispatcher going deaf
/// (#90 — nothing inbound arrives at all, observed for 45 minutes).
///
/// They arrived as separate findings and it would have been natural to give
/// each its own withdrawal. That is the defect this repo repeats most: one
/// invariant implemented per path, where fixing the path in the bug report
/// leaves the others broken. Here the shared invariant is *what this node tells
/// the swarm about itself*, and two writers of it could advertise different
/// things on the same broadcast.
///
/// So `SharedState::inference_outage` is the single answer, and
/// `can_serve_inference` is set from it — never by re-deriving either cause at
/// the capability site. The threshold is shared for the same reason: the log
/// line that names a stall and the withdrawal that acts on it must not disagree
/// about when it began.
#[test]
fn both_inference_outages_withdraw_through_one_predicate() {
    let monitor = std::fs::read_to_string("src/health/monitor.rs").expect("read monitor.rs");
    let body = method_body(&monitor, "    async fn broadcast_capabilities(")
        .expect("broadcast_capabilities was renamed — re-point this guard");

    assert!(
        body.contains("inference_outage()"),
        "broadcast_capabilities must ask `SharedState::inference_outage` — it \
         is the single answer to whether this node can run a request, and both \
         FUTURE_WORK #89 and #90 depend on it giving ONE answer"
    );

    let setter = statements(body)
        .into_iter()
        .find(|(_, s)| s.contains("can_serve_inference:"))
        .map(|(_, s)| s)
        .expect("broadcast_capabilities must set `can_serve_inference`");
    assert!(
        setter.contains("outage"),
        "`can_serve_inference` must be set from the predicate's answer, not \
         re-derived. A second derivation here is how the graphics-stack case \
         and the dispatcher case come to advertise different things about the \
         same node.\n  {setter}"
    );

    // The threshold lives with the predicate, so the reader that REPORTS a
    // stall and the one that acts on it cannot disagree about when it began.
    // Scoped to that method: other durations in this file are unrelated, and a
    // whole-file scan for the literal caught `WSL_FIREWALL_GRACE` on the first
    // run — a guard that fires on a neighbour teaches the next person to widen
    // an exemption rather than fix a defect.
    let stall = method_body(&monitor, "    fn report_dispatcher_stall(")
        .expect("report_dispatcher_stall was renamed — re-point this guard");
    assert!(
        stall.contains("DISPATCH_STALL_AFTER"),
        "report_dispatcher_stall must read `daemon::state::DISPATCH_STALL_AFTER`"
    );
    for (line, stmt) in statements(stall) {
        assert!(
            !stmt.contains("from_secs("),
            "src/health/monitor.rs:{line}: a duration literal inside \
             report_dispatcher_stall is a second stall threshold — the log line \
             and the capability withdrawal would then start at different \
             times.\n  {stmt}"
        );
    }

    let state = std::fs::read_to_string("src/daemon/state/mod.rs").expect("read state/mod.rs");
    assert!(
        state.contains("pub const DISPATCH_STALL_AFTER"),
        "DISPATCH_STALL_AFTER must stay defined beside `inference_outage`, \
         which is its other reader"
    );
}

/// The guard above must be able to fire on a re-derivation, not merely on the
/// absence of a call. Planted violation, per `.claude/rules/arch-guards-and-tests.md` §
/// "A source-scanning guard is only as good as the spellings it knows".
#[test]
fn the_outage_guard_catches_a_re_derived_withdrawal() {
    let planted = "impl HealthMonitor {\n\
        \x20   async fn broadcast_capabilities(&mut self) {\n\
        \x20       let outage = self.shared_state.inference_outage();\n\
        \x20       let cap = NodeCapability {\n\
        \x20           can_serve_inference: !crate::daemon::gpu_support::gpu_runtime_has_failed(),\n\
        \x20       };\n\
        \x20   }\n\
        }\n";
    let body = method_body(planted, "    async fn broadcast_capabilities(")
        .expect("the extractor must find the method");

    // The presence half passes — the call IS there — which is exactly why the
    // guard cannot rest on it.
    assert!(body.contains("inference_outage()"));

    let setter = statements(body)
        .into_iter()
        .find(|(_, s)| s.contains("can_serve_inference:"))
        .map(|(_, s)| s)
        .expect("the scanner must see the setter");
    assert!(
        !setter.contains("outage"),
        "the planted re-derivation must be caught: it calls the predicate and \
         then ignores it, which is the shape a second withdrawal would take"
    );

    // Null control: the real shape must satisfy the same check.
    let correct = "impl HealthMonitor {\n\
        \x20   async fn broadcast_capabilities(&mut self) {\n\
        \x20       let outage = self.shared_state.inference_outage();\n\
        \x20       let cap = NodeCapability {\n\
        \x20           can_serve_inference: outage.is_none(),\n\
        \x20       };\n\
        \x20   }\n\
        }\n";
    let ok_body = method_body(correct, "    async fn broadcast_capabilities(").unwrap();
    let ok_setter = statements(ok_body)
        .into_iter()
        .find(|(_, s)| s.contains("can_serve_inference:"))
        .map(|(_, s)| s)
        .expect("the scanner must see the correct setter too");
    assert!(
        ok_setter.contains("outage"),
        "a guard that cannot pass on correct code is not a guard"
    );
}

/// Does this statement CONSTRUCT a `PipelineError`, as opposed to matching one?
///
/// `matches!(err, SwarmError::PipelineError(_))` in a test is legitimate — it
/// asks a question about a value. Only a construction puts the wrong hint in
/// front of a reader. The discriminator is the binding: a construction is
/// followed by a payload (`"..."`, `format!`, an identifier), a pattern by `_)`.
fn constructs_pipeline_error(stmt: &str) -> bool {
    const NEEDLE: &str = "SwarmError::PipelineError(";
    stmt.match_indices(NEEDLE)
        .any(|(i, _)| !stmt[i + NEEDLE.len()..].starts_with("_)"))
}

/// **A failure during EXECUTION is ours or it is named; it is never the routing
/// search's internal signal.**
///
/// `SwarmError::PipelineError` is what the route planner returns to itself. The
/// rung walker in `assemble_pipeline_for` catches each one and tries the next
/// bound, and `greedy_assign` catches its own capacity refusal and re-runs
/// unbounded — so those producers are control flow and never reach a caller.
///
/// Three execution-path failures were filed under the same variant and DID
/// reach callers: "Pipeline has no segments", "Pipeline completed without
/// producing a result" and "Response channel dropped". All three are this
/// node's own machinery, and all three inherited `PipelineError`'s hint —
/// *"the model is missing a piece, fetch it with `swarmllm get-model <name>
/// --all`"* — which names a condition none of them is. A reader following it
/// could not be helped by it, which is gotcha #295's family and the reason
/// `docs/FUTURE_WORK.md` #86 exists. They are `SwarmError::Internal` now, which
/// carries no hint by design: there is nothing a reader can do about our bug.
///
/// The line this guard draws is the directory, because it matches the meaning:
/// `inference/scheduler/` PLANS a route and may signal to itself;
/// `inference/pipeline/` RUNS one, and a failure there has a real cause that
/// deserves its own name.
#[test]
fn an_execution_failure_is_never_the_route_planners_internal_signal() {
    for path in rust_sources_under("src/inference/pipeline") {
        let src = std::fs::read_to_string(&path).expect("read source");
        for (line, stmt) in statements(&src) {
            assert!(
                !constructs_pipeline_error(&stmt),
                "{}:{line}: `PipelineError` is the ROUTE PLANNER's signal to \
                 itself — the rung walker and `greedy_assign` both catch it and \
                 retry, so nothing here is expecting it. Raising it while \
                 EXECUTING hands the caller a hint telling them to fetch a \
                 missing model part, whatever actually went wrong \
                 (FUTURE_WORK #86). Use `Internal` when it is ours, or give the \
                 failure its own variant.\n  {stmt}",
                path.display()
            );
        }
    }

    // And the planner still owns it — if this goes to zero the variant is dead
    // and should be removed outright rather than left as a trap.
    let planner: usize = rust_sources_under("src/inference/scheduler")
        .iter()
        .map(|p| {
            std::fs::read_to_string(p)
                .expect("read source")
                .matches("SwarmError::PipelineError(")
                .count()
        })
        .sum();
    assert!(
        planner > 0,
        "no producer left in the route planner: `PipelineError` is now dead and \
         should be deleted, along with its `classify_error` arm and its \
         `pipeline_generic` hint in 21 locales"
    );
}

/// The guard above must fire on the shape it forbids, including across the line
/// break rustfmt puts in a long `return Err(...)`. Planted violation, per
/// `.claude/rules/arch-guards-and-tests.md` § "A source-scanning guard is only as good
/// as the spellings it knows".
#[test]
fn the_execution_failure_guard_catches_a_wrapped_pipeline_error() {
    let planted = "fn run(&self) -> Result<(), SwarmError> {\n\
        \x20   return Err(SwarmError::PipelineError(\n\
        \x20       \"Pipeline has no segments\".to_string(),\n\
        \x20   ));\n\
        }\n";
    let caught = statements(planted)
        .into_iter()
        .any(|(_, s)| constructs_pipeline_error(&s));
    assert!(
        caught,
        "the statement scanner must rejoin the wrapped `return Err(` that \
         rustfmt produces — every one of the three real sites had that shape, \
         so a guard blind to it would have caught none of them"
    );

    // Null control: the replacement must not trip it.
    let fixed = "fn run(&self) -> Result<(), SwarmError> {\n\
        \x20   return Err(SwarmError::Internal(\n\
        \x20       \"Pipeline has no segments\".to_string(),\n\
        \x20   ));\n\
        }\n";
    assert!(
        !statements(fixed)
            .into_iter()
            .any(|(_, s)| constructs_pipeline_error(&s)),
        "a guard that cannot pass on the corrected code is not a guard"
    );

    // And asking whether a value IS one is not producing one. This is what the
    // guard caught on its first run — a test in `pipeline/local.rs` pinning the
    // old variant — and silencing it by exempting the file would have left the
    // rule unable to see a real construction beside it.
    assert!(
        !constructs_pipeline_error("assert!(matches!(err, SwarmError::PipelineError(_)));"),
        "matching on the variant is legitimate; only building one misleads a reader"
    );
}

/// **The pipeline's segment count is read live, never cached across the forward
/// loop — because `is_last` decides which segment SAMPLES.**
///
/// A failover can replace one segment with several, when no single stand-in
/// holds the failed range but a few cover it between them
/// (`docs/FUTURE_WORK.md` #17). It splices them into the assignment so the
/// replacement survives into every later decode step.
///
/// `forward_through_segments` used to take `self.assignment.segments.len()`
/// once, before its loop. Nothing spliced, so it was never stale — but with a
/// splice it is wrong for the rest of THAT forward in two places, and the
/// second one is silent:
///
/// * the loop bound, so the spliced-in tail is never run;
/// * `is_last`, which decides which segment samples and carries `generated_ids`.
///   Off by one, a middle segment ends the pipeline and the reply is quietly
///   not the model's. Nothing errors and nothing warns — the same shape as the
///   KV-context loss that `failover_can_restore_state` exists to refuse.
///
/// Later tokens were always fine, because the function re-enters per forward.
/// Only the forward that failed over could see the stale value, which is
/// exactly the reading that would survive casual testing.
#[test]
fn the_pipelines_segment_count_is_never_cached_across_the_forward_loop() {
    let src = std::fs::read_to_string("src/inference/pipeline/distributed.rs")
        .expect("read distributed.rs");
    let body = method_body(
        &src,
        "    pub(super) async fn forward_through_segments_inner(",
    )
    .expect("forward_through_segments_inner was renamed — re-point this guard");

    for (line, stmt) in statements(body) {
        // A binding that snapshots the length, e.g. `let num_segments =
        // self.assignment.segments.len();`. Comparing against it directly is
        // what the loop does and is fine; storing it is what goes stale.
        let binds_len = stmt.trim_start().starts_with("let ")
            && stmt.contains("segments.len()")
            && !stmt.contains("==")
            && !stmt.contains("<");
        assert!(
            !binds_len,
            "src/inference/pipeline/distributed.rs:{line}: the segment count \
             must be read live. A failover can splice one segment into several \
             part-way through this loop, and a cached count then names the \
             wrong segment as last — which is the one that samples.\n  {stmt}"
        );
    }

    assert!(
        body.contains("let is_last = idx == self.assignment.segments.len() - 1;"),
        "`is_last` must be computed from the live segment count"
    );
}

/// The guard above must fire on the binding it forbids and pass on the live
/// read that replaced it. Planted violation, per `.claude/rules/arch-guards-and-tests.md`
/// § "A source-scanning guard is only as good as the spellings it knows".
#[test]
fn the_segment_count_guard_catches_a_cached_length() {
    let binds = |stmt: &str| {
        stmt.trim_start().starts_with("let ")
            && stmt.contains("segments.len()")
            && !stmt.contains("==")
            && !stmt.contains("<")
    };

    assert!(
        binds("let num_segments = self.assignment.segments.len();"),
        "the exact shape this replaced must be caught"
    );
    // rustfmt wraps a longer one; `statements` rejoins it, so the guard sees
    // the same single line and must still catch it.
    let wrapped = "        let num_segments =\n            self.assignment.segments.len();\n";
    assert!(
        statements(wrapped).into_iter().any(|(_, s)| binds(&s)),
        "a wrapped binding is the same defect and must not slip through"
    );

    // Null controls: the live comparisons the loop actually uses must pass.
    assert!(
        !binds("let is_last = idx == self.assignment.segments.len() - 1;"),
        "comparing against the live length is the fix, not the defect"
    );
    assert!(
        !binds("while idx < self.assignment.segments.len() {"),
        "the live loop bound must not be flagged"
    );
}

/// The gossip byte counters must come from the SAME `libp2p-gossipsub` libp2p
/// itself uses.
///
/// `libp2p-gossipsub` is a direct dependency of this crate for one reason: to
/// switch on its `metrics` feature, which the `libp2p` facade's own `metrics`
/// feature does NOT enable. That is the only way the announcement half of this
/// node's traffic can be measured rather than inferred by elimination, which is
/// what two field reports had to do (2026-09-11, 2026-09-20).
///
/// The hazard is that the direct requirement and libp2p's drift apart. Cargo
/// would then build **two** copies, `libp2p` would register its counters into
/// one and `network::bandwidth::GossipMeter` would read the other — and the
/// failure has no symptom: the split simply reads absent, which is also what a
/// node that has sent no gossip yet reads (gotcha #582). A version bump is the
/// likely trigger, which is exactly when nobody is looking at this.
///
/// Reads the RESOLVED tree rather than the requirement text, because it is the
/// resolution that decides how many copies exist.
///
/// ⚠ **What planting the violation actually showed (2026-09-21).** Pinning the
/// direct requirement BACKWARDS (`0.49` → `0.48`) does not produce two copies:
/// cargo refuses to resolve at all, because the older minor has no `metrics`
/// feature — *"`libp2p-gossipsub` does not have that feature"*. So a backward
/// drift is already loud and this guard is not what catches it.
///
/// **The case it exists for is the FORWARD one**: `libp2p` bumps to a newer
/// gossipsub while this requirement stays put. Both carry `metrics`, both
/// resolve, and cargo builds two copies — silently. That case cannot be planted
/// today because no such version exists yet, which is precisely why the guard
/// is written now rather than when the bump lands.
#[test]
fn the_gossip_counters_come_from_the_same_crate_libp2p_uses() {
    let out = std::process::Command::new(env!("CARGO"))
        .args(["metadata", "--format-version", "1"])
        .current_dir(repo_root())
        .output()
        .expect("cargo metadata");
    assert!(out.status.success(), "cargo metadata failed");
    let meta: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("cargo metadata is not JSON");

    let versions: std::collections::BTreeSet<String> = meta["packages"]
        .as_array()
        .expect("packages array")
        .iter()
        .filter(|p| p["name"].as_str() == Some("libp2p-gossipsub"))
        .filter_map(|p| p["version"].as_str().map(str::to_string))
        .collect();

    assert_eq!(
        versions.len(),
        1,
        "the resolved tree has {} copies of libp2p-gossipsub ({:?}). libp2p registers \
         its gossip counters into one and `network::bandwidth::GossipMeter` reads the \
         other, so the per-topic traffic split goes SILENTLY ABSENT. Align the direct \
         requirement in Cargo.toml with whatever libp2p pins. (To confirm this guard \
         still fires, set that requirement to an older minor and re-run.)",
        versions.len(),
        versions
    );
}

/// The resolved packages named `name` that are NOT the vendored copy under
/// `vendor/<name>` — `(version, source)` of each. Pure, so the planted
/// violation below can check it.
fn copies_outside_vendor(packages: &[serde_json::Value], name: &str) -> Vec<String> {
    let vendored = format!("vendor/{name}/Cargo.toml");
    packages
        .iter()
        .filter(|p| p["name"].as_str() == Some(name))
        .filter(|p| {
            !p["source"].is_null()
                || !p["manifest_path"]
                    .as_str()
                    .unwrap_or("")
                    .replace('\\', "/")
                    .ends_with(&vendored)
        })
        .map(|p| format!("{} from {}", p["version"], p["source"]))
        .collect()
}

/// The resolved tree, as `cargo metadata` lists its packages.
fn resolved_packages() -> Vec<serde_json::Value> {
    let out = std::process::Command::new(env!("CARGO"))
        .args(["metadata", "--format-version", "1"])
        .current_dir(repo_root())
        .output()
        .expect("cargo metadata");
    assert!(out.status.success(), "cargo metadata failed");
    let meta: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("cargo metadata is not JSON");
    meta["packages"].as_array().expect("packages array").clone()
}

/// Gossip runs on the vendored `libp2p-gossipsub`, which tells a peer our
/// subscriptions again when it reconnects beside an old connection — the
/// connection a peer that restarted leaves behind until it times out. Upstream
/// tells only the first connection, so a restarted peer dropped our GRAFTs and
/// its gossip reached nobody holding such a connection (2026-11-05: an
/// updated computer's location and figures stayed at its first second on
/// every peer). The patch adds no API, so a `libp2p` needing a newer gossipsub
/// would leave it unused with only cargo's "patch was not used" warning.
#[test]
fn gossip_runs_on_the_vendored_copy_that_tells_a_reconnected_peer_our_subscriptions() {
    let packages = resolved_packages();
    let outside = copies_outside_vendor(&packages, "libp2p-gossipsub");
    assert!(
        outside.is_empty(),
        "libp2p-gossipsub resolves outside vendor/libp2p-gossipsub: {outside:?}. Re-vendor \
         the gossipsub `libp2p` now requires and carry `send_our_subscriptions` over \
         (vendor/libp2p-gossipsub/src/behaviour.rs, its CHANGELOG's SwarmLLM entry)."
    );
    assert!(
        packages
            .iter()
            .any(|p| p["name"].as_str() == Some("libp2p-gossipsub")),
        "no libp2p-gossipsub in the resolved tree at all — this guard is reading the wrong tree"
    );
    let behaviour =
        std::fs::read_to_string(repo_root().join("vendor/libp2p-gossipsub/src/behaviour.rs"))
            .expect("vendor/libp2p-gossipsub/src/behaviour.rs");
    assert!(
        behaviour
            .matches("self.send_our_subscriptions(peer_id)")
            .count()
            >= 2,
        "the vendored gossipsub no longer tells a reconnected peer our subscriptions on both \
         events (a connection opening beside another, one closing beside another)"
    );
    // The backported PRUNE fix (rust-libp2p PR #6707): `cargo audit` still names
    // 0.49.5 for RUSTSEC-2026-0534, which CI ignores because the fix is here.
    let prune = behaviour
        .find("fn handle_prune(")
        .expect("the vendored gossipsub has a handle_prune");
    let body_end = behaviour[prune + 1..]
        .find("\n    fn ")
        .map_or(behaviour.len(), |e| prune + 1 + e);
    assert!(
        behaviour[prune..body_end].contains("if !self.mesh.contains_key(&topic_hash) {"),
        "the vendored gossipsub no longer skips a PRUNE for a topic never joined \
         (RUSTSEC-2026-0534, rust-libp2p PR #6707) — SECURITY.md and CI's audit treat it as \
         fixed here; carry the fix over or stop ignoring the advisory"
    );
}

/// Every advisory CI's `cargo audit` ignores is explained in SECURITY.md §
/// "Known accepted advisories", and every one listed there is ignored: an
/// ignore nobody explained hides a finding, and a row nobody ignores is stale
/// (2026-11-13, seven new advisories found only by running the audit by hand).
#[test]
fn every_ignored_advisory_is_explained_in_security_md() {
    let read = |path: &str| {
        std::fs::read_to_string(repo_root().join(path)).unwrap_or_else(|e| panic!("{path}: {e}"))
    };
    let ignored: std::collections::BTreeSet<String> = read(".github/workflows/ci.yml")
        .split("--ignore ")
        .skip(1)
        .filter_map(|rest| rest.split_whitespace().next())
        .map(str::to_string)
        .collect();
    let mut explained = std::collections::BTreeSet::new();
    for row in read("SECURITY.md")
        .lines()
        .filter(|l| l.starts_with("| RUSTSEC-"))
    {
        let ids = row.split('|').nth(1).expect("a table row's first cell");
        let mut prefix = String::new();
        for id in ids.split(',').map(str::trim) {
            if let Some(number) = id.strip_prefix('-') {
                explained.insert(format!("{prefix}-{number}"));
            } else {
                prefix = id
                    .rsplit_once('-')
                    .expect("RUSTSEC-YYYY-NNNN")
                    .0
                    .to_string();
                explained.insert(id.to_string());
            }
        }
    }
    assert!(
        !ignored.is_empty(),
        "no `--ignore` found in ci.yml — the guard reads the wrong file"
    );
    let unexplained: Vec<_> = ignored.difference(&explained).collect();
    let stale: Vec<_> = explained.difference(&ignored).collect();
    assert!(
        unexplained.is_empty() && stale.is_empty(),
        "ci.yml ignores advisories SECURITY.md does not explain: {unexplained:?}; SECURITY.md \
         lists advisories ci.yml no longer ignores: {stale:?}"
    );
}

/// Every rayon pool in this binary — candle's, the decode pool, the prompt
/// pool — must run on the vendored `rayon-core`, whose idle workers spin
/// before they sleep (FUTURE_WORK #137: 8-thread processor decode 172 →
/// 123-127 ms a token). `[patch.crates-io]` only applies while the vendored
/// version satisfies what `rayon` asks for; a `rayon` needing a newer
/// `rayon-core` makes cargo print "patch was not used" and build the registry
/// copy — the speed goes and nothing fails. This does.
#[test]
fn rayon_core_is_the_vendored_copy_that_spins_before_sleeping() {
    let packages = resolved_packages();
    let outside = copies_outside_vendor(&packages, "rayon-core");
    assert!(
        outside.is_empty(),
        "rayon-core resolves outside vendor/rayon-core: {outside:?}. The vendored copy's \
         idle-worker spin is what keeps small decode regions from paying a wake per worker \
         (FUTURE_WORK #137) — re-vendor the rayon-core that `rayon` now requires and carry \
         the `spin_budget` patch over (vendor/rayon-core/src/sleep/mod.rs)."
    );
    assert!(
        packages
            .iter()
            .any(|p| p["name"].as_str() == Some("rayon-core")),
        "no rayon-core in the resolved tree at all — this guard is reading the wrong tree"
    );
    let sleep = std::fs::read_to_string(repo_root().join("vendor/rayon-core/src/sleep/mod.rs"))
        .expect("vendor/rayon-core/src/sleep/mod.rs");
    assert!(
        sleep.contains("fn spin_budget()") && sleep.contains("SWARMLLM_RAYON_SPIN_US"),
        "the vendored rayon-core no longer carries the idle-worker spin (`spin_budget`)"
    );
}

/// Every QUIC connection runs on the vendored `quinn-proto`, whose stream assembler
/// merges each run of contiguous data into one buffer and lets the gaps it keeps grow
/// with the data buffered (quinn-rs/quinn PR #2976, issue #2955). Upstream 0.11.18-19
/// keep the data behind ONE lost packet as alternating pieces and close the connection
/// "too many gaps in stream buffer" past 1,024 of them — a split's 12.9 MB prompt pass to
/// Australia lost its reply that way (FUTURE_WORK #429). The patch adds no API, so a
/// `quinn` needing a newer `quinn-proto` would leave it unused with only a warning.
#[test]
fn quic_runs_on_the_vendored_quinn_proto_that_keeps_a_lossy_stream() {
    let packages = resolved_packages();
    let outside = copies_outside_vendor(&packages, "quinn-proto");
    assert!(
        outside.is_empty(),
        "quinn-proto resolves outside vendor/quinn-proto: {outside:?}. If that release \
         carries quinn PR #2976 (\"bound assembler gaps by the data buffered\"), drop the \
         vendored copy and this guard; otherwise re-vendor it and carry the assembler patch \
         over (vendor/quinn-proto/src/connection/assembler.rs, `push_merged`, `max_spans`)."
    );
    assert!(
        packages
            .iter()
            .any(|p| p["name"].as_str() == Some("quinn-proto")),
        "no quinn-proto in the resolved tree at all — this guard is reading the wrong tree"
    );
    let assembler =
        std::fs::read_to_string(repo_root().join("vendor/quinn-proto/src/connection/assembler.rs"))
            .expect("vendor/quinn-proto/src/connection/assembler.rs");
    assert!(
        assembler.contains("fn push_merged(")
            && assembler.contains("fn max_spans(")
            && assembler.contains("self.defragment(start) > max_spans(self.buffered)"),
        "the vendored quinn-proto no longer merges contiguous data or scales its gap limit \
         with the data buffered (quinn PR #2976)"
    );
    // The second patch (#762): small messages sent twice on a line that loses packets, a probe
    // that carries data. The build fails without its `TransportConfig::early_copies`; these are
    // the parts it would compile without.
    let read = |f: &str| {
        std::fs::read_to_string(
            repo_root()
                .join("vendor/quinn-proto/src/connection")
                .join(f),
        )
        .unwrap_or_else(|e| panic!("{f}: {e}"))
    };
    let connection = read("mod.rs");
    for call in [
        "self.queue_early_copy(now)",
        "self.probe_with_data();",
        ".settled(newly_acked.elts().count(), false)",
        "self.early_copies.settled(lost_packets.len(), true)",
    ] {
        assert!(
            connection.contains(call),
            "the vendored quinn-proto no longer calls `{call}` (early_copies.rs, #762)"
        );
    }
    assert!(
        read("send_buffer.rs").contains("fn is_in_flight(")
            && read("packet_builder.rs").contains("early_copies.on_sent("),
        "the vendored quinn-proto no longer keeps a copy from outliving its original (#762)"
    );
    // The third (#642): BBR's window and pace follow the rate measured on the line. All of it
    // compiles away unnoticed with a fresh upstream copy.
    let bbr =
        std::fs::read_to_string(repo_root().join("vendor/quinn-proto/src/congestion/bbr/mod.rs"))
            .expect("vendor/quinn-proto/src/congestion/bbr/mod.rs");
    assert!(
        bbr.contains("self.line_loss.is_lossy(now)")
            && bbr.contains("fn pacing_rate(&self) -> Option<u64>")
            && !bbr.contains("self.cwnd_gain < target_window")
            && bbr.contains(".contradicts(now, self.min_rtt")
            && !bbr.contains("= rtt.min()")
            && connection.contains("self.path.pacing_window()"),
        "the vendored quinn-proto's BBR grows its window without limit again, or paces a transfer \
         by it: a part upload then loses a quarter of its packets; or its window is made for the \
         shortest the path ever was, and a path that becomes longer crawls (docs/invariants/network.md \
         § \"A transfer is paced at the rate measured on the line\")"
    );
}

/// The planted violation: a registry copy beside (or instead of) the vendored
/// one is reported, the vendored one alone is not — for each crate asked about.
#[test]
fn the_vendored_crate_guard_sees_a_registry_copy() {
    let gossip_vendored = serde_json::json!({
        "name": "libp2p-gossipsub", "version": "0.49.5", "source": null,
        "manifest_path": "/repo/vendor/libp2p-gossipsub/Cargo.toml"
    });
    let gossip_registry = serde_json::json!({
        "name": "libp2p-gossipsub", "version": "0.49.6",
        "source": "registry+https://github.com/rust-lang/crates.io-index",
        "manifest_path": "/home/u/.cargo/registry/src/x/libp2p-gossipsub-0.49.6/Cargo.toml"
    });
    assert!(
        copies_outside_vendor(std::slice::from_ref(&gossip_vendored), "libp2p-gossipsub")
            .is_empty()
    );
    assert_eq!(
        copies_outside_vendor(&[gossip_vendored, gossip_registry], "libp2p-gossipsub").len(),
        1
    );
    let vendored = serde_json::json!({
        "name": "rayon-core", "version": "1.13.0", "source": null,
        "manifest_path": "/repo/vendor/rayon-core/Cargo.toml"
    });
    let registry = serde_json::json!({
        "name": "rayon-core", "version": "1.14.0",
        "source": "registry+https://github.com/rust-lang/crates.io-index",
        "manifest_path": "/home/u/.cargo/registry/src/x/rayon-core-1.14.0/Cargo.toml"
    });
    let other = serde_json::json!({
        "name": "rayon", "version": "1.12.0", "source": "registry+x", "manifest_path": "/x"
    });
    assert!(copies_outside_vendor(&[vendored.clone(), other.clone()], "rayon-core").is_empty());
    assert_eq!(
        copies_outside_vendor(&[vendored, registry.clone(), other], "rayon-core").len(),
        1
    );
    assert_eq!(copies_outside_vendor(&[registry], "rayon-core").len(), 1);
}

/// The oldest quinn-proto whose stream receive assembler does not refuse a
/// stream that has no gaps in it (quinn-rs/quinn#2809, fixed by #2814).
const QUINN_PROTO_FIXED: (u64, u64, u64) = (0, 11, 18);

/// The resolved quinn-proto versions older than [`QUINN_PROTO_FIXED`].
/// Pure, so the planted violation below can check the comparison itself.
fn quinn_proto_versions_with_the_gap_regression<'a>(
    versions: impl IntoIterator<Item = &'a str>,
) -> Vec<String> {
    versions
        .into_iter()
        .filter(|v| {
            let mut parts = v
                .split(['.', '-', '+'])
                .map(|p| p.parse::<u64>().unwrap_or(0));
            let parsed = (
                parts.next().unwrap_or(0),
                parts.next().unwrap_or(0),
                parts.next().unwrap_or(0),
            );
            parsed < QUINN_PROTO_FIXED
        })
        .map(str::to_string)
        .collect()
}

/// **No build of this node may carry a quinn-proto that closes a connection
/// over a stream with no gaps in it.**
///
/// 0.11.17 — in every release from v0.3.148 to v0.3.205 — refused any stream
/// whose reader fell ~2048 packets behind, however contiguous the data, and the
/// refusal is `INTERNAL_ERROR "too many gaps in stream buffer"`, which closes the
/// whole CONNECTION with every request on it. The receiving side raises it, so
/// a node running the bad version kills transfers sent TO it. Measured on the
/// live node: 99 such closes between 2026-09-17 and 2026-09-25, most during
/// shard transfers, and one of them lost a computed 28.8 MB prompt-pass result
/// on its way back to the coordinator, which then waited out its client (field
/// report, 2026-09-25). The 2026-09-06 shard chunk-size cut was a mitigation of
/// this written before the cause was known.
///
/// Reads the RESOLVED tree, because a `cargo update` that walks it back is how
/// the regression would return — no manifest names quinn-proto directly.
#[test]
fn the_quic_library_is_past_the_stream_buffer_regression() {
    let out = std::process::Command::new(env!("CARGO"))
        .args(["metadata", "--format-version", "1"])
        .current_dir(repo_root())
        .output()
        .expect("cargo metadata");
    assert!(out.status.success(), "cargo metadata failed");
    let meta: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("cargo metadata is not JSON");
    let versions: Vec<&str> = meta["packages"]
        .as_array()
        .expect("packages array")
        .iter()
        .filter(|p| p["name"].as_str() == Some("quinn-proto"))
        .filter_map(|p| p["version"].as_str())
        .collect();
    assert!(
        !versions.is_empty(),
        "quinn-proto is not in the resolved tree at all — if QUIC moved to another \
         library, re-point this guard rather than deleting it"
    );
    let bad = quinn_proto_versions_with_the_gap_regression(versions.iter().copied());
    assert!(
        bad.is_empty(),
        "the resolved tree carries quinn-proto {bad:?}, older than {QUINN_PROTO_FIXED:?}. \
         Those builds close a whole QUIC connection when a stream's reader falls behind \
         (quinn-rs/quinn#2809), which drops shard transfers and computed pipeline \
         results in flight. `cargo update -p quinn-proto --precise 0.11.18` or later."
    );
}

/// The planted violation: the comparison fires on the version that shipped the
/// regression and on anything older, and not on the fix or later.
#[test]
fn the_quic_version_guard_fires_on_the_regressed_build() {
    assert_eq!(
        quinn_proto_versions_with_the_gap_regression(["0.11.17", "0.11.15", "0.10.9"]),
        vec!["0.11.17", "0.11.15", "0.10.9"]
    );
    assert!(quinn_proto_versions_with_the_gap_regression([
        "0.11.18", "0.11.19", "0.12.0", "1.0.0"
    ])
    .is_empty());
}

/// What this node GOSSIPS as demand must be what it MEASURED, never the merged
/// view it assembled from everyone else.
///
/// `region_demand` is written by the inbound `ModelDemandGossip` handler, so a
/// publisher that iterates it re-originates every peer's demand under this
/// node's id. Measured on the live swarm 2026-09-21: a probe node that had
/// served zero requests and held zero models published ~93 demand messages
/// every 30 s, all of it other people's traffic, each round refreshing
/// timestamps that should have been ageing out. `swarm/regions` was carrying 87
/// messages a second inbound as a result — at 557 bytes each, a message-rate
/// problem that no payload shrink would have touched.
///
/// GossipSub already propagates the originator's message to every node;
/// re-originating it was never what made it travel.
#[test]
fn the_demand_we_gossip_is_the_demand_we_measured() {
    let src = std::fs::read_to_string("src/health/monitor.rs")
        .expect("the gossip publisher lives in the health monitor");
    let mut offenders = Vec::new();
    for (line, text) in statements(&src) {
        // `local_region_demand` contains the shorter name as a substring, so
        // the check is for a read of the MERGED map specifically.
        let reads_merged_map = text.contains(".region_demand")
            && !text.contains(".local_region_demand")
            && (text.contains(".iter()") || text.contains(".get("));
        if reads_merged_map {
            offenders.push(format!("src/health/monitor.rs:{line}: {}", text.trim()));
        }
    }
    assert!(
        offenders.is_empty(),
        "the health monitor must publish demand from `local_region_demand` (what \
         this node measured), never from `region_demand` (what every peer told \
         it). Publishing the merged map re-originates the whole swarm's demand \
         table under this node's id every 30 s:\n{}",
        offenders.join("\n")
    );
}

/// The scan above must be able to see the mistake it forbids, in the shape the
/// defect actually had — a `for … in self.shared_state.region_demand.iter()`
/// that rustfmt may wrap across lines — and must NOT fire on the map it steers
/// people towards, or the fix would read as the bug.
#[test]
fn the_demand_source_guard_catches_the_form_the_defect_took() {
    let wrapped = "fn f() {\n    for entry in self\n        .shared_state\n        .region_demand\n        .iter()\n    {\n        let _ = entry;\n    }\n}\n";
    assert!(
        statements(wrapped)
            .iter()
            .any(|(_, t)| t.contains(".region_demand")
                && !t.contains(".local_region_demand")
                && t.contains(".iter()")),
        "the guard cannot see a wrapped chain, which is the form the publisher had"
    );
    let fixed = "fn f() {\n    for entry in self.shared_state.local_region_demand.iter() {\n        let _ = entry;\n    }\n}\n";
    assert!(
        statements(fixed)
            .iter()
            .all(|(_, t)| !(t.contains(".region_demand")
                && !t.contains(".local_region_demand")
                && t.contains(".iter()"))),
        "the guard must not fire on `local_region_demand`, or the fix reads as the bug"
    );
}

/// Where a `RegionShardSummary` is BUILT in `text` — the only way to send one.
fn region_summaries_built(path: &str, text: &str) -> Vec<String> {
    statements(text)
        .into_iter()
        .filter(|(_, t)| t.contains("RegionShardSummary {"))
        .map(|(line, t)| format!("{path}:{line}: {}", t.trim()))
        .collect()
}

/// Region summaries are not gossiped (2026-10-15, #91). Every node
/// re-announced one `RegionShardSummary` per KNOWN model every 5 minutes —
/// measured on the release node, a third of the gossip it sent once each
/// message's ~6.5 copies were counted — and nothing used them: auto-manage
/// scoring counts its own region from the holder records it has
/// (`count_regional_holders`), the dashboard's map from peers' capabilities.
/// Older nodes still send them and dispatch drops them, so the variant stays;
/// building one in `src/` is how the traffic would come back.
#[test]
fn no_node_builds_a_region_summary_to_gossip() {
    let offenders: Vec<String> = walk_rs_files("src")
        .iter()
        .flat_map(|path| {
            let text = std::fs::read_to_string(path).expect("a source file");
            region_summaries_built(path, &text)
        })
        .collect();
    assert!(
        offenders.is_empty(),
        "a `RegionShardSummary` is built again — nothing reads one (scoring counts \
         its region from holder records), and sending it cost a third of an idle \
         node's gossip:\n{}",
        offenders.join("\n")
    );
}

/// The scan sees a summary built the way the monitor built it, wrapped by
/// rustfmt, and not the arm that drops an older node's.
#[test]
fn the_region_summary_guard_sees_one_being_built() {
    let built = "fn f() {\n    let summary = crate::types::RegionShardSummary {\n        region: r,\n        model_id: m,\n    };\n}\n";
    assert_eq!(region_summaries_built("planted.rs", built).len(), 1);
    let dropped = "fn f() {\n    match msg {\n        SwarmMessage::RegionShardSummary(_) => {}\n        _ => {}\n    }\n}\n";
    assert!(region_summaries_built("planted.rs", dropped).is_empty());
}

/// `downloadShards(...)` call sites whose request names no work.
///
/// `/api/admin/hf/download-shards` needs exactly one of a `shards` list,
/// `peer_fair_share` or `all_shards`, and refuses a body with none. The Models
/// tab's Download button sent `{repo_id, filename}` from the day it was
/// written (2026-05-11) until 2026-09-23 — every click a 400, in the one place
/// a new user looks for a model — and nothing noticed, because nothing ever
/// clicked it. The argument must be an object literal so this can read it.
fn shard_downloads_naming_no_work(src: &str) -> Vec<String> {
    let mut offenders = Vec::new();
    let mut from = 0;
    while let Some(rel) = src[from..].find("downloadShards(") {
        let at = from + rel;
        from = at + "downloadShards(".len();
        let rest = src[from..].trim_start();
        if !rest.starts_with('{') {
            offenders.push(format!(
                "not an object literal: {}",
                rest.chars().take(60).collect::<String>()
            ));
            continue;
        }
        // The literal, braces balanced.
        let mut depth = 0usize;
        let mut end = rest.len();
        for (i, c) in rest.char_indices() {
            match c {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        end = i + 1;
                        break;
                    }
                }
                _ => {}
            }
        }
        let literal = &rest[..end];
        let names_work = ["shards:", "peer_fair_share:", "all_shards:"]
            .iter()
            .any(|k| literal.contains(k));
        if !names_work {
            offenders.push(literal.chars().take(80).collect());
        }
    }
    offenders
}

#[test]
fn every_shard_download_request_names_its_work() {
    let offenders: Vec<String> = read_frontend_js()
        .iter()
        .flat_map(|(path, src)| {
            shard_downloads_naming_no_work(src)
                .into_iter()
                .map(move |o| format!("{path}: {o}"))
        })
        .collect();
    assert!(
        offenders.is_empty(),
        "a download-shards request that names no parts is refused with a 400 — \
         pass `shards`, `peer_fair_share` or `all_shards` in an object literal:\n  {}",
        offenders.join("\n  ")
    );
}

/// The scan's reach, planted: the shape that shipped, a variable it cannot
/// read, and the three correct forms.
#[test]
fn the_shard_download_guard_catches_a_request_naming_no_work() {
    let shipped = "App.hf.downloadShards({ repo_id: repo.repo_id, filename: filename }).then(f);";
    assert_eq!(shard_downloads_naming_no_work(shipped).len(), 1);
    assert_eq!(
        shard_downloads_naming_no_work("App.hf.downloadShards(body);").len(),
        1,
        "a variable hides what it asks for"
    );
    for ok in [
        "App.hf.downloadShards({ repo_id: r, filename: f, shards: missing })",
        "App.hf.downloadShards({ repo_id: r, filename: f, peer_fair_share: true })",
        "App.hf.downloadShards({\n  repo_id: r,\n  filename: f,\n  all_shards: whole,\n})",
    ] {
        assert!(shard_downloads_naming_no_work(ok).is_empty(), "{ok}");
    }
    // The helper's own definition is not a call.
    assert!(shard_downloads_naming_no_work("downloadShards: async function(body) {").is_empty());
}

/// Code lines (not comments) that decide something from a peer's socket
/// address being loopback.
fn socket_loopback_checks(src: &str) -> Vec<String> {
    src.lines()
        .filter(|l| {
            let t = l.trim_start();
            !t.starts_with("//") && t.contains(".ip().is_loopback()")
        })
        .map(|l| l.trim().to_string())
        .collect()
}

/// "Is the person making this request at this machine?" has ONE answer:
/// `api::origin::RequestOrigin::is_this_machine`.
///
/// `addr.ip().is_loopback()` means only that the last TCP hop began in this
/// network namespace, and a reverse proxy on the same host is exactly that for
/// everyone who can reach it. Seven privileges were decided that way — the
/// automatic API-key handout, keyless `/metrics`, update check and apply,
/// shutdown, prompt previews, the rate-limit exemption — and the book's own
/// nginx example handed all of them to every visitor (2026-09-23).
#[test]
fn no_request_privilege_is_decided_by_a_bare_loopback_check() {
    let offenders: Vec<String> = walk_rs_files("src/api")
        .into_iter()
        .filter(|p| !p.ends_with("src/api/origin.rs"))
        .flat_map(|p| {
            let src = std::fs::read_to_string(repo_root().join(&p)).unwrap_or_default();
            socket_loopback_checks(&src)
                .into_iter()
                .map(move |l| format!("{p}: {l}"))
        })
        .collect();
    assert!(
        offenders.is_empty(),
        "decide it with `RequestOrigin::is_this_machine()` (api/origin.rs), which also \
         refuses a same-host reverse proxy:\n  {}",
        offenders.join("\n  ")
    );
}

/// The upload limit is read for ONE computer, by
/// `SharedState::part_upload_limit_to` (#775): it is for the owner's internet
/// connection, and an upload path reading the setting itself would hold a
/// computer in the same home to it. The network code books every upload.
#[test]
fn every_upload_of_a_part_asks_whose_connection_the_limit_is_for() {
    let offenders: Vec<String> = walk_rs_files("src/network")
        .into_iter()
        .filter(|p| {
            std::fs::read_to_string(repo_root().join(p))
                .unwrap_or_default()
                .contains(".shard_upload_mbps(")
        })
        .collect();
    assert!(
        offenders.is_empty(),
        "read the limit with `SharedState::part_upload_limit_to(peer)`: {offenders:?}"
    );
}

#[test]
fn the_loopback_guard_sees_a_check_and_skips_a_comment() {
    let planted = "    if !addr.ip().is_loopback() {\n        return Err(e);\n    }";
    assert_eq!(socket_loopback_checks(planted).len(), 1);
    let chained = "let include_preview = addr.ip().is_loopback();";
    assert_eq!(socket_loopback_checks(chained).len(), 1);
    let comment = "    // used to be `addr.ip().is_loopback()`, which a proxy satisfies";
    assert!(socket_loopback_checks(comment).is_empty());
}

/// Every per-layer loop in the split loader, and whether it asks the placement
/// where its layer goes: `(line, places_its_layer)`.
///
/// A loop is a `for layer_idx in layer_start..layer_end` or a
/// `(layer_start..layer_end)` range mapped `|layer_idx|` (the parallel mmap
/// load spawns a thread per layer); it places its layer when
/// `placement.device_for(layer_idx)` appears in the lines that open its body —
/// 20 lines, against 4 to 12 in today's five loops.
fn loader_layer_loops(src: &str) -> Vec<(String, bool)> {
    let lines: Vec<&str> = src.lines().collect();
    let mut out = Vec::new();
    for (i, l) in lines.iter().enumerate() {
        let t = l.trim_start();
        if t.starts_with("//") || !t.contains("layer_start..layer_end") {
            continue;
        }
        let head = lines[i..(i + 3).min(lines.len())].join("\n");
        if !(t.starts_with("for layer_idx in") || head.contains(".map(|layer_idx|")) {
            continue;
        }
        let opening = lines[i..(i + 20).min(lines.len())].join("\n");
        out.push((
            format!("line {}: {}", i + 1, t),
            opening.contains("placement.device_for(layer_idx)"),
        ));
    }
    out
}

/// Every per-layer loop in the split loader puts its layer where the
/// placement says.
///
/// A card/processor split is applied by SHADOWING `device`, `cos` and `sin` at
/// the head of each per-layer loop (`split::hybrid::LayerPlacement`), and a loop
/// that does not is invisible until runtime — or, as here, invisible
/// altogether: the parallel whole-file loop took the segment's device for every
/// layer, so a split model loaded WHOLE on the card on that path while the
/// model and the KV budget counted only the first n there (review of #104,
/// 2026-09-25). The gotcha recording the shadowing design counted four loops;
/// there were five.
/// A model split between the card and the processor ends its last layers on the
/// processor while the final norm and the output head sit on the card, so EVERY
/// forward path must bring its output back through
/// `SplitModel::output_on_primary_device` before either is applied. The single
/// path did; the batched one did not, and every burst of concurrent requests to
/// such a model failed with "final_norm: device mismatch" (a 500) on v0.3.209
/// and earlier while each request alone was fine (found by the v0.3.210 gate,
/// 2026-09-27). Neither CI nor any CPU test has a second device to see it.
#[test]
fn every_forward_path_brings_a_split_segments_output_back_to_the_card() {
    let src = std::fs::read_to_string(repo_root().join("src/inference/split/executor.rs"))
        .expect("executor.rs");
    assert!(
        src.contains("fn output_on_primary_device("),
        "the one helper is gone"
    );
    for sig in ["fn forward_inner_body(", "fn forward_batch_body("] {
        let body = method_body(&src, sig).unwrap_or_else(|| panic!("{sig} not found"));
        assert!(
            body.contains("output_on_primary_device("),
            "{sig} applies the final norm without bringing a card/processor split's \
             output back to the card first — call `self.output_on_primary_device(hidden)?`"
        );
    }
}

#[test]
fn every_layer_loop_in_the_loader_places_its_layer() {
    let loops: Vec<(String, bool)> = walk_rs_files("src/inference/split/loader")
        .into_iter()
        .flat_map(|p| {
            let src = std::fs::read_to_string(repo_root().join(&p)).unwrap_or_default();
            loader_layer_loops(&src)
                .into_iter()
                .map(move |(l, ok)| (format!("{p}: {l}"), ok))
        })
        .collect();
    // A scan that finds no loop proves nothing; five exist today.
    assert!(
        loops.len() >= 5,
        "found only {} layer loops: {loops:?}",
        loops.len()
    );
    let offenders: Vec<&String> = loops.iter().filter(|(_, ok)| !ok).map(|(l, _)| l).collect();
    assert!(
        offenders.is_empty(),
        "shadow `let device = placement.device_for(layer_idx);` and \
         `let (cos, sin) = placement.rope_for(layer_idx);` at the head of each:\n  {offenders:?}"
    );
}

#[test]
fn the_layer_placement_guard_sees_both_loop_forms() {
    let sequential =
        "for layer_idx in layer_start..layer_end {\n    let w = ct.tensor(f, n, &device)?;\n}";
    assert_eq!(
        loader_layer_loops(sequential),
        vec![(
            "line 1: for layer_idx in layer_start..layer_end {".to_string(),
            false
        )]
    );
    let parallel = "let handles: Vec<_> = (layer_start..layer_end)\n    .map(|layer_idx| {\n        s.spawn(move || load(device_ref))\n    })";
    assert_eq!(loader_layer_loops(parallel).len(), 1);
    assert!(!loader_layer_loops(parallel)[0].1, "unplaced parallel loop");
    let placed = "for layer_idx in layer_start..layer_end {\n    let device = placement.device_for(layer_idx);\n}";
    assert!(loader_layer_loops(placed)[0].1);
    // A range test that is not a loop is not counted.
    assert!(loader_layer_loops("Some(idx) => (layer_start..layer_end).contains(&idx),").is_empty());
}

/// Does a free-memory reading synchronize the card before it asks how much is
/// free? `None` when the text has no CUDA reading at all. Whitespace-blind, so
/// a reformat cannot retire it.
fn cuda_free_reading_synchronizes_first(body: &str) -> Option<bool> {
    let flat: String = body.chars().filter(|c| !c.is_whitespace()).collect();
    let read = flat.find(".mem_get_info()")?;
    Some(flat[..read].contains(".synchronize()"))
}

/// `docs/FUTURE_WORK.md` #121: cudarc frees through the card's memory pool, and
/// the pool returns what was freed only at a synchronize — so a reading taken
/// without one counts the cache the last request just dropped as still in use,
/// and the next long prompt is refused against half its real budget (measured
/// on the released v0.3.207, 4 runs of 4). The reading is CUDA-gated: no
/// default build, test or clippy run compiles it, so the order is pinned here.
#[test]
fn the_cards_free_memory_is_read_after_a_synchronize() {
    let src = std::fs::read_to_string(repo_root().join("src/inference/split/kv_budget.rs"))
        .expect("read kv_budget.rs");
    let body = fn_body(&src, "pub(crate) fn device_free_and_total_bytes(")
        .expect("device_free_and_total_bytes moved — move this guard with it");
    assert_eq!(
        cuda_free_reading_synchronizes_first(body),
        Some(true),
        "the CUDA arm of `device_free_and_total_bytes` must synchronize the \
         device's stream BEFORE `mem_get_info()`, or memory a finished request \
         freed still reads as used (FUTURE_WORK #121)"
    );
}

/// #816: what a guesser must leave a conversation has ONE price,
/// `SplitModel::one_conversation_in`. The bare growth field leaves out the
/// prompt forward's width, which the placement and admission both charge: ten
/// places asked it, and Gemma 4 26B's helper took a long question's room.
#[test]
fn one_conversation_beside_a_guesser_has_one_price() {
    let bare = |src: &str| {
        let flat: String = src.split_whitespace().collect();
        flat.contains("kv_growth.bytes_for(")
    };
    // The form it exists to catch, as rustfmt wraps a deeper one.
    assert!(bare(
        "let one = self\n    .kv_growth\n    .bytes_for(planned);"
    ));
    assert!(bare(
        "(b, self.host_kv_growth.bytes_for(self.planned_seq_len()))"
    ));
    let dir = repo_root().join("src/inference/split");
    let mut asked = 0;
    for name in [
        "block_drafter.rs",
        "end_drafter.rs",
        "mtp.rs",
        "shared_kv_head.rs",
        "sibling_drafter.rs",
    ] {
        let src = std::fs::read_to_string(dir.join(name)).expect("read a guesser's file");
        let flat: String = src.split_whitespace().collect();
        assert!(
            !bare(&src),
            "{name} prices a conversation off the bare growth: ask \
             `SplitModel::one_conversation_in` (or `growth_in`), which charges a sliding \
             window's caches the widest prompt forward too (#816)"
        );
        asked += flat.matches("one_conversation_in(").count();
    }
    assert!(asked >= 8, "the guessers' room checks moved: {asked} left");
}

/// The guard above, against the forms it exists to catch — planted.
#[test]
fn the_free_memory_sync_guard_catches_an_unsynchronized_read() {
    // The pre-fix source, as rustfmt laid it out.
    assert_eq!(
        cuda_free_reading_synchronizes_first(
            "return dev\n    .cuda_stream()\n    .context()\n    .mem_get_info()\n    .ok()"
        ),
        Some(false)
    );
    // A synchronize AFTER the reading is no help.
    assert_eq!(
        cuda_free_reading_synchronizes_first(
            "let r = stream.context().mem_get_info(); let _ = stream.synchronize();"
        ),
        Some(false)
    );
    assert_eq!(
        cuda_free_reading_synchronizes_first(
            "let stream = dev.cuda_stream();\nlet _ = stream.synchronize();\nreturn stream\n    .context()\n    .mem_get_info()"
        ),
        Some(true)
    );
    assert_eq!(
        cuda_free_reading_synchronizes_first("fn nothing_to_read() {}"),
        None
    );
}

/// Lines of `src` that open a CUDA device anywhere but inside `load_device`.
fn card_opened_outside_load_device(src: &str) -> Vec<String> {
    let allowed = fn_body(src, "fn load_device(").map(|b| {
        let start = b.as_ptr() as usize - src.as_ptr() as usize;
        start..start + b.len()
    });
    let mut out = Vec::new();
    for pat in ["cuda_if_available(", "new_cuda(", "new_cuda_with_stream("] {
        for (at, _) in src.match_indices(pat) {
            if allowed.as_ref().is_some_and(|r| r.contains(&at)) {
                continue;
            }
            let line = src[..at].matches('\n').count() + 1;
            out.push(format!("line {line}: {pat}"));
        }
    }
    out
}

/// `docs/FUTURE_WORK.md` #146: the card's memory pool must be told to keep what
/// it frees, or every synchronize hands it back to the driver and the next
/// admission fetches it fresh — the step that slowed ~1000× with host uptime.
/// `loader::load_device` is where that happens, so a model that reaches the
/// card by any other road in the loader runs without it. CUDA-gated: nothing
/// but this guard sees the device choice in a default build.
#[test]
fn every_split_model_reaches_the_card_through_load_device() {
    let dir = repo_root().join("src/inference/split/loader");
    let mut offenders = Vec::new();
    for path in rust_files_under(&dir) {
        let src = std::fs::read_to_string(&path).expect("read loader file");
        for hit in card_opened_outside_load_device(&src) {
            offenders.push(format!("{}: {hit}", path.display()));
        }
    }
    assert!(
        offenders.is_empty(),
        "a split model is put on the card without `load_device` — it would run \
         with a pool that hands memory back at every synchronize (#146): {offenders:#?}"
    );
    // Planted: the shape `shards.rs` had twice before the fix, beside the
    // helper itself, which is the one place allowed to open the card.
    let planted = "pub(super) fn load_device(force_cpu: bool) -> Device {\n    let device = Device::cuda_if_available(0).unwrap_or(Device::Cpu);\n    keep(&device);\n    device\n}\n\nfn load() {\n    let device = if force_cpu {\n        Device::Cpu\n    } else {\n        Device::cuda_if_available(0).unwrap_or(Device::Cpu)\n    };\n}\n";
    assert_eq!(
        card_opened_outside_load_device(planted),
        vec!["line 11: cuda_if_available(".to_string()]
    );
}

/// Does the card-pace gate run before the worker chooses between the batched
/// table and the sequential path? `None` when the text lacks one of the three.
/// Whitespace-blind, so a reformat cannot retire it.
fn card_pace_gates_before_the_path_choice(generate_arm: &str) -> Option<bool> {
    let flat: String = generate_arm
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    let gate = flat.find("card_pace.admits(")?;
    let batched = flat.find("slot_admission_eligible(")?;
    let sequential = flat.find("handle_generate(")?;
    Some(gate < batched && gate < sequential)
}

/// `docs/FUTURE_WORK.md` #146, gotcha #754: a worker kept admitting chats while
/// its card stalled 2-60 s per step, and the PC hung. The pace must gate a new
/// generation BEFORE the path choice — a request the full table turns away
/// falls through to `handle_generate` and runs on the card anyway, so a gate on
/// the table alone would cap nothing. And both device-bound steps on the
/// worker loop must be timed into it, or it can never trip.
#[test]
fn a_stalling_card_gates_every_generation_path() {
    let src = std::fs::read_to_string(repo_root().join("src/inference/model_worker.rs"))
        .expect("read model_worker.rs");
    let handler = fn_body(&src, "async fn handle_daemon_msg(")
        .expect("handle_daemon_msg moved — move this guard with it");
    // The arm's opening, whatever its binding is spelled (`gen`, `mut gen`).
    let arm_start = handler
        .find("DaemonMsg::Generate(")
        .expect("the Generate arm moved — move this guard with it");
    let arm = &handler[arm_start..];
    let arm = &arm[..arm.find("DaemonMsg::CancelRequest").unwrap_or(arm.len())];
    assert_eq!(
        card_pace_gates_before_the_path_choice(arm),
        Some(true),
        "`card_pace.admits(` must run in the Generate arm BEFORE both \
         `slot_admission_eligible(` and `handle_generate(` (FUTURE_WORK #146)"
    );
    let flat = |s: &str| s.chars().filter(|c| !c.is_whitespace()).collect::<String>();
    let run = flat(fn_body(&src, "pub async fn run_worker(").expect("run_worker moved"));
    let tick = run
        .find("step_decode_pool(")
        .expect("the decode tick moved");
    assert!(
        run[tick..].contains("card_pace.observe("),
        "the decode tick must be timed into the card pace"
    );
    let admit =
        flat(fn_body(&src, "async fn try_register_generate_slot(").expect("admission moved"));
    let observed = admit
        .find("card_pace.observe(")
        .expect("the admission's device calls must be timed into the card pace");
    let remote = admit
        .find("try_remote_prefix_hydrate(")
        .expect("remote probe moved");
    assert!(
        admit
            .find("admission_done(card_pace)")
            .is_some_and(|done| done < remote)
            && observed < remote,
        "admission must be timed BEFORE the remote prefix probe, which waits on the \
         network, not the card"
    );
}

/// The guard above, against the forms it exists to catch — planted.
#[test]
fn the_card_pace_guard_catches_a_gate_after_the_path_choice() {
    let gated =
        "let running = slot_table.len();\nif !card_pace.admits(running, now) { return false; }\n\
                 if batch_generate && slot_admission_eligible(g) {}\nhandle_generate(writer)";
    assert_eq!(card_pace_gates_before_the_path_choice(gated), Some(true));
    // Gating only the batched table: the fall-through still reaches the card.
    let table_only = "if batch_generate && slot_admission_eligible(g) {\n    if card_pace.admits(n, now) {}\n}\n\
                      handle_generate(writer)";
    assert_eq!(
        card_pace_gates_before_the_path_choice(table_only),
        Some(false)
    );
    // No gate at all.
    assert_eq!(
        card_pace_gates_before_the_path_choice("slot_admission_eligible(g); handle_generate(w)"),
        None
    );
}

/// Does this call hand the pool the request's OWN class — `worker_requester`,
/// the one answer to "is this the owner's work or a peer's"?
fn forwards_as_the_requests_own(body: &str) -> bool {
    let flat: String = body.chars().filter(|c| !c.is_whitespace()).collect();
    flat.contains(".forward_for_request(") && flat.contains("worker_requester(")
}

/// Does this worker handler mark a forward the daemon flagged as the owner's —
/// AFTER the prompt pass clears the request's bookkeeping, which releases the
/// mark? A mark made before the clear is wiped at every prompt pass.
fn marks_an_owners_forward(body: &str) -> bool {
    let flat: String = body.chars().filter(|c| !c.is_whitespace()).collect();
    let Some(mark) = flat.find("iffwd.for_the_owner{") else {
        return false;
    };
    if !flat[mark..].contains("mark_owner_request(") {
        return false;
    }
    match flat.find("kv_store.clear_request(") {
        Some(clear) => clear < mark,
        None => true,
    }
}

/// The owner's own segment of a split request is read on the owner's width
/// (`process_pool::Requester`, FUTURE_WORK #119). Until the pre-release review
/// of 2026-09-26 only the `Generate` path marked a request as the owner's, so
/// a request the router split read its prompt at the contribution width — the
/// "one invariant, N paths" shape. Both halves are pinned: the coordinator's
/// local segment says whose it is, and the worker marks what it is told.
#[test]
fn the_owners_own_segment_is_forwarded_as_the_owners() {
    let read = |p: &str| std::fs::read_to_string(repo_root().join(p)).expect(p);
    let local = read("src/inference/pipeline/local.rs");
    let body = fn_body(&local, "pub(super) async fn process_local_segment(")
        .expect("process_local_segment moved — move this guard with it");
    assert!(
        forwards_as_the_requests_own(body),
        "process_local_segment must forward with `worker_requester(..)` — it runs this \
         node's own segment of a request the router coordinates, which is the owner's \
         unless a peer delegated it (2026-10-02)"
    );
    // And that answer is the owner's for everything but a request a peer handed
    // us to lead (`RoutePlanOverride::lead_here`), whose work is the swarm's —
    // given by ONE rule the scheduler's bound on this node reads too (#266).
    let pipeline = read("src/inference/pipeline/mod.rs");
    let answer = fn_body(&pipeline, "pub(crate) fn requester_for_override(")
        .expect("requester_for_override moved — move this guard with it");
    assert!(
        answer.contains("lead_here")
            && answer.contains("Requester::Swarm")
            && answer.contains("Requester::Owner"),
        "requester_for_override must answer Swarm for a delegated request and Owner otherwise"
    );
    let asked = fn_body(&pipeline, "pub(crate) fn worker_requester(")
        .expect("worker_requester moved — move this guard with it");
    assert!(
        asked.contains("requester_for_override("),
        "worker_requester must answer through requester_for_override, the rule the \
         scheduler reads (#266)"
    );
    let worker = read("src/inference/model_worker.rs");
    let body = fn_body(&worker, "async fn handle_forward(")
        .expect("handle_forward moved — move this guard with it");
    assert!(
        marks_an_owners_forward(body),
        "handle_forward must `mark_owner_request` when `fwd.for_the_owner` is set"
    );
}

/// The guard above, against what it exists to catch — planted.
#[test]
fn the_owner_segment_guard_catches_a_forward_that_says_nothing() {
    assert!(!forwards_as_the_requests_own(
        ".forward_for_request(layer_forward, self.request.cancel.clone())"
    ));
    assert!(!forwards_as_the_requests_own(
        ".forward_for_request(f, None, crate::inference::process_pool::Requester::Swarm)"
    ));
    // A hardcoded owner is the pre-2026-10-02 shape: a delegated request would
    // run on the owner's width.
    assert!(!forwards_as_the_requests_own(
        ".forward_for_request(f, c, crate::inference::process_pool::Requester::Owner)"
    ));
    assert!(forwards_as_the_requests_own(
        ".forward_for_request(\n    f,\n    c,\n    super::worker_requester(&self.request),\n)"
    ));
    assert!(!marks_an_owners_forward("let request_id = fwd.request_id;"));
    assert!(marks_an_owners_forward(
        "if fwd.for_the_owner {\n    kv_store.mark_owner_request(&id);\n}"
    ));
    // The first version of this fix: marked, then wiped by the prompt pass's clear.
    assert!(!marks_an_owners_forward(
        "if fwd.for_the_owner { kv_store.mark_owner_request(&id); }\n\
         if fwd.sequence_num == 0 { kv_store.clear_request(&key, &id); }"
    ));
    assert!(marks_an_owners_forward(
        "if fwd.sequence_num == 0 { kv_store.clear_request(&key, &id); }\n\
         if fwd.for_the_owner { kv_store.mark_owner_request(&id); }"
    ));
}

/// Statements outside `src/config/` that read `speculative_gamma` bare.
fn raw_guess_count_reads(src: &str) -> Vec<usize> {
    statements(src)
        .into_iter()
        .filter(|(_, s)| s.contains(".speculative_gamma"))
        .map(|(line, _)| line)
        .collect()
}

/// How many tokens a round guesses is read through ONE accessor.
///
/// `InferenceConfig::guesses_per_check` clamps `speculative_gamma` to what a
/// peer accepts on the wire. Three paths send guesses to another computer and
/// each read the field bare, so a configured value past the cap would have
/// failed every such request on whichever path forgot to clamp (2026-09-28).
#[test]
fn the_guess_count_is_read_through_one_accessor() {
    let mut offenders = Vec::new();
    for path in rust_sources_under("src") {
        let rel = path
            .strip_prefix(repo_root())
            .unwrap()
            .to_string_lossy()
            .to_string();
        if rel.starts_with("src/config/") {
            continue;
        }
        let src = std::fs::read_to_string(&path).unwrap();
        for line in raw_guess_count_reads(&src) {
            offenders.push(format!("{rel}:{line}"));
        }
    }
    assert!(
        offenders.is_empty(),
        "read `inference.guesses_per_check()`, never `speculative_gamma`, outside \
         src/config/ — it is what keeps a check inside the wire cap: {offenders:?}"
    );
}

/// The guard above, against what it exists to catch — planted, wrapped.
#[test]
fn the_guess_count_guard_catches_a_wrapped_bare_read() {
    assert_eq!(
        raw_guess_count_reads(
            "let g = self\n    .config\n    .inference\n    .speculative_gamma\n    .max(1);"
        ),
        vec![1]
    );
    assert!(raw_guess_count_reads("let g = cfg.inference.guesses_per_check();").is_empty());
}

/// After an update handoff the replacement must wait for the PORTS, not only for
/// the previous process, and it can only do so once the configuration has said
/// which ports those are — and before anything binds or locks.
///
/// On Windows the previous version's UDP port stayed owned by its process id for
/// ~0.9 s after the process had left the process list; the replacement bound
/// 9 ms after "the previous version has exited", failed, and the updated node
/// stopped — 2 of 2 real updates (#769). Removing the call compiles, and every
/// test of the wait itself stays green, so the call site is pinned here.
#[test]
fn an_updated_node_waits_for_its_ports_before_it_starts() {
    let src = std::fs::read_to_string(repo_root().join("src/cli/run.rs")).expect("cli/run.rs");
    let body = fn_body(&src, "pub async fn run_daemon(").expect("run_daemon");
    let at = |needle: &str| {
        statements(body)
            .iter()
            .position(|(_, s)| s.contains(needle))
            .unwrap_or_else(|| panic!("run_daemon no longer contains `{needle}`"))
    };
    let config = at("Config::load_or_create(");
    let anchor = at("apply_anchor_mode()");
    let wait = at("await_ports_released(");
    let db = at("Database::open_for_a_start(");
    assert!(
        config < wait && anchor < wait,
        "the port wait must come after the configuration (and anchor mode) decide the ports"
    );
    assert!(
        wait < db,
        "the port wait must come before the database is opened and the daemon binds"
    );
}

/// Every node must hold the SAME upload of a model (#151). A model id comes
/// from a file name, so independent uploads of one model share an id; which
/// one a node fetches from is `hf_sources`, and it used to be written by six
/// paths with six rules — the first gossip heard, whatever the dashboard
/// clicked, the first search hit, a file on disk. Nine of twenty models on the
/// live swarm ended up held as two or three uploads that could never be split
/// together. `SharedState::write_hf_source` (behind `note_origin_claim` and
/// `adopt_canonical_build`) is the one writer now; startup's restore of the
/// verified choice is the one other.
#[test]
fn a_models_source_is_written_only_through_the_canonical_choice() {
    let root = repo_root();
    let sanctioned: &[(&str, &str)] = &[
        ("src/daemon/state/canonical.rs", "write_hf_source"),
        // Restoring the canonical upload this node verified on an earlier run.
        ("src/daemon/state/mod.rs", "new"),
    ];
    let mut offenders: Vec<String> = Vec::new();
    for path in rust_files_under(&root.join("src")) {
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        let production = production_code(&text);
        let src = production.as_str();
        if !src.contains("hf_sources") {
            continue;
        }
        let rel = path
            .strip_prefix(&root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        for (line, stmt) in statements(src) {
            if !(stmt.contains("hf_sources.insert(") || stmt.contains("hf_sources.entry(")) {
                continue;
            }
            let enclosing = enclosing_fn_name(src, line);
            let allowed = sanctioned
                .iter()
                .any(|(f, func)| *f == rel && Some(*func) == enclosing.as_deref());
            if !allowed {
                offenders.push(format!(
                    "{rel}:{line} (in {}): {stmt}",
                    enclosing.as_deref().unwrap_or("?")
                ));
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "a model's HuggingFace source is chosen by `model::canonical` and written only \
         through `SharedState::note_origin_claim` / `adopt_canonical_build` — a path that \
         writes its own choice puts a different upload on this node than on its peers:\n  {}",
        offenders.join("\n  ")
    );
}

/// Null control: the scan reads a source write rustfmt has wrapped.
#[test]
fn the_source_write_scan_sees_a_wrapped_insert() {
    let planted = r#"
fn adopt_whatever(&self) {
    self.shared_state
        .models
        .hf_sources
        .insert(mid.clone(), source);
}
"#;
    assert!(statements(planted)
        .into_iter()
        .any(|(_, s)| s.contains("hf_sources.insert(")));
}

/// A model's header says where every tensor in its parts is, so it must come
/// from the same upload as the parts. `fetch_model_header` fetches only from a
/// source whose file is the size the manifest says; four sites used to fetch
/// from whatever `hf_sources` held, which put another upload's header beside a
/// peer-provisioned node's parts. The HuggingFace client itself, the switch
/// onto the canonical upload (which fetches into its staging directory) and the
/// two download paths that probe the very source they write parts from are the
/// only other callers.
#[test]
fn a_models_header_is_fetched_only_from_the_upload_its_parts_are() {
    let root = repo_root();
    let sanctioned: &[(&str, &str)] = &[
        ("src/daemon/state/canonical.rs", "fetch_model_header"),
        ("src/model/auto_manage/canonical.rs", "verify_upload"),
        ("src/model/auto_manage/canonical.rs", "staged_header"),
        ("src/api/admin_hf/shards.rs", "hf_download_shards"),
        ("src/model/auto_manage/download.rs", "trigger_download"),
    ];
    let mut offenders: Vec<String> = Vec::new();
    for path in rust_files_under(&root.join("src")) {
        let rel = path
            .strip_prefix(&root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        if rel.starts_with("src/model/huggingface/") {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        let production = production_code(&text);
        let src = production.as_str();
        for (line, stmt) in statements(src) {
            if !stmt.contains("download_gguf_header(") {
                continue;
            }
            let enclosing = enclosing_fn_name(src, line);
            let allowed = sanctioned
                .iter()
                .any(|(f, func)| *f == rel && Some(*func) == enclosing.as_deref());
            if !allowed {
                offenders.push(format!(
                    "{rel}:{line} (in {}): {stmt}",
                    enclosing.as_deref().unwrap_or("?")
                ));
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "fetch a model's header through `SharedState::fetch_model_header`, which refuses a \
         source of another upload than the parts beside it:\n  {}",
        offenders.join("\n  ")
    );
}

/// `state.events.events.x` — a sub-struct named twice — is what a mechanical
/// rename into the four SharedState sub-structs leaves behind, and it compiles
/// wherever the inner type happens to have a field of the same name.
/// `.claude/rules/completeness.md` listed this as a grep to run by hand, and a
/// Stop hook ran it into a log nobody read; this is that grep, made to fail.
/// Scanned as statements, so a chain rustfmt wrapped is still seen.
fn doubled_substruct_paths(text: &str) -> Vec<(usize, String)> {
    const DOUBLED: &[&str] = &[
        ".events.events.",
        ".models.models.",
        ".credits.credits.",
        ".metrics.metrics.",
    ];
    statements(text)
        .into_iter()
        .filter(|(_, s)| DOUBLED.iter().any(|d| s.contains(d)))
        .collect()
}

#[test]
fn no_shared_state_path_names_a_sub_struct_twice() {
    let root = repo_root();
    let mut offenders = Vec::new();
    for path in rust_sources_under("src") {
        let text = std::fs::read_to_string(&path).expect("read source");
        for (line, stmt) in doubled_substruct_paths(&text) {
            let rel = path.strip_prefix(&root).unwrap_or(&path).display();
            offenders.push(format!("{rel}:{line}: {stmt}"));
        }
    }
    assert!(
        offenders.is_empty(),
        "a SharedState path names its sub-struct twice — the accessor is \
         `state.events.x`, not `state.events.events.x`:\n  {}",
        offenders.join("\n  ")
    );
}

#[test]
fn the_doubled_substruct_guard_sees_a_wrapped_chain() {
    assert_eq!(
        doubled_substruct_paths("s.events.events.activity_tx.send(e);").len(),
        1
    );
    assert_eq!(
        doubled_substruct_paths(
            "self.shared_state\n    .metrics\n    .metrics\n    .node_stats\n    .load();"
        )
        .len(),
        1,
        "rustfmt's wrapped form must be caught"
    );
    assert!(doubled_substruct_paths("s.events.activity_tx.send(e);").is_empty());
}

/// The dashboard ships to non-technical users, and debug output in their
/// browser console is noise at best and a leak of request detail at worst.
/// Same history as the guard above: a documented grep and an unread Stop-hook
/// log, never a failure. Vendored minified libraries are not ours to edit.
#[test]
fn the_frontend_leaves_no_debug_output_in_the_console() {
    let root = repo_root();
    let mut stack = vec![root.join("frontend/js")];
    let mut offenders = Vec::new();
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for e in rd.filter_map(|e| e.ok()) {
            let p = e.path();
            let name = p
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .to_string();
            if p.is_dir() {
                stack.push(p);
            } else if name.ends_with(".js") && !name.ends_with(".min.js") {
                let text = std::fs::read_to_string(&p).expect("read js");
                for (i, line) in text.lines().enumerate() {
                    let code = line.trim_start();
                    if code.starts_with("//") {
                        continue;
                    }
                    if [
                        "console.log(",
                        "console.warn(",
                        "console.error(",
                        "console.debug(",
                    ]
                    .iter()
                    .any(|c| code.contains(c))
                    {
                        let rel = p.strip_prefix(&root).unwrap_or(&p).display();
                        offenders.push(format!("{rel}:{}: {}", i + 1, code));
                    }
                }
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "console output left in the dashboard — remove it, or report the \
         condition through the UI (toast / status) if a user should see it:\n  {}",
        offenders.join("\n  ")
    );
}

/// The graphics card is read through ONE NVML session (`auto_manage::nvml`,
/// FUTURE_WORK #490): every `nvidia-smi` the node started under WSL2 left ~15 KB
/// of Windows' kernel memory behind, ~9,500 a day — and a reading blocks for as
/// long as the graphics driver does (14 minutes during one card reset on
/// 2026-10-04, FUTURE_WORK #220), which the session bounds. So `src/` starts no
/// `nvidia-smi` and loads NVIDIA's library nowhere else. The launcher is a
/// separate binary that asks once, before the daemon exists.
#[test]
fn the_card_is_read_through_one_nvml_session() {
    let root = repo_root();
    let flat = |stmt: &str| -> String { stmt.chars().filter(|c| !c.is_whitespace()).collect() };
    let starts_nvidia_smi = |stmt: &str| flat(stmt).contains("\"nvidia-smi\"");
    let loads_nvml = |stmt: &str| {
        let flat = flat(stmt);
        flat.contains("libnvidia-ml") || flat.contains("nvml.dll")
    };
    for planted in [
        "let out = std::process::Command::new(\n    \"nvidia-smi\",\n)\n.args([\"--query-gpu=memory.used\"])\n.output();",
        "static SMI: BoundedCommand = BoundedCommand::new(\"nvidia-smi\", TIMEOUT);",
    ] {
        assert!(
            statements(planted).iter().any(|(_, s)| starts_nvidia_smi(s)),
            "the scan cannot see {planted:?}"
        );
    }
    assert!(statements("let lib = Library::new(\"libnvidia-ml.so.1\");")
        .iter()
        .any(|(_, s)| loads_nvml(s)));
    let mut offenders = Vec::new();
    for path in rust_files_under(&root.join("src")) {
        let rel = path
            .strip_prefix(&root)
            .unwrap_or(&path)
            .display()
            .to_string()
            .replace('\\', "/");
        let text = std::fs::read_to_string(&path).expect("read source");
        for (line, stmt) in statements(&text) {
            let spawns = starts_nvidia_smi(&stmt) && rel != "src/bin/launcher.rs";
            let loads = loads_nvml(&stmt) && rel != "src/model/auto_manage/nvml.rs";
            if spawns || loads {
                offenders.push(format!("{rel}:{line}"));
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "the card read outside `auto_manage::nvml` — an `nvidia-smi` leaks Windows' kernel \
         memory under WSL2, and a second session would not share its bound: {offenders:?}"
    );
}

/// The `{name}` placeholders in a translation string.
fn placeholder_names(s: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let mut rest = s;
    while let Some(open) = rest.find('{') {
        rest = &rest[open + 1..];
        let Some(close) = rest.find('}') else { break };
        let name = &rest[..close];
        // Any script: a placeholder translated into `{узел}` or `{ノード}` is
        // the same mistake as `{computer}`, and an ASCII-only reader passed it
        // (gotcha #413). Whitespace or a quote means JSON or prose, not a name.
        if !name.is_empty()
            && !name
                .chars()
                .any(|c| c.is_whitespace() || c == '"' || c == '{')
        {
            out.insert(name.to_string());
        }
        rest = &rest[close + 1..];
    }
    out
}

/// Placeholders a locale uses that English does not, per key. The code fills in
/// only the names English uses, so any other is shown to the reader as typed:
/// nl and id had translated `{node}` into `{computer}` / `{komputer}` in five
/// activity and route strings (2026-10-05). Leaving one OUT is allowed — a
/// singular can say "one event" with no `{count}`.
fn placeholders_english_does_not_supply(
    english: &serde_json::Map<String, serde_json::Value>,
    locale: &serde_json::Map<String, serde_json::Value>,
) -> Vec<(String, Vec<String>)> {
    let mut out = Vec::new();
    for (key, value) in locale {
        let (Some(text), Some(en)) = (value.as_str(), english.get(key).and_then(|v| v.as_str()))
        else {
            continue;
        };
        let extra: Vec<String> = placeholder_names(text)
            .difference(&placeholder_names(en))
            .cloned()
            .collect();
        if !extra.is_empty() {
            out.push((key.clone(), extra));
        }
    }
    out
}

fn locale_map(path: &PathBuf) -> serde_json::Map<String, serde_json::Value> {
    let raw = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    serde_json::from_str(&raw).unwrap_or_else(|e| panic!("{} is not JSON: {e}", path.display()))
}

#[test]
fn every_locale_uses_only_the_placeholders_english_supplies() {
    let english = locale_map(&repo_root().join("frontend/i18n/en.json"));
    let mut offenders = Vec::new();
    for path in locale_files() {
        for (key, extra) in placeholders_english_does_not_supply(&english, &locale_map(&path)) {
            offenders.push(format!(
                "{} {key}: {extra:?}",
                path.file_name().unwrap().to_string_lossy()
            ));
        }
    }
    assert!(
        offenders.is_empty(),
        "these translations use placeholders the code never fills in, so the reader sees \
         them raw — keep English's `{{name}}` exactly: {offenders:#?}"
    );
}

#[test]
fn the_placeholder_check_catches_a_translated_placeholder_name() {
    let english: serde_json::Map<String, serde_json::Value> =
        serde_json::from_str(r#"{"a": "Peer: {node}", "b": "{count} events"}"#).unwrap();
    let planted: serde_json::Map<String, serde_json::Value> =
        serde_json::from_str(r#"{"a": "Computer: {computer}", "b": "one event"}"#).unwrap();
    let found = placeholders_english_does_not_supply(&english, &planted);
    assert_eq!(found, vec![("a".to_string(), vec!["computer".to_string()])]);
    // A placeholder translated into another script is caught the same way.
    let planted: serde_json::Map<String, serde_json::Value> =
        serde_json::from_str(r#"{"a": "Узел: {узел}"}"#).unwrap();
    let found = placeholders_english_does_not_supply(&english, &planted);
    assert_eq!(found, vec![("a".to_string(), vec!["узел".to_string()])]);
}

/// The CLI's subcommands as a user types them, from `enum Commands` in
/// `src/main.rs` (clap derives kebab-case names from the variants).
fn cli_subcommands() -> BTreeSet<String> {
    let src = std::fs::read_to_string(repo_root().join("src/main.rs")).expect("read main.rs");
    let start = src
        .find("enum Commands {")
        .expect("main.rs defines `enum Commands`");
    let body = &src[start..];
    let body = &body[..body
        .find("\n}\n")
        .expect("`enum Commands` closes in column 0")];
    let mut out = BTreeSet::new();
    for line in body.lines().skip(1) {
        // A variant sits at exactly one level of indentation.
        let Some(t) = line.strip_prefix("    ") else {
            continue;
        };
        if !t.starts_with(|c: char| c.is_ascii_uppercase()) {
            continue;
        }
        let name: String = t
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric())
            .collect();
        let mut kebab = String::new();
        for (i, c) in name.chars().enumerate() {
            if c.is_ascii_uppercase() && i > 0 {
                kebab.push('-');
            }
            kebab.push(c.to_ascii_lowercase());
        }
        out.insert(kebab);
    }
    out
}

/// Every `` `swarmllm <command> …` `` in `text` that would not work as written:
/// a command that does not exist, or `get-model` given anything but a tier.
/// Six error hints told the reader to run `swarmllm get-model <name> --all` to
/// fetch a model's missing parts — `get-model` takes a reference TIER (smoke,
/// standard, stress; `model::reference`) and answered "Unknown tier"
/// (2026-10-05).
fn unusable_cli_mentions(text: &str, commands: &BTreeSet<String>) -> Vec<String> {
    let mut out = Vec::new();
    for chunk in text.split("`swarmllm ").skip(1) {
        let Some(end) = chunk.find('`') else { continue };
        let mut words = chunk[..end].split_whitespace();
        let Some(command) = words.next() else {
            continue;
        };
        // `swarmllm --version`, `swarmllm -p 8800`: a global flag, not a command.
        if command.starts_with('-') {
            continue;
        }
        if !commands.contains(command) {
            out.push(format!("`swarmllm {}` — no such command", &chunk[..end]));
        } else if command == "get-model"
            && words
                .next()
                .is_some_and(|a| !matches!(a, "smoke" | "standard" | "stress" | "<tier>"))
        {
            out.push(format!(
                "`swarmllm {}` — get-model takes a tier",
                &chunk[..end]
            ));
        }
    }
    out
}

#[test]
fn a_hint_tells_the_reader_to_run_only_a_command_that_works() {
    let commands = cli_subcommands();
    assert!(
        commands.contains("get-model") && commands.contains("privacy") && commands.len() > 8,
        "the subcommand reader no longer sees `enum Commands`: {commands:?}"
    );
    let mut sources: Vec<PathBuf> = locale_files();
    sources.push(repo_root().join("src/error.rs"));
    let mut offenders = Vec::new();
    for path in sources {
        let text = std::fs::read_to_string(&path).expect("readable");
        for bad in unusable_cli_mentions(&text, &commands) {
            offenders.push(format!("{}: {bad}", path.display()));
        }
    }
    assert!(
        offenders.is_empty(),
        "a hint tells the reader to run a command that does not work as written: {offenders:#?}"
    );
}

#[test]
fn the_cli_mention_check_catches_a_model_name_given_to_get_model() {
    let commands = cli_subcommands();
    let planted = "Download it (or run `swarmllm get-model <name> --all`), or `swarmllm fetch x`. \
                   `swarmllm privacy <name>`, `swarmllm get-model standard` and \
                   `swarmllm --version` are fine.";
    let found = unusable_cli_mentions(planted, &commands);
    assert_eq!(found.len(), 2, "{found:?}");
}

/// Does a function body that builds a `KvCacheStore` also sweep it? Whitespace
/// is removed first, so a chain rustfmt wrapped (`kv_store\n.cleanup_expired()`)
/// still reads as one.
fn builds_and_sweeps_a_kv_store(body: &str) -> bool {
    let flat: String = body.chars().filter(|c| !c.is_whitespace()).collect();
    flat.contains("KvCacheStore::new(") && flat.contains(".cleanup_expired()")
}

/// A worker's KV-cache store is swept (report #005, 2026-10-07). Its TTL was
/// configured and never run — only the daemon's own store was swept — so a
/// conversation nobody released stayed for the worker's whole life: every
/// segment a node served for another computer, whose coordinator releases only
/// its own workers. On a peer serving a 30B, a reply 71 s in was refused for
/// "other conversations" that had ended.
#[test]
fn a_workers_kv_store_is_swept_by_the_worker_that_builds_it() {
    let src = std::fs::read_to_string(repo_root().join("src/inference/model_worker.rs"))
        .expect("read model_worker.rs");
    let body = fn_body(&src, "pub async fn run_worker(")
        .expect("run_worker moved — move this guard with it");
    assert!(
        builds_and_sweeps_a_kv_store(body),
        "`run_worker` builds the worker's KvCacheStore and must run its TTL sweep \
         (`cleanup_expired`) — nothing else in the worker process ever does"
    );
}

/// The guard above, against the defect it exists to catch — planted.
#[test]
fn the_kv_sweep_guard_catches_a_store_nobody_sweeps() {
    let unswept = "{\n    let kv_store = Arc::new(KvCacheStore::new(\n        ttl,\n    ));\n    loop { kv_store.occupancy(); }\n}";
    assert!(!builds_and_sweeps_a_kv_store(unswept));
    let wrapped = "{\n    let kv_store = Arc::new(KvCacheStore::new(ttl));\n    kv_store\n        .cleanup_expired();\n}";
    assert!(builds_and_sweeps_a_kv_store(wrapped));
}

/// Is every message a worker loop hands to `handle_daemon_msg` preceded by an
/// `apply_cancels` call made since the message before it? The text before each
/// hand-off, back to the previous one, must call it.
fn every_message_is_handled_after_the_cancels_before_it(body: &str) -> bool {
    let pieces: Vec<&str> = body.split("handle_daemon_msg(").collect();
    pieces.len() > 1
        && pieces[..pieces.len() - 1]
            .iter()
            .all(|before| before.contains("apply_cancels("))
}

/// A cancel that reached a worker before a message is settled before that
/// message is handled (2026-11-25). The reader task marks a cancel and does not
/// wake the loop, and the loop released a cancelled request's cache only after
/// the NEXT message. On a computer serving part of a split, that next message
/// is usually the coordinator's next request asking whether it fits: a card
/// with room for one conversation turned it down for the cache the cancel had
/// already ended, and the reply failed.
#[test]
fn a_worker_settles_the_cancels_before_each_message_it_handles() {
    let src = std::fs::read_to_string(repo_root().join("src/inference/model_worker.rs"))
        .expect("read model_worker.rs");
    let body = fn_body(&src, "pub async fn run_worker(")
        .expect("run_worker moved — move this guard with it");
    assert!(
        every_message_is_handled_after_the_cancels_before_it(body),
        "every `handle_daemon_msg` call in `run_worker` must follow an `apply_cancels` \
         call made since the message before it — a message weighed before the cancels \
         queued ahead of it sees caches already ended"
    );
}

/// The guard above, against the defect it exists to catch — planted.
#[test]
fn the_cancel_order_guard_catches_a_message_handled_before_the_cancels() {
    let settled_after = "{ let m = rx.recv(); handle_daemon_msg(m);\n  for _ in 0..16 { apply_cancels(&c); handle_daemon_msg(m2); }\n  apply_cancels(&c); }";
    assert!(!every_message_is_handled_after_the_cancels_before_it(
        settled_after
    ));
    let settled_before = "{ let m = rx.recv(); apply_cancels(&c); handle_daemon_msg(m);\n  for _ in 0..16 { apply_cancels(&c); handle_daemon_msg(m2); } }";
    assert!(every_message_is_handled_after_the_cancels_before_it(
        settled_before
    ));
    assert!(!every_message_is_handled_after_the_cancels_before_it(
        "{ apply_cancels(&c); }"
    ));
}

/// The first libp2p-upnp release that backs off a mapping the router refused
/// (libp2p PR 6128). 0.5.0 re-asked the moment each refusal came back, for the
/// node's whole life.
const UPNP_BACKS_OFF: (u64, u64) = (0, 6);

/// The libp2p-upnp versions in a `cargo tree --prefix none` listing older than
/// [`UPNP_BACKS_OFF`]. Read from the TREE, which is feature-resolved: the
/// lockfile still lists the facade's 0.5.0 (named only through a weak
/// `libp2p-upnp?/tokio` feature, rust-lang/cargo#10801) though nothing builds it.
fn upnp_versions_without_the_backoff(tree: &str) -> Vec<String> {
    built_versions_older_than(tree, "libp2p-upnp", UPNP_BACKS_OFF)
}

/// The versions of `krate` in a `cargo tree --prefix none` listing whose
/// (major, minor) is below `floor`.
fn built_versions_older_than(tree: &str, krate: &str, floor: (u64, u64)) -> Vec<String> {
    let prefix = format!("{krate} v");
    tree.lines()
        .filter_map(|line| line.trim().strip_prefix(prefix.as_str()))
        .filter_map(|rest| rest.split_whitespace().next())
        .filter(|version| {
            let mut parts = version.split('.').map(|p| p.parse::<u64>().unwrap_or(0));
            let major_minor = (parts.next().unwrap_or(0), parts.next().unwrap_or(0));
            major_minor < floor
        })
        .map(str::to_string)
        .collect()
}

/// The normal-dependency tree this build compiles, one `name vX.Y.Z` a line —
/// feature-resolved, unlike the lockfile.
fn normal_dependency_tree() -> String {
    let out = std::process::Command::new(env!("CARGO"))
        .args([
            "tree", "-e", "normal", "--prefix", "none", "--format", "{p}", "--frozen",
        ])
        .current_dir(repo_root())
        .output()
        .expect("cargo tree");
    assert!(
        out.status.success(),
        "cargo tree failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// UPnP is the release that backs off (2026-10-08). On 0.5.0 a node whose ports
/// another device held — a second node behind the same router — asked the
/// router for them again as soon as each refusal arrived, for as long as it ran,
/// and said nothing at the default log level. Re-enabling the facade's `upnp`
/// feature, or pinning the direct dependency back, brings that loop back.
#[test]
fn upnp_is_the_release_that_backs_off() {
    let tree = normal_dependency_tree();
    assert!(
        tree.lines().any(|l| l.trim().starts_with("libp2p-upnp v")),
        "no libp2p-upnp in the build — if UPnP was removed on purpose, remove this guard"
    );
    let old = upnp_versions_without_the_backoff(&tree);
    assert!(
        old.is_empty(),
        "libp2p-upnp {old:?} is built — it retries a refused mapping without pause. Keep the \
         facade's `upnp` feature OFF and the direct `libp2p-upnp` dependency at 0.6 or later"
    );
}

/// The guard above, against the listing it exists to catch — planted.
#[test]
fn the_upnp_guard_catches_the_release_without_the_backoff() {
    let planted =
        "libp2p v0.56.0\nlibp2p-upnp v0.5.0\nlibp2p-upnp v0.6.0\nlibp2p-upnp v0.10.1 (*)\n";
    assert_eq!(upnp_versions_without_the_backoff(planted), vec!["0.5.0"]);
}

/// The P2P TCP port is `network::manager::p2p_tcp_port(listen_port)`, never a
/// sum written at the call site (pre-release review, 2026-11-09). Four sites —
/// the invite code, the WSL firewall advice (twice) and the anchor's startup
/// banner — wrote `port + 10`, an unchecked `u16` sum: past 65525 it panics in
/// a debug build and wraps in a release one, so an invite code named a port
/// nothing listened on while the listener saturated to 65535.
#[test]
fn the_p2p_tcp_port_is_never_an_unchecked_sum() {
    let mut offenders = Vec::new();
    for path in rust_sources_under("src") {
        let src = std::fs::read_to_string(&path).expect("read a source file");
        for line in strip_c_comments(&production_code(&src)).lines() {
            if unchecked_port_sum(line) {
                offenders.push(format!("{}: {}", path.display(), line.trim()));
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "an unchecked `port + 10` — name the P2P TCP port with \
         `crate::network::manager::p2p_tcp_port(port)`:\n{}",
        offenders.join("\n")
    );
}

/// Does this line add 10 to a name ending in `port` with a bare `+`?
fn unchecked_port_sum(line: &str) -> bool {
    let mut from = 0;
    while let Some(at) = line[from..].find("port") {
        let end = from + at + "port".len();
        from = end;
        let continues_the_name = line[end..]
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
        if continues_the_name {
            continue;
        }
        let Some(after_plus) = line[end..].trim_start().strip_prefix('+') else {
            continue;
        };
        let Some(tail) = after_plus.trim_start().strip_prefix("10") else {
            continue;
        };
        if !tail.starts_with(|c: char| c.is_ascii_digit() || c == '.') {
            return true;
        }
    }
    false
}

/// The guard above, against the spellings it exists to catch — planted.
#[test]
fn the_port_sum_guard_catches_each_spelling() {
    for planted in [
        "let tcp_port = port + 10;",
        "p2p_tcp = port+10,",
        "self.config.node.listen_port + 10)",
        "format!(\"{}\", port +  10)",
    ] {
        assert!(unchecked_port_sum(planted), "missed: {planted}");
    }
    for fine in [
        "let tcp_port = crate::network::manager::p2p_tcp_port(port);",
        "port + 100",
        "port + 1",
        "port + 10.5",
        "listen_port.saturating_add(10)",
        "portion + 10",
    ] {
        assert!(!unchecked_port_sum(fine), "flagged: {fine}");
    }
}

/// The first igd-next that resolves a router's control URL as a URL (0.18,
/// `common::endpoint`). 0.16 pasted it after the router's address as text.
const IGD_JOINS_THE_CONTROL_URL: (u64, u64) = (0, 18);

/// UPnP reaches a router that lists an absolute control URL (2026-10-23). On
/// igd-next 0.16 a router describing its WAN service at
/// `http://192.168.1.1:5555/ctrl?11` was asked at
/// `http://192.168.1.1:5555http://192.168.1.1:5555/ctrl?11`, and the node logged
/// "no IGD gateway found" with UPnP on at the router. vendor/libp2p-upnp is
/// 0.6.0 built on igd-next 0.18; a libp2p that needs a newer libp2p-upnp leaves
/// that patch unused, and the registry copy brings 0.16 back without an error.
#[test]
fn upnp_reaches_a_router_that_lists_an_absolute_control_url() {
    let tree = normal_dependency_tree();
    assert!(
        tree.lines().any(|l| l.trim().starts_with("igd-next v")),
        "no igd-next in the build — if UPnP was removed on purpose, remove this guard"
    );
    let old = built_versions_older_than(&tree, "igd-next", IGD_JOINS_THE_CONTROL_URL);
    assert!(
        old.is_empty(),
        "igd-next {old:?} is built — it cannot reach a router whose control URL is \
         absolute. Keep `[patch.crates-io] libp2p-upnp` pointing at vendor/libp2p-upnp \
         (igd-next 0.18), or move to a libp2p-upnp release that needs 0.18 itself"
    );
}

/// The guard above, against the listing it exists to catch — planted.
#[test]
fn the_igd_guard_catches_the_release_that_pastes_the_control_url() {
    let planted = "libp2p-upnp v0.6.0\nigd-next v0.16.2\nigd-next v0.18.0 (*)\nigd-next-x v0.1.0\n";
    assert_eq!(
        built_versions_older_than(planted, "igd-next", IGD_JOINS_THE_CONTROL_URL),
        vec!["0.16.2"]
    );
}

/// Machine memory is read in ONE place: `daemon::machine_memory`.
///
/// Five places read it — the planner's RAM budget, the worker's admission,
/// the health monitor's advertisement, the stats API and the pool's device
/// stats — and each called `sysinfo` itself, so none saw a container's memory
/// limit: a node in a 4 GB container planned, advertised and admitted against
/// the whole host. Three readers that disagreed also left the release gate's
/// failover step at the mercy of the machine's free RAM (FUTURE_WORK #162 b).
/// A sixth reader calling `sysinfo` directly would bring both back.
#[test]
fn machine_memory_is_read_in_one_place() {
    let root = repo_root();
    let files: Vec<(String, String)> = rust_files_under(&root.join("src"))
        .into_iter()
        .map(|p| {
            let rel = p
                .strip_prefix(&root)
                .unwrap_or(&p)
                .to_string_lossy()
                .replace('\\', "/");
            (rel, std::fs::read_to_string(&p).unwrap_or_default())
        })
        .collect();
    let offenders = machine_memory_reads_outside_the_reader(&files);
    assert!(
        offenders.is_empty(),
        "machine memory read outside `daemon::machine_memory` — call \
         `machine_memory()` / `machine_memory_mb()` instead, so a container's \
         limit is honoured everywhere:\n  {}",
        offenders.join("\n  ")
    );
}

/// Every statement outside `src/daemon/machine_memory.rs` reading the
/// machine's memory through `sysinfo`.
fn machine_memory_reads_outside_the_reader(files: &[(String, String)]) -> Vec<String> {
    const READS: [&str; 5] = [
        ".total_memory()",
        ".available_memory()",
        ".used_memory()",
        ".free_memory()",
        ".cgroup_limits()",
    ];
    let mut out = Vec::new();
    for (path, src) in files {
        if path.ends_with("src/daemon/machine_memory.rs") {
            continue;
        }
        for (line, st) in statements(src) {
            if READS.iter().any(|r| st.contains(r)) {
                out.push(format!("{path}:{line}: {st}"));
            }
        }
    }
    out
}

#[test]
fn the_machine_memory_guard_sees_a_reader_rustfmt_has_wrapped() {
    let planted = vec![
        (
            "src/model/x.rs".to_string(),
            "fn f() {\n    let t = sys\n        .total_memory() / 1024;\n}\n".to_string(),
        ),
        (
            "src/api/y.rs".to_string(),
            "fn g() { let a = s.available_memory(); }\n".to_string(),
        ),
        (
            "src/daemon/machine_memory.rs".to_string(),
            "fn h() { let a = s.available_memory(); }\n".to_string(),
        ),
        (
            "src/api/z.rs".to_string(),
            "fn k() { let m = p.memory(); }\n".to_string(),
        ),
    ];
    let found = machine_memory_reads_outside_the_reader(&planted);
    assert_eq!(found.len(), 2, "{found:?}");
    assert!(found[0].starts_with("src/model/x.rs") && found[1].starts_with("src/api/y.rs"));
}

/// The number assigned to `name` in `src` (`const NAME: u64 = 45;`,
/// `var NAME = 30000;`), digits only.
fn assigned_number(src: &str, name: &str) -> Option<u64> {
    let at = src.find(name)?;
    let after_eq = &src[at..][src[at..].find('=')? + 1..];
    let digits: String = after_eq
        .trim_start()
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '_')
        .filter(|c| *c != '_')
        .collect();
    digits.parse().ok()
}

/// **A restarted node waits for an open dashboard longer than that dashboard
/// can take to come back** (#267). The page retries its connection on a backoff
/// capped by `WS_RETRY_MAX_MS`, then asks for a ticket; a window shorter than
/// that opens a second tab beside a first that was about to reconnect — which
/// is the defect the window exists to stop. The two numbers live in two
/// languages, so only this compares them.
#[test]
fn the_dashboard_reconnect_window_outlasts_the_pages_retry_backoff() {
    let root = repo_root();
    let page =
        std::fs::read_to_string(root.join("frontend/js/components/notifications.js")).unwrap();
    let daemon = std::fs::read_to_string(root.join("src/daemon/background.rs")).unwrap();
    let retry_max_ms =
        assigned_number(&page, "WS_RETRY_MAX_MS").expect("notifications.js sets WS_RETRY_MAX_MS");
    let window_secs = assigned_number(&daemon, "const DASHBOARD_RECONNECT_WINDOW_SECS")
        .expect("background.rs sets DASHBOARD_RECONNECT_WINDOW_SECS");
    // A ticket round trip and Chrome's once-a-second batching of a hidden
    // tab's timers, with room to spare.
    let margin_ms = 10_000;
    assert!(
        window_secs * 1000 >= retry_max_ms + margin_ms,
        "a restarted node waits {window_secs} s for an open dashboard to reconnect, but the page \
         may wait {retry_max_ms} ms between attempts: raise DASHBOARD_RECONNECT_WINDOW_SECS to at \
         least {} s",
        (retry_max_ms + margin_ms).div_ceil(1000)
    );
    assert_eq!(assigned_number("var X_MS = 30000;", "X_MS"), Some(30000));
    assert_eq!(
        assigned_number("const Y: u64 = 1_500;", "const Y"),
        Some(1500)
    );
}

/// Every READ of a `.online` field in `text` — a write (`.online = …`) and a
/// longer name (`.online_count`) are not reads.
fn stored_online_reads(text: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    for (line, stmt) in statements(text) {
        for (at, _) in stmt.match_indices(".online") {
            let rest = &stmt[at + ".online".len()..];
            if rest.starts_with(|c: char| c.is_alphanumeric() || c == '_') {
                continue;
            }
            let rest = rest.trim_start();
            if rest.starts_with('=') && !rest.starts_with("==") {
                continue;
            }
            out.push((line, stmt.clone()));
        }
    }
    out
}

/// **A pool member's liveness is read through `pool::types::member_is_online`,
/// never its stored `online` flag** — set when a device joins or reports and
/// never cleared, it showed a device stopped two days earlier as on line in
/// `swarmllm pool status` (field report 2026-10-15). The flag stays on the
/// wire for older nodes; nothing may read it.
#[test]
fn a_pool_members_liveness_is_never_read_from_its_stored_flag() {
    // The scan sees a read, wrapped or not, and passes a write.
    assert_eq!(
        stored_online_reads("let on = m\n    .online;\nmember.online = true;\n").len(),
        1
    );
    assert!(stored_online_reads("if m.online_count == 0 {}").is_empty());
    let mut offenders = Vec::new();
    for f in walk_rs_files(&repo_root().join("src").to_string_lossy()) {
        let text = std::fs::read_to_string(&f).unwrap_or_default();
        for (line, stmt) in stored_online_reads(&text) {
            offenders.push(format!("{f}:{line}: {stmt}"));
        }
    }
    assert!(
        offenders.is_empty(),
        "read a pool member's liveness through `pool::types::member_is_online`, \
         not its stored flag:\n{offenders:#?}"
    );
}

/// Where `marker` sits in `text`: the name of the function around each
/// occurrence (the last `fn` line above it). Comment lines are skipped.
fn enclosing_fn_names(text: &str, marker: &str) -> Vec<String> {
    let mut current = String::new();
    let mut out = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("//") {
            continue;
        }
        if let Some(at) = trimmed.find("fn ") {
            let before = &trimmed[..at];
            let is_signature = before.split_whitespace().all(|w| {
                matches!(w, "pub" | "async" | "const" | "unsafe") || w.starts_with("pub(")
            });
            if is_signature {
                current = trimmed[at + 3..]
                    .split(['(', '<'])
                    .next()
                    .unwrap_or("")
                    .to_string();
            }
        }
        if line.contains(marker) {
            out.push(current.clone());
        }
    }
    out
}

/// **Every download nobody asked for asks `SharedState::metered_hold` first** — a fresh laptop took 1.4 GB over a phone's tether in five minutes
/// (field report 2026-10-15; `daemon::metered`). A new place that starts a
/// download on its own must ask it, or be listed here with why it need not.
#[test]
fn every_automatic_download_asks_whether_the_connection_is_metered() {
    // The rebalancer used to start whole-model downloads of its own; it now
    // wakes the download pass instead (pre-release review, 2026-10-15), so a
    // start there is in neither list and fails here.
    const ASKS: &[(&str, &str)] = &[("src/model/auto_manage/manager.rs", "evaluate_and_download")];
    const NEED_NOT: &[(&str, &str)] = &[
        // A part already held being repaired, or a download already under way.
        (
            "src/model/auto_manage/manager.rs",
            "complete_pending_shard_fetches",
        ),
        // The owner asked for the model.
        ("src/api/admin_models/listing.rs", "add_model_interest"),
        // The receiving end.
        ("src/model/acquisition.rs", "run"),
    ];
    assert_eq!(
        enclosing_fn_names(
            "    pub(super) async fn pass(&self) {\n        // self.trigger_download(c)\n        self.trigger_download(c).await;\n",
            ".trigger_download("
        ),
        ["pass"],
        "the scan names the function a start sits in, and skips a comment"
    );
    let mut offenders = Vec::new();
    for f in walk_rs_files(&repo_root().join("src").to_string_lossy()) {
        let rel = f
            .strip_prefix(&format!("{}/", repo_root().display()))
            .unwrap_or(&f)
            .to_string();
        let text = std::fs::read_to_string(&f).unwrap_or_default();
        let mut starts = enclosing_fn_names(&text, ".trigger_download(");
        starts.extend(enclosing_fn_names(&text, "AcquisitionCommand::Acquire {"));
        for name in starts {
            let site = (rel.as_str(), name.as_str());
            if NEED_NOT.contains(&site) {
                continue;
            }
            if !ASKS.contains(&site) {
                offenders.push(format!(
                    "{rel}: `{name}` starts a download and is in neither list"
                ));
                continue;
            }
            let body = fn_body(&text, &format!("fn {name}(")).unwrap_or("");
            let asks = body.find("metered_hold().await");
            let starts_at = [".trigger_download(", "AcquisitionCommand::Acquire {"]
                .iter()
                .filter_map(|m| body.find(m))
                .min();
            if !matches!((asks, starts_at), (Some(a), Some(s)) if a < s) {
                offenders.push(format!(
                    "{rel}: `{name}` starts a download without asking `metered_hold()` first"
                ));
            }
        }
    }
    assert!(offenders.is_empty(), "{offenders:#?}");
}

/// The dispatcher's arms that take a peer's work (a per-peer slot) without
/// asking the rules for a request that has not started — where the metered
/// hold (#277) and the reserve for running requests (#123) are answered.
fn peer_work_arms_without_admission(dispatch: &str) -> Vec<String> {
    let mut arms: Vec<(String, String)> = Vec::new();
    for line in dispatch.lines() {
        let t = line.trim_start();
        let t = t.strip_prefix("msg @ ").unwrap_or(t);
        if let Some(rest) = t.strip_prefix("SwarmMessage::") {
            if t.trim_end().ends_with("=> {") {
                let name: String = rest
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric())
                    .collect();
                arms.push((name, String::new()));
                continue;
            }
        }
        if let Some((_, body)) = arms.last_mut() {
            body.push_str(line);
            body.push('\n');
        }
    }
    arms.into_iter()
        .filter(|(_, body)| {
            (body.contains("PeerWorkSlot::try_take(") || body.contains("StreamWorkSlot::try_take("))
                && !body.contains("admits_a_new_request(")
                && !body.contains("admit_own_forward(")
        })
        .map(|(name, _)| name)
        .collect()
}

/// **Every upload a peer starts asks whether this node holds back on a
/// metered connection** (#277, `daemon::metered`): new work for a peer (the
/// dispatcher's arms that take a peer's work go through
/// `admits_a_new_request`, whose metered answer is a required argument), the
/// parts and prompt-cache snapshots a peer asks for (answered as a miss), and
/// the capability that tells planners to skip this node. Delivery Optimization
/// stops the same uploads on a metered connection; a tester paid for 9 GB over
/// a phone's tether (field report 2026-10-15).
#[test]
fn every_upload_a_peer_starts_asks_whether_the_connection_is_metered() {
    assert_eq!(
        peer_work_arms_without_admission(
            "    SwarmMessage::Planted(req) => {\n        let s = PeerWorkSlot::try_take(&c, &p, 4);\n    }\n    SwarmMessage::LayerForward(f) => {\n        PeerWorkSlot::try_take(&c, &p, 4);\n        admit_own_forward(&f, s, &sem, 8, hold);\n    }\n"
        ),
        ["Planted"],
        "the scan sees an arm that takes a peer's work without the admission rules"
    );
    let dispatch =
        std::fs::read_to_string("src/daemon/dispatch/mod.rs").expect("read dispatch/mod.rs");
    let live = dispatch.split("#[cfg(test)]").next().unwrap_or(&dispatch);
    assert_eq!(
        peer_work_arms_without_admission(live),
        Vec::<String>::new(),
        "an arm takes a peer's work without `admits_a_new_request` — a new request \
         would be served on a metered connection"
    );
    let arms = live.matches("PeerWorkSlot::try_take(").count();
    assert!(
        arms >= 3,
        "the scan found {arms} places that take a peer's work"
    );

    let requests =
        std::fs::read_to_string("src/network/manager/requests.rs").expect("read requests.rs");
    for (arm, next, serves) in [
        (
            "SwarmRequest::ShardTransfer(",
            "SwarmRequest::PrefixKvFetch(",
            "prepare_shard_read(",
        ),
        (
            "SwarmRequest::PrefixKvFetch(",
            "SwarmRequest::TensorPayload(",
            "pending_prefix_kv_inbound.len()",
        ),
    ] {
        let start = requests
            .find(arm)
            .unwrap_or_else(|| panic!("{arm} moved — re-point this guard"));
        let end = requests[start..]
            .find(next)
            .map(|e| start + e)
            .unwrap_or_else(|| panic!("{next} moved — re-point this guard"));
        let body = &requests[start..end];
        let asks = body.find("metered_hold_now()");
        let serves_at = body.find(serves);
        assert!(
            matches!((asks, serves_at), (Some(a), Some(s)) if a < s),
            "{arm} must ask `metered_hold_now()` before it serves ({serves})"
        );
    }

    let monitor = std::fs::read_to_string("src/health/monitor.rs").expect("read monitor.rs");
    let body = method_body(&monitor, "    async fn broadcast_capabilities(")
        .expect("broadcast_capabilities was renamed — re-point this guard");
    let setter = statements(body)
        .into_iter()
        .find(|(_, s)| s.contains("can_serve_inference:"))
        .map(|(_, s)| s)
        .expect("broadcast_capabilities must set `can_serve_inference`");
    // The field's own expression, not the whole struct literal around it.
    let field = setter
        .split("can_serve_inference:")
        .nth(1)
        .and_then(|rest| rest.split(',').next())
        .unwrap_or("");
    // One answer for the capability and the dispatcher (#444): the field reads
    // the hold `peer_work_hold_now()` returns, and that answer asks every reason
    // — so a reason added there withdraws inference here too.
    assert!(
        field.contains("peer_work_hold"),
        "the capability must withdraw inference while this node holds back new \
         work for other computers, from the one answer the dispatcher reads, or \
         planners keep choosing a node that refuses: `can_serve_inference:{field}`"
    );
    assert!(
        statements(body)
            .iter()
            .any(|(_, s)| s.contains("peer_work_hold_now()")),
        "broadcast_capabilities must read its hold from `peer_work_hold_now()`"
    );
    let heat = std::fs::read_to_string("src/daemon/host_heat.rs").expect("read host_heat.rs");
    let answer = method_body(&heat, "    pub fn peer_work_hold_now(")
        .expect("peer_work_hold_now was renamed — re-point this guard");
    for (asks, reason) in [
        ("metered_hold_now()", "a metered connection (#277)"),
        ("host_heat_hold_now()", "a computer cooling down (#440)"),
        ("update_drain.now()", "an update draining this node (#444)"),
    ] {
        assert!(
            statements(answer).iter().any(|(_, s)| s.contains(asks)),
            "`peer_work_hold_now` must hold back for {reason} (`{asks}`), or a \
             node in that state keeps taking new work and keeps being offered it"
        );
    }
}

/// The admission calls in `src` — `admits_a_new_request(` / `admit_own_forward(`
/// / `admit_stream_chunk(` (a prompt piece starts a request too, #171) outside
/// their own definitions and outside `admit_own_forward`'s body, which passes
/// its argument on — whose arguments do not ask `peer_work_hold_now()`.
fn admission_calls_missing_the_hold(src: &str) -> (usize, Vec<String>) {
    let mut code = production_code(src);
    if let Some(body) = fn_body(&code, "fn admit_own_forward(") {
        let blank = " ".repeat(body.len());
        code = code.replacen(body, &blank, 1);
    }
    let mut calls = 0;
    let mut missing = Vec::new();
    for (line, stmt) in statements(&code) {
        if !(stmt.contains("admits_a_new_request(")
            || stmt.contains("admit_own_forward(")
            || stmt.contains("admit_stream_chunk("))
        {
            continue;
        }
        if stmt.trim_start().starts_with("fn ") || stmt.contains(" fn ") || stmt.starts_with("use ")
        {
            continue;
        }
        calls += 1;
        if !stmt.contains("peer_work_hold_now()") {
            missing.push(format!("line {line}: {stmt}"));
        }
    }
    (calls, missing)
}

#[test]
fn the_admission_hold_guard_sees_a_call_that_asks_nothing() {
    let planted = "fn x() {\n    if let Err(why) = admits_a_new_request(\n        sem.available_permits(),\n        limit,\n        None,\n        &use_,\n    ) {\n        return;\n    }\n}\n";
    let (calls, missing) = admission_calls_missing_the_hold(planted);
    assert_eq!((calls, missing.len()), (1, 1), "{missing:?}");
    let asked = planted.replace(
        "        None,",
        "        shared_state.peer_work_hold_now(),",
    );
    assert_eq!(admission_calls_missing_the_hold(&asked), (1, Vec::new()));
    let stream = "fn x() {\n    let admitted = match forward.stream_seq {\n        Some(seq) => admit_stream_chunk(\n            &forward,\n            None,\n            || judge(),\n        )\n        .and_then(|()| take()),\n        None => own(),\n    };\n}\n";
    let (calls, missing) = admission_calls_missing_the_hold(stream);
    assert_eq!((calls, missing.len()), (1, 1), "{missing:?}");
}

/// Every place the dispatcher starts a peer's request asks the ONE hold answer
/// (`SharedState::peer_work_hold_now`: a metered connection, #277, or a computer
/// cooling down, #440) — never `None`, never only one of the two reasons.
#[test]
fn every_new_request_a_peer_starts_asks_whether_this_node_holds_back() {
    let src = std::fs::read_to_string("src/daemon/dispatch/mod.rs").expect("read dispatch/mod.rs");
    let (calls, missing) = admission_calls_missing_the_hold(&src);
    assert!(
        calls >= 4,
        "the forward, stream, whole-model and image-encode admissions moved — re-point this guard ({calls} found)"
    );
    assert!(
        missing.is_empty(),
        "a peer's new request is admitted without asking `peer_work_hold_now()`:\n{}",
        missing.join("\n")
    );
    let ask = std::fs::read_to_string("src/daemon/dispatch/prompt_admission.rs")
        .expect("read prompt_admission.rs");
    assert!(
        ask.contains("peer_work_hold_now()") && !ask.contains("metered_hold_now()"),
        "a peer's prompt-admission ask must be refused for the same reasons its forwards would be"
    );
}

/// The names that read this computer's memory budget — an `nvidia-smi` on a
/// computer with a graphics card.
const CARD_READINGS: &[&str] = &[
    "node_model_budget_mb",
    "node_ram_model_budget_mb",
    "compute_vram_budget",
    "query_gpu_vram_free_mb",
    "nvml::",
    "card_budget_for_planning",
];

fn reads_the_card(body: &str) -> Option<&'static str> {
    CARD_READINGS.iter().copied().find(|n| body.contains(n))
}

/// **The capacity snapshot reads nothing from the card** — it is rebuilt ON
/// the network loop at every peer connect and disconnect, and an `nvidia-smi`
/// there is 2-6 s on a busy card under WSL (gotcha #831; pre-release review,
/// 2026-10-15). The model budget it carries is read by the health monitor's
/// tick, on a blocking thread (`refresh_swarm_capacity_reading_the_budget`),
/// and passed in.
#[test]
fn the_capacity_snapshot_built_on_the_network_loop_reads_nothing_from_the_card() {
    assert_eq!(
        reads_the_card("fn x() {\n    let b = crate::model::auto_manage::vram::node_model_budget_mb(state);\n}\n"),
        Some("node_model_budget_mb"),
        "the scan sees a budget read"
    );
    assert_eq!(
        reads_the_card("fn x(model_budget_mb: Option<u64>) {}\n"),
        None
    );

    let path = repo_root().join("src/daemon/state/capacity.rs");
    let text = std::fs::read_to_string(&path).unwrap();
    for name in [
        "compute_swarm_capacity",
        "refresh_swarm_capacity",
        "current_model_budget_mb",
    ] {
        let body = fn_body(&text, &format!("pub fn {name}("))
            .unwrap_or_else(|| panic!("capacity.rs has no `pub fn {name}(`"));
        assert_eq!(
            reads_the_card(body),
            None,
            "`{name}` runs on the network loop and must not read the card"
        );
    }
    let reader = fn_body(
        &text,
        "pub async fn refresh_swarm_capacity_reading_the_budget(",
    )
    .expect("the budget is read in one place");
    assert!(
        reader.contains("spawn_blocking"),
        "the budget is read on a blocking thread"
    );

    let mut callers = Vec::new();
    for f in walk_rs_files(&repo_root().join("src").to_string_lossy()) {
        let text = std::fs::read_to_string(&f).unwrap_or_default();
        if f.ends_with("daemon/state/capacity.rs") || f.ends_with("daemon/state/mod.rs") {
            continue;
        }
        if text.contains("refresh_swarm_capacity_reading_the_budget(") {
            callers.push(f);
        }
    }
    assert!(
        callers.len() == 1 && callers[0].ends_with("health/monitor.rs"),
        "only the health monitor's tick reads the budget for the snapshot: {callers:?}"
    );
}

/// Every place a `SplitModel` reads its token-embedding table OTHER than
/// `embed_tokens` — the scan behind
/// `every_token_lookup_goes_through_embed_tokens`.
///
/// Outside that one method the table may only be asked about (`is_some`,
/// `is_none`, how many rows it has — `SplitModel::embedding_rows`, which a
/// forward's token ids are checked against — and where it lives,
/// `SplitModel::token_table_at_home`, #507), set aside (`take`), put back
/// (`=`) or handed on whole to a view of the model (`split::view`, #449: a
/// `.clone()` the statement does nothing else with — the view's own lookups go
/// through ITS `embed_tokens` — or to a reply's guesser, `SplitModel::word_rows`,
/// whose one reader widens too, #751). Anything else reads it.
fn token_table_reads_outside_embed_tokens(text: &str) -> Vec<(usize, String)> {
    let body = method_body(text, "fn table_rows(").unwrap_or("");
    // Blank the one method out, keeping its line breaks so a reported line
    // is the file's own.
    let blank = "\n".repeat(body.matches('\n').count());
    let scanned = if body.is_empty() {
        text.to_string()
    } else {
        text.replacen(body, &blank, 1)
    };
    let mut out = Vec::new();
    for (line_no, st) in statements(&scanned) {
        let mut rest = st.as_str();
        while let Some(at) = rest.find("self.tok_embeddings") {
            let after = &rest[at + "self.tok_embeddings".len()..];
            let allowed = [
                ".is_some()",
                ".is_none()",
                ".take()",
                " = ",
                ".as_ref().map(TokenEmbedding::rows)",
                ".as_ref().map(TokenEmbedding::device)",
            ]
            .iter()
            .any(|ok| after.starts_with(ok))
                || after.strip_prefix(".clone()").is_some_and(|rest| {
                    let rest = rest.trim_start();
                    rest.is_empty()
                        || rest.starts_with(['}', ','])
                        || (rest == ";" && st.trim_start().starts_with("return "))
                });
            if !allowed {
                out.push((line_no, st.trim().to_string()));
                break;
            }
            rest = after;
        }
    }
    out
}

/// The token-embedding table is kept as f16 (`EMBEDDING_DTYPE`) and every
/// layer after it reads f32 — on a processor a norm REFUSES f16
/// (`attn_norm: unsupported dtype for rmsnorm F16`; a card accepts it, so a
/// card node never shows the fault). `SplitModel::embed_tokens` is the one
/// lookup: the table, the widening, Gemma's scale. Three paths have done their
/// own lookup and dropped the widening: the batched forward (gotcha #241: every
/// request on a processor failed once two overlapped), and on 2026-10-19 the
/// first segment's picture splice (every picture on a processor) and tensor
/// parallelism's embed step (gotcha #901).
#[test]
fn every_token_lookup_goes_through_embed_tokens() {
    let root = repo_root();
    let mut offenders: Vec<String> = Vec::new();
    for p in rust_files_under(&root.join("src/inference/split")) {
        let rel = p
            .strip_prefix(&root)
            .unwrap_or(&p)
            .to_string_lossy()
            .replace('\\', "/");
        // Tests build tables by hand; the loader builds the field itself.
        if rel.contains("/tests/") || rel.contains("/loader/") {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&p) else {
            continue;
        };
        for (line_no, st) in token_table_reads_outside_embed_tokens(&text) {
            offenders.push(format!("{rel}:{line_no}: {st}"));
        }
        // The rows before the model's scale or norm: a drafter trained on them
        // reads them, a forward never does.
        let bare = ["fn embed_tokens(", "fn rows_for_a_drafter("]
            .iter()
            .filter_map(|name| method_body(&text, name))
            .map(|body| body.matches("self.table_rows(").count())
            .sum::<usize>();
        if text.matches("self.table_rows(").count() != bare {
            offenders.push(format!("{rel}: `self.table_rows(` in a forward"));
        }
    }
    assert!(
        offenders.is_empty(),
        "embed tokens with `self.embed_tokens(&ids)?` — it widens the f16 table's \
         rows to the f32 the layers read and applies Gemma's scale; a lookup of \
         its own fails every request on a processor (gotchas #241, #901):\n{}",
        offenders.join("\n")
    );
}

/// The scan above must see the two shapes that shipped: a lookup chained off
/// `.as_ref()` and one bound by `if let Some(ref ..)`, each wrapped by rustfmt.
/// Asking the row count is not a lookup; a lookup through `.map` still is;
/// handing the table on whole to a view or a caller is not, a lookup off its
/// clone, or a clone kept in a variable, is.
#[test]
fn the_token_lookup_guard_catches_both_shapes_that_shipped() {
    let planted = "impl SplitModel {\n    fn table_rows(&self, input: &Tensor) -> Result<Tensor, SwarmError> {\n        let emb = self\n            .tok_embeddings\n            .as_ref()\n            .unwrap()\n            .forward(input)?;\n        Ok(emb)\n    }\n    fn splice(&self) {\n        let is_first = self.tok_embeddings.is_some();\n        let tok_emb_layer = self\n            .tok_embeddings\n            .as_ref()\n            .unwrap();\n    }\n    fn tp(&mut self) {\n        if let Some(ref emb) = self.tok_embeddings {\n            emb.forward(&input);\n        }\n        let t = self.tok_embeddings.take();\n        self.tok_embeddings = t;\n    }\n    fn rows(&self) -> Option<usize> {\n        self.tok_embeddings\n            .as_ref()\n            .map(TokenEmbedding::rows)\n    }\n    fn mapped(&self) {\n        let e = self.tok_embeddings.as_ref().map(|t| t.forward(&input));\n    }\n    fn view(&self) -> Self {\n        Self {\n            tok_embeddings: if first {\n                self.tok_embeddings.clone()\n            } else {\n                None\n            },\n        }\n    }\n    fn cloned_lookup(&self) {\n        let e = self.tok_embeddings.clone().unwrap().forward(&input);\n    }\n    fn handed_on(&self) {\n        if self.tok_embeddings.is_some() {\n            return self.tok_embeddings.clone();\n        }\n    }\n    fn kept_for_a_lookup(&self) {\n        let t = self.tok_embeddings.clone();\n    }\n}\n";
    let hits = token_table_reads_outside_embed_tokens(planted);
    let lines: Vec<usize> = hits.iter().map(|(l, _)| *l).collect();
    assert_eq!(lines, vec![12, 18, 30, 42, 50], "found {hits:?}");
}

/// Every node an integration test builds names a data directory of its own.
///
/// `tests/` links the library WITHOUT `cfg(test)`, so `Config::default()` there
/// names the user's real `~/.local/share/swarmllm` — where a live node on the
/// same machine keeps its API key (gotcha #226) and its models (#924: two
/// one-byte "shards" a test wrote showed up as a stray model directory). Unit
/// tests are covered where the path is chosen (`config::node::default_data_dir`).
#[test]
fn every_integration_test_node_has_a_data_dir_of_its_own() {
    let mut found = Vec::new();
    for path in walk_rs_files("tests") {
        if path.ends_with("repo_consistency.rs") {
            continue;
        }
        let src = std::fs::read_to_string(&path).unwrap();
        found.extend(
            nodes_without_a_data_dir(&src)
                .into_iter()
                .map(|line| format!("{path}:{line}")),
        );
    }
    assert!(
        found.is_empty(),
        "these build a node on the user's own data directory — set \
         `config.node.data_dir` to a temporary one: {found:?}"
    );
}

/// The line of every function in `src` that builds a `SharedState` without
/// setting `node.data_dir` first.
fn nodes_without_a_data_dir(src: &str) -> Vec<usize> {
    fn_bodies(src)
        .into_iter()
        .filter(|&(start, end)| {
            let body = &src[start..end];
            body.contains("SharedState::new(")
                && !statements(body)
                    .iter()
                    .any(|(_, s)| s.contains(".node.data_dir ="))
        })
        .map(|(start, _)| src[..start].lines().count() + 1)
        .collect()
}

#[test]
fn the_data_dir_guard_catches_a_node_on_the_default_directory() {
    let planted = "fn spawn() {\n    let config = Config::default();\n    \
                   let (s, _, _) = swarmllm::daemon::SharedState::new(\n        \
                   config, id, db, ex, None,\n    );\n}\n";
    assert_eq!(nodes_without_a_data_dir(planted).len(), 1);
    let wrapped = "fn spawn() {\n    let mut config = Config::default();\n    \
                   config\n        .node\n        .data_dir = dir;\n    \
                   let (s, _, _) = SharedState::new(config, id, db, ex, None);\n}\n";
    assert!(nodes_without_a_data_dir(wrapped).is_empty());
}

/// Every site in `src` that decompresses zstd with no cap on the output, as
/// 1-indexed lines: a `decode_all(` (or `copy_decode(`), or a zstd `Decoder`
/// whose function never `.take(`s from it. Test code and comments are skipped.
fn uncapped_zstd_sites(src: &str) -> Vec<usize> {
    let tests = cfg_test_spans(src);
    let bodies = fn_bodies(src);
    let bare_decoder_is_zstd = src.contains("use zstd");
    let line_of = |at: usize| src[..at].matches('\n').count() + 1;
    let skipped = |at: usize| {
        let line_start = src[..at].rfind('\n').map_or(0, |i| i + 1);
        tests.iter().any(|(s, e)| *s < at && at < *e) || src[line_start..at].contains("//")
    };
    let mut out = Vec::new();
    for needle in ["decode_all(", "copy_decode("] {
        let mut from = 0;
        while let Some(rel) = src[from..].find(needle) {
            let at = from + rel;
            from = at + 1;
            if !skipped(at) {
                out.push(line_of(at));
            }
        }
    }
    let mut from = 0;
    while let Some(rel) = src[from..].find("Decoder::new(") {
        let at = from + rel;
        from = at + 1;
        let path_start = src[..at]
            .rfind(|c: char| !(c.is_alphanumeric() || c == '_' || c == ':'))
            .map_or(0, |i| i + 1);
        let path = &src[path_start..at];
        let is_zstd = path.contains("zstd::") || (path.is_empty() && bare_decoder_is_zstd);
        if !is_zstd || skipped(at) {
            continue;
        }
        let capped = bodies
            .iter()
            .filter(|(s, e)| *s < at && at < *e)
            .min_by_key(|(s, e)| e - s)
            .is_some_and(|&(_, end)| src[at..end].contains(".take("));
        if !capped {
            out.push(line_of(at));
        }
    }
    out.sort_unstable();
    out
}

/// #580: every prompt, stop set and verdict on a pipeline path takes the
/// model's template from ONE read, `PipelineExecutor::header_data`, which
/// fetches a header this computer lacks (`SharedState::model_header_here`).
/// Four sites read the file on their own and none fetched it: a computer whose
/// header prune had given back rendered prompts from the model's name (a
/// caller's `enable_thinking` dropped, gpt-oss not read as harmony).
#[test]
fn a_pipeline_reads_the_model_header_only_through_header_data() {
    let root = repo_root();
    let mut offenders = Vec::new();
    for path in rust_sources_under("src/inference/pipeline") {
        if module_file_is_test_only(&path) {
            continue;
        }
        let rel = path
            .strip_prefix(&root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        let code = production_code(&std::fs::read_to_string(&path).expect("read source"));
        let inside_header_data = code.find("fn header_data(").map(|at| {
            let end = code[at..].find("\n    }\n").map_or(code.len(), |e| at + e);
            (at, end)
        });
        let mut from = 0;
        while let Some(rel_at) = code[from..].find("template_from_header(") {
            let at = from + rel_at;
            from = at + 1;
            if code[..at].ends_with("fn ") {
                continue;
            }
            let sanctioned = inside_header_data.is_some_and(|(s, e)| s < at && at < e);
            if !sanctioned {
                offenders.push(format!("{rel}:{}", code[..at].matches('\n').count() + 1));
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "a pipeline path reads the model header itself instead of through \
         `PipelineExecutor::header_data`, so a computer without the header renders \
         from the model's name: {offenders:?}"
    );
}

/// Where `src` encodes a `LayerForward` itself, outside the gate (line numbers).
fn forward_encodes_outside_the_gate(src: &str) -> Vec<usize> {
    let code = production_code(src);
    let mut out = Vec::new();
    for needle in ["encode_layer_forward(", "encode_layer_forward_encrypted("] {
        let mut from = 0;
        while let Some(rel) = code[from..].find(needle) {
            let at = from + rel;
            from = at + 1;
            let line_start = code[..at].rfind('\n').map_or(0, |i| i + 1);
            let is_definition = code[..at].ends_with("fn ");
            if !is_definition && !code[line_start..at].contains("//") {
                out.push(code[..at].matches('\n').count() + 1);
            }
        }
    }
    out.sort_unstable();
    out
}

/// Every `LayerForward` this node sends crosses the one sender-side gate in
/// `network::pipeline_stream` (`encode_forward_for_wire`, or unsealed
/// `encode_plaintext_forward_for`), which leaves out what the peer does not
/// read (trailer `0x16`, `features::SAMPLING_EXTRAS`). The relay and plaintext
/// sends in `network/manager/tensors.rs` encoded on their own and skipped it
/// (security review, 2026-12-12).
#[test]
fn a_forward_reaches_the_wire_only_through_the_sender_gate() {
    let root = repo_root();
    let mut offenders = Vec::new();
    for path in rust_sources_under("src") {
        if module_file_is_test_only(&path) {
            continue;
        }
        let rel = path
            .strip_prefix(&root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        // The gate itself, and the codec it calls.
        if rel == "src/network/pipeline_stream.rs" || rel.starts_with("src/network/protocol/") {
            continue;
        }
        let src = std::fs::read_to_string(&path).expect("read source");
        for line in forward_encodes_outside_the_gate(&src) {
            offenders.push(format!("{rel}:{line}"));
        }
    }
    assert!(
        offenders.is_empty(),
        "a LayerForward encoded outside `pipeline_stream::encode_forward_for_wire` / \
         `encode_plaintext_forward_for` skips the sender-side gate, so an older peer can be \
         sent a trailer it does not read: {offenders:?}"
    );
}

#[test]
fn the_sender_gate_guard_catches_an_ungated_encode() {
    let planted = r#"
fn send(&mut self) {
    let payload = match protocol::encode_layer_forward(
        &forward,
    ) {
        Ok(p) => p,
    };
    let sealed = crate::network::protocol::encode_layer_forward_encrypted(&f, s);
}
fn one_line() { let p = protocol::encode_layer_forward(&forward); }
pub fn encode_layer_forward(forward: &LayerForward) {}

#[cfg(test)]
mod tests {
    fn fixture() { let _ = encode_layer_forward(&f).unwrap(); }
}
"#;
    assert_eq!(forward_encodes_outside_the_gate(planted), vec![3, 8, 10]);
}

/// A peer's compressed bytes are decompressed only with a cap on the output:
/// `allreduce::decompress_peer_bytes` (the size expected), a zstd `Decoder`
/// read through `.take(cap)`, or `zstd::bulk::decompress(data, cap)`. zstd
/// turns a few hundred KB of zeros into gigabytes, and an uncapped decode of a
/// peer's bytes let any peer exhaust this node's memory: the image payload
/// (gotcha #901), then tensor parallelism's two reduced results and the ring
/// all-reduce's chunks (sweep 2026-10-24). `decode_all` stays only where the
/// bytes are this node's OWN, listed below with their count.
/// Uses of a capability's `observed_latencies` other than emptying it or
/// counting it for the size cap, by line.
fn second_hand_speed_uses(src: &str) -> Vec<usize> {
    const FIELD: &str = "observed_latencies";
    let code = production_code(src);
    code.match_indices(FIELD)
        .filter(|(at, _)| {
            let line = &code[code[..*at].rfind('\n').map_or(0, |n| n + 1)..*at];
            let after = code[at + FIELD.len()..].trim_start();
            !line.trim_start().starts_with("//")
                && ![": vec![]", ": Vec::new()", "= Vec::new()", ".len()"]
                    .iter()
                    .any(|fine| after.starts_with(fine))
        })
        .map(|(at, _)| code[..at].matches('\n').count() + 1)
        .collect()
}

/// #708: what another computer timed of a third describes the path between
/// THEM. Folded into this node's own figures and passed on from node to node,
/// it stood a card timed at ~10 ms a layer at 289, long past its expiry. A
/// computer's speed here is this node's own steps or the computer's own word.
#[test]
fn a_speed_another_computer_timed_prices_nothing_here() {
    let root = repo_root();
    let mut offenders = Vec::new();
    for path in rust_sources_under("src") {
        if module_file_is_test_only(&path) {
            continue;
        }
        let src = std::fs::read_to_string(&path).expect("read source");
        for line in second_hand_speed_uses(&src) {
            let rel = path.strip_prefix(&root).unwrap_or(&path);
            offenders.push(format!("{}:{line}", rel.display()));
        }
    }
    assert!(
        offenders.is_empty(),
        "`observed_latencies` is sent empty and read by nothing (#708, \
         docs/invariants/scheduling.md): {offenders:#?}"
    );
    let planted =
        "/// `observed_latencies` in words\nfn a(cap: &Cap) {\n    for o in &cap.observed_latencies {\n        merge(o);\n    }\n}\n\
                   fn b() -> Cap {\n    Cap { observed_latencies, n: 1 }\n}\n\
                   fn c(cap: &mut Cap) {\n    cap.observed_latencies = Vec::new();\n}\n";
    assert_eq!(second_hand_speed_uses(planted), [3, 8]);
}

#[test]
fn no_production_code_decompresses_without_a_cap_on_the_output() {
    // `ring_allreduce_network` unpacking the partial this node compressed itself.
    const OWN_BYTES: &[(&str, usize)] = &[("src/inference/allreduce.rs", 1)];
    let root = repo_root();
    let mut offenders = Vec::new();
    let sources = rust_sources_under("src")
        .into_iter()
        .chain(rust_sources_under("crates"));
    for path in sources {
        if module_file_is_test_only(&path) {
            continue;
        }
        let src = std::fs::read_to_string(&path).expect("read source");
        let sites = uncapped_zstd_sites(&src);
        let rel = path
            .strip_prefix(&root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        let allowed = OWN_BYTES
            .iter()
            .find(|(f, _)| *f == rel)
            .map_or(0, |(_, n)| *n);
        if sites.len() != allowed {
            offenders.push(format!("{rel}: lines {sites:?} (allowed {allowed})"));
        }
    }
    assert!(
        offenders.is_empty(),
        "zstd decoded with no cap on the output — a peer's bytes can expand to \
         gigabytes; use `allreduce::decompress_peer_bytes` or `.take(cap)` \
         (or, for this node's own bytes, update OWN_BYTES): {offenders:#?}"
    );
}

#[test]
fn the_zstd_cap_guard_catches_every_uncapped_form() {
    let planted = "fn a(peer: &[u8]) -> Vec<u8> {\n    \
                   zstd::decode_all(std::io::Cursor::new(peer)).unwrap()\n}\n\
                   fn b(peer: &[u8]) -> Vec<u8> {\n    \
                   zstd::stream::decode_all(peer).unwrap()\n}\n\
                   fn c(peer: &[u8]) {\n    \
                   let mut d = zstd::Decoder::new(peer).unwrap();\n    \
                   let mut v = Vec::new();\n    d.read_to_end(&mut v).unwrap();\n}\n";
    assert_eq!(uncapped_zstd_sites(planted), vec![2, 5, 8]);
    let bare = "use zstd::Decoder;\nfn c(peer: &[u8]) {\n    \
                let mut d = Decoder::new(peer).unwrap();\n    d.read_to_end(&mut v);\n}\n";
    assert_eq!(uncapped_zstd_sites(bare), vec![3]);
    let fine = "fn a(peer: &[u8]) {\n    \
                let d = zstd::stream::read::Decoder::new(peer).unwrap();\n    \
                d.take(MAX).read_to_end(&mut v).unwrap();\n}\n\
                fn b() {\n    // an uncapped `zstd::decode_all(x)` was the bug\n}\n\
                fn c() {\n    let _ = CachedDecoder::new(vocab, None);\n}\n\
                #[cfg(test)]\nmod tests {\n    fn t() {\n        \
                zstd::decode_all(&b\"\"[..]).unwrap();\n    }\n}\n";
    assert!(
        uncapped_zstd_sites(fine).is_empty(),
        "{:?}",
        uncapped_zstd_sites(fine)
    );
}

/// Lines in `src` (test code and comments skipped) that compute a part's
/// NUMBER as `shard_count` less one — the last part — in any spelling
/// rustfmt leaves: a wrapped chain, a cast, `checked_sub`.
fn last_part_by_number_sites(src: &str) -> Vec<usize> {
    let masked = production_code(src);
    let mut out = Vec::new();
    for (line, stmt) in statements(&masked) {
        let flat = stmt.replace(char::is_whitespace, "");
        let mut from = 0usize;
        while let Some(k) = flat[from..].find("shard_count") {
            let at = from + k;
            from = at + "shard_count".len();
            let starts_a_name = flat[..at]
                .chars()
                .next_back()
                .is_none_or(|c| !(c.is_alphanumeric() || c == '_'));
            if !starts_a_name {
                continue;
            }
            let mut tail = &flat[from..];
            for cast in ["asusize", "asu32", "asu64", "asi64"] {
                tail = tail.strip_prefix(cast).unwrap_or(tail);
            }
            tail = tail.strip_prefix(')').unwrap_or(tail);
            let less_one = [".saturating_sub(1)", ".checked_sub(1)", ".wrapping_sub(1)"]
                .iter()
                .any(|p| tail.starts_with(p))
                || tail
                    .strip_prefix("-1")
                    .is_some_and(|rest| !rest.starts_with(|c: char| c.is_ascii_digit()));
            if less_one {
                out.push(line);
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// No production code judges "the end of a model" by part NUMBER (#408). A
/// model's last part may hold only its output head and a next-token block,
/// with the last LAYER in the part before it — the 27B's part 31 is [64, 65)
/// and layer 63 is in part 30, Ornith-1.5 is cut the same way — so "holds part
/// `shard_count - 1`" said the 27B could finish a reply here while part 30 was
/// on another computer, and prompt privacy read ON. The ends are read off the
/// layer ranges in ONE place, `inference::shard_layout`
/// (`parts_that_finish`, `parts_at_the_ends`, and `head_part` where the
/// question really is "which part holds the head").
#[test]
fn no_production_code_judges_a_models_end_by_part_number() {
    let root = repo_root();
    let mut offenders = Vec::new();
    let sources = rust_sources_under("src")
        .into_iter()
        .chain(rust_sources_under("crates"));
    for path in sources {
        if module_file_is_test_only(&path) {
            continue;
        }
        let rel = path
            .strip_prefix(&root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        if rel == "src/inference/shard_layout.rs" {
            continue;
        }
        let src = std::fs::read_to_string(&path).expect("read source");
        let sites = last_part_by_number_sites(&src);
        if !sites.is_empty() {
            offenders.push(format!("{rel}: lines {sites:?}"));
        }
    }
    assert!(
        offenders.is_empty(),
        "the last part's NUMBER read as the end of a model — it may hold only \
         the head, with the last layer in the part before it (#408); ask \
         `split::parts_that_finish` / `parts_at_the_ends`, or `head_part` for \
         the head's part: {offenders:#?}"
    );
}

/// The lines (1-based) of production statements in `src` that install a
/// peer's capability (`.capability = Some(..)`), each with whether it reads
/// the region through `api::admin::capability_as_kept`.
fn capability_installs(src: &str) -> Vec<(usize, bool)> {
    let masked = production_code(src);
    statements(&masked)
        .into_iter()
        .filter_map(|(line, stmt)| {
            let flat = stmt.replace(char::is_whitespace, "");
            flat.contains(".capability=Some(").then(|| {
                (
                    line,
                    flat.contains(".capability=Some(crate::api::admin::capability_as_kept("),
                )
            })
        })
        .collect()
}

/// A peer's capability enters the registry with its region read as a
/// country (#407's residual): every installer goes through
/// `api::admin::capability_as_kept`, so no reader — the scheduler's region
/// score, a route's regions, the relay's records — is handed the text the
/// peer chose. The scheduler read a padded or made-up region as a far
/// country (0.2) where an unknown one is 0.7.
#[test]
fn every_peer_capability_is_installed_with_its_region_read_as_a_country() {
    let root = repo_root();
    let (mut installs, mut offenders) = (0usize, Vec::new());
    for path in rust_sources_under("src") {
        if module_file_is_test_only(&path) {
            continue;
        }
        let rel = path
            .strip_prefix(&root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        let src = std::fs::read_to_string(&path).expect("read source");
        for (line, kept) in capability_installs(&src) {
            installs += 1;
            if !kept {
                offenders.push(format!("{rel}:{line}"));
            }
        }
    }
    assert!(
        installs >= 1,
        "the scan found {installs} capability installers — the dispatcher's is one \
         (the DHT record's went with #402: nothing ever wrote one); the scanner no \
         longer sees it"
    );
    assert!(
        offenders.is_empty(),
        "a peer's capability installed without `api::admin::capability_as_kept` \
         keeps the region text the peer chose (#407): {offenders:#?}"
    );
}

#[test]
fn the_capability_install_guard_sees_a_wrapped_install_and_skips_tests() {
    let planted = "fn a(p: &mut P, cap: C) {\n    if ok {\n        p\n            .capability = \
                   Some(cap.clone());\n        q.capability =\n            \
                   Some(crate::api::admin::capability_as_kept(cap));\n    }\n}\n\
                   #[cfg(test)]\nmod tests {\n    fn t(p: &mut P) { p.capability = Some(c()); }\n}\n";
    assert_eq!(capability_installs(planted), vec![(3, false), (5, true)]);
}

#[test]
fn the_last_part_guard_catches_every_spelling() {
    let planted = "fn a(m: &M) -> u32 {\n    \
                   m.shard_count.saturating_sub(1)\n}\n\
                   fn b(m: &M) -> bool {\n    \
                   held.contains(&(m.shard_count - 1))\n}\n\
                   fn c(m: &M) -> u32 {\n    \
                   let last = manifest\n        .shard_count\n        .saturating_sub(1);\n    last\n}\n\
                   fn d(m: &M) -> usize {\n    \
                   (m.shard_count as usize) - 1\n}\n\
                   fn e(shard_count: u32) -> Option<u32> {\n    \
                   shard_count.checked_sub(1)\n}\n";
    assert_eq!(last_part_by_number_sites(planted), vec![2, 5, 8, 14, 17]);
    let fine = "fn a(m: &M) -> u32 {\n    head_part(m.shard_count)\n}\n\
                fn b() {\n    // `shard_count - 1` was the bug\n}\n\
                fn c(m: &M) -> u32 {\n    m.shard_count - 10\n}\n\
                fn d(m: &M) -> u32 {\n    m.max_shard_count - 1 + m.num_layers.saturating_sub(1)\n}\n\
                #[cfg(test)]\nmod tests {\n    fn t(m: &M) {\n        \
                let _ = m.shard_count - 1;\n    }\n}\n";
    assert!(
        last_part_by_number_sites(fine).is_empty(),
        "{:?}",
        last_part_by_number_sites(fine)
    );
}

/// The free space of a disk is read in ONE place, `auto_manage::disk_space_for`
/// (#334 (4)): the disk the path is really on, by the filesystem itself on
/// Linux. sysinfo's disk list leaves out network and tmpfs mounts and matches a
/// path by its spelling; summed, it is every disk's room added together. The
/// health monitor advertised that sum to peers, and after #334 (4) fixed it
/// there the stats payload still summed it for the setup wizard, which sized a
/// storage budget from it (sweep 2026-10-27).
#[test]
fn a_disk_is_read_only_through_disk_space_for() {
    const THE_ONE_READING: &str = "src/model/auto_manage/mod.rs";
    let root = repo_root();
    let mut offenders = Vec::new();
    for path in rust_sources_under("src") {
        let rel = path
            .strip_prefix(&root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        if rel == THE_ONE_READING || module_file_is_test_only(&path) {
            continue;
        }
        let src = std::fs::read_to_string(&path).expect("read source");
        let sites = disk_list_sites(&src);
        if !sites.is_empty() {
            offenders.push(format!("{rel}: lines {sites:?}"));
        }
    }
    assert!(
        offenders.is_empty(),
        "a disk's space read from sysinfo's disk list outside \
         `auto_manage::disk_space_for` — call it with the path whose disk you \
         mean: {offenders:#?}"
    );
}

/// #368 (2026-10-28): the storage budget, the dashboard's disk
/// meter and the free disk advertised to peers asked `disk_space_for` about the
/// DATA directory, so a `models` link to another drive was budgeted, shown and
/// advertised as the data directory's drive — while what it held was counted on
/// the other. The one answer is `auto_manage::models_disk`; no production code
/// asks `disk_space_for` about a data directory (a download's destination,
/// under `models/`, is asked directly).
#[test]
fn the_models_disk_is_asked_of_the_models_directory() {
    let root = repo_root();
    let mut offenders = Vec::new();
    for path in rust_sources_under("src") {
        if module_file_is_test_only(&path) {
            continue;
        }
        let rel = path
            .strip_prefix(&root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        let src = std::fs::read_to_string(&path).expect("read source");
        let sites = data_dir_disk_sites(&src);
        if !sites.is_empty() {
            offenders.push(format!("{rel}: lines {sites:?}"));
        }
    }
    assert!(
        offenders.is_empty(),
        "`disk_space_for` asked about a data directory — the models may be on \
         another disk; ask `auto_manage::models_disk`: {offenders:#?}"
    );
}

/// The guard above sees the call however rustfmt wraps it, and passes the
/// forms that are right.
#[test]
fn the_models_disk_guard_catches_a_data_directory_however_it_is_wrapped() {
    let wrapped =
        "fn f(state: &S) {\n    let d = crate::model::auto_manage::disk_space_for(\n        \
                   &state.config.node.data_dir,\n    );\n}\n";
    assert_eq!(data_dir_disk_sites(wrapped), vec![2]);
    let bare = "fn f(data_dir: &Path) -> u64 {\n    disk_space_for(&data_dir).map_or(0, |d| d.free_bytes)\n}\n";
    assert_eq!(data_dir_disk_sites(bare), vec![2]);
    let the_answer = "fn models_disk(data_dir: &Path) -> Option<DiskSpace> {\n    \
                      disk_space_for(&models_root(data_dir))\n}\n";
    assert!(data_dir_disk_sites(the_answer).is_empty());
    let a_destination = "fn g(dest_dir: &Path) {\n    check(disk_space_for(dest_dir));\n}\n";
    assert!(data_dir_disk_sites(a_destination).is_empty());
    let in_a_comment = "/// e.g. `disk_space_for(&state.config.node.data_dir)`\nfn h() {}\n";
    assert!(data_dir_disk_sites(in_a_comment).is_empty());
}

/// Production calls of `disk_space_for(` whose argument names a data
/// directory (and not the models directory under it), as 1-indexed lines.
/// The argument is read to its matching parenthesis, across lines.
fn data_dir_disk_sites(src: &str) -> Vec<usize> {
    const CALL: &str = "disk_space_for(";
    let tests = cfg_test_spans(src);
    let line_of = |at: usize| src[..at].matches('\n').count() + 1;
    let mut out = Vec::new();
    let mut from = 0;
    while let Some(rel) = src[from..].find(CALL) {
        let at = from + rel;
        from = at + 1;
        let open = at + CALL.len() - 1;
        let mut depth = 0usize;
        let mut end = src.len();
        for (i, ch) in src[open..].char_indices() {
            match ch {
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth == 0 {
                        end = open + i;
                        break;
                    }
                }
                _ => {}
            }
        }
        let argument = &src[open..end];
        let line_start = src[..at].rfind('\n').map_or(0, |i| i + 1);
        let in_test = tests.iter().any(|(s, e)| *s < at && at < *e);
        let commented = src[line_start..at].contains("//");
        let a_data_dir = argument.contains("data_dir") && !argument.contains("models_root(");
        if !in_test && !commented && a_data_dir {
            out.push(line_of(at));
        }
    }
    out
}

/// Every use of sysinfo's disk list (`Disks::`) in production code, as 1-indexed
/// lines. Test code and comments are skipped.
fn disk_list_sites(src: &str) -> Vec<usize> {
    let tests = cfg_test_spans(src);
    let line_of = |at: usize| src[..at].matches('\n').count() + 1;
    let mut out = Vec::new();
    let mut from = 0;
    while let Some(rel) = src[from..].find("Disks::") {
        let at = from + rel;
        from = at + 1;
        let line_start = src[..at].rfind('\n').map_or(0, |i| i + 1);
        let in_test = tests.iter().any(|(s, e)| *s < at && at < *e);
        if !in_test && !src[line_start..at].contains("//") {
            out.push(line_of(at));
        }
    }
    out
}

#[test]
fn the_disk_reading_guard_catches_every_spelling() {
    let planted = "fn a() {\n    let d = sysinfo::Disks::new_with_refreshed_list();\n}\n\
                   use sysinfo::{Disks, System};\n\
                   fn b() {\n    let d = Disks::new();\n}\n";
    assert_eq!(disk_list_sites(planted), vec![2, 6]);
    let fine = "fn a() {\n    // the old `sysinfo::Disks::new_with_refreshed_list()` sum\n    \
                let d = disk_space_for(&dir);\n}\n\
                fn b() {\n    let s = DiskSpace::default();\n}\n\
                #[cfg(test)]\nmod tests {\n    fn t() {\n        \
                let d = sysinfo::Disks::new_with_refreshed_list();\n    }\n}\n";
    assert!(
        disk_list_sites(fine).is_empty(),
        "{:?}",
        disk_list_sites(fine)
    );
}

/// Every call of candle's `argmax` / `argmax_keepdim` in production code, as
/// 1-indexed lines. Test code and comments are skipped.
fn candle_argmax_sites(src: &str) -> Vec<usize> {
    let tests = cfg_test_spans(src);
    let line_of = |at: usize| src[..at].matches('\n').count() + 1;
    let mut out = Vec::new();
    for needle in [".argmax(", ".argmax_keepdim("] {
        let mut from = 0;
        while let Some(rel) = src[from..].find(needle) {
            let at = from + rel;
            from = at + 1;
            let line_start = src[..at].rfind('\n').map_or(0, |i| i + 1);
            let skipped =
                tests.iter().any(|(s, e)| *s < at && at < *e) || src[line_start..at].contains("//");
            if !skipped {
                out.push(line_of(at));
            }
        }
    }
    out.sort_unstable();
    out
}

/// A greedy pick that decides a reply is the FIRST of equal maxima on every
/// path — `sampling::argmax` on the host, `tree_rank::greedy_picks` on a card —
/// never candle's `argmax`, whose card kernel keeps the lowest THREAD of a tie
/// (thread t reads ids t, t + 1024, …): the card's speculative check read 1024
/// where every other path read 1 (pre-release review of v0.3.251). The
/// drafter's own guesses may use it — they decide only what is guessed, never
/// the reply — listed below with their count.
#[test]
fn no_reply_is_picked_by_candles_argmax() {
    // `split/draft.rs`: the composed tree ranking and the chain drafter's
    // guesses on the card — both only what is guessed.
    const GUESSES_ONLY: &[(&str, usize)] = &[
        ("src/inference/split/draft.rs", 2),
        ("src/inference/split/shared_kv_head.rs", 1),
    ];
    let root = repo_root();
    let mut offenders = Vec::new();
    for path in rust_sources_under("src")
        .into_iter()
        .chain(rust_sources_under("crates"))
    {
        if module_file_is_test_only(&path) {
            continue;
        }
        let src = std::fs::read_to_string(&path).expect("read source");
        let sites = candle_argmax_sites(&src);
        let rel = path
            .strip_prefix(&root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        let allowed = GUESSES_ONLY
            .iter()
            .find(|(f, _)| *f == rel)
            .map_or(0, |(_, n)| *n);
        if sites.len() != allowed {
            offenders.push(format!("{rel}: lines {sites:?} (allowed {allowed})"));
        }
    }
    assert!(
        offenders.is_empty(),
        "candle's argmax picks where a reply is decided — its card kernel breaks a tie \
         by thread order; use `sampling::argmax` or `tree_rank::greedy_picks` (or, for \
         a drafter's guess, update GUESSES_ONLY): {offenders:#?}"
    );
}

#[test]
fn the_argmax_guard_sees_every_form_and_skips_tests_and_comments() {
    let planted = "fn a(t: &Tensor) -> Vec<u32> {\n    \
                   t.argmax(D::Minus1).unwrap().to_vec1().unwrap()\n}\n\
                   fn b(t: &Tensor) {\n    let p = t\n        .squeeze(0)\n        \
                   .and_then(|r| r.argmax_keepdim(1));\n}\n";
    assert_eq!(candle_argmax_sites(planted), vec![2, 7]);
    let fine = "fn a(row: &[f32]) -> u32 {\n    sampling::argmax(row)\n}\n\
                // candle's `.argmax(` broke ties by thread\n\
                #[cfg(test)]\nmod tests {\n    fn t(r: &Tensor) {\n        \
                r.argmax(0).unwrap();\n    }\n}\n";
    assert!(
        candle_argmax_sites(fine).is_empty(),
        "{:?}",
        candle_argmax_sites(fine)
    );
}

/// The calls that format in the BROWSER's locale: no locale argument, `[]` or
/// `undefined`. The dashboard writes numbers and dates in its own language
/// through `utils.uiLocale()` — a dashboard set to Italian in an English browser
/// showed `8,192` beside Italian text (field report 2026-12-11).
fn browser_locale_calls(text: &str) -> Vec<(usize, String)> {
    let mut found = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let code = line.trim_start();
        if code.starts_with("//") {
            continue;
        }
        for call in [
            "toLocaleString(",
            "toLocaleDateString(",
            "toLocaleTimeString(",
        ] {
            let mut rest = code;
            while let Some(at) = rest.find(call) {
                let after = rest[at + call.len()..].trim_start();
                if after.starts_with(')')
                    || after.starts_with("[]")
                    || after.starts_with("undefined")
                {
                    found.push((i + 1, code.to_string()));
                }
                rest = &rest[at + call.len()..];
            }
        }
    }
    found
}

#[test]
fn the_dashboard_formats_numbers_and_dates_in_its_own_language() {
    let root = repo_root();
    let mut stack = vec![root.join("frontend/js")];
    let mut offenders = Vec::new();
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for e in rd.filter_map(|e| e.ok()) {
            let p = e.path();
            let name = p
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .to_string();
            if p.is_dir() {
                stack.push(p);
            } else if name.ends_with(".js") && !name.ends_with(".min.js") {
                let text = std::fs::read_to_string(&p).expect("read js");
                for (line, code) in browser_locale_calls(&text) {
                    let rel = p.strip_prefix(&root).unwrap_or(&p).display();
                    offenders.push(format!("{rel}:{line}: {code}"));
                }
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "formatted in the browser's locale, not the dashboard's — pass \
         `U.uiLocale()` (or use `U.formatWholeNumber` / `U.formatDecimal`):\n  {}",
        offenders.join("\n  ")
    );
}

#[test]
fn the_locale_guard_sees_every_browser_locale_call() {
    let planted = "a = n.toLocaleString();\n\
                   b = d.toLocaleTimeString([], { hour: 'numeric' });\n\
                   c = d.toLocaleDateString( undefined );\n\
                   // e = n.toLocaleString();\n\
                   f = n.toLocaleString(U.uiLocale());\n";
    let lines: Vec<usize> = browser_locale_calls(planted)
        .iter()
        .map(|(l, _)| *l)
        .collect();
    assert_eq!(
        lines,
        vec![1, 2, 3],
        "every bare call, never a comment or a passed locale"
    );
}

/// Does this line of a shell script start a node (`… run -p` / `run --port`)?
/// A comment never does.
fn starts_a_node(line: &str) -> bool {
    !line.trim_start().starts_with('#')
        && [" run -p", " run --port"].iter().any(|form| {
            line.match_indices(form).any(|(at, _)| {
                line[at + form.len()..]
                    .chars()
                    .next()
                    .is_none_or(|c| c == ' ' || c == '"' || c == '=')
            })
        })
}

/// Where a node this script starts would open a browser tab, as 1-based line
/// numbers: each config it WRITES (`> …config.toml`, by heredoc or `printf`)
/// without `open_browser_on_start = false`, and — where it writes none — each
/// node it starts, which then reads a config not its own (the live node's opens
/// a tab). A stub `xdg-open` first on PATH (`nobrowser`) covers every node the
/// script starts: on Linux it is the node's only way to open one
/// (`daemon::helpers::open_browser`). An append (`>>`) adds to a config already
/// written, so it is not a config of its own.
fn browser_tab_openings(script: &str) -> Vec<usize> {
    let lines: Vec<&str> = script.lines().collect();
    let code = |l: &str| !l.trim_start().starts_with('#');
    if lines.iter().any(|l| code(l) && l.contains("nobrowser")) {
        return Vec::new();
    }
    let switch = "open_browser_on_start = false";
    let mut open = Vec::new();
    let mut writes = 0usize;
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        let to_a_config = code(line) && line.contains("config.toml") && !line.contains(">>");
        if let Some(at) = line
            .find("<<")
            .filter(|&at| to_a_config && line[..at].contains('>'))
        {
            let term: String = line[at + 2..]
                .trim_start_matches('-')
                .trim_start()
                .trim_start_matches(['\'', '"'])
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            writes += 1;
            let mut held = false;
            let mut j = i + 1;
            while j < lines.len() && lines[j].trim() != term {
                held |= lines[j].contains(switch);
                j += 1;
            }
            if !held {
                open.push(i + 1);
            }
            i = j + 1;
            continue;
        }
        if to_a_config && line.trim_start().starts_with("printf") && line.contains('>') {
            writes += 1;
            if !line.contains(switch) {
                open.push(i + 1);
            }
        }
        i += 1;
    }
    if writes == 0 {
        open.extend(
            lines
                .iter()
                .enumerate()
                .filter(|(_, l)| starts_a_node(l))
                .map(|(n, _)| n + 1),
        );
    }
    open
}

/// A node a test starts never opens a browser tab. 25 dashboard tabs, one per
/// rig restart, held 8.5 GB of this machine (gotcha #839); on 2026-12-13 two
/// rigs copied from `two_node_test.sh`, which lacked the switch, opened one at
/// every node start, as did eight other scripts here.
#[test]
fn no_test_node_opens_a_browser_tab() {
    let dir = repo_root().join("examples");
    let mut offenders = Vec::new();
    let mut starting = 0usize;
    for entry in std::fs::read_dir(&dir).unwrap_or_else(|e| panic!("read {dir:?}: {e}")) {
        let path = entry.expect("an entry").path();
        if path.extension().is_none_or(|x| x != "sh") {
            continue;
        }
        let text = std::fs::read_to_string(&path).expect("a script");
        if text.lines().any(starts_a_node) {
            starting += 1;
        }
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        offenders.extend(
            browser_tab_openings(&text)
                .into_iter()
                .map(|line| format!("examples/{name}:{line}")),
        );
    }
    assert!(
        starting >= 20,
        "the scan saw {starting} scripts that start a node; it no longer reads how they start one"
    );
    offenders.sort();
    assert!(
        offenders.is_empty(),
        "a node started here would open a browser tab — put `[ui]` + `open_browser_on_start = \
         false` in every config the script writes, or a stub `xdg-open` (`nobrowser`) first on \
         PATH where the node reads a config not its own:\n  {}",
        offenders.join("\n  ")
    );
}

#[test]
fn the_browser_tab_guard_sees_every_way_a_script_opens_one() {
    let start = "\"$BIN\" run -p 8931 > log 2>&1 &\n";
    assert_eq!(
        browser_tab_openings(start),
        vec![1],
        "a node on a config not its own"
    );
    assert_eq!(
        browser_tab_openings("nohup $B run --port $p --data-dir $D > $L 2>&1 &\n"),
        vec![1],
        "the long flag"
    );
    assert!(
        browser_tab_openings("# \"$BIN\" run -p 1\n").is_empty(),
        "a comment"
    );
    assert!(
        browser_tab_openings(&format!("export PATH=\"$OUT/nobrowser:$PATH\"\n{start}")).is_empty(),
        "the stub covers every start"
    );
    let heredoc = |body: &str| {
        format!(
            "cat > \"$D/config.toml\" <<'CFG'\n[auto_manage]\nenabled = false\n{body}CFG\n{start}"
        )
    };
    assert_eq!(
        browser_tab_openings(&heredoc("")),
        vec![1],
        "a config without the switch"
    );
    assert!(
        browser_tab_openings(&heredoc("[ui]\nopen_browser_on_start = false\n")).is_empty(),
        "a config with it"
    );
    assert_eq!(
        browser_tab_openings(&format!(
            "printf '[auto_manage]\\nenabled = false\\n' > \"$D/config.toml\"\n{start}"
        )),
        vec![1],
        "a printf config without the switch"
    );
    assert_eq!(
        browser_tab_openings(&format!(
            "{}cat >> \"$D/config.toml\" <<EOF\n[inference]\nEOF\n",
            heredoc("[ui]\nopen_browser_on_start = false\n")
        )),
        Vec::<usize>::new(),
        "an append adds to a config already written"
    );
}
