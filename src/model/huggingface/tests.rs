use super::shards::{coalesce_byte_ranges, parse_http_date, tensor_slices_in_chunk};
use super::*;
use std::time::SystemTime;

#[test]
fn download_url_format() {
    let url = download_url("TheBloke/Llama-2-7B-GGUF", "llama-2-7b.Q4_K_M.gguf").unwrap();
    assert_eq!(
        url,
        "https://huggingface.co/TheBloke/Llama-2-7B-GGUF/resolve/main/llama-2-7b.Q4_K_M.gguf"
    );
}

#[test]
fn download_url_rejects_path_traversal_filename() {
    assert!(download_url("org/name", "../../etc/passwd").is_err());
    assert!(download_url("org/name", "%2F%2Fevil.gguf").is_err());
    assert!(download_url("org/name", "evil%5Cwindows.gguf").is_err());
    assert!(download_url("org/name", "name\0null.gguf").is_err());
    assert!(download_url("org/name", "/abs/path.gguf").is_err());
    assert!(download_url("org/name", "").is_err());
}

#[test]
fn urlencoding_basic() {
    assert_eq!(urlencoding::encode("hello world"), "hello%20world");
    assert_eq!(urlencoding::encode("foo+bar"), "foo%2Bbar");
    assert_eq!(urlencoding::encode("simple"), "simple");
}

#[test]
fn coalesce_empty() {
    assert!(coalesce_byte_ranges(&[], 0).is_empty());
}

#[test]
fn coalesce_no_merge() {
    // Two ranges far apart
    let ranges = vec![(0, 100), (1000, 100)];
    let merged = coalesce_byte_ranges(&ranges, 50);
    assert_eq!(merged, vec![(0, 100), (1000, 1100)]);
}

#[test]
fn coalesce_adjacent() {
    // Two adjacent ranges
    let ranges = vec![(0, 100), (100, 100)];
    let merged = coalesce_byte_ranges(&ranges, 0);
    assert_eq!(merged, vec![(0, 200)]);
}

#[test]
fn coalesce_with_gap() {
    // Two ranges with a small gap within max_gap
    let ranges = vec![(0, 100), (110, 100)];
    let merged = coalesce_byte_ranges(&ranges, 20);
    assert_eq!(merged, vec![(0, 210)]);

    // Same gap but max_gap is too small
    let merged = coalesce_byte_ranges(&ranges, 5);
    assert_eq!(merged, vec![(0, 100), (110, 210)]);
}

#[test]
fn coalesce_unsorted() {
    // Input not sorted — should still work
    let ranges = vec![(200, 50), (0, 100), (100, 100)];
    let merged = coalesce_byte_ranges(&ranges, 0);
    assert_eq!(merged, vec![(0, 250)]);
}

#[test]
fn parse_retry_after_delta_seconds() {
    assert_eq!(parse_retry_after("120"), Some(120));
    assert_eq!(parse_retry_after("0"), Some(0));
    assert_eq!(parse_retry_after("1"), Some(1));
    assert_eq!(parse_retry_after(" 60 "), Some(60));
}

#[test]
fn parse_retry_after_http_date() {
    // Use a date far in the future to ensure it's always > now
    let result = parse_retry_after("Fri, 01 Jan 2100 00:00:00 GMT");
    assert!(result.is_some());
    let secs = result.unwrap();
    // Should be many years in the future
    assert!(secs > 365 * 24 * 3600);
}

#[test]
fn parse_retry_after_http_date_past_returns_small() {
    // A date in the past should return at least 1 second (clamped)
    // or None since duration_since would fail
    let result = parse_retry_after("Mon, 01 Jan 2001 00:00:00 GMT");
    // Past date: duration_since(now) fails, returns None
    assert!(result.is_none());
}

#[test]
fn parse_retry_after_invalid() {
    assert_eq!(parse_retry_after("not-a-number"), None);
    assert_eq!(parse_retry_after(""), None);
    assert_eq!(parse_retry_after("abc def"), None);
}

#[test]
fn parse_retry_after_all_months() {
    let months = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    for month in months {
        let date = format!("Mon, 15 {} 2100 12:00:00 GMT", month);
        let result = parse_retry_after(&date);
        assert!(result.is_some(), "Failed to parse month: {}", month);
    }
}

#[test]
fn coalesce_real_world() {
    // Simulate tensor ranges with small gaps (like GGUF alignment padding)
    let ranges = vec![
        (1000, 5000),      // tensor 1: [1000, 6000)
        (6032, 5000),      // tensor 2: [6032, 11032) — 32-byte gap
        (11064, 5000),     // tensor 3: [11064, 16064) — 32-byte gap
        (5_000_000, 5000), // tensor 4: [5000000, 5005000) — ~5MB gap
    ];
    let merged = coalesce_byte_ranges(&ranges, 4 * 1024 * 1024);
    // First 3 should merge (within 4MB gap), tensor 4 is separate (>4MB gap)
    assert_eq!(merged.len(), 2);
    assert_eq!(merged[0], (1000, 16064));
    assert_eq!(merged[1], (5_000_000, 5_005_000));
}

#[test]
fn parse_http_date_basic() {
    let dt = parse_http_date("Fri, 28 Feb 2026 04:00:00 GMT");
    assert!(dt.is_some());
    // Verify it's a reasonable timestamp (after 2025)
    let since_epoch = dt
        .unwrap()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    // 2026-02-28 should be ~1772 million seconds since epoch
    assert!(since_epoch > 1_770_000_000);
    assert!(since_epoch < 1_780_000_000);
}

#[test]
fn parse_http_date_invalid() {
    assert!(parse_http_date("not a date").is_none());
    assert!(parse_http_date("").is_none());
    assert!(parse_http_date("Fri, 28 Xxx 2026 04:00:00 GMT").is_none());
    // Wrong timezone
    assert!(parse_http_date("Fri, 28 Feb 2026 04:00:00 EST").is_none());
}

// ── Streaming tensor extraction ─────────────────────────────────────────────
//
// A coalesced range carries gap bytes between tensors, and only the tensor bytes
// belong in the shard. Getting this wrong writes a subtly corrupt shard that
// BLAKE3 only catches after the whole download. Every boundary is pinned.

/// Reference implementation: what the old buffer-the-whole-range code produced.
/// The streaming version must agree with it for any chunking.
fn extract_whole(tensors: &[(u64, u64)], range_start: u64, buf: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    for &(off, size) in tensors {
        let a = (off - range_start) as usize;
        out.extend_from_slice(&buf[a..a + size as usize]);
    }
    out
}

/// Feed `buf` through the streaming extractor in fixed-size chunks.
fn extract_streamed(tensors: &[(u64, u64)], range_start: u64, buf: &[u8], chunk: usize) -> Vec<u8> {
    let mut out = Vec::new();
    let mut abs = range_start;
    for c in buf.chunks(chunk) {
        for (s, l) in tensor_slices_in_chunk(tensors, abs, c.len()) {
            out.extend_from_slice(&c[s..s + l]);
        }
        abs += c.len() as u64;
    }
    out
}

#[test]
fn streaming_extraction_matches_buffering_at_every_chunk_size() {
    // Two tensors with a gap between them, inside one coalesced range.
    let range_start = 1000u64;
    let buf: Vec<u8> = (0..200u32).map(|i| (i % 251) as u8).collect();
    // tensor A: 1010..1050, gap, tensor B: 1080..1180
    let tensors = [(1010u64, 40u64), (1080u64, 100u64)];

    let expected = extract_whole(&tensors, range_start, &buf);
    assert_eq!(expected.len(), 140);

    // Chunk boundaries must not matter — including sizes that split a tensor,
    // land exactly on a boundary, or fall entirely inside the gap.
    for chunk in [1usize, 3, 7, 16, 39, 40, 41, 100, 199, 200, 512] {
        assert_eq!(
            extract_streamed(&tensors, range_start, &buf, chunk),
            expected,
            "mismatch at chunk size {chunk}"
        );
    }
}

#[test]
fn a_chunk_entirely_inside_a_gap_writes_nothing() {
    let tensors = [(100u64, 10u64), (200u64, 10u64)];
    // Chunk covering 130..160 — wholly between the two tensors.
    assert!(tensor_slices_in_chunk(&tensors, 130, 30).is_empty());
}

#[test]
fn a_tensor_spanning_several_chunks_is_reassembled_in_order() {
    let tensors = [(0u64, 100u64)];
    let mut got = Vec::new();
    for (i, start) in [0u64, 30, 60, 90].iter().enumerate() {
        let len = if i == 3 { 10 } else { 30 };
        got.extend(tensor_slices_in_chunk(&tensors, *start, len));
    }
    // Every chunk is fully inside the tensor, so each contributes all its bytes.
    assert_eq!(got, vec![(0, 30), (0, 30), (0, 30), (0, 10)]);
}

#[test]
fn tensors_touching_the_chunk_edges_are_included_whole() {
    let tensors = [(10u64, 5u64), (20u64, 5u64)];
    // Chunk exactly spans 10..25, so both tensors are fully covered.
    assert_eq!(
        tensor_slices_in_chunk(&tensors, 10, 15),
        vec![(0, 5), (10, 5)]
    );
    // A chunk ending exactly where a tensor starts must not include it.
    assert!(tensor_slices_in_chunk(&tensors, 0, 10).is_empty());
    // A chunk starting exactly where a tensor ends must not include it.
    assert!(tensor_slices_in_chunk(&tensors, 15, 5).is_empty());
}

#[test]
fn no_tensors_means_no_writes() {
    assert!(tensor_slices_in_chunk(&[], 0, 4096).is_empty());
}

/// Field report 2026-10-15. Tags as the HuggingFace API returned them that
/// day: the safetensors repo is `feature-extraction` AND tagged
/// `text-generation` (which let it into the trending list as "Chat"), the GGUF
/// re-upload has no pipeline tag at all, and a drafter that IS a text
/// generator carries `feature-extraction` among its tags.
#[test]
fn an_embedding_repo_is_told_apart_from_a_chat_model() {
    let tags = |t: &[&str]| t.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    assert!(is_embedding_repo(
        Some("feature-extraction"),
        &tags(&[
            "sentence-transformers",
            "qwen3",
            "text-generation",
            "feature-extraction"
        ])
    ));
    assert!(is_embedding_repo(
        None,
        &tags(&["gguf", "feature-extraction"])
    ));
    assert!(is_embedding_repo(Some("sentence-similarity"), &tags(&[])));
    assert!(
        is_embedding_repo(Some("text-classification"), &tags(&[])),
        "a reranker"
    );

    assert!(!is_embedding_repo(
        Some("text-generation"),
        &tags(&["qwen3", "feature-extraction", "speculative-decoding"])
    ));
    assert!(!is_embedding_repo(None, &tags(&["gguf", "conversational"])));
    assert!(!is_embedding_repo(
        None,
        &tags(&["feature-extraction", "text-generation"])
    ));
    assert!(!is_embedding_repo(None, &tags(&["gguf"])), "nothing said");
}

/// A safety-removed or adult model is told by its name or HuggingFace's own
/// tag; a plain instruct model and a name that merely contains a short word
/// are not (field report 2026-10-15).
#[test]
fn an_uncensored_model_is_told_by_its_name_or_its_tag() {
    let tags = |t: &[&str]| t.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    assert!(is_uncensored_model(
        "qwen2.5-coder-7b-instruct-abliterated-q4-k-m",
        &[]
    ));
    assert!(is_uncensored_model(
        "huihui-ai/Qwen2.5-Coder-7B-Instruct-Abliterated-GGUF",
        &[]
    ));
    assert!(is_uncensored_model("Llama-3-8B-Lexi-Uncensored", &[]));
    assert!(is_uncensored_model("Cyber-Ornith-1.5-9B-OBLITERATED", &[]));
    assert!(is_uncensored_model("some-model-NSFW-3B", &[]));
    assert!(is_uncensored_model(
        "someone/roleplay-12b",
        &tags(&["gguf", "not-for-all-audiences"])
    ));
    assert!(!is_uncensored_model(
        "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
        &tags(&["gguf", "text-generation"])
    ));
    assert!(!is_uncensored_model(
        "qwen2.5-coder-7b-instruct-q4-k-m",
        &[]
    ));
}

/// The quantisation a repo's download would take: the search's own
/// preference (Q4_K_M, then a Q4), else the lightest file it offers; a
/// projector is not a quantisation of the model (field report 2026-10-15).
#[test]
fn a_repo_offers_the_quantisation_its_download_would_take() {
    assert_eq!(
        offered_quant(["Qwen3-0.6B-Q8_0.gguf", "README.md"]).as_deref(),
        Some("Q8_0")
    );
    assert_eq!(
        offered_quant(["m-Q8_0.gguf", "m-Q4_K_S.gguf", "m-Q4_K_M.gguf"]).as_deref(),
        Some("Q4_K_M")
    );
    assert_eq!(
        offered_quant(["m-Q8_0.gguf", "m-Q4_K_S.gguf"]).as_deref(),
        Some("Q4_K_S")
    );
    assert_eq!(
        offered_quant(["mmproj-m-f16.gguf", "m-F16.gguf", "m-Q6_K.gguf"]).as_deref(),
        Some("Q6_K")
    );
    assert_eq!(offered_quant(["config.json"]), None);
    // A format of one to three bits only where nothing else is offered (#404),
    // and then the one that keeps the most.
    assert_eq!(
        offered_quant(["m-IQ2_XS.gguf", "m-Q6_K.gguf"]).as_deref(),
        Some("Q6_K")
    );
    assert_eq!(
        offered_quant(["m-IQ3_XXS.gguf", "Q4_K_M/m-Q4_K_M.gguf"]).as_deref(),
        Some("Q4_K_M")
    );
    assert_eq!(
        offered_quant(["m-UD-IQ1_S.gguf", "m-IQ3_XXS.gguf", "m-IQ2_M.gguf"]).as_deref(),
        Some("IQ3_XXS")
    );
    // Of the files a node could host: none can take a TQ1_0.
    assert_eq!(offered_quant(["m-TQ1_0.gguf", "Q4_K_M/m.gguf"]), None);
    assert_eq!(offered_quant(TERNARY_27B).as_deref(), Some("PTQ1_0"));
}

/// `prism-ml/Ternary-Bonsai-2.5-27B-gguf`'s files (2027-01-01).
const TERNARY_27B: [&str; 9] = [
    "README.md",
    "Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf",
    "Ternary-Bonsai-2.5-27B-PQ2_0.gguf",
    "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf",
    "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf",
    "Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf",
    "Ternary-Bonsai-2.5-27B-Q2_0.gguf",
    "Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf",
    "Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf",
];

/// One set of weights packed three ways (#837): unasked, the tightest is taken, with
/// the model's own guess head where the repository has it so. An asked one is found by
/// its name, and a helper in the middle of whose name `DFlash2` stands is no model.
#[test]
fn of_one_set_of_weights_packed_in_several_ways_the_tightest_is_taken() {
    use super::search::{choose_file, makers_pick};
    let repo = "prism-ml/Ternary-Bonsai-2.5-27B-gguf";
    let of_27b = |quant| choose_file(repo, &TERNARY_27B, quant);
    let tightest = "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf";
    assert_eq!(makers_pick(TERNARY_27B), Some(tightest));
    assert_eq!(of_27b(None).as_deref(), Ok(tightest));
    assert_eq!(of_27b(Some("ptq1_0")).as_deref(), Ok(tightest));
    assert_eq!(
        of_27b(Some("PQ2_0")).as_deref(),
        Ok("Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf")
    );
    assert_eq!(
        of_27b(Some("Ternary-Bonsai-2.5-27B-PTQ1_0.gguf")).as_deref(),
        Ok("Ternary-Bonsai-2.5-27B-PTQ1_0.gguf")
    );
    let of_9b = [
        "Ternary-Bonsai-2-9B-DFlash2-Q8_0.gguf",
        "Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf",
        "Ternary-Bonsai-2-9B-PQ2_0.gguf",
        "Ternary-Bonsai-2-9B-PTQ1_0.gguf",
        "Ternary-Bonsai-2-9B-Q2_0.gguf",
    ];
    assert!(!is_the_model_file(of_9b[0]));
    assert_eq!(extract_quant_tag(of_9b[1]).as_deref(), Some("PQ2_0"));
    assert_eq!(choose_file(repo, &of_9b, None).as_deref(), Ok(of_9b[3]));
    // Builds fitted to formats of two to four bits (ISTA-DASLab's GSQ): three bits and a half,
    // which its makers recommend, with the guess head; an asked one is still the asked one.
    let of_gsq = [
        "Qwen3.8-27B-GSQ-RCO-IQ2_S-mtp.gguf",
        "Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf",
        "Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf",
        "Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf",
        "imatrix-qwen3.8-27b.gguf",
        "mmproj-Qwen3.8-27B-BF16.gguf",
    ];
    assert_eq!(choose_file(repo, &of_gsq, None).as_deref(), Ok(of_gsq[2]));
    assert_eq!(
        choose_file(repo, &of_gsq, Some("IQ2_S")).as_deref(),
        Ok(of_gsq[0])
    );
    // Before the heavier Q4 such a repository may hold, and its Q2_K_XL.
    let of_35b = [
        "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
        "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        "Qwen4-35B-A3B-GSQ-RCO-Q2_K_XL-00001-of-00002.gguf",
        "Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf",
        "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
    ];
    assert_eq!(makers_pick(of_35b), Some(of_35b[0]));
    assert_eq!(offered_quant(of_35b).as_deref(), Some("IQ3_S"));
    // None of either: the ordinary rule, where the smallest is the worst.
    assert_eq!(makers_pick(["m-Q2_0.gguf", "m-IQ1_S.gguf"]), None);
}

/// **The search lists only files that are the model itself** (field report
/// 2026-11-04: it recommended an `mmproj` file). A projector or a
/// multi-token-prediction head never reaches the recommendation or the
/// variants, whatever its case or folder; the model's own files all do — and
/// the daily list's picker answers the same.
#[test]
fn the_search_lists_only_the_model_files_of_a_repo() {
    let listing = [
        "mmproj-Qwen_Qwen3.5-4B-f16.gguf",
        "MMPROJ-model-Q8_0.gguf",
        "mtp-Qwen_Qwen3.5-4B-Q4_K_M.gguf",
        "Qwen_Qwen3.5-4B-Q4_K_M.gguf",
        "Q8_0/Qwen_Qwen3.5-4B-Q8_0.gguf",
        "README.md",
    ];
    let siblings = listing
        .iter()
        .map(|name| super::private_types::HfFileInfo {
            rfilename: name.to_string(),
            size: Some(1),
            lfs: None,
        })
        .collect();
    let kept: Vec<String> = super::search::model_files(siblings)
        .into_iter()
        .map(|f| f.rfilename)
        .collect();
    assert_eq!(
        kept,
        [
            "Qwen_Qwen3.5-4B-Q4_K_M.gguf",
            "Q8_0/Qwen_Qwen3.5-4B-Q8_0.gguf"
        ]
    );
    // An upload in several files is one entry, at the size of them all; a set
    // with a file missing is none (#404).
    let file = |name: &str, size| super::private_types::HfFileInfo {
        rfilename: name.into(),
        size: Some(size),
        lfs: None,
    };
    let kept: Vec<(String, Option<u64>)> = super::search::model_files(vec![
        file("Q8_0/m-Q8_0-00002-of-00002.gguf", 5),
        file("Q8_0/m-Q8_0-00001-of-00002.gguf", 40),
        file("m-F16-00001-of-00003.gguf", 40),
        file("m-F16-00003-of-00003.gguf", 40),
        file("m-Q4_K_M.gguf", 20),
    ])
    .into_iter()
    .map(|f| (f.rfilename, f.size))
    .collect();
    assert_eq!(
        kept,
        [
            ("Q8_0/m-Q8_0-00001-of-00002.gguf".to_string(), Some(45)),
            ("m-Q4_K_M.gguf".to_string(), Some(20)),
        ]
    );
    // A repository that keeps every build's second file once, in a folder of its own: each
    // build is one entry at the size of both, by the lightest of the shared ones, which are
    // no model themselves. Names and sizes are ISTA-DASLab's Qwen4 35B-A3B GSQ-RCO's, 8.9
    // million downloads a month (2027-01-01), and were all refused.
    let listing = || {
        vec![
            file("Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf", 15),
            file("Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf", 16),
            file("mmproj-Qwen4-35B-A3B-BF16.gguf", 1),
            file("ngram/Qwen4-35B-A3B-ngram-BF16.gguf", 41),
            file("ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf", 22),
        ]
    };
    let kept: Vec<(String, Option<u64>)> = super::search::model_files(listing())
        .into_iter()
        .map(|f| (f.rfilename, f.size))
        .collect();
    assert_eq!(
        kept,
        [
            (
                "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf".to_string(),
                Some(37)
            ),
            (
                "Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf".to_string(),
                Some(38)
            ),
        ]
    );
    let named = listing();
    let second = super::several_files::shared_second_file(
        named.iter().map(|f| (f.rfilename.as_str(), f.size)),
    );
    assert_eq!(second, Some(("ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf", 22)));
    // It stands for a second of TWO alone.
    let of_three = super::search::model_files(vec![
        file("m-Q4_K_M-00001-of-00003.gguf", 15),
        file("ngram/m-ngram-Q8_0.gguf", 22),
    ]);
    assert!(of_three.is_empty());
    // HuggingFace reads ONE file of a page, here the image reader, a helper or a steering
    // vector: the model beside it is offered, of a family nobody has named yet (2027-01-02).
    let page = |names: &[&str]| names.iter().map(|n| file(n, 17)).collect::<Vec<_>>();
    let of_27b = [
        "Qwen3.8-27B-iMatrix-NVFP4-MTP.gguf",
        "mmproj-Qwen3.8-27B-F16.gguf",
    ];
    let with_a_vector = ["m-IQ3_S.gguf", "m-cvec-nht.gguf"];
    for (names, named) in [
        (of_27b, "clip"),
        (["m-NVFP4.gguf", "m-DFlash2-BF16.gguf"], "dflash"),
        (with_a_vector, "controlvector"),
    ] {
        let (files, family) = super::search::offered(page(&names), Some(named));
        let files: Vec<&str> = files.iter().map(|f| f.rfilename.as_str()).collect();
        assert_eq!((files.as_slice(), family), (&names[..1], None), "{named}");
    }
    let (files, family) = super::search::offered(page(&of_27b), Some("qwen35"));
    assert_eq!((files.len(), family.as_deref()), (1, Some("qwen35")));
    let vectors = page(&[
        "vectors/autonomy/greedy.raw.gguf",
        "vectors/greedy.unit.gguf",
    ]);
    let untagged = page(&["llava-v1.5-7b.gguf", "mmproj-model-f16.gguf"]);
    let (files, family) = super::search::offered(untagged, Some("clip"));
    assert_eq!(
        (files.len(), family),
        (1, None),
        "a model that names no format"
    );
    let (files, _) = super::search::offered(vectors, Some("controlvector"));
    assert!(files.is_empty());
    // Beside the models of the Hub's 100 most downloaded uploads, 2026-12-27, and of the
    // Qwen4 uploads most downloaded, 2027-01-02.
    for beside in [
        "ple/ple-Qwen4-35B-A3B-uncensored-Q8_0.gguf",
        "Qwen4-35B-A3B-PLE-Q4.gguf",
        "Qwen4-35B-A3B-Chiseled-PLE-FP8.gguf",
        "engram/Qwen4-35B-A3B-engram-Q5_1.gguf",
        "no-ple/Qwen4-35B-A3B-uncensored-Q4_K_M-no-ple.gguf",
        "Qwen3.8-Flash-Next-Gyro-M-TQ2_0-noPLE.gguf",
        "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
        "dspark-Inkling-2-Mini-Q8_0.gguf",
        "eagle3-m-Q8_0.gguf",
        "imatrix_unsloth.gguf",
        "Diplodocus-preview.imatrix.gguf",
        "Qwen4-35B-A3B-Uncensored-LoRA.gguf",
    ] {
        assert!(!is_the_model_file(beside), "{beside}");
    }
    // The one Q4_K_M of this upload is the helper: the model is the other file.
    let unsloth = [
        "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf",
        "Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf",
        "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
    ];
    assert_eq!(
        super::search::choose_file("unsloth/Muse", &unsloth, None).as_deref(),
        Ok("Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf")
    );
    assert_eq!(super::popular::pick_file(unsloth, 30_000_000_000), None);
    assert!(!is_the_model_file("sub/mmproj-m-F16.gguf"));
    assert!(!is_the_model_file("sub\\mtp-m-Q4_K_M.gguf"));
    assert!(is_the_model_file("m-Q4_K_M.gguf"));
    // Models made with a calibration, named so by their makers.
    for model in [
        // Whole, and saying how they keep their table of word groups.
        "Qwen4-35B-A3B-AD-IQ2_XS-PLE-00001-of-00002.gguf",
        "Qwen4-35B-A3B-AD-IQ1-PLE4-Mixed-v1-00001-of-00002.gguf",
        "Qwen4-35B-A3B-Swift-Max-v3-Q4_K_M-Q8PLE.gguf",
        "Qwen3.8-27B-iMatrix-NVFP4-MTP.gguf",
        "Qwen3.8-27B-Uncensored-Cyber-IQ4_XS-imatrix-fromq8.gguf",
        "m-Q4_K_M-imatrix.gguf",
    ] {
        assert!(is_the_model_file(model), "{model}");
    }
}

/// A name from a person, a listing or a peer goes into an address only as a
/// plain path inside the repository (#404 (3)).
#[test]
fn a_repo_file_is_a_plain_path_to_a_gguf() {
    for good in [
        "m-Q4_K_M.gguf",
        "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
        "tinyllamas/split/stories15M-q8_0-00001-of-00003.gguf",
    ] {
        assert!(super::is_a_repo_file(good), "{good}");
        assert!(download_url("org/name", good).is_ok(), "{good}");
    }
    let long = format!("{}.gguf", "m".repeat(300));
    for bad in [
        "",
        ".gguf",
        "m.bin",
        "/m.gguf",
        "a//m-Q8_0.gguf",
        "Q8_0/m.gguf",
        "../m-Q8_0.gguf",
        "a/../m-Q8_0.gguf",
        "a/./m-Q8_0.gguf",
        ".git/m-Q8_0.gguf",
        "a/b/c/d/e/m-Q8_0.gguf",
        "a\\m-Q8_0.gguf",
        "a%2Fm.gguf",
        "a?b.gguf",
        "a#b.gguf",
        "m\0.gguf",
        "modèle.gguf",
        &long,
    ] {
        assert!(!super::is_a_repo_file(bad), "{bad:?}");
    }
}

/// **A file no node could host is known by its name** (field report
/// 2026-11-03): a TQ quantization or Q1_0, a later file of a split upload, a
/// file only its folder names. A K-quant, an IQ quantization (all read since
/// #404), Q8_0 and the float files raise nothing — unsloth's dynamic names
/// included.
#[test]
fn a_file_no_node_could_host_is_known_by_its_name() {
    for (name, why) in [
        // The IQ types candle reads, and the mixes named for them (#404).
        ("Qwen3.8-Flash-Next-IQ2_XS.gguf", None),
        ("m-IQ3_M.gguf", None),
        ("m.IQ2_M.gguf", None),
        ("m-UD-IQ1_S.gguf", None),
        ("m-Q2_0.gguf", None),
        ("m-IQ4_NL.gguf", None),
        ("m.IQ4_XS.gguf", None),
        ("m-TQ1_0.gguf", Some(CannotHost::UnreadableQuantization)),
        ("m-Q1_0.gguf", Some(CannotHost::UnreadableQuantization)),
        (
            "TQ2_0/m-TQ2_0.gguf",
            Some(CannotHost::UnreadableQuantization),
        ),
        ("IQ2_XS/m-IQ2_XS.gguf", None),
        // In a folder, and in several files named by the first (#404).
        ("UD-Q4_K_XL/m-UD-Q4_K_XL.gguf", None),
        ("m-Q4_K_M-00001-of-00002.gguf", None),
        ("Q8_0/m-Q8_0-00001-of-00002.gguf", None),
        (
            "Q8_0/m-Q8_0-00002-of-00002.gguf",
            Some(CannotHost::SplitAcrossFiles),
        ),
        ("m-Q8_0-1-of-2.gguf", Some(CannotHost::SplitAcrossFiles)),
        // Only the folder says which build it is.
        ("Q8_0/m.gguf", Some(CannotHost::InAFolder)),
        ("../m-Q8_0.gguf", Some(CannotHost::InAFolder)),
        ("Q8_0\\m-Q8_0.gguf", Some(CannotHost::InAFolder)),
        ("m-Q4_K_M.gguf", None),
        ("m-UD-Q2_K_XL.gguf", None),
        ("m-Q8_0.gguf", None),
        ("m-F16.gguf", None),
        ("m-BF16.gguf", None),
        ("Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf", None),
        ("phi-of-thought-7b-Q4_K_M.gguf", None),
    ] {
        assert_eq!(cannot_host(name), why, "{name}");
    }
}

/// The name rule and the header check agree: every type the engine refuses
/// a header for (`split::UNREADABLE_GGML_TYPES`, the list its refusal names)
/// is a quantization a file's name is refused for — and none it reads is.
#[test]
fn a_file_name_is_refused_for_every_type_the_header_check_refuses() {
    for &(_, name) in crate::inference::split::UNREADABLE_GGML_TYPES {
        assert!(quant_is_unreadable(name), "{name}");
        assert_eq!(
            cannot_host(&format!("m-{name}.gguf")),
            Some(CannotHost::UnreadableQuantization),
            "{name}"
        );
    }
    for name in [
        "Q2_K", "Q3_K_M", "Q4_0", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0", "F16", "BF16", "MXFP4",
        "NVFP4", "IQ4_NL", "IQ4_XS", "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS",
        "IQ3_S", "Q2_0", "PQ2_0", "PTQ1_0",
    ] {
        assert!(!quant_is_unreadable(name), "{name}");
        assert_eq!(cannot_host(&format!("m-{name}.gguf")), None, "{name}");
    }
}

/// `swarmllm get-model user/repo[:QUANT]` takes the file a quantisation names,
/// in any case, or the search's own pick without one — and only a file this
/// node could host; a refusal names what the repository does offer.
#[test]
fn a_fetch_by_repository_takes_the_file_its_quantisation_names() {
    use super::search::choose_file;
    let files = [
        "Qwen3-4B-Q8_0.gguf",
        "Qwen3-4B-Q4_K_M.gguf",
        "Qwen3-4B-TQ1_0.gguf",
        "mmproj-Qwen3-4B-f16.gguf",
        "Q5_K_M/Qwen3-4B-Q5_K_M.gguf",
        "BF16/Qwen3-4B.gguf",
    ];
    let repo = "Qwen/Qwen3-4B-GGUF";
    assert_eq!(
        choose_file(repo, &files, None).as_deref(),
        Ok("Qwen3-4B-Q4_K_M.gguf")
    );
    assert_eq!(
        choose_file(repo, &files, Some("q8_0")).as_deref(),
        Ok("Qwen3-4B-Q8_0.gguf")
    );
    // In a folder: chosen by its own name (#404).
    assert_eq!(
        choose_file(repo, &files, Some("Q5_K_M")).as_deref(),
        Ok("Q5_K_M/Qwen3-4B-Q5_K_M.gguf")
    );
    // Unreadable, or named by its folder alone: never chosen, and the refusal
    // lists the rest.
    for quant in ["BF16", "TQ1_0"] {
        let refusal = choose_file(repo, &files, Some(quant)).unwrap_err();
        assert!(refusal.contains(quant), "{refusal}");
        assert!(
            refusal.contains("it offers Q4_K_M, Q5_K_M, Q8_0"),
            "{refusal}"
        );
    }
    // In several files: the first names it, and one whole file of the same
    // quantisation comes before it.
    let split = [
        "m-Q4_K_M-00001-of-00002.gguf",
        "m-Q4_K_M-00002-of-00002.gguf",
    ];
    assert_eq!(choose_file("o/m", &split, None).as_deref(), Ok(split[0]));
    assert_eq!(
        choose_file("o/m", &[split[0], "m-Q4_K_M.gguf"], None).as_deref(),
        Ok("m-Q4_K_M.gguf")
    );
    // A file that says nothing of its quantisation comes before a last resort.
    for (files, chosen) in [
        (["m-IQ3_M.gguf", "m.gguf"], "m.gguf"),
        (["m-IQ3_M.gguf", "m-Q8_0.gguf"], "m-Q8_0.gguf"),
        (["m-IQ2_M.gguf", "m-IQ3_M.gguf"], "m-IQ3_M.gguf"),
    ] {
        assert_eq!(choose_file("o/m", &files, None).as_deref(), Ok(chosen));
    }
    assert!(choose_file("o/m", &split[1..], None)
        .unwrap_err()
        .contains("can be fetched by this computer"));
    assert!(choose_file("o/m", &[], None)
        .unwrap_err()
        .contains("no GGUF"));
}

/// The Hub's "Use this model" commands pass the label its pages show
/// (`owner/repo:UD-Q4_K_XL` for an Unsloth dynamic quant), which keeps the `UD-`
/// a bare quantisation tag drops; a file's exact name is taken too, and a
/// refusal offers the labels a person can copy.
#[test]
fn a_fetch_by_repository_takes_the_label_the_hub_shows() {
    use super::search::choose_file;
    let files = [
        "Qwen3-8B-Q4_K_M.gguf",
        "Qwen3-8B-UD-Q4_K_XL.gguf",
        "Qwen3-8B-UD-IQ1_S.gguf",
    ];
    let repo = "unsloth/Qwen3-8B-GGUF";
    for asked in [
        "UD-Q4_K_XL",
        "ud-q4_k_xl",
        "Q4_K_XL",
        "qwen3-8b-ud-q4_k_xl.gguf",
    ] {
        assert_eq!(
            choose_file(repo, &files, Some(asked)).as_deref(),
            Ok("Qwen3-8B-UD-Q4_K_XL.gguf"),
            "{asked}"
        );
    }
    assert_eq!(
        choose_file(repo, &files, Some("Q4_K_M")).as_deref(),
        Ok("Qwen3-8B-Q4_K_M.gguf")
    );
    // A plain file is never handed out for a `UD-` ask: they are different weights.
    assert!(choose_file(repo, &["m-Q4_K_XL.gguf"], Some("UD-Q4_K_XL")).is_err());
    let refusal = choose_file(repo, &files, Some("Q8_0")).unwrap_err();
    assert!(
        refusal.contains("it offers Q4_K_M, UD-IQ1_S, UD-Q4_K_XL"),
        "{refusal}"
    );
}
