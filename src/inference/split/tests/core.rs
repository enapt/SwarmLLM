//! Core split-inference tests: tensor roundtrips, sampling, KV cache,
//! LRU eviction, batch forward, flash-attn vs standard, model-arch
//! detection, MLP activation comparison, and decode/prefill bench timings.

use super::super::super::layers::{run_attention, standard_attention};
use super::super::*;
use super::common::*;
use crate::inference::split::kv_cache::{KvHome, LayerKv};
use candle_core::quantized::QTensor;
use candle_core::{Device, Tensor};

#[test]
fn tensor_roundtrip() {
    let data = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let tensor = Tensor::from_vec(data.clone(), &[2, 3], &Device::Cpu).unwrap();
    let bytes = tensor_to_bytes(&tensor).unwrap();
    let restored = bytes_to_tensor(&bytes).unwrap();
    let restored_data = restored.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    assert_eq!(data, restored_data);
    assert_eq!(restored.shape().dims(), &[2, 3]);
}

#[test]
fn tensor_q8_0_roundtrip() {
    // Hidden-state-like tensor [1, 32] (one full Q8_0 block) — verify the
    // tensor_to_bytes_q8_0 → bytes_to_tensor dispatch works end-to-end.
    let data: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.1).collect();
    let tensor = Tensor::from_vec(data.clone(), &[1, 32], &Device::Cpu).unwrap();
    let bytes = tensor_to_bytes_q8_0(&tensor).unwrap();

    // Q8_0: 4 (ndim) + 8 (shape: 2 dims × 4) + 4 (dtype tag) + 34 (one block) = 50 bytes
    assert_eq!(bytes.len(), 4 + 8 + 4 + 34);

    let restored = bytes_to_tensor(&bytes).unwrap();
    assert_eq!(restored.shape().dims(), &[1, 32]);

    let restored_data = restored.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let max_err = data
        .iter()
        .zip(restored_data.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err < 0.01, "Q8_0 roundtrip max err {max_err} too high");
}

#[test]
fn tensor_q8_0_compresses_vs_f32() {
    // 4096-element hidden state slice: f32 = 4 + 4 + 4 + 16384 = 16396 bytes;
    // Q8_0 = 4 + 4 + 4 + (128 blocks × 34) = 4364 bytes (~3.76× smaller).
    let data: Vec<f32> = (0..4096).map(|i| (i as f32).sin()).collect();
    let tensor = Tensor::from_vec(data, &[1, 4096], &Device::Cpu).unwrap();

    let f32_bytes = tensor_to_bytes(&tensor).unwrap();
    let q8_bytes = tensor_to_bytes_q8_0(&tensor).unwrap();

    let ratio = f32_bytes.len() as f32 / q8_bytes.len() as f32;
    assert!(ratio > 3.5, "expected >3.5× compression, got {ratio}");
}

/// Header for a tensor of `shape` and `dtype_tag`, with no payload after it.
fn tensor_header(shape: &[u32], dtype_tag: u32) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(shape.len() as u32).to_le_bytes());
    for &d in shape {
        bytes.extend_from_slice(&d.to_le_bytes());
    }
    bytes.extend_from_slice(&dtype_tag.to_le_bytes());
    bytes
}

#[test]
fn a_long_prompts_activation_is_not_refused_by_a_fixed_element_count() {
    // [1, 10712, 4096] — the hidden state an ~11.2k-token agent prompt
    // produces on an 8B model, and the exact element count (43,876,352) a
    // v0.3.153 node refused four times in a row. The old cap was
    // 32 * 1024 * 1024, i.e. exactly 8192 positions at hidden 4096, so every
    // prompt past the default context length was unroutable across nodes.
    //
    // Only the header is built: the guard must answer from the shape and the
    // bytes present, before allocating anything, so the test costs nothing.
    let header = tensor_header(&[1, 10712, 4096], 0);
    let err = bytes_to_tensor(&header).unwrap_err().to_string();
    assert!(
        err.contains("truncated"),
        "expected a complaint about the missing payload, got: {err}"
    );
    assert!(
        !err.contains("too large"),
        "the element count itself must no longer be a refusal: {err}"
    );
}

#[test]
fn a_shape_the_payload_cannot_back_is_refused_before_anything_is_allocated() {
    // The hazard the element cap was written for: a header declaring a
    // billion elements with nothing behind it. `Vec::with_capacity` would
    // reserve 4 GB; the payload check refuses first.
    for (shape, dtype_tag) in [
        (&[1u32, 1_000_000_000u32][..], 0u32),
        (&[1, 1_000_000_000], 1),
    ] {
        let err = bytes_to_tensor(&tensor_header(shape, dtype_tag))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("truncated"),
            "dtype {dtype_tag} must be refused for want of payload, got: {err}"
        );
    }
    // One byte short is still short — the check is exact, not approximate.
    let mut nearly = tensor_header(&[2, 3], 0);
    nearly.extend_from_slice(&[0u8; 23]);
    assert!(bytes_to_tensor(&nearly).is_err());
    nearly.push(0);
    assert!(bytes_to_tensor(&nearly).is_ok());
}

#[test]
fn a_tensor_far_past_the_old_cap_still_round_trips() {
    // 36 M elements — over the retired 33,554,432 ceiling — as Q8_0, which
    // keeps the payload at ~38 MB rather than 144. Proves the path works at
    // that scale, not merely that the refusal is gone.
    let n = 36 * 1024 * 1024usize;
    let data: Vec<f32> = (0..n).map(|i| ((i % 97) as f32 - 48.0) * 0.01).collect();
    let tensor = Tensor::from_vec(data, &[1, n], &Device::Cpu).unwrap();
    let bytes = tensor_to_bytes_q8_0(&tensor).unwrap();
    let restored = bytes_to_tensor(&bytes).unwrap();
    assert_eq!(restored.shape().dims(), &[1, n]);
}

#[test]
fn sample_greedy() {
    let logits = Tensor::from_vec(vec![0.1f32, 0.2, 5.0, 0.3], &[1, 4], &Device::Cpu).unwrap();
    let token = sample_token(&logits, 0.0, 1.0).unwrap();
    assert_eq!(token, 2); // index of 5.0
}

#[test]
fn available_layer_ranges_from_manifest_basic() {
    use crate::types::{ModelId, ModelManifest, ShardInfo};

    let manifest = ModelManifest {
        id: ModelId("test".into()),
        name: "test".into(),
        architecture: crate::types::ModelArchitecture::Llama,
        num_layers: 12,
        num_params_billions: 0.0,
        quantization: crate::types::Quantization::Q4KM,
        total_size_bytes: 1000,
        shard_count: 3,
        shards: vec![
            ShardInfo {
                index: 0,
                layer_range: (0, 4),
                size_bytes: 300,
                hash: [0u8; 32],
                tensors: vec![],
            },
            ShardInfo {
                index: 1,
                layer_range: (4, 8),
                size_bytes: 300,
                hash: [0u8; 32],
                tensors: vec![],
            },
            ShardInfo {
                index: 2,
                layer_range: (8, 12),
                size_bytes: 400,
                hash: [0u8; 32],
                tensors: vec![],
            },
        ],
        tokenizer_hash: [0u8; 32],
        manifest_hash: [0u8; 32],
        publisher: crate::types::NodeId([0u8; 32]),
        publish_date: chrono::Utc::now(),
        license: "MIT".into(),
        mmproj: None,
        context_length: None,
        header: None,
    };

    // Single shard
    let ranges = available_layer_ranges_from_manifest(&manifest, &[0]);
    assert_eq!(ranges, vec![(0, 4)]);

    // Non-contiguous shards
    let ranges = available_layer_ranges_from_manifest(&manifest, &[0, 2]);
    assert_eq!(ranges, vec![(0, 4), (8, 12)]);

    // All shards → single range
    let ranges = available_layer_ranges_from_manifest(&manifest, &[0, 1, 2]);
    assert_eq!(ranges, vec![(0, 12)]);
}

// ── KvCacheStore tests ──

#[test]
fn kv_cache_store_isolates_requests() {
    let store = KvCacheStore::new(std::time::Duration::from_secs(600));

    // Two different request IDs should get independent caches
    let model_key = "test-model";
    let req_a = "request-a";
    let req_b = "request-b";
    let num_layers = 2;

    // Create caches for both requests using KvCache
    {
        let mut entry_a = store.get_or_create(model_key, req_a, num_layers);
        let mut cache = LayerKv::with_capacity(2, 128, 128);
        let k = Tensor::from_vec(vec![1.0f32, 2.0], &[1, 1, 1, 2], &Device::Cpu).unwrap();
        let v = Tensor::from_vec(vec![3.0f32, 4.0], &[1, 1, 1, 2], &Device::Cpu).unwrap();
        cache.append(&k, &v).unwrap();
        entry_a.layers[0] = Some(cache);
    }
    {
        let mut entry_b = store.get_or_create(model_key, req_b, num_layers);
        let mut cache = LayerKv::with_capacity(2, 128, 128);
        let k = Tensor::from_vec(vec![10.0f32, 20.0], &[1, 1, 1, 2], &Device::Cpu).unwrap();
        let v = Tensor::from_vec(vec![30.0f32, 40.0], &[1, 1, 1, 2], &Device::Cpu).unwrap();
        cache.append(&k, &v).unwrap();
        entry_b.layers[0] = Some(cache);
    }

    // Verify request A has its own cache values
    {
        let entry_a = store.get_or_create(model_key, req_a, num_layers);
        let cache = entry_a.layers[0].as_ref().unwrap();
        let k = cache.k().unwrap().unwrap();
        let k_data = k.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(k_data, vec![1.0, 2.0]);
    }

    // Verify request B has its own separate cache values
    {
        let entry_b = store.get_or_create(model_key, req_b, num_layers);
        let cache = entry_b.layers[0].as_ref().unwrap();
        let k = cache.k().unwrap().unwrap();
        let k_data = k.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(k_data, vec![10.0, 20.0]);
    }

    assert_eq!(store.active_entries(), 2);
}

#[test]
fn kv_cache_store_clear_request() {
    let store = KvCacheStore::new(std::time::Duration::from_secs(600));

    let model_key = "test-model";
    let req_a = "request-a";
    let req_b = "request-b";

    // Create caches for two requests
    store.get_or_create(model_key, req_a, 4);
    store.get_or_create(model_key, req_b, 4);
    assert_eq!(store.active_entries(), 2);

    // Clear only request A
    store.clear_request(model_key, req_a);
    assert_eq!(store.active_entries(), 1);

    // Request B should still exist
    let entry_b = store.get_or_create(model_key, req_b, 4);
    assert_eq!(entry_b.layers.len(), 4);
}

#[test]
fn kv_cache_store_cleanup_request_id() {
    let store = KvCacheStore::new(std::time::Duration::from_secs(600));

    // Create caches for the same request across multiple models
    store.get_or_create("model-a", "req-1", 2);
    store.get_or_create("model-b", "req-1", 2);
    store.get_or_create("model-a", "req-2", 2);
    assert_eq!(store.active_entries(), 3);

    // cleanup_request_id removes all entries for req-1
    store.cleanup_request_id("req-1");
    assert_eq!(store.active_entries(), 1);
}

/// A cleanup that frees the memory must stop charging for it.
///
/// `outstanding_admission_bytes` draws a claim down by what its request has
/// allocated, and reads that from `caches`. So the draw-down — the thing that
/// was relied on to bound a claim nobody removed — disappears with the cache
/// entry: a claim left behind by a cleanup springs back from zero to its full
/// size. That is not theoretical. On the live node a 5101-token prompt left
/// 1848 MB owed against 3042 MB of conversation budget, and every later prompt
/// that size was refused for the ten minutes until the TTL sweep, with a
/// message telling the user to close other programs.
///
/// `cleanup_request_id` is the path a SEGMENT takes (`DaemonMsg::ReleaseRequestKv`),
/// which is every request on a node serving a model it holds — the single most
/// common path there is.
#[test]
fn a_finished_requests_admission_claim_does_not_outlive_its_cache() {
    let store = KvCacheStore::new(std::time::Duration::from_secs(600));

    store.get_or_create("model-a", "req-1", 2);
    store.record_prompt_admission("req-1", KvHome::Host, 1848 * 1024 * 1024);
    assert_eq!(
        store.outstanding_admission_bytes(KvHome::Host),
        1848 * 1024 * 1024,
        "a prompt admitted but not yet prefilled is owed in full"
    );

    // The request finishes: the segment path releases it through here.
    store.cleanup_request_id("req-1");

    assert_eq!(
        store.outstanding_admission_bytes(KvHome::Host),
        0,
        "the cleanup freed this request's cache, so nothing may still be owed \
         for it — without the claim release the draw-down goes with the cache \
         entry and the full claim is charged until the TTL sweep"
    );
}

// ── KV truncation (DSD Phase 2) ──

#[test]
fn kv_truncate_to_preserves_prefix_and_drops_suffix() {
    let store = KvCacheStore::new(std::time::Duration::from_secs(600));
    {
        let mut entry = store.get_or_create("m", "r", 1);
        let mut cache = LayerKv::with_capacity(2, 128, 128);
        append_pos(&mut cache, 1.0, 10.0);
        append_pos(&mut cache, 2.0, 20.0);
        append_pos(&mut cache, 3.0, 30.0);
        append_pos(&mut cache, 4.0, 40.0);
        entry.layers[0] = Some(cache);
    }
    store.truncate_request_to("m", "r", 2).unwrap();

    let entry = store.get_or_create("m", "r", 1);
    let cache = entry.layers[0].as_ref().unwrap();
    assert_eq!(cache.current_seq_len(), 2);
    let k = cache.k().unwrap().unwrap();
    let k_data = k.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    // Each appended pos contributed 2 lanes (head_dim=2), so first 4 lanes correspond to positions 0-1.
    assert_eq!(k_data, vec![1.0, 1.0, 2.0, 2.0]);
    let v = cache.v().unwrap().unwrap();
    let v_data = v.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    assert_eq!(v_data, vec![10.0, 10.0, 20.0, 20.0]);
}

#[test]
fn kv_truncate_to_target_geq_current_is_noop() {
    let store = KvCacheStore::new(std::time::Duration::from_secs(600));
    {
        let mut entry = store.get_or_create("m", "r", 1);
        let mut cache = LayerKv::with_capacity(2, 128, 128);
        append_pos(&mut cache, 1.0, 10.0);
        append_pos(&mut cache, 2.0, 20.0);
        entry.layers[0] = Some(cache);
    }
    // Asking to truncate to 5 when only 2 positions exist must not corrupt the cache.
    store.truncate_request_to("m", "r", 5).unwrap();

    let entry = store.get_or_create("m", "r", 1);
    let cache = entry.layers[0].as_ref().unwrap();
    assert_eq!(cache.current_seq_len(), 2);
}

#[test]
fn kv_truncate_unallocated_layer_is_skipped() {
    let store = KvCacheStore::new(std::time::Duration::from_secs(600));
    {
        let mut entry = store.get_or_create("m", "r", 3);
        // Layer 0 has data; layers 1 and 2 are None — must be skipped, not panic.
        let mut cache = LayerKv::with_capacity(2, 128, 128);
        append_pos(&mut cache, 1.0, 10.0);
        append_pos(&mut cache, 2.0, 20.0);
        entry.layers[0] = Some(cache);
    }
    store.truncate_request_to("m", "r", 1).unwrap();

    let entry = store.get_or_create("m", "r", 3);
    let cache = entry.layers[0].as_ref().unwrap();
    assert_eq!(cache.current_seq_len(), 1);
    assert!(entry.layers[1].is_none());
    assert!(entry.layers[2].is_none());
}

#[test]
fn kv_truncate_missing_request_is_noop() {
    let store = KvCacheStore::new(std::time::Duration::from_secs(600));
    // No entry inserted — must succeed silently.
    store
        .truncate_request_to("m", "absent-request", 4)
        .expect("truncate on missing request should be a silent no-op");
}

#[test]
fn kv_truncate_all_layers_aligned() {
    // DSD partial-accept across multiple layers: every layer must end at the
    // same target_len so subsequent forward passes find a consistent KV state.
    let store = KvCacheStore::new(std::time::Duration::from_secs(600));
    {
        let mut entry = store.get_or_create("m", "r", 4);
        for slot in entry.layers.iter_mut().take(4) {
            let mut cache = LayerKv::with_capacity(2, 128, 128);
            append_pos(&mut cache, 1.0, 10.0);
            append_pos(&mut cache, 2.0, 20.0);
            append_pos(&mut cache, 3.0, 30.0);
            append_pos(&mut cache, 4.0, 40.0);
            *slot = Some(cache);
        }
    }
    store.truncate_request_to("m", "r", 2).unwrap();

    let entry = store.get_or_create("m", "r", 4);
    for (layer_idx, slot) in entry.layers.iter().enumerate().take(4) {
        let cache = slot.as_ref().unwrap();
        assert_eq!(
            cache.current_seq_len(),
            2,
            "layer {layer_idx} expected len=2 after truncate"
        );
    }
}

#[test]
fn kv_cache_store_cleanup_expired() {
    let store = KvCacheStore::new(std::time::Duration::from_millis(1));

    store.get_or_create("model", "req-1", 2);
    store.get_or_create("model", "req-2", 2);
    assert_eq!(store.active_entries(), 2);

    // Wait for TTL to expire
    std::thread::sleep(std::time::Duration::from_millis(10));

    let cleaned = store.cleanup_expired();
    assert_eq!(cleaned, 2);
    assert_eq!(store.active_entries(), 0);
}

#[test]
fn kv_cache_store_fresh_entry_survives_cleanup() {
    let store = KvCacheStore::new(std::time::Duration::from_millis(50));

    // Create an entry that will expire
    store.get_or_create("model", "req-old", 2);
    std::thread::sleep(std::time::Duration::from_millis(60));

    // Create a fresh entry
    store.get_or_create("model", "req-new", 2);

    // Cleanup should only remove the old one
    let cleaned = store.cleanup_expired();
    assert_eq!(cleaned, 1);
    assert_eq!(store.active_entries(), 1);
}

// ── Split-model metadata cache tests ──
//
// This map used to be governed by a VRAM budget that evicted entries AND
// killed their workers — a second accountant for one graphics card, with a
// different estimate and weaker guards than `ModelProcessPool`'s own admission
// (gotcha #402). It is now a metadata cache bounded by entry count, and the
// card has one owner. The first test below is the regression guard.

/// **Memory is not a reason to trim.** Two entries whose recorded footprint
/// dwarfs any plausible card are left alone while the cache is under its count
/// cap — under the old budget-driven eviction, this shape unloaded a worker.
#[test]
fn a_full_card_is_not_a_reason_to_drop_metadata() {
    use crate::types::*;

    let split_models: dashmap::DashMap<SplitModelKey, SplitModelEntry> = dashmap::DashMap::new();
    let active_pipelines: dashmap::DashMap<uuid::Uuid, PipelineAssignment> =
        dashmap::DashMap::new();

    split_models.insert((ModelId("big".into()), 0, 32), make_dummy_entry(6033));
    split_models.insert((ModelId("also-big".into()), 0, 28), make_dummy_entry(4685));

    let trimmed = trim_split_model_cache(&split_models, &active_pipelines, 64);
    assert!(
        trimmed.is_empty(),
        "10 GB of registered weights against any real card — and still nothing to do, \
         because this cache holds header metadata, not graphics memory"
    );
    assert_eq!(split_models.len(), 2);
}

/// The cap is on the count, and the least recently used goes first.
#[test]
fn the_metadata_cache_trims_least_recently_used_down_to_its_cap() {
    use crate::types::*;

    let split_models: dashmap::DashMap<SplitModelKey, SplitModelEntry> = dashmap::DashMap::new();
    let active_pipelines: dashmap::DashMap<uuid::Uuid, PipelineAssignment> =
        dashmap::DashMap::new();

    for i in 0..5u64 {
        let mut e = make_dummy_entry(100);
        e.last_used = std::sync::atomic::AtomicU64::new(i * 100);
        split_models.insert((ModelId(format!("model-{i}")), 0, 10), e);
    }

    let trimmed = trim_split_model_cache(&split_models, &active_pipelines, 3);
    assert_eq!(trimmed.len(), 2);
    assert_eq!(split_models.len(), 3);
    assert!(!split_models.contains_key(&(ModelId("model-0".into()), 0, 10)));
    assert!(!split_models.contains_key(&(ModelId("model-1".into()), 0, 10)));
    assert!(split_models.contains_key(&(ModelId("model-4".into()), 0, 10)));
}

/// Under the cap there is nothing to do.
#[test]
fn the_metadata_cache_is_left_alone_under_its_cap() {
    use crate::types::*;

    let split_models: dashmap::DashMap<SplitModelKey, SplitModelEntry> = dashmap::DashMap::new();
    let active_pipelines: dashmap::DashMap<uuid::Uuid, PipelineAssignment> =
        dashmap::DashMap::new();
    split_models.insert((ModelId("m".into()), 0, 10), make_dummy_entry(200));

    assert!(trim_split_model_cache(&split_models, &active_pipelines, 64).is_empty());
    assert_eq!(split_models.len(), 1);
}

/// A model with a request in flight keeps its metadata, however stale it looks:
/// rebuilding it mid-pipeline is avoidable work.
#[test]
fn the_metadata_cache_keeps_entries_for_models_with_active_pipelines() {
    use crate::types::*;

    let split_models: dashmap::DashMap<SplitModelKey, SplitModelEntry> = dashmap::DashMap::new();
    let active_pipelines: dashmap::DashMap<uuid::Uuid, PipelineAssignment> =
        dashmap::DashMap::new();

    let busy = (ModelId("active-model".into()), 0, 10);
    let mut busy_entry = make_dummy_entry(500);
    busy_entry.last_used = std::sync::atomic::AtomicU64::new(0); // the LRU pick
    split_models.insert(busy.clone(), busy_entry);

    let idle = (ModelId("idle-model".into()), 0, 10);
    let mut idle_entry = make_dummy_entry(500);
    idle_entry.last_used = std::sync::atomic::AtomicU64::new(200);
    split_models.insert(idle.clone(), idle_entry);

    active_pipelines.insert(
        uuid::Uuid::new_v4(),
        PipelineAssignment {
            request_id: uuid::Uuid::new_v4(),
            segments: vec![PipelineSegment {
                node_id: NodeId([1u8; 32]),
                shard_id: ShardId {
                    model_id: ModelId("active-model".into()),
                    index: 0,
                },
                layer_range: (0, 10),
                fresh_slice: false,
            }],
            standbys: vec![],
            tp_groups: vec![],
            supports_speculative: false,
        },
    );

    let trimmed = trim_split_model_cache(&split_models, &active_pipelines, 1);
    assert_eq!(trimmed, vec![idle], "the busy model is protected");
    assert!(split_models.contains_key(&busy));
}

// The graphics-budget sum this file used to exercise is gone: a budget is now
// charged by what `ModelProcessPool` has committed, not by summing these
// metadata entries (`docs/FUTURE_WORK.md` #55). The replacement assertion —
// that an entry with no worker behind it is worth zero in either memory scope —
// lives beside the accessor, in `daemon::state`'s
// `metadata_entries_are_not_committed_memory_in_either_scope`.

// ── Batch forward tests ──

#[test]
fn forward_batch_matches_sequential() {
    let hidden_dim = 128;
    let num_layers = 2;
    let mut model = make_test_split_model(num_layers, hidden_dim);
    let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));

    // Create two different input tensors (simulating decode step, seq_len=1)
    let input_a = Tensor::randn(0f32, 1.0, (1, 1, hidden_dim), &Device::Cpu).unwrap();
    let input_b = Tensor::randn(0f32, 1.0, (1, 1, hidden_dim), &Device::Cpu).unwrap();
    let index_pos = 5;

    // Run sequentially
    let out_a = model
        .forward(&input_a, index_pos, &kv_store, "seq-a")
        .unwrap();

    // Clear KV for a fresh comparison
    kv_store.clear_request(
        &format!(
            "{}-{}-{}",
            model.layer_start, model.layer_end, model.total_layers
        ),
        "seq-a",
    );

    let out_b = model
        .forward(&input_b, index_pos, &kv_store, "seq-b")
        .unwrap();
    kv_store.clear_request(
        &format!(
            "{}-{}-{}",
            model.layer_start, model.layer_end, model.total_layers
        ),
        "seq-b",
    );

    // Run batched
    let items = vec![
        BatchItem {
            input: &input_a,
            index_pos,
            request_id: "batch-a",
        },
        BatchItem {
            input: &input_b,
            index_pos,
            request_id: "batch-b",
        },
    ];
    let batch_out = model.forward_batch(&items, &kv_store).unwrap();

    // Compare shapes
    assert_eq!(out_a.shape(), batch_out[0].shape());
    assert_eq!(out_b.shape(), batch_out[1].shape());

    // Compare values (should be close — same model, same inputs, same index_pos)
    let diff_a = (&out_a - &batch_out[0]).unwrap().abs().unwrap();
    let diff_b = (&out_b - &batch_out[1]).unwrap().abs().unwrap();
    let flat_a = diff_a.flatten_all().unwrap();
    let flat_b = diff_b.flatten_all().unwrap();
    let max_diff_a: f32 = flat_a.max(0).unwrap().to_vec0().unwrap();
    let max_diff_b: f32 = flat_b.max(0).unwrap().to_vec0().unwrap();

    // Allow small numerical differences from batched vs sequential path
    assert!(
        max_diff_a < 1e-4,
        "Batch output A differs from sequential: max_diff={max_diff_a}"
    );
    assert!(
        max_diff_b < 1e-4,
        "Batch output B differs from sequential: max_diff={max_diff_b}"
    );
}

/// A batch's step keeps each request the rows a forward of its own keeps it
/// (#790): the asked layers' and no others, the request's own row.
#[test]
fn a_batch_keeps_each_requests_rows_as_a_forward_of_its_own_does() {
    let hidden_dim = 128;
    let mut model = make_test_split_model(3, hidden_dim);
    let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
    let layers = std::collections::HashSet::from([0, 2]);
    let capture = Capture {
        layers: &layers,
        last: usize::MAX,
    };
    let inputs: Vec<Tensor> = (0..3)
        .map(|_| Tensor::randn(0f32, 1.0, (1, 1, hidden_dim), &Device::Cpu).unwrap())
        .collect();
    let values = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let alone: Vec<_> = inputs
        .iter()
        .enumerate()
        .map(|(i, x)| {
            model
                .forward_keeping(x, 0, &kv_store, &format!("alone-{i}"), capture, false)
                .unwrap()
        })
        .collect();
    let names: Vec<String> = (0..3).map(|i| format!("batch-{i}")).collect();
    let items: Vec<BatchItem> = inputs
        .iter()
        .zip(&names)
        .map(|(input, request_id)| BatchItem {
            input,
            index_pos: 0,
            request_id,
        })
        .collect();
    let batch = model
        .forward_batch_keeping(&items, &kv_store, Some(capture), false)
        .unwrap();
    assert_eq!(batch.len(), 3);
    for ((out, kept), (own_out, own_kept)) in batch.iter().zip(&alone) {
        assert_eq!(kept.len(), 2);
        let pairs = [
            (out, own_out),
            (&kept[&0], &own_kept[&0]),
            (&kept[&2], &own_kept[&2]),
        ];
        for (got, want) in pairs {
            assert_eq!(got.dims(), want.dims());
            for (a, b) in values(got).iter().zip(values(want)) {
                assert!((a - b).abs() < 1e-4, "{a} against {b}");
            }
        }
    }
    // Nothing asked, nothing kept.
    let plain = model.forward_batch_keeping(&items, &kv_store, None, false);
    assert!(plain.unwrap().iter().all(|(_, kept)| kept.is_empty()));
}

#[test]
fn forward_batch_single_item_matches_forward() {
    let hidden_dim = 128;
    let mut model = make_test_split_model(1, hidden_dim);
    let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));

    let input = Tensor::randn(0f32, 1.0, (1, 1, hidden_dim), &Device::Cpu).unwrap();
    let index_pos = 0;

    // Single-item batch should use forward() path
    let items = vec![BatchItem {
        input: &input,
        index_pos,
        request_id: "single",
    }];
    let batch_out = model.forward_batch(&items, &kv_store).unwrap();
    assert_eq!(batch_out.len(), 1);

    // Shape should be [1, 1, hidden_dim] for intermediate segment
    assert_eq!(batch_out[0].dims(), &[1, 1, hidden_dim]);
}

/// A failed step that could not put a request's caches back where it began
/// leaves its entry's lists empty (`put_back_where_the_step_began`). A forward
/// on that entry — a rerun after the card's saved prompts go, a refused
/// capture's plain step, a batch — is refused as a lost conversation, never
/// run: the layer loops index a slot per layer, and an empty list panicked the
/// worker where the failure itself was a plain error (#367 (d) (3b)).
#[test]
fn a_forward_on_caches_a_failed_step_could_not_put_back_is_refused() {
    let hidden_dim = 128;
    let mut model = make_test_split_model(2, hidden_dim);
    let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
    let step = Tensor::randn(0f32, 1.0, (1, 1, hidden_dim), &Device::Cpu).unwrap();
    for req in ["lost", "kept"] {
        model.forward(&step, 0, &kv_store, req).unwrap();
    }
    {
        let key = KvCacheStore::cache_key(model.kv_model_key(), "lost");
        let mut entry = kv_store.get_or_create_keyed(&key, 2);
        std::mem::take(&mut entry.layers);
        std::mem::take(&mut entry.ssm_states);
    }
    assert_eq!(
        kv_store.positions_in_place(model.kv_model_key(), "lost", 2),
        None
    );

    let one = model.forward(&step, 1, &kv_store, "lost");
    assert!(
        one.as_ref()
            .is_err_and(|e| e.to_string().contains("conversation")),
        "a single forward: {one:?}"
    );
    let items = [
        BatchItem {
            input: &step,
            index_pos: 1,
            request_id: "kept",
        },
        BatchItem {
            input: &step,
            index_pos: 1,
            request_id: "lost",
        },
    ];
    assert!(model.forward_batch(&items, &kv_store).is_err(), "a batch");
    assert_eq!(
        kv_store.positions_in_place(model.kv_model_key(), "kept", 2),
        Some(1),
        "the other request's caches are left as they were"
    );
    model.forward(&step, 1, &kv_store, "kept").unwrap();
}

#[test]
fn forward_batch_empty_returns_empty() {
    let mut model = make_test_split_model(1, 128);
    let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));

    let items: Vec<BatchItem<'_>> = vec![];
    let out = model.forward_batch(&items, &kv_store).unwrap();
    assert!(out.is_empty());
}

/// #282: a token the model file lists in `tokenizer.ggml.suppress_tokens` is
/// pushed out of reach by the HEAD, so every path that makes logits — one
/// request, a speculative check's every position, a batch of two — hands the
/// sampler a row that never picks it, and every other logit unchanged.
#[test]
fn a_suppressed_token_is_out_of_reach_on_every_forward_path() {
    let (hidden_dim, vocab) = (128, 40);
    let mut model = make_test_split_model(1, hidden_dim);
    model.norm = Some(make_rms_norm_dim(hidden_dim, &Device::Cpu).into());
    model.output = Some(make_qmatmul(hidden_dim, vocab, &Device::Cpu));
    let a = Tensor::randn(0f32, 1.0, (1, 3, hidden_dim), &Device::Cpu).unwrap();
    let b = Tensor::randn(0f32, 1.0, (1, 3, hidden_dim), &Device::Cpu).unwrap();
    let rows = |t: &Tensor| t.reshape(((), vocab)).unwrap().to_vec2::<f32>().unwrap();
    let argmax = |row: &[f32]| {
        (0..row.len())
            .max_by(|&i, &j| row[i].total_cmp(&row[j]))
            .unwrap()
    };

    let kv = KvCacheStore::new(std::time::Duration::from_secs(600));
    let free = rows(&model.forward(&a, 0, &kv, "free").unwrap());
    let favourite = argmax(&free[0]);
    let mut row = vec![0f32; vocab];
    row[favourite] = executor::SUPPRESSED_LOGIT;
    model.suppressed_logits = Some(Tensor::from_vec(row, vocab, &Device::Cpu).unwrap());

    let single = rows(&model.forward(&a, 0, &kv, "single").unwrap());
    let checks = rows(
        &model
            .forward_verify_all_positions(&a, 0, &kv, "checks")
            .unwrap(),
    );
    let items = [
        BatchItem {
            input: &a,
            index_pos: 0,
            request_id: "batch-a",
        },
        BatchItem {
            input: &b,
            index_pos: 0,
            request_id: "batch-b",
        },
    ];
    let batched: Vec<Vec<f32>> = model
        .forward_batch(&items, &kv)
        .unwrap()
        .iter()
        .flat_map(rows)
        .collect();
    assert_eq!((checks.len(), batched.len()), (3, 2));

    for (path, got) in [
        ("single", &single),
        ("checks", &checks),
        ("batched", &batched),
    ] {
        for row in got.iter() {
            assert!(row[favourite] < -1.0e29, "{path}: {}", row[favourite]);
            assert_ne!(argmax(row), favourite, "{path}");
        }
    }
    for (i, (s, f)) in single[0].iter().zip(&free[0]).enumerate() {
        if i != favourite {
            assert_eq!(s, f, "logit {i} moved");
        }
    }
}

/// #800 (d): a forward told that its caller reads each row's highest scores
/// alone gives those scores bit for bit and every other word a lower one — for
/// one position, a check's every position and a batch, under a soft cap and
/// with the likeliest words suppressed — and the next forward, told nothing,
/// gives the whole row.
#[test]
fn a_forward_read_for_its_best_words_scores_them_as_the_whole_one() {
    use candle_core::quantized::{gguf_file, repack, GgmlDType};
    let (hidden_dim, vocab, best) = (256, 8192, 40);
    let mut model = make_test_split_model(1, hidden_dim);
    let kv = KvCacheStore::new(std::time::Duration::from_secs(600));
    let a = Tensor::randn(0f32, 1.0, (1, 3, hidden_dim), &Device::Cpu).unwrap();
    let b = Tensor::randn(0f32, 1.0, (1, 3, hidden_dim), &Device::Cpu).unwrap();
    let flat = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();

    // A head that has favourites, as a trained one: every 100th word leans
    // towards what the layers hand on for `a`'s last position or `b`'s.
    let ends: Vec<Vec<f32>> = [(&a, "end of a"), (&b, "end of b")]
        .map(|(x, id)| {
            let out = flat(&model.forward(x, 0, &kv, id).unwrap());
            out[out.len() - hidden_dim..].to_vec()
        })
        .to_vec();
    let mut head = flat(&Tensor::randn(0f32, 1.0, (vocab, hidden_dim), &Device::Cpu).unwrap());
    for (n, row) in head.chunks_mut(hidden_dim).step_by(100).enumerate() {
        let end = &ends[n % 2];
        let size = (end.iter().map(|v| v * v).sum::<f32>() / hidden_dim as f32).sqrt();
        for (w, e) in row.iter_mut().zip(end) {
            *w += e / size * (1.0 + 0.02 * n as f32);
        }
    }
    let head = Tensor::from_vec(head, (vocab, hidden_dim), &Device::Cpu).unwrap();
    let head = QTensor::quantize(&head, GgmlDType::Q6K).unwrap();
    let mut file = std::io::Cursor::new(Vec::new());
    gguf_file::write(&mut file, &[], &[("output.weight", &head)]).unwrap();
    file.set_position(0);
    let head = gguf_file::Content::read(&mut file)
        .unwrap()
        .output_head(&mut file, "output.weight", &Device::Cpu, true)
        .unwrap();
    model.norm = Some(make_rms_norm_dim(hidden_dim, &Device::Cpu).into());
    model.output = Some(QMatMul::from_qtensor(head).unwrap());
    model.total_layers = model.layer_end;
    model.final_logit_softcap = Some(30.0);

    let forwards = |model: &mut SplitModel, best: Option<usize>, id: &str| -> Vec<Vec<f32>> {
        model.reading_the_best(best, |model| {
            let item = |input, request_id| BatchItem {
                input,
                index_pos: 0,
                request_id,
            };
            let (ia, ib) = (format!("{id} batch a"), format!("{id} batch b"));
            let mut rows = flat(&model.forward(&a, 0, &kv, id).unwrap());
            let every = model.forward_verify_all_positions(&a, 0, &kv, &format!("{id} checks"));
            rows.extend(flat(&every.unwrap()));
            for out in model
                .forward_batch(&[item(&a, &ia), item(&b, &ib)], &kv)
                .unwrap()
            {
                rows.extend(flat(&out));
            }
            rows.chunks(vocab).map(<[f32]>::to_vec).collect()
        })
    };
    for suppress in [0, 3] {
        let whole = forwards(&mut model, None, &format!("whole {suppress}"));
        assert_eq!(whole.len(), 6, "one, three of a check, two of a batch");
        if suppress > 0 {
            // The likeliest words of all: out of reach, and still counted.
            let mut order: Vec<usize> = (0..vocab).collect();
            order.sort_by(|&i, &j| whole[0][j].total_cmp(&whole[0][i]));
            let mut row = vec![0f32; vocab];
            for &word in &order[..suppress] {
                row[word] = executor::SUPPRESSED_LOGIT;
            }
            model.suppressed_logits = Some(Tensor::from_vec(row, vocab, &Device::Cpu).unwrap());
        }
        let whole = forwards(&mut model, None, &format!("whole again {suppress}"));
        // A head learns its heavy columns from the first rows it is asked for.
        for i in 0..2 {
            forwards(&mut model, Some(best), &format!("learning {suppress} {i}"));
        }
        let before = repack::readings();
        let told = forwards(&mut model, Some(best), &format!("best {suppress}"));
        if repack::keeps_a_head_in_two() {
            assert!(
                repack::readings()[0] >= before[0] + 3,
                "the first reading answered"
            );
            assert!(told != whole, "the other words are told lower scores");
        }
        for (told, whole) in told.iter().zip(&whole) {
            let mut order: Vec<usize> = (0..vocab).collect();
            order.sort_by(|&i, &j| whole[j].total_cmp(&whole[i]));
            let least = whole[order[best - 1]];
            for &word in &order[..best] {
                assert_eq!(told[word].to_bits(), whole[word].to_bits(), "word {word}");
            }
            for &word in &order[best..] {
                assert!(
                    told[word] <= least,
                    "word {word}: {} over {least}",
                    told[word]
                );
            }
        }
        assert_eq!(
            forwards(&mut model, None, &format!("after {suppress}")),
            whole
        );
    }
}

#[test]
fn forward_batch_prefill_chunks_match_sequential() {
    // Item 7 Phase 4: when all items share (seq_len > 1, index_pos), the
    // fused prefill-batch forward should match sequential forwards.
    let hidden_dim = 128;
    let num_layers = 2;
    let mut model = make_test_split_model(num_layers, hidden_dim);
    let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));

    let chunk_len = 8;
    let input_a = Tensor::randn(0f32, 1.0, (1, chunk_len, hidden_dim), &Device::Cpu).unwrap();
    let input_b = Tensor::randn(0f32, 1.0, (1, chunk_len, hidden_dim), &Device::Cpu).unwrap();
    let index_pos = 0;

    let out_a = model
        .forward(&input_a, index_pos, &kv_store, "seq-a")
        .unwrap();
    kv_store.clear_request(
        &format!(
            "{}-{}-{}",
            model.layer_start, model.layer_end, model.total_layers
        ),
        "seq-a",
    );
    let out_b = model
        .forward(&input_b, index_pos, &kv_store, "seq-b")
        .unwrap();
    kv_store.clear_request(
        &format!(
            "{}-{}-{}",
            model.layer_start, model.layer_end, model.total_layers
        ),
        "seq-b",
    );

    let items = vec![
        BatchItem {
            input: &input_a,
            index_pos,
            request_id: "batch-a",
        },
        BatchItem {
            input: &input_b,
            index_pos,
            request_id: "batch-b",
        },
    ];
    let batch_out = model.forward_batch(&items, &kv_store).unwrap();

    assert_eq!(batch_out.len(), 2);
    assert_eq!(out_a.shape(), batch_out[0].shape());
    assert_eq!(out_b.shape(), batch_out[1].shape());

    let max_diff = |a: &Tensor, b: &Tensor| -> f32 {
        (a - b)
            .unwrap()
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .max(0)
            .unwrap()
            .to_vec0()
            .unwrap()
    };
    let da = max_diff(&out_a, &batch_out[0]);
    let db = max_diff(&out_b, &batch_out[1]);
    assert!(da < 1e-4, "prefill batch A differs: max_diff={da}");
    assert!(db < 1e-4, "prefill batch B differs: max_diff={db}");
}

/// Requests with unequal rows at unequal places in their conversations share
/// ONE pass, and each is answered as a forward of its own answers it: its last
/// scores, or every row's, and the hidden states kept for its guessers. A step
/// beside a check, a prompt's chunk and a conversation's first words: until
/// 2026-12-28 any of these made the batch run one request after another (#790).
#[test]
fn requests_of_unequal_rows_share_one_pass_and_read_as_if_alone() {
    let (hidden_dim, vocab) = (128, 40);
    let mut model = make_test_split_model(3, hidden_dim);
    model.norm = Some(make_rms_norm_dim(hidden_dim, &Device::Cpu).into());
    model.output = Some(make_qmatmul(hidden_dim, vocab, &Device::Cpu));
    let kv = KvCacheStore::new(std::time::Duration::from_secs(600));
    // Positions already read, and the rows read now.
    let asked = [(5usize, 1usize), (2, 4), (0, 3), (9, 1), (5, 2)];
    let rows_of = |n: usize| Tensor::randn(0f32, 1.0, (1, n, hidden_dim), &Device::Cpu).unwrap();
    let histories = asked.map(|(at, _)| (at > 0).then(|| rows_of(at)));
    let inputs = asked.map(|(_, n)| rows_of(n));
    let layers = std::collections::HashSet::from([0, 2]);
    let capture = Capture {
        layers: &layers,
        last: 2,
    };
    let name = |with: &str, i: usize, model: &mut SplitModel| {
        let request = format!("{with}-{i}");
        if let Some(history) = &histories[i] {
            model.forward(history, 0, &kv, &request).unwrap();
        }
        request
    };
    for every_row in [false, true] {
        let mut alone = Vec::new();
        for (i, (at, _)) in asked.into_iter().enumerate() {
            let request = name(&format!("alone-{every_row}"), i, &mut model);
            alone.push(
                model
                    .forward_keeping(&inputs[i], at, &kv, &request, capture, every_row)
                    .unwrap(),
            );
        }
        let together: Vec<String> = (0..asked.len())
            .map(|i| name(&format!("together-{every_row}"), i, &mut model))
            .collect();
        let items: Vec<BatchItem> = together
            .iter()
            .enumerate()
            .map(|(i, request_id)| BatchItem {
                input: &inputs[i],
                index_pos: asked[i].0,
                request_id,
            })
            .collect();
        let before = model.shared_so_far();
        let batch = model
            .forward_batch_keeping(&items, &kv, Some(capture), every_row)
            .unwrap();
        let now = model.shared_so_far();
        assert_eq!(
            (now.0 - before.0, now.1 - before.1, now.2 - before.2),
            (1, 5, 11),
            "one pass, five requests, eleven rows"
        );
        for (i, ((out, kept), (own_out, own_kept))) in batch.iter().zip(&alone).enumerate() {
            let mut pairs = vec![("scores", out, own_out)];
            for layer in [0, 2] {
                pairs.push(("kept rows", &kept[&layer], &own_kept[&layer]));
            }
            for (what, got, want) in pairs {
                assert_eq!(got.dims(), want.dims(), "request {i}, {what}");
                let off = (got - want).unwrap().abs().unwrap().max_all().unwrap();
                let off = off.to_scalar::<f32>().unwrap();
                assert!(
                    off < 1e-3,
                    "request {i}, {what}, every row {every_row}: {off}"
                );
            }
        }
        // And each cache stands where a forward of its own leaves it.
        for (i, (at, n)) in asked.into_iter().enumerate() {
            let held = kv.request_positions(model.kv_model_key(), &together[i]);
            assert_eq!(held, at + n, "request {i}");
        }
    }
}

/// One request shares its pass with nobody, and is not counted as if it did.
#[test]
fn a_batch_of_one_is_no_shared_pass() {
    let mut model = make_test_split_model(2, 128);
    let kv = KvCacheStore::new(std::time::Duration::from_secs(600));
    let input = Tensor::randn(0f32, 1.0, (1, 4, 128), &Device::Cpu).unwrap();
    let items = [BatchItem {
        input: &input,
        index_pos: 0,
        request_id: "solo",
    }];
    model.forward_batch(&items, &kv).unwrap();
    assert_eq!(model.shared_so_far(), (0, 0, 0));
}

// ── Flash-attention CPU verification ──

#[test]
fn flash_attn_cpu_vs_standard_attention() {
    // Compare CPU flash attention output vs standard matmul attention
    let device = Device::Cpu;
    let b = 1;
    let n_head = 4;
    let n_kv_head = 2; // GQA: 4 Q heads, 2 KV heads
    let seq_len = 8;
    let head_dim = 32;

    let q = Tensor::randn(0f32, 0.1, (b, n_head, seq_len, head_dim), &device).unwrap();
    let k = Tensor::randn(0f32, 0.1, (b, n_kv_head, seq_len, head_dim), &device).unwrap();
    let v = Tensor::randn(0f32, 0.1, (b, n_kv_head, seq_len, head_dim), &device).unwrap();

    // Build causal mask (u8: 1=masked, 0=visible)
    let mask_data: Vec<f32> = (0..seq_len)
        .flat_map(|i| (0..seq_len).map(move |j| if j > i { f32::NEG_INFINITY } else { 0.0 }))
        .collect();
    let mask = Tensor::from_slice(&mask_data, (seq_len, seq_len), &device).unwrap();

    // Standard path
    let out_std = standard_attention(
        &q,
        &k,
        &v,
        Some(&mask),
        head_dim,
        n_head,
        n_kv_head,
        None,
        0,
        None,
    )
    .unwrap();

    // Flash path (run_attention dispatches to CPU flash on CPU device)
    let out_flash = run_attention(
        &q,
        &k,
        &v,
        Some(&mask),
        n_head,
        n_kv_head,
        head_dim,
        None,
        None,
    )
    .unwrap();

    assert_eq!(out_std.shape(), out_flash.shape());

    let diff = (&out_std - &out_flash).unwrap().abs().unwrap();
    let max_diff: f32 = diff
        .flatten_all()
        .unwrap()
        .max(0)
        .unwrap()
        .to_vec0()
        .unwrap();
    assert!(
        max_diff < 1e-4,
        "CPU flash attention differs from standard: max_diff={max_diff}"
    );
}

#[test]
fn flash_attn_cpu_decode_no_mask() {
    // Test decode step (seq_len=1) — no mask needed
    let device = Device::Cpu;
    let b = 1;
    let n_head = 4;
    let n_kv_head = 2;
    let head_dim = 32;
    let kv_len = 16;

    let q = Tensor::randn(0f32, 0.1, (b, n_head, 1, head_dim), &device).unwrap();
    let k = Tensor::randn(0f32, 0.1, (b, n_kv_head, kv_len, head_dim), &device).unwrap();
    let v = Tensor::randn(0f32, 0.1, (b, n_kv_head, kv_len, head_dim), &device).unwrap();

    // Standard path (no mask for decode)
    let out_std =
        standard_attention(&q, &k, &v, None, head_dim, n_head, n_kv_head, None, 0, None).unwrap();

    // Flash path
    let out_flash =
        run_attention(&q, &k, &v, None, n_head, n_kv_head, head_dim, None, None).unwrap();

    assert_eq!(out_std.shape(), out_flash.shape());

    let diff = (&out_std - &out_flash).unwrap().abs().unwrap();
    let max_diff: f32 = diff
        .flatten_all()
        .unwrap()
        .max(0)
        .unwrap()
        .to_vec0()
        .unwrap();
    assert!(
        max_diff < 1e-4,
        "CPU flash decode differs from standard: max_diff={max_diff}"
    );
}

// ── Model architecture detection ──

#[test]
fn model_arch_detection() {
    assert_eq!(ModelArch::from_gguf_arch("llama"), ModelArch::Llama);
    assert_eq!(ModelArch::from_gguf_arch("qwen2"), ModelArch::Qwen2);
    assert_eq!(ModelArch::from_gguf_arch("qwen3"), ModelArch::Qwen2);
    assert_eq!(ModelArch::from_gguf_arch("gemma"), ModelArch::Gemma);
    assert_eq!(ModelArch::from_gguf_arch("gemma2"), ModelArch::Gemma2);
    assert_eq!(ModelArch::from_gguf_arch("phi3"), ModelArch::Phi3);
    assert_eq!(ModelArch::from_gguf_arch("mistral"), ModelArch::Mistral);
    assert_eq!(ModelArch::from_gguf_arch("qwen2moe"), ModelArch::Qwen2);
    assert_eq!(ModelArch::from_gguf_arch("deepseek2"), ModelArch::DeepSeek2);
    assert_eq!(ModelArch::from_gguf_arch("glm4"), ModelArch::Glm4);
    assert_eq!(ModelArch::from_gguf_arch("glm4moe"), ModelArch::Glm4Moe);
    assert_eq!(ModelArch::from_gguf_arch("qwen3vl"), ModelArch::Qwen2);
    assert_eq!(ModelArch::from_gguf_arch("qwen2vl"), ModelArch::Qwen2);
    assert_eq!(ModelArch::from_gguf_arch("granite"), ModelArch::Llama);
    assert_eq!(ModelArch::from_gguf_arch("llama4"), ModelArch::Llama4);
    assert_eq!(
        ModelArch::from_gguf_arch("starcoder2"),
        ModelArch::Starcoder2
    );
    assert_eq!(ModelArch::from_gguf_arch("qwen35"), ModelArch::Qwen35);
    assert_eq!(ModelArch::from_gguf_arch("qwen35moe"), ModelArch::Qwen35Moe);
    assert_eq!(ModelArch::from_gguf_arch("qwen3next"), ModelArch::Qwen3Next);
    assert!(matches!(
        ModelArch::from_gguf_arch("unknown_arch"),
        ModelArch::Unknown(_)
    ));
}

#[test]
fn model_arch_properties() {
    // RoPE layout, EVERY supported arch, as llama.cpp's `llama_model_rope_type`
    // assigns it (NEOX = contiguous, NORM = interleaved). This used to assert
    // DeepSeek2 contiguous — agreeing with the code, not with the reference —
    // and GLM-4 wrote broken code because of the same mistake (#96).
    for (arch, contiguous) in [
        ("llama", false),
        ("mistral", false),
        ("glm4", false),
        ("llama4", false),
        ("deepseek2", false),
        ("qwen2", true),
        ("qwen3", true),
        ("qwen2moe", true),
        ("gemma", true),
        ("gemma2", true),
        ("phi3", true),
        ("starcoder2", true),
        // `llama_model_rope_type`: LLM_ARCH_QWEN3NEXT is NEOX (#390).
        ("qwen3next", true),
        // GLM_4_MOE is NEOX where GLM-4 is NORM (#390, master 2026-11-02).
        ("glm4moe", true),
        // QWEN3VL is IMROPE and QWEN2VL MROPE, which turn a text position as
        // NEOX does.
        ("qwen3vl", true),
        ("qwen2vl", true),
        // GRANITE is NORM, as Llama (#390).
        ("granite", false),
    ] {
        assert_eq!(
            ModelArch::from_gguf_arch(arch).use_rope_contiguous(),
            contiguous,
            "{arch}: llama.cpp says {}",
            if contiguous { "NEOX" } else { "NORM" }
        );
    }

    // Activation: Gemma uses Gelu, others SiLU
    assert_eq!(ModelArch::Gemma.default_activation(), Activation::Gelu);
    assert_eq!(ModelArch::Gemma2.default_activation(), Activation::Gelu);
    assert_eq!(ModelArch::Llama.default_activation(), Activation::SiLU);
    assert_eq!(ModelArch::Qwen2.default_activation(), Activation::SiLU);
    assert_eq!(ModelArch::Phi3.default_activation(), Activation::SiLU);
    assert_eq!(ModelArch::Mistral.default_activation(), Activation::SiLU);

    // Gemma norm: only Gemma family
    assert!(ModelArch::Gemma.use_gemma_norm());
    assert!(ModelArch::Gemma2.use_gemma_norm());
    assert!(!ModelArch::Llama.use_gemma_norm());
    assert!(!ModelArch::Qwen2.use_gemma_norm());

    // Supported: known architectures are supported, Unknown is not
    assert!(ModelArch::Llama.is_supported());
    assert!(ModelArch::Qwen2.is_supported());
    assert!(ModelArch::Gemma2.is_supported());
    assert!(ModelArch::Phi3.is_supported());
    // Recognised, not supported: no real DeepSeek-2 file loads (#116).
    assert!(!ModelArch::DeepSeek2.is_supported());
    // Qwen 3.5 is verified against llama.cpp: dense (#117), MoE (#228 (1)).
    assert!(ModelArch::Qwen35.is_supported());
    assert!(ModelArch::Qwen35Moe.is_supported());
    assert!(ModelArch::Qwen35.is_hybrid_ssm());
    assert!(ModelArch::Qwen35Moe.is_hybrid_ssm());
    // Qwen3-Next matched llama.cpp on test files only (#390): refused until a
    // real file's reply is checked, unless the operator names it.
    assert!(ModelArch::Qwen3Next.is_hybrid_ssm());
    assert_eq!(
        ModelArch::Qwen3Next.is_supported(),
        std::env::var("SWARMLLM_UNCHECKED_FAMILIES").is_ok_and(|v| v.contains("qwen3next"))
    );
    // GLM-4.5 likewise (#390).
    assert_eq!(
        ModelArch::Glm4Moe.is_supported(),
        std::env::var("SWARMLLM_UNCHECKED_FAMILIES").is_ok_and(|v| v.contains("glm4moe"))
    );
    assert!(!ModelArch::supported_list().contains(&"glm4moe"));
    assert!(!ModelArch::Llama.is_hybrid_ssm());
    assert!(!ModelArch::Unknown("mamba".to_string()).is_supported());
}

// ── MLP activation comparison ──

#[test]
fn mlp_activation_silu_vs_gelu() {
    // Verify SiLU and Gelu produce different outputs
    let device = Device::Cpu;
    let dim = 64;
    let make_qmatmul = |in_d: usize, out_d: usize| -> QMatMul {
        let w = Tensor::randn(0f32, 0.02, (out_d, in_d), &device).unwrap();
        let qt = QTensor::quantize(&w, candle_core::quantized::GgmlDType::F32).unwrap();
        QMatMul::from_qtensor(qt).expect("QMatMul load failed")
    };

    // Shared weights
    let gate = make_qmatmul(dim, dim * 4);
    let down = make_qmatmul(dim * 4, dim);
    let up = make_qmatmul(dim, dim * 4);

    let mlp_silu = Mlp {
        ffn_gate: Some(gate.clone()),
        ffn_down: down.clone(),
        ffn_up: up.clone(),
        activation: Activation::SiLU,
    };
    let mlp_gelu = Mlp {
        ffn_gate: Some(gate),
        ffn_down: down,
        ffn_up: up,
        activation: Activation::Gelu,
    };

    let input = Tensor::randn(0f32, 1.0, (1, 4, dim), &device).unwrap();
    let out_silu = mlp_silu.forward(&input, None).unwrap();
    let out_gelu = mlp_gelu.forward(&input, None).unwrap();

    assert_eq!(out_silu.shape(), out_gelu.shape());
    let diff = (&out_silu - &out_gelu).unwrap().abs().unwrap();
    let max_diff: f32 = diff
        .flatten_all()
        .unwrap()
        .max(0)
        .unwrap()
        .to_vec0()
        .unwrap();
    assert!(
        max_diff > 0.0,
        "SiLU and Gelu should produce different outputs"
    );
}

// ── Performance benchmarks (#[ignore] by default) ──

/// Benchmark `SplitModel::forward_batch` vs sequential `forward()` across
/// batch sizes 1/2/4/8 on a medium test model (22 layers, 1024 hidden_dim).
/// Not a correctness test — prints timing to stdout when invoked with
/// `cargo test --release forward_batch_timing -- --nocapture --ignored`.
///
/// Ignored by default because it takes ~10 seconds on CPU and doesn't
/// assert anything; intended for hand-running during perf investigations.
#[test]
#[ignore]
fn forward_batch_timing() {
    let hidden_dim = 1024;
    let num_layers = 22;
    // Try CUDA first (the batching win's home turf); fall back to CPU.
    let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
    let (device, device_label) = match candle_core::Device::new_cuda(0) {
        Ok(d) => (d, "CUDA:0"),
        Err(_) => (candle_core::Device::Cpu, "CPU"),
    };
    let mut model = make_test_split_model_on(num_layers, hidden_dim, device);
    let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));

    let iters = 20usize;
    let batch_sizes = [1usize, 2, 4, 8];

    eprintln!(
        "\nforward_batch timing | hidden={hidden_dim} layers={num_layers} iters={iters} device={device_label}\n"
    );
    eprintln!(
        "{:<10} {:<18} {:<18} {:<10}",
        "batch", "batch_ms/iter", "sequential_ms/iter", "speedup"
    );
    eprintln!("{:-<60}", "");

    for &batch_size in &batch_sizes {
        // Fresh inputs on the test device per batch size.
        let inputs: Vec<Tensor> = (0..batch_size)
            .map(|_| Tensor::randn(0f32, 1.0, (1, 1, hidden_dim), model.device()).unwrap())
            .collect();

        // Warm up
        for (slot, input) in inputs.iter().enumerate() {
            let rid = format!("warm-{slot}");
            let _ = model.forward(input, 0, &kv_store, &rid);
            kv_store.clear_request(
                &format!(
                    "{}-{}-{}",
                    model.layer_start, model.layer_end, model.total_layers
                ),
                &rid,
            );
        }

        // Time batched
        let items: Vec<BatchItem> = inputs
            .iter()
            .enumerate()
            .map(|(i, t)| BatchItem {
                input: t,
                index_pos: 0,
                request_id: Box::leak(format!("bench-batch-{i}").into_boxed_str()),
            })
            .collect();
        let start = std::time::Instant::now();
        for _ in 0..iters {
            // Reset KV per iter so each call does equal work
            for item in &items {
                kv_store.clear_request(
                    &format!(
                        "{}-{}-{}",
                        model.layer_start, model.layer_end, model.total_layers
                    ),
                    item.request_id,
                );
            }
            let _ = model.forward_batch(&items, &kv_store).unwrap();
        }
        let batch_ms = start.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        // Time sequential
        let start = std::time::Instant::now();
        for _ in 0..iters {
            for (i, t) in inputs.iter().enumerate() {
                let rid = format!("bench-seq-{i}");
                kv_store.clear_request(
                    &format!(
                        "{}-{}-{}",
                        model.layer_start, model.layer_end, model.total_layers
                    ),
                    &rid,
                );
                let _ = model.forward(t, 0, &kv_store, &rid).unwrap();
            }
        }
        let seq_ms = start.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        let speedup = seq_ms / batch_ms.max(1e-9);
        eprintln!("{batch_size:<10} {batch_ms:<18.2} {seq_ms:<18.2} {speedup:<10.2}x");
    }
    eprintln!();
}

/// Item 7 Phase 4 timing: fused prefill-chunk `forward_batch` vs N sequential
/// `forward()` calls at seq_len > 1.  Measures the synthetic ceiling of the
/// Phase A batching win under burst-admit of same-shape prompts — the
/// end-to-end bench (`swarmllm bench --concurrency N`) translates this into
/// TTFT improvement once the same admits queue up in the worker's mpsc.
///
/// Run with:
///   cargo test --release forward_prefill_batch_timing -- --nocapture --ignored
#[test]
#[ignore]
fn forward_prefill_batch_timing() {
    let hidden_dim = 1024;
    let num_layers = 22;
    let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
    let (device, device_label) = match candle_core::Device::new_cuda(0) {
        Ok(d) => (d, "CUDA:0"),
        Err(_) => (candle_core::Device::Cpu, "CPU"),
    };
    let mut model = make_test_split_model_on(num_layers, hidden_dim, device);
    let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));

    let iters = 10usize;
    // Filter chunk sizes to what the test model's context window permits.
    // `make_test_split_model_on` uses max_seq_len = 128, so 512 won't fit.
    let raw_chunk_sizes = [32usize, 64, 128];
    let batch_sizes = [2usize, 4, 8];
    let chunk_sizes: Vec<usize> = raw_chunk_sizes
        .into_iter()
        .filter(|&c| c <= model.max_seq_len)
        .collect();

    eprintln!(
        "\nforward_prefill_batch timing | hidden={hidden_dim} layers={num_layers} iters={iters} device={device_label}"
    );
    eprintln!("(batch of N `[1, chunk]` inputs vs N sequential `forward()` calls)\n");
    eprintln!(
        "{:<8} {:<8} {:<18} {:<18} {:<10}",
        "chunk", "batch", "batch_ms/iter", "sequential_ms/iter", "speedup"
    );
    eprintln!("{:-<66}", "");

    let cache_prefix = format!(
        "{}-{}-{}",
        model.layer_start, model.layer_end, model.total_layers
    );

    for &chunk_size in chunk_sizes.iter() {
        for &batch_size in &batch_sizes {
            let inputs: Vec<Tensor> = (0..batch_size)
                .map(|_| {
                    Tensor::randn(0f32, 1.0, (1, chunk_size, hidden_dim), model.device()).unwrap()
                })
                .collect();

            // Warm up one batched call.
            {
                let items: Vec<BatchItem> = inputs
                    .iter()
                    .enumerate()
                    .map(|(i, t)| BatchItem {
                        input: t,
                        index_pos: 0,
                        request_id: Box::leak(
                            format!("warm-{chunk_size}-{batch_size}-{i}").into_boxed_str(),
                        ),
                    })
                    .collect();
                let _ = model.forward_batch(&items, &kv_store).unwrap();
                for item in &items {
                    kv_store.clear_request(&cache_prefix, item.request_id);
                }
            }

            // Time batched.
            let items: Vec<BatchItem> = inputs
                .iter()
                .enumerate()
                .map(|(i, t)| BatchItem {
                    input: t,
                    index_pos: 0,
                    request_id: Box::leak(
                        format!("bench-prefill-batch-{chunk_size}-{batch_size}-{i}")
                            .into_boxed_str(),
                    ),
                })
                .collect();
            let start = std::time::Instant::now();
            for _ in 0..iters {
                for item in &items {
                    kv_store.clear_request(&cache_prefix, item.request_id);
                }
                let _ = model.forward_batch(&items, &kv_store).unwrap();
            }
            let batch_ms = start.elapsed().as_secs_f64() * 1000.0 / iters as f64;

            // Time sequential.
            let start = std::time::Instant::now();
            for _ in 0..iters {
                for (i, t) in inputs.iter().enumerate() {
                    let rid = format!("bench-prefill-seq-{chunk_size}-{batch_size}-{i}");
                    kv_store.clear_request(&cache_prefix, &rid);
                    let _ = model.forward(t, 0, &kv_store, &rid).unwrap();
                }
            }
            let seq_ms = start.elapsed().as_secs_f64() * 1000.0 / iters as f64;

            let speedup = seq_ms / batch_ms.max(1e-9);
            eprintln!(
                "{chunk_size:<8} {batch_size:<8} {batch_ms:<18.2} {seq_ms:<18.2} {speedup:<10.2}x"
            );
        }
    }
    eprintln!();
}

// ── Tail-segment load without shard 0 (real model on disk; #[ignore] by default) ──

/// A node serving the LAST pipeline segment of a weight-tied model must be able
/// to load its output head from `tied_output_weight.bin`, because the tensor the
/// head aliases (`token_embd.weight`) physically lives in shard 0 — which such a
/// node has no reason to hold.
///
/// Point `SWARMLLM_TAIL_MODEL_DIR` at a model directory containing ONLY a late
/// shard plus `gguf_header.bin`, `manifest.json` and `tied_output_weight.bin`.
/// That is the exact on-disk state of a real swarm node serving the tail. Before
/// the sidecar was wired into `ShardReader` this failed with "Failed to load
/// output head: ShardReader: position N is in a missing region".
///
/// Negative control: move the sidecar aside and re-run — the load must fail.
#[test]
#[ignore] // SWARMLLM_TAIL_MODEL_DIR=... cargo test tail_segment_loads -- --ignored --nocapture
fn tail_segment_loads_without_shard_zero() {
    let Ok(dir) = std::env::var("SWARMLLM_TAIL_MODEL_DIR") else {
        eprintln!("Skipping: set SWARMLLM_TAIL_MODEL_DIR to a tail-only model dir");
        return;
    };
    let model_dir = std::path::Path::new(&dir);
    let manifest: serde_json::Value =
        serde_json::from_reader(std::fs::File::open(model_dir.join("manifest.json")).unwrap())
            .unwrap();
    let total_size = manifest["total_size_bytes"].as_u64().unwrap();

    // Use the highest-indexed shard actually present — the tail.
    let mut chosen = None;
    for s in manifest["shards"].as_array().unwrap() {
        let idx = s["index"].as_u64().unwrap() as u32;
        let path = model_dir.join(format!("shard_{idx:03}.bin"));
        if !path.exists() {
            continue;
        }
        let entries: Vec<crate::types::ShardTensorEntry> =
            serde_json::from_value(s["tensors"].clone()).unwrap();
        let lr = s["layer_range"].as_array().unwrap();
        let range = (
            lr[0].as_u64().unwrap() as usize,
            lr[1].as_u64().unwrap() as usize,
        );
        chosen = Some((idx, path, entries, range));
    }
    let (idx, path, entries, (layer_start, layer_end)) =
        chosen.expect("no shard_NNN.bin present in SWARMLLM_TAIL_MODEL_DIR");
    assert!(
        layer_start > 0,
        "dir must NOT contain shard 0 or the test proves nothing — got layers {layer_start}..{layer_end}"
    );
    eprintln!("Loading tail: shard {idx}, layers {layer_start}..{layer_end}, no shard 0 present");

    let model = SplitModel::load_from_shards(
        model_dir,
        vec![(idx, path)],
        &[entries],
        total_size,
        layer_start,
        layer_end,
        false, // is_first — embeddings live in shard 0, which we don't have
        true,  // is_last  — so the output head IS needed
    )
    .expect("tail segment must load its output head from tied_output_weight.bin");

    assert_eq!(
        model.total_layers,
        manifest["num_layers"].as_u64().unwrap() as usize
    );
    eprintln!("OK — output head loaded without shard 0");
}

/// The head-room guard must actually refuse a forward, not just compute a
/// verdict nobody reads. Sets a budget of zero so the very first quantum is
/// over it, and checks the error a caller would see.
///
/// This is the wiring test: `kv_budget`'s own tests prove the arithmetic, and
/// would keep passing if the guard were never called (which is how a
/// correctly-computed occupancy counter came to be read in the wrong process
/// earlier the same week).
#[test]
fn a_forward_is_refused_when_the_kv_budget_is_exhausted() {
    let hidden_dim = 128;
    let mut model = make_test_split_model(1, hidden_dim);
    model.kv_budget_bytes = Some(0);
    model.kv_growth = crate::inference::split::kv_budget::KvGrowth::flat(1_000_000);

    let store = KvCacheStore::new(std::time::Duration::from_secs(60));
    let input = Tensor::randn(0f32, 1.0, (1, 3, hidden_dim), &Device::Cpu).unwrap();
    let err = model
        .forward(&input, 0, &store, "over-budget")
        .expect_err("a zero budget must refuse the first quantum");

    // `LocalMemoryUnavailable` rather than the `ServiceUnavailable` this
    // asserted until report #019: THIS node's budget refused it, which is the
    // one local failure the router re-plans. Both are 503 with the same
    // `error_type`, deliberately — a peer receiving this over the wire still
    // reads it as an ordinary refusal, because the class does not survive the
    // hop and `reclassify_flattened_error` never produces the local variant.
    assert!(
        matches!(err, crate::error::SwarmError::LocalMemoryUnavailable(_)),
        "our own budget refusing is the variant the router re-plans, got {err:?}"
    );
    assert_eq!(
        crate::error::classify_error(&err).0,
        axum::http::StatusCode::SERVICE_UNAVAILABLE,
        "and it must still be a 503 so a coordinator re-routes to a peer"
    );
    assert!(
        err.to_string().contains("KV cache"),
        "the message must say what ran out: {err}"
    );
}

/// The same model with no budget recorded — every CPU node, and any GPU node
/// where free VRAM could not be read — must be completely unaffected.
#[test]
fn no_recorded_budget_means_no_refusal() {
    let hidden_dim = 128;
    let mut model = make_test_split_model(1, hidden_dim);
    model.kv_budget_bytes = None;
    model.kv_growth = crate::inference::split::kv_budget::KvGrowth::flat(u64::MAX);

    let store = KvCacheStore::new(std::time::Duration::from_secs(60));
    let input = Tensor::randn(0f32, 1.0, (1, 3, hidden_dim), &Device::Cpu).unwrap();
    assert!(
        model.forward(&input, 0, &store, "unbudgeted").is_ok(),
        "an unknown budget must never be read as a zero one"
    );
}

/// A request refused for exceeding the KV budget must not leave its cache
/// behind.
///
/// A long prompt is prefilled in chunks and claims a quantum each time it
/// crosses one, so by the time a chunk is refused the request has usually
/// allocated several. Leaving them made a refusal a RATCHET: the request failed,
/// its cache survived until the session expired ten minutes later, and the next
/// attempt started from a higher `in_use`. Measured on a live node 2026-08-25 —
/// refusals at 1152, then 2304, then 3456 MB against a 1166 MB budget, in exact
/// one-quantum steps, until the card sat at 97% and decode had fallen from
/// 29 tok/s to 1.0 (gotcha #387).
///
/// The sequence driven here is the one described: a first chunk that fits the
/// budget, then a later chunk that OUTGROWS the buffer and is refused at the
/// boundary. Until 2026-09-12 the second call re-ran `index_pos = 0` on the
/// same request, which never grows anything; the guard fired only because it
/// derived its claim from the position rather than reading the buffer
/// (gotcha #572). The window is wider than a quantum so the cache can grow at
/// all — the default 128-position test model never can.
#[test]
fn a_refused_request_gives_back_the_cache_it_had_taken() {
    let mut model = super::common::make_test_split_model_with_window(2, 64, 4096);
    let store = KvCacheStore::new(std::time::Duration::from_secs(600));
    let dev = candle_core::Device::Cpu;

    // 2 layers × K and V × 64 elements a position: 1 KB at f32, half that in
    // the processor's half cache (#174).
    let el = crate::inference::layers::processor_kv_element_bytes();
    model.kv_growth = crate::inference::split::kv_budget::KvGrowth::flat(256 * el);
    // Room for one 512-position quantum and very little else, so the first
    // chunk is admitted and the growth the second one needs is not.
    model.kv_budget_bytes = Some(600 * 256 * el);

    let first = candle_core::Tensor::zeros((1, 8, 64), candle_core::DType::F32, &dev).unwrap();
    let req = "refused-request";
    model
        .forward(&first, 0, &store, req)
        .expect("the first chunk fits the budget");
    assert_eq!(
        store.active_entries(),
        1,
        "the first chunk must have allocated a cache entry, or the test proves nothing"
    );

    // The next chunk crosses the quantum the first one reserved, so the cache
    // must grow — and the budget cannot cover a second quantum.
    let second = candle_core::Tensor::zeros((1, 512, 64), candle_core::DType::F32, &dev).unwrap();
    let err = model
        .forward(&second, 8, &store, req)
        .expect_err("a claim past the budget must be refused");
    assert!(
        matches!(err, crate::error::SwarmError::LocalMemoryUnavailable(_)),
        "our own budget refusing is the variant the router re-plans: {err:?}"
    );
    assert_eq!(
        crate::error::classify_error(&err).0,
        axum::http::StatusCode::SERVICE_UNAVAILABLE,
        "and it must still be a 503 so a coordinator can re-route it"
    );
    assert_eq!(
        store.active_entries(),
        0,
        "the refused request must give its cache back — otherwise every refusal \
         permanently raises the floor and the node ratchets itself to a halt"
    );
}

/// A prompt pass issued in chunks fills the KV cache exactly as the one-shot
/// pass does and returns the same hidden states — the property that lets a
/// worker stop between chunks when the client has gone (gotcha #445) without
/// changing any answer. Checked on the output AND on a decode step afterwards,
/// which reads the cache each pass left behind.
#[test]
fn a_prompt_pass_in_chunks_matches_the_whole_pass() {
    let hidden_dim = 128;
    let mut model = make_test_split_model(2, hidden_dim);
    let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
    let seq = 11;
    let input = Tensor::randn(0f32, 1.0, (1, seq, hidden_dim), &Device::Cpu).unwrap();

    let whole = model.forward(&input, 0, &kv_store, "whole").unwrap();
    // 4-position chunks over 11 positions: 4, 4, 3 — a ragged tail included.
    let chunked = model
        .forward_prompt_in_chunks(&input, 0, &kv_store, "chunked", None, false, 4)
        .unwrap();
    assert_eq!(chunked.dims(), whole.dims());
    assert_tensors_close(
        &chunked,
        &whole,
        1e-3,
        "a chunked prompt pass must return what the one-shot pass returns",
    );

    // The caches must agree too: the same next token attends over each.
    let next = Tensor::randn(0f32, 1.0, (1, 1, hidden_dim), &Device::Cpu).unwrap();
    let after_whole = model.forward(&next, seq, &kv_store, "whole").unwrap();
    let after_chunked = model.forward(&next, seq, &kv_store, "chunked").unwrap();
    assert_tensors_close(
        &after_chunked,
        &after_whole,
        1e-3,
        "the KV cache a chunked pass leaves behind must equal the one-shot pass's",
    );

    // A chunk size of zero, or one no smaller than the prompt, IS the one-shot
    // call — bitwise, since it takes the same path.
    for chunk in [0usize, seq, seq + 5] {
        let same = model
            .forward_prompt_in_chunks(
                &input,
                0,
                &kv_store,
                &format!("one-shot-{chunk}"),
                None,
                false,
                chunk,
            )
            .unwrap();
        assert_tensors_close(
            &same,
            &whole,
            1e-6,
            "chunk={chunk} must be the one-shot call",
        );
    }
}

/// A prompt pass handed no chunk of its own (`model_worker::handle_generate`,
/// every lone request's) is cut where the KV budget says a prompt forward ends
/// (`SplitModel::widest_prompt_forward`), and answers what the one-shot pass
/// answers. Read in one forward, a 15,288-token prompt's activations spilled
/// an 8 GB card into system memory (FUTURE_WORK #456).
#[test]
fn a_lone_requests_prompt_pass_is_cut_where_the_budget_says_a_forward_ends() {
    let hidden_dim = 128;
    // Room for two forwards of a Mac's graphics and a tail.
    let mut model = make_test_split_model_with_window(2, hidden_dim, 2048);
    let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
    let widest = model.widest_prompt_forward();
    let seq = 2 * widest + 37;
    assert!(seq <= 2048, "the prompt must fit the model's context");
    let input = Tensor::randn(0f32, 1.0, (1, seq, hidden_dim), &Device::Cpu).unwrap();

    let whole = model.forward(&input, 0, &kv_store, "whole").unwrap();
    super::super::executor::take_widest_forward();
    let (cut, kept) = model
        .forward_prompt_keeping(&input, 0, &kv_store, "cut", None)
        .unwrap();
    let read = super::super::executor::take_widest_forward();

    assert!(
        read <= widest,
        "a {seq}-position prompt pass read {read} positions in one forward, past the \
         {widest} the KV budget plans for"
    );
    assert!(kept.is_empty(), "nothing asked to be kept");
    assert_tensors_close(
        &cut,
        &whole,
        1e-3,
        "the cut prompt pass must answer what the one-shot pass answers",
    );
}

/// A split's block drafter reads the prompt pass's last rows of each layer it
/// asks for (#428 stage 3), however the worker cut the pass: in 4-position
/// chunks (4, 4, 3) the six rows kept span two chunks, and equal the one-shot
/// pass's; a layer not asked for is not kept.
#[test]
fn a_chunked_prompt_pass_keeps_the_same_last_rows_as_the_whole_pass() {
    let hidden_dim = 128;
    let mut model = make_test_split_model(3, hidden_dim);
    let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
    let input = Tensor::randn(0f32, 1.0, (1, 11, hidden_dim), &Device::Cpu).unwrap();
    let layers: std::collections::HashSet<usize> = [0usize, 2].into_iter().collect();
    let capture = Capture {
        layers: &layers,
        last: 6,
    };
    let (_, whole) = model
        .forward_prompt_in_chunks_keeping(
            &input,
            0,
            &kv_store,
            "whole",
            None,
            false,
            0,
            Some(capture),
        )
        .unwrap();
    let (_, chunked) = model
        .forward_prompt_in_chunks_keeping(
            &input,
            0,
            &kv_store,
            "chunked",
            None,
            false,
            4,
            Some(capture),
        )
        .unwrap();
    for layer in [0usize, 2] {
        assert_eq!(whole[&layer].dims(), &[1, 6, hidden_dim], "layer {layer}");
        assert_eq!(chunked[&layer].dims(), &[1, 6, hidden_dim], "layer {layer}");
        assert_tensors_close(
            &chunked[&layer],
            &whole[&layer],
            1e-3,
            "a chunked pass keeps the one-shot pass's last rows",
        );
    }
    assert!(!whole.contains_key(&1) && !chunked.contains_key(&1));
    let (_, none) = model
        .forward_prompt_in_chunks_keeping(&input, 0, &kv_store, "none", None, false, 4, None)
        .unwrap();
    assert!(none.is_empty(), "nothing kept unasked");
}

/// A split of a model with recurrent layers runs its prompt pass to the save
/// point, saves, then runs the rest (#10): two forwards. A block drafter asks
/// for more of the pass's last rows than follow the save point on most turns
/// (64 against 16-79), and the rows of the two forwards, joined
/// (`Capture::joined`), are the one-shot pass's — the six last rows of an
/// 11-position pass cut at 7, four of them after the cut. Kept only from the
/// second forward they were four; the worker skipped the save instead, and the
/// next turn read its whole prompt again (2026-12-20, the 27B field check).
#[test]
fn a_prompt_pass_cut_at_its_save_point_keeps_the_whole_passs_last_rows() {
    let hidden_dim = 128;
    let mut model = make_test_split_model(3, hidden_dim);
    let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
    let input = Tensor::randn(0f32, 1.0, (1, 11, hidden_dim), &Device::Cpu).unwrap();
    let layers: std::collections::HashSet<usize> = [0usize, 2].into_iter().collect();
    let capture = Capture {
        layers: &layers,
        last: 6,
    };
    let (_, whole) = model
        .forward_prompt_in_chunks_keeping(
            &input,
            0,
            &kv_store,
            "whole",
            None,
            false,
            0,
            Some(capture),
        )
        .unwrap();
    let cut = 7;
    let (_, earlier) = model
        .forward_prompt_in_chunks_keeping(
            &input.narrow(1, 0, cut).unwrap().contiguous().unwrap(),
            0,
            &kv_store,
            "cut",
            None,
            false,
            0,
            Some(capture),
        )
        .unwrap();
    let (_, later) = model
        .forward_prompt_in_chunks_keeping(
            &input
                .narrow(1, cut, 11 - cut)
                .unwrap()
                .contiguous()
                .unwrap(),
            cut,
            &kv_store,
            "cut",
            None,
            false,
            0,
            Some(capture),
        )
        .unwrap();
    assert_eq!(later[&0].dims(), &[1, 11 - cut, hidden_dim]);
    let joined = capture.joined(earlier, later, &Device::Cpu).unwrap();
    for layer in [0usize, 2] {
        assert_eq!(joined[&layer].dims(), &[1, 6, hidden_dim], "layer {layer}");
        assert_tensors_close(
            &joined[&layer],
            &whole[&layer],
            1e-3,
            "a pass cut at its save point keeps the one-shot pass's last rows",
        );
    }
    assert!(
        !joined.contains_key(&1),
        "a layer not asked for is not kept"
    );
}

/// A card/processor split's first prompt (the .298 and .299 gates' 14B): its
/// processor layers read a chunk of 32 or more ON THE CARD (#138 (1c)) and a
/// shorter one on the processor, so a prompt cut 512 + 8 kept a processor
/// layer's rows on the card from the first chunk and on the processor from the
/// second, and joining them failed the reply — "device mismatch in cat, lhs:
/// Cuda, rhs: Cpu". Every row a forward keeps is on the model's own device,
/// whichever device ran the layer. Needs a card; returns without one.
#[test]
fn a_splits_kept_rows_are_on_the_models_device_whichever_device_ran_the_chunk() {
    use crate::inference::layers::{
        let_processor_layers_read_prompts_on, PROMPT_ON_CARD_MIN_TOKENS,
    };
    let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
    let Ok(card) = Device::new_cuda(0) else {
        return;
    };
    let hidden_dim = 128;
    let tail = 8;
    assert!(tail < PROMPT_ON_CARD_MIN_TOKENS);
    let mut model = make_test_split_model_with_window(3, hidden_dim, 1024);
    // Every layer held by the processor, each given the card for prompts.
    model.layer_devices = vec![Device::Cpu; 3];
    let_processor_layers_read_prompts_on(&mut model.layers, &card, true, true);
    assert!(model.reads_prompts_on_card());
    let first = crate::inference::prefill_pacer::prompt_chunk_ceiling(1, model.prompt_reader(0));
    assert_eq!(first, crate::inference::prefill_pacer::CARD_CHUNK_TOKENS);
    let input = Tensor::randn(0f32, 1.0, (1, first + tail, hidden_dim), &Device::Cpu).unwrap();
    let layers: std::collections::HashSet<usize> = [1usize, 2].into_iter().collect();
    let capture = Capture {
        layers: &layers,
        last: 12,
    };
    let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
    let (out, kept) = model
        .forward_prompt_in_chunks_keeping(
            &input,
            0,
            &kv_store,
            "split",
            None,
            false,
            1,
            Some(capture),
        )
        .expect("a prompt cut 512 + 8 on a card/processor split");
    assert!(out.device().is_cpu());
    // The same pass with no card anywhere: the rows a reader is handed.
    let mut alone = make_test_split_model_with_window(3, hidden_dim, 1024);
    let (_, want) = alone
        .forward_prompt_in_chunks_keeping(
            &input,
            0,
            &kv_store,
            "alone",
            None,
            false,
            0,
            Some(capture),
        )
        .unwrap();
    // The first chunk's products ran on the card (int8 MMQ, f16), so the rows
    // are the processor's only to the card's precision (0.08 at most on
    // 2026-11-18); what a wrong join breaks is their ORDER — each kept row is
    // nearest the reference row at its own position.
    let distance = |a: &[f32], b: &[f32]| -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y) * (x - y))
            .sum::<f32>()
            .sqrt()
    };
    for layer in [1usize, 2] {
        let rows = &kept[&layer];
        assert!(
            rows.device().is_cpu(),
            "layer {layer}'s rows are off the model's device"
        );
        assert_eq!(rows.dims(), &[1, 12, hidden_dim], "layer {layer}");
        let got = rows.squeeze(0).unwrap().to_vec2::<f32>().unwrap();
        let reference = want[&layer].squeeze(0).unwrap().to_vec2::<f32>().unwrap();
        for (i, row) in got.iter().enumerate() {
            let own = distance(row, &reference[i]);
            let size = distance(&reference[i], &vec![0.0; hidden_dim]);
            assert!(
                own < 0.05 * size,
                "layer {layer} row {i}: {own} off a row of {size}"
            );
            for (j, other) in reference.iter().enumerate().filter(|&(j, _)| j != i) {
                assert!(
                    own < distance(row, other),
                    "layer {layer}: kept row {i} is nearer the reference's row {j}"
                );
            }
        }
    }
}

/// The reason the chunks exist: a request cancelled while its prompt pass is
/// running stops at the next chunk boundary instead of finishing the prompt.
/// Control: the same pass with the oracle saying "not cancelled" completes.
#[test]
fn a_cancelled_request_stops_at_the_next_chunk_boundary() {
    let hidden_dim = 128;
    let mut model = make_test_split_model(1, hidden_dim);
    let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
    let input = Tensor::randn(0f32, 1.0, (1, 12, hidden_dim), &Device::Cpu).unwrap();

    // ONE layer, deliberately: the per-layer probe fires only between layers,
    // so on this segment the chunk boundary is the only place a cancel can be
    // noticed — the case the chunking exists for. The request is cancelled
    // from the start; nothing looks before the first chunk, so exactly that
    // chunk's positions reach the cache and the rest never run.
    kv_store.set_cancel_oracle(Box::new(|req: &str| req == "cancelled"));
    let err = model
        .forward_prompt_in_chunks(&input, 0, &kv_store, "cancelled", None, false, 4)
        .unwrap_err();
    assert!(
        crate::inference::split::kv_cache::forward_was_cancelled(&err),
        "a cancelled request must end with the cancel marker, got {err}"
    );
    let occ = kv_store.occupancy();
    assert_eq!(
        occ.tokens, 4,
        "exactly the chunk that was running when the cancel landed is in the cache"
    );

    // Control: an uncancelled request runs every chunk.
    let out = model
        .forward_prompt_in_chunks(&input, 0, &kv_store, "kept", None, false, 4)
        .unwrap();
    assert_eq!(out.dims(), &[1, 12, hidden_dim]);
}

/// A step that fails part-way through its layers costs the step, not the
/// conversation: the caches go back cut to the length they had, and the same
/// step run again answers exactly as if it had never failed. A refused CUDA
/// graph capture re-runs its step on what this puts back
/// (`forward_decode_as_graph`). Before, the error dropped every layer's cache
/// and left the request's entry with no layers at all.
#[test]
fn a_step_that_fails_part_way_keeps_the_conversation() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    let hidden_dim = 128;
    // Three layers: the cancel probe runs BETWEEN layers, so the step fails
    // after layer 0 has appended its position and before the others have.
    let mut model = make_test_split_model(3, hidden_dim);
    let kv_store = KvCacheStore::new(std::time::Duration::from_secs(600));
    let prompt = Tensor::randn(0f32, 1.0, (1, 5, hidden_dim), &Device::Cpu).unwrap();
    let step = Tensor::randn(0f32, 1.0, (1, 1, hidden_dim), &Device::Cpu).unwrap();

    model.forward(&prompt, 0, &kv_store, "reference").unwrap();
    let expected = model.forward(&step, 5, &kv_store, "reference").unwrap();

    model.forward(&prompt, 0, &kv_store, "interrupted").unwrap();
    let cancelled = Arc::new(AtomicBool::new(true));
    let flag = cancelled.clone();
    kv_store.set_cancel_oracle(Box::new(move |req: &str| {
        req == "interrupted" && flag.load(Ordering::SeqCst)
    }));
    let err = model
        .forward(&step, 5, &kv_store, "interrupted")
        .unwrap_err();
    assert!(
        crate::inference::split::kv_cache::forward_was_cancelled(&err),
        "the step must fail with the cancel marker, got {err}"
    );
    assert_eq!(
        kv_store.request_positions(&model.kv_model_key, "interrupted"),
        5,
        "every layer's cache is back, at the prompt's length"
    );

    cancelled.store(false, Ordering::SeqCst);
    let again = model.forward(&step, 5, &kv_store, "interrupted").unwrap();
    // Layer 0 had appended position 5 before the failure; had it kept it, the
    // retry would attend over a duplicate position and answer differently.
    assert_tensors_close(
        &again,
        &expected,
        1e-6,
        "the retried step must answer as if it had never failed",
    );
}

/// A processor-held projection multiplies a prompt on the card the loader gave
/// it (#138 (1b)): each weight copied there for the call — a fused weight once
/// for all its slices — the activation once, the products brought back. The
/// processor stands in for the card here, so the copies run and the kernels do
/// not change: every product must come back bit for bit. `on_the_card` is
/// called directly as well as through `forward`, because `forward` falls back
/// to the processor on any error and would hide a copy that fails.
#[test]
fn a_prompts_processor_projections_read_on_the_card_give_the_processors_answer() {
    use crate::inference::layers::{
        let_processor_layers_read_prompts_on, PromptCardGiven, PROMPT_ON_CARD_MIN_TOKENS,
    };
    use candle_core::quantized::GgmlDType as G;
    let device = Device::Cpu;
    let flat = |t: &Tensor| -> Vec<f32> { t.flatten_all().unwrap().to_vec1().unwrap() };
    let q4k = |o: usize, i: usize| {
        let w = Tensor::randn(0f32, 0.05, (o, i), &device).unwrap();
        QMatMul::from_qtensor(QTensor::quantize(&w, G::Q4K).unwrap()).unwrap()
    };
    let given = |w: &QMatMul| {
        let mut w = w.clone();
        w.prompt_card = Some(device.clone());
        w
    };
    let (a, b) = (q4k(64, 256), q4k(32, 256));
    let dense = QMatMul::from_dense(Tensor::randn(0f32, 0.05, (48, 256), &device).unwrap());
    let fused = QMatMul::make_fused(
        QTensor::quantize(
            &Tensor::randn(0f32, 0.05, (96, 256), &device).unwrap(),
            G::Q4K,
        )
        .unwrap(),
    )
    .unwrap();
    let slices: Vec<QMatMul> = (0..3)
        .map(|i| QMatMul::from_fused_slice(fused.clone(), i * 32, 32))
        .collect();
    for tokens in [
        1,
        PROMPT_ON_CARD_MIN_TOKENS - 1,
        PROMPT_ON_CARD_MIN_TOKENS,
        100,
    ] {
        let x = Tensor::randn(0f32, 1.0, (1, tokens, 256), &device).unwrap();
        for w in [&a, &dense] {
            let here = flat(&w.forward(&x).unwrap());
            assert_eq!(
                flat(&given(w).forward(&x).unwrap()),
                here,
                "{tokens} tokens"
            );
            let copied = QMatMul::on_the_card(&device, &x, &[w]).unwrap();
            assert_eq!(flat(&copied[0]), here, "{tokens} tokens, the copy itself");
        }
        for group in [vec![&a, &b], slices.iter().collect::<Vec<_>>()] {
            let here: Vec<Vec<f32>> = QMatMul::forward_shared(&x, &group)
                .unwrap()
                .iter()
                .map(flat)
                .collect();
            let given_group: Vec<QMatMul> = group.iter().map(|w| given(w)).collect();
            let given_refs: Vec<&QMatMul> = given_group.iter().collect();
            let through: Vec<Vec<f32>> = QMatMul::forward_shared(&x, &given_refs)
                .unwrap()
                .iter()
                .map(flat)
                .collect();
            assert_eq!(through, here, "{tokens} tokens, shared");
            let copied: Vec<Vec<f32>> = QMatMul::on_the_card(&device, &x, &group)
                .unwrap()
                .iter()
                .map(flat)
                .collect();
            assert_eq!(copied, here, "{tokens} tokens, shared, the copy itself");
        }
    }

    // The loader's pass gives a processor layer's every projection the card;
    // the chunk ceiling then reads at least 512 a forward for the split.
    use crate::inference::layers::prompt_bytes_per_token;
    use crate::inference::prefill_pacer::{prompt_chunk_ceiling, PromptReader, CARD_CHUNK_TOKENS};
    let mut model = make_test_split_model(2, 256);
    model.layer_devices = vec![device.clone(); 2];
    assert!(!model.reads_prompts_on_card());
    assert_eq!(
        let_processor_layers_read_prompts_on(&mut model.layers, &device, false, true),
        PromptCardGiven::default(),
        "projections not asked for"
    );
    assert!(!model.reads_prompts_on_card());
    assert_eq!(model.prompt_reader(0), PromptReader::Processor);
    assert!(
        prompt_bytes_per_token(&mut model.layers).is_nothing(),
        "no layer copies"
    );
    assert_eq!(
        let_processor_layers_read_prompts_on(&mut model.layers, &device, true, true),
        PromptCardGiven {
            projection_layers: 2,
            expert_layers: 0
        }
    );
    for layer in model.layers.iter_mut() {
        assert!(layer
            .projections_mut()
            .iter()
            .all(|p| p.prompt_card.is_some()));
    }
    assert!(model.reads_prompts_on_card());
    // #138 (1e): the slope its chunks are sized by is each projection's input
    // and output rows at f32 — attention's four 256 + 256, the feed-forward's
    // three 256 + 1,024 — and with no card to read the room of, the floor.
    // #209 step 2: the copied feed-forward's blocks hold its wide rows for 512
    // tokens at most, so past that a token costs only its narrow ones — the
    // input, the blocks' outputs and their join, three rows of 256.
    let slope = prompt_bytes_per_token(&mut model.layers);
    assert_eq!(
        slope.within_a_block(),
        4 * (4 * (256 + 256) + 3 * (256 + 1024))
    );
    assert_eq!(slope.per_token, 4 * (4 * (256 + 256) + 3 * 256));
    assert_eq!(slope.block_tokens, 512);
    assert_eq!(
        model.prompt_reader(0),
        PromptReader::CardCopyingWeights { room_tokens: 0 }
    );
    assert_eq!(
        prompt_chunk_ceiling(128, model.prompt_reader(0)),
        CARD_CHUNK_TOKENS
    );
}

/// #138 (1e): a split's next prompt forward is predicted from the last one the
/// card's pool measured — its take again at the same shape, each token and
/// position of history it differs by priced, and the causal mask's growth,
/// the one term faster than the chunk, counted in full. The take is measured
/// without the cache the forward added (#292: a reserved request's first
/// chunk adds all of it), so what the caches keep is priced for every token
/// the forward reads, not for the difference.
#[test]
fn a_prompt_forward_is_predicted_from_the_last_one_measured() {
    use crate::inference::layers::PromptActivationBytes;
    use crate::inference::split::model::{MeasuredPrompt, PromptTokenBytes};
    let last = MeasuredPrompt {
        tokens: 512,
        index_pos: 0,
        took_bytes: 900 << 20,
        masked: true,
        picks_at_once: 0,
    };
    let per = PromptTokenBytes {
        activations: PromptActivationBytes {
            per_token: 300 << 10,
            ..Default::default()
        },
        kept: 80 << 10,
        history: 24 << 10,
        mask: true,
    };
    let mask = |t: u64, at: u64| 8 * t * (at + t);
    let kept = |t: u64| t * (80 << 10);
    assert_eq!(
        last.predicted_bytes(per, 512, 0),
        (900 << 20) + kept(512),
        "the same shape, and the cache it keeps"
    );
    // Twice the tokens from the start: 512 more activations, 512 more
    // positions of history, the larger mask and the cache of all 1024.
    assert_eq!(
        last.predicted_bytes(per, 1024, 0),
        (900 << 20) + 512 * (300 << 10) + kept(1024) + 512 * (24 << 10) + mask(1024, 0)
            - mask(512, 0)
    );
    // The next chunk of the same prompt, as long again: its history, its
    // mask and its own cache.
    assert_eq!(
        last.predicted_bytes(per, 512, 512),
        (900 << 20) + kept(512) + 512 * (24 << 10) + mask(512, 512) - mask(512, 0)
    );
    // Without a cache to keep, the same shape is the take alone — the prime's
    // figure, which is given the cache's real bytes instead.
    let uncached = PromptTokenBytes { kept: 0, ..per };
    assert_eq!(last.predicted_bytes(uncached, 512, 0), 900 << 20);
    // Fewer tokens predict less, and never below nothing.
    assert!(last.predicted_bytes(per, 256, 0) < last.predicted_bytes(per, 512, 0));
    let small = MeasuredPrompt {
        took_bytes: 1,
        ..last
    };
    assert_eq!(small.predicted_bytes(per, 32, 0), 0);
}

/// A reserved request's first chunk allocates its whole reservation (#292), so a
/// chunk sized by what each token keeps ran past the card: an 8K-token prompt
/// read after a measured 79-token one was cut 2,304 tokens beside 216 MB of the
/// 768 MB of cache it allocated, and spilled into the system's memory — 12.4 s
/// for a forward of ~0.9 (2026-12-19). Sized beside the cache a forward really
/// allocates (`SplitModel::prompt_reader_for`), the chunk is cut where both fit.
#[test]
fn a_reserved_prompts_first_chunk_is_sized_beside_its_whole_reservation() {
    use crate::inference::layers::PromptActivationBytes;
    use crate::inference::split::model::{tokens_that_fit, MeasuredPrompt, PromptTokenBytes};
    let last = MeasuredPrompt {
        tokens: 79,
        index_pos: 0,
        took_bytes: 219 << 20,
        masked: true,
        picks_at_once: 0,
    };
    let per = PromptTokenBytes {
        activations: PromptActivationBytes {
            per_token: 340 << 10,
            ..Default::default()
        },
        kept: 96 << 10,
        history: 0,
        mask: true,
    };
    let budget = 1_169u64 << 20;
    // What each token keeps, the way a chunk was sized before.
    let per_token = tokens_that_fit(last, per, 0, budget, 512..4_097, None);
    // The reservation the first chunk allocates whatever its width.
    let reservation = 7_959u64 * (96 << 10);
    let first_chunk = |_t: usize| reservation;
    let unkept = PromptTokenBytes { kept: 0, ..per };
    let sized = tokens_that_fit(last, unkept, 0, budget, 512..4_097, Some(&first_chunk));
    assert!(per_token > 2_000, "{per_token}");
    assert!((512..700).contains(&sized), "{sized}");
    let takes = |t: usize| last.predicted_bytes(unkept, t, 0) + reservation;
    assert!(takes(sized) <= budget, "the chunk and its cache fit");
    assert!(takes(per_token) > budget, "the per-token width did not");
    // A later chunk allocates nothing: its room is the activations' alone.
    let later = |_t: usize| 0u64;
    assert!(tokens_that_fit(last, unkept, 2_000, budget, 512..4_097, Some(&later)) > sized);
    // Not even the floor fits: 0, and the chunk is read at the floor's width.
    let huge = |_t: usize| budget;
    assert_eq!(
        tokens_that_fit(last, unkept, 0, budget, 512..4_097, Some(&huge)),
        0
    );
}

/// A card/processor split whose card guesses for itself, until a guesser
/// trained for the model sits beside it: the prompt pass keeps rows for one of
/// the two, and kept the card's (a Gemma 4 12B's DFlash drafter held 1,057 MB
/// of an 8 GB card and guessed nothing, 2026-12-24).
#[test]
fn a_trained_guesser_beside_a_card_and_processor_split_replaces_the_cards_own() {
    let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
    let Ok(card) = Device::new_cuda(0) else {
        eprintln!("SKIPPED: no card");
        return;
    };
    let mut model = super::a_cut_model_whose_card_guesses(&card);
    assert_eq!(model.card_guess_skips(), Some(vec![false, true, false]));
    model.mtp = Some(super::views::placeholder_guess_head(model.hidden_dim));
    assert!(model.has_a_trained_guesser());
    assert_eq!(model.card_guess_skips(), None);
}

/// A block drafter the card has no room for goes to the machine's memory only
/// where the card cannot guess for itself. Beside one that can it took the
/// card's place at three times the time a round: Qwen3-14B wrote 8.9 words a
/// second for 12.9 (2026-12-31).
#[test]
fn a_drafter_goes_to_system_memory_only_where_the_card_guesses_nothing() {
    let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
    let Ok(card) = Device::new_cuda(0) else {
        eprintln!("SKIPPED: no card");
        return;
    };
    let mut model = super::a_cut_model_whose_card_guesses(&card);
    model.host_kv_growth = crate::inference::split::kv_budget::KvGrowth::flat(1024);
    assert!(model.card_guess_skips().is_some());
    assert_eq!(model.drafter_may_sit_in_system_memory(), None);
    // The processor's layers last: a card's guess would be its first layers
    // and the head, which are kept 0-14% of the time, so it makes none.
    model.layer_devices = vec![card.clone(), card, Device::Cpu];
    assert_eq!(model.card_guess_skips(), None);
    assert!(model.drafter_may_sit_in_system_memory().is_some());
}

/// **`SplitModel::prompt_reader_for` itself, on a card** (7a2ded719): the
/// arithmetic above is pinned without one; this drives the method — the
/// request's reservation read off the store by its id, the positions a first
/// forward claims, their bytes in the card's home, and the card's free memory
/// read after a synchronize. A reservation larger than any card leaves the
/// reserved request's first chunk no room (0: read at the floor's width),
/// while another request on the same model keeps room, as `prompt_reader`
/// (which prices what each token keeps) gives both. Needs a card; returns
/// without one.
#[test]
fn a_reserved_requests_first_chunk_on_a_card_is_sized_beside_its_reservation() {
    use crate::inference::layers::{
        let_processor_layers_read_prompts_on, prompt_card_hold, PromptActivationBytes,
    };
    use crate::inference::prefill_pacer::PromptReader;
    use crate::inference::split::kv_budget::KvGrowth;
    use crate::inference::split::model::MeasuredPrompt;
    let _card_to_itself = crate::inference::cuda_graph::card_to_itself();
    let Ok(card) = Device::new_cuda(0) else {
        eprintln!("SKIPPED: no card");
        return;
    };
    let mut model = make_test_split_model_with_window(3, 128, 1024);
    // A card/processor split: the first layer and the caches on the card,
    // the rest on the processor, reading prompts on the card.
    model.device = card.clone();
    model.layer_devices = vec![card.clone(), Device::Cpu, Device::Cpu];
    let_processor_layers_read_prompts_on(&mut model.layers[1..], &card, true, true);
    // 64 KiB a position over a million positions: ~64 GiB, past any card.
    model.max_seq_len = 1 << 20;
    model.kv_growth = KvGrowth::flat(64 << 10);
    model.prompt_room.last = Some(MeasuredPrompt {
        tokens: 64,
        index_pos: 0,
        took_bytes: 64 << 10,
        masked: true,
        picks_at_once: 0,
    });
    let room = |reader: PromptReader| match reader {
        PromptReader::CardCopyingWeights { room_tokens } => room_tokens,
        other => panic!("a card/processor split copies its weights, not {other:?}"),
    };
    let store = KvCacheStore::new(std::time::Duration::from_secs(600));
    store.set_reserved_positions("reserved", 1 << 20);
    let per_token = room(model.prompt_reader(0));
    assert!(
        per_token > 0,
        "a measured forward on a card that says: room"
    );
    assert!(
        room(model.prompt_reader_for(0, &store, "unreserved")) > 0,
        "a request with no reservation keeps room for its first chunk"
    );
    // A chunk the card refused keeps the next ones narrow, and not for good (#822).
    prompt_card_hold::note_prompt_card_fallback();
    assert_eq!(room(model.prompt_reader(0)), 0, "it fell back just now");
    prompt_card_hold::end_the_hold();
    assert!(room(model.prompt_reader(0)) > 0, "the hold is over");
    assert_eq!(
        room(model.prompt_reader_for(0, &store, "reserved")),
        0,
        "the reserved request's first chunk is priced with its whole reservation"
    );
    // A forward that fell back stopped at what the card had: what it took says
    // nothing of what one needs, and the figure before it stays (#822).
    let took = |model: &SplitModel| model.prompt_room.last.map(|l| l.took_bytes);
    // What the loader reads off the layers it leaves beside the card: without
    // it no forward of the model is measured.
    model.prompt_room.activations = PromptActivationBytes {
        per_token: 1 << 10,
        per_block_token: 0,
        block_tokens: 0,
        most_picks_at_once: 0,
    };
    let began = model.begin_prompt_measure(&store, "unreserved", 0, 64, 0);
    assert!(began.is_some(), "a forward of 64 positions is measured");
    prompt_card_hold::note_prompt_card_fallback();
    model.end_prompt_measure(began, &store, "unreserved", 64, 0);
    prompt_card_hold::end_the_hold();
    assert_eq!(took(&model), Some(64 << 10), "a cut-short forward is kept");
    let began = model.begin_prompt_measure(&store, "unreserved", 0, 64, 0);
    model.end_prompt_measure(began, &store, "unreserved", 64, 0);
    assert_ne!(took(&model), Some(64 << 10), "a whole one replaces it");

    // A mixture's picks: the forward says how many tokens' its layers may hold
    // before they run, and takes the word back however it ends (#829). What it
    // records is what they held: a piece the wide kernel refused ran in smaller
    // ones, and more taken off the next forward's price left it short.
    model.prompt_room.activations = PromptActivationBytes {
        per_token: 1 << 10,
        per_block_token: 1 << 10,
        block_tokens: 16,
        most_picks_at_once: 2_048,
    };
    use crate::inference::layers::{note_picks_held, picks_allowed_at_once};
    let began = model.begin_prompt_measure(&store, "unreserved", 0, 64, 0);
    assert_eq!(
        picks_allowed_at_once(),
        64,
        "the card has room for them all"
    );
    note_picks_held(32);
    note_picks_held(20);
    model.end_prompt_measure(began, &store, "unreserved", 64, 0);
    assert_eq!(picks_allowed_at_once(), 0);
    assert_eq!(model.prompt_room.last.map(|l| l.picks_at_once), Some(32));
    drop(model.begin_prompt_measure(&store, "unreserved", 0, 64, 0));
    assert_eq!(
        picks_allowed_at_once(),
        0,
        "a forward that failed on the way"
    );
}

/// **A model placed by use sizes its first prompt forward too** (#829): all it
/// copies is a stack of experts whose size is known, so the forward is
/// predicted from the stack alone. Read at the floor of 512 tokens, a worker's
/// first question copied every expert once more than it had to, ~1.4 s of a
/// 30B's 6.3. A split that copies weights through the ring, or turns them to
/// halves, still measures one first; a measured forward always wins.
#[test]
fn a_first_prompt_forward_is_sized_by_its_expert_stack_alone() {
    use crate::inference::layers::PromptActivationBytes;
    use crate::inference::split::model::{
        tokens_that_fit, MeasuredPrompt, PromptRoom, PromptTokenBytes,
    };
    let stack = 208u64 << 20;
    let room = PromptRoom {
        stack_bytes: stack,
        stack_alone: true,
        ..Default::default()
    };
    let known = room.known().expect("a stack alone is known");
    assert_eq!((known.tokens, known.took_bytes), (0, stack));
    let per = PromptTokenBytes {
        activations: PromptActivationBytes {
            per_token: 48 << 10,
            per_block_token: 112 << 10,
            block_tokens: 1024,
            most_picks_at_once: 2048,
        },
        kept: 0,
        history: 0,
        mask: false,
    };
    assert_eq!(
        known.predicted_bytes(per, 2048, 0),
        stack + 2048 * (48 << 10) + 1024 * (112 << 10)
    );
    // 416 MiB hold exactly those 2,048 tokens; the floor alone was read before.
    let fit = |budget: u64| tokens_that_fit(known, per, 0, budget, 512..4097, None);
    assert_eq!(fit(416 << 20), 2048);
    assert_eq!(fit(200 << 20), 0, "not even the stack fits");
    let copies_more = PromptRoom {
        stack_alone: false,
        ..room
    };
    assert!(copies_more.known().is_none());
    let measured = MeasuredPrompt {
        tokens: 512,
        index_pos: 0,
        took_bytes: 269 << 20,
        masked: false,
        picks_at_once: 0,
    };
    let after = PromptRoom {
        last: Some(measured),
        ..room
    };
    assert_eq!(after.known().map(|k| k.took_bytes), Some(269 << 20));
}

/// **A forward is predicted from what the last one HELD** (#829's review): a
/// mixture's picks go in even pieces, so 1,025 tokens held 513 tokens' of them
/// and not a block's 1,024 — a next forward of 2,048 holds 511 more, 58 MB on
/// Qwen3-30B-A3B. And a mask is taken off only a take that held one: a picture's
/// request makes none for the chunks beside the picture.
#[test]
fn a_prompt_forward_is_predicted_from_what_the_last_one_held() {
    use crate::inference::layers::{even_piece, PromptActivationBytes};
    use crate::inference::split::model::{
        a_forward_makes_a_mask, MeasuredPrompt, PromptTokenBytes,
    };
    assert_eq!(
        [0, 1, 1_024, 1_025, 2_048, 2_050].map(|t| even_piece(t, 1_024)),
        [0, 1, 1_024, 513, 1_024, 684]
    );
    let (own, picks) = (48u64 << 10, 114u64 << 10);
    let per = |most_picks_at_once: usize| PromptTokenBytes {
        activations: PromptActivationBytes {
            per_token: own,
            per_block_token: picks,
            block_tokens: 1_024,
            most_picks_at_once,
        },
        kept: 0,
        history: 0,
        mask: false,
    };
    let last = |tokens: usize| MeasuredPrompt {
        tokens,
        index_pos: 0,
        took_bytes: 400 << 20,
        masked: false,
        picks_at_once: 0,
    };
    let narrow = (400 << 20) + 1_023 * own;
    assert_eq!(
        last(1_025).predicted_bytes(per(2_048), 2_048, 0),
        narrow + 511 * picks
    );
    // A dense feed-forward's blocks are whole ones and a rest: a block was held.
    assert_eq!(last(1_025).predicted_bytes(per(0), 2_048, 0), narrow);
    // Within a block both are the tokens' own.
    assert_eq!(
        last(512).predicted_bytes(per(2_048), 1_024, 0),
        (400 << 20) + 512 * (own + picks)
    );

    let picture = 100..700;
    let masked = |at: usize, tokens: usize| {
        a_forward_makes_a_mask(false, std::slice::from_ref(&picture), at, tokens)
    };
    assert!(masked(0, 1_024) && masked(699, 10));
    assert!(!masked(700, 2_048), "the text after the picture");
    assert!(!masked(0, 100), "the text before it");
    assert!(a_forward_makes_a_mask(true, &[], 0, 512));
}

/// **A forward holds as many tokens' picks at once as the card has room for**
/// (#829): every piece launches the experts' kernels again, and a block of 1,024
/// tokens read 1,800 of a 30B's 7% slower with a gigabyte free. Never more than
/// the kernel takes: a forward priced for picks it did not hold leaves the next
/// one's price short by them.
#[test]
fn a_prompt_forward_holds_the_picks_its_room_takes() {
    use crate::inference::layers::PromptActivationBytes;
    use crate::inference::split::model::{picks_that_fit, MeasuredPrompt, PromptTokenBytes};
    let (own, picks, stack) = (48u64 << 10, 112u64 << 10, 208u64 << 20);
    let per = PromptTokenBytes {
        activations: PromptActivationBytes {
            per_token: own,
            per_block_token: picks,
            block_tokens: 1_024,
            most_picks_at_once: 2_048,
        },
        kept: 0,
        history: 0,
        mask: false,
    };
    let last = MeasuredPrompt {
        tokens: 0,
        index_pos: 0,
        took_bytes: stack,
        masked: false,
        picks_at_once: 0,
    };
    let takes = |tokens: u64, held: u64| stack + tokens * own + held * picks;
    let held = |tokens: usize, budget: u64| picks_that_fit(last, per, tokens, 0, budget);
    assert_eq!(held(1_800, takes(1_800, 1_800)), 1_800, "all of them");
    assert_eq!(
        held(1_800, takes(1_800, 1_800) - 1),
        1_024,
        "no room for them"
    );
    assert_eq!(held(4_096, u64::MAX), 2_048, "the kernel takes no more");
    assert_eq!(held(4_096, takes(4_096, 2_048) - 1), 1_366, "three pieces");
    assert_eq!(
        held(4_096, takes(4_096, 1_366) - 1),
        1_024,
        "four, as sized"
    );
    let older_kernel = PromptTokenBytes {
        activations: PromptActivationBytes {
            most_picks_at_once: 512,
            ..per.activations
        },
        ..per
    };
    assert_eq!(
        picks_that_fit(last, older_kernel, 1_800, 0, u64::MAX),
        1_024
    );

    // What a forward held is taken off the next one's price, and no more.
    let whole = MeasuredPrompt {
        tokens: 1_800,
        took_bytes: takes(1_800, 1_800),
        picks_at_once: 1_800,
        ..last
    };
    assert_eq!(whole.predicted_bytes(per, 4_096, 0), takes(4_096, 1_024));
    let wide = PromptTokenBytes {
        activations: per.activations.holding(2_048),
        ..per
    };
    assert_eq!(whole.predicted_bytes(wide, 4_096, 0), takes(4_096, 2_048));
}

/// #209 step 2: a copied feed-forward's blocks share one copy of its weights,
/// so they are cut small and hold its wide rows for at most a block's tokens.
/// A chunk is priced the same way: past the block a token costs only its
/// narrow rows, and a measured forward shorter than the block is charged the
/// rest of the block at the full figure.
#[test]
fn a_copied_feed_forwards_wide_rows_are_priced_only_up_to_its_block() {
    use crate::inference::layers::PromptActivationBytes;
    use crate::inference::split::model::{MeasuredPrompt, PromptTokenBytes};
    let act = PromptActivationBytes {
        per_token: 200 << 10,
        per_block_token: 300 << 10,
        block_tokens: 512,
        most_picks_at_once: 0,
    };
    assert_eq!(act.within_a_block(), 500 << 10);
    assert_eq!(act.of(256), 256 * (500 << 10));
    assert_eq!(act.of(2048), 2048 * (200 << 10) + 512 * (300 << 10));
    let per = PromptTokenBytes {
        activations: act,
        kept: 0,
        history: 0,
        mask: true,
    };
    let mask = |t: u64, at: u64| 8 * t * (at + t);
    let last = MeasuredPrompt {
        tokens: 512,
        index_pos: 0,
        took_bytes: 266 << 20,
        masked: true,
        picks_at_once: 0,
    };
    assert_eq!(
        last.predicted_bytes(per, 2048, 0),
        (266 << 20) + 1536 * (200 << 10) + mask(2048, 0) - mask(512, 0),
        "past the block, the narrow rows alone"
    );
    let short = MeasuredPrompt {
        tokens: 256,
        ..last
    };
    assert_eq!(
        short.predicted_bytes(per, 2048, 0),
        (266 << 20) + 256 * (500 << 10) + 1536 * (200 << 10) + mask(2048, 0) - mask(256, 0),
        "the rest of the block at the full figure, then the narrow rows"
    );
    // Flash attention reads no causal mask, so none is made and none is charged
    // (#829): 4,096 tokens after 3,000 were charged 232 MB for one.
    let unmasked = PromptTokenBytes { mask: false, ..per };
    let text = MeasuredPrompt {
        masked: false,
        picks_at_once: 0,
        ..last
    };
    assert_eq!(
        text.predicted_bytes(unmasked, 2048, 3000),
        (266 << 20) + 1536 * (200 << 10),
        "no mask is made, none is charged"
    );
    // A picture's prompt makes one, and the text read before it had none to
    // take off.
    assert_eq!(
        text.predicted_bytes(per, 2048, 0),
        (266 << 20) + 1536 * (200 << 10) + mask(2048, 0)
    );
    // Without a block (the A/B, or no copied feed-forward) it is the line it was.
    let flat = PromptActivationBytes {
        per_token: 500 << 10,
        ..Default::default()
    };
    assert_eq!(flat.of(2048), 2048 * (500 << 10));
    assert!(PromptActivationBytes::default().is_nothing());
}

/// The card's copy ring is one buffer a forward makes and keeps, not part of
/// what a forward takes (#209): a measured forward that MADE it leaves it out
/// of its take — one in four 14B rig arms took 521 MB for 512 tokens, the
/// others ~266 — and a prediction adds it back only while it is absent, as
/// after an idle trim gave it back; never one never seen.
#[test]
fn the_copy_ring_is_priced_once_never_in_a_forwards_take() {
    use crate::inference::split::model::{forward_take, PromptRoom};
    let ring = 256u64 << 20;
    assert_eq!(
        forward_take(1100 << 20, 579 << 20, 0, 0, ring),
        265 << 20,
        "a forward that made the ring left it in its take"
    );
    assert_eq!(
        forward_take(1100 << 20, 835 << 20, 0, ring, ring),
        265 << 20,
        "a ring held before and after is in neither the peak's rise nor the take"
    );
    assert_eq!(
        forward_take(1100 << 20, 579 << 20, 40 << 20, 0, ring),
        225 << 20,
        "the cache it added comes off as before"
    );
    let room = PromptRoom {
        copy_ring: ring,
        ..Default::default()
    };
    assert_eq!(room.copy_ring_to_make(0), ring, "an idle trim gave it back");
    assert_eq!(room.copy_ring_to_make(ring), 0, "the card still holds it");
    assert_eq!(
        PromptRoom::default().copy_ring_to_make(0),
        0,
        "a ring never seen is never priced"
    );
}

/// A processor layer of a prompt chunk runs whole on the card it was given
/// (#138 (1c)): norms, biases and the RoPE rows the chunk reads copied over,
/// the cache kept where it lives. The processor stands in for the card, so
/// every product must come back bit for bit — over two chunks, the second
/// reading RoPE rows from position `chunk` off a warm cache, then a decoded
/// token. The layer is also run directly, output and kept cache both, because
/// the executor falls back to the processor on any error and would hide one;
/// `attend` takes its cache-home branch even here, where the "card" is the
/// processor.
///
/// Over the 8-bit cache too (#606): a processor standing in for the card reads
/// its rows, never the halves a card is sent, which cannot hold every value.
#[test]
fn a_prompt_chunk_read_whole_on_the_card_gives_the_processors_answer() {
    for eight_bit in [false, true] {
        let _kept = eight_bit.then(crate::inference::layers::cache_kept_8bit);
        a_prompt_chunk_read_whole_on_the_card_gives_the_processors_answer_with(eight_bit);
    }
}

fn a_prompt_chunk_read_whole_on_the_card_gives_the_processors_answer_with(eight_bit: bool) {
    use crate::inference::layers::{
        let_processor_layers_read_prompts_on, LayerOnTheCard, PROMPT_ON_CARD_MIN_TOKENS,
    };
    let device = Device::Cpu;
    let hidden = 128;
    let chunk = PROMPT_ON_CARD_MIN_TOKENS + 8;
    // Widened: a processor cache keeps f16 (#174).
    let flat = |t: &Tensor| -> Vec<f32> {
        t.flatten_all()
            .unwrap()
            .to_dtype(candle_core::DType::F32)
            .unwrap()
            .to_vec1()
            .unwrap()
    };
    let mut model = make_test_split_model(2, hidden);
    model.layer_devices = vec![device.clone(); 2];
    let store = KvCacheStore::new(std::time::Duration::from_secs(600));
    let first = Tensor::randn(0f32, 1.0, (1, chunk, hidden), &device).unwrap();
    let second = Tensor::randn(0f32, 1.0, (1, chunk, hidden), &device).unwrap();
    let token = Tensor::randn(0f32, 1.0, (1, 1, hidden), &device).unwrap();
    let run = |model: &mut SplitModel, request: &str| -> Vec<Vec<f32>> {
        vec![
            flat(&model.forward(&first, 0, &store, request).unwrap()),
            flat(&model.forward(&second, chunk, &store, request).unwrap()),
            flat(&model.forward(&token, 2 * chunk, &store, request).unwrap()),
        ]
    };
    let processor = run(&mut model, "processor");

    let dense = |model: &SplitModel| match &model.layers[0] {
        LayerVariant::Dense(lw) => lw.clone(),
        _ => unreachable!("the test model is dense"),
    };
    assert!(LayerOnTheCard::card_for(&dense(&model), chunk, false).is_none());
    let_processor_layers_read_prompts_on(&mut model.layers, &device, true, true);
    let lw = dense(&model);
    assert!(LayerOnTheCard::card_for(&lw, chunk, false).is_some());
    assert!(
        LayerOnTheCard::card_for(&lw, PROMPT_ON_CARD_MIN_TOKENS - 1, false).is_none(),
        "a chunk under the batch llama.cpp offloads at stays"
    );
    assert!(
        LayerOnTheCard::card_for(&lw, chunk, true).is_none(),
        "an adapter's weights stay where they were loaded"
    );
    assert_eq!(run(&mut model, "card"), processor, "8-bit {eight_bit}");

    let causal = |query: usize, keys: usize| -> Tensor {
        let offset = keys - query;
        let rows: Vec<f32> = (0..query)
            .flat_map(|i| {
                (0..keys).map(move |j| {
                    if j > offset + i {
                        f32::NEG_INFINITY
                    } else {
                        0.0
                    }
                })
            })
            .collect();
        Tensor::from_slice(&rows, (query, keys), &device).unwrap()
    };
    let kept = |c: &Option<LayerKv>| -> (Vec<f32>, Vec<f32>) {
        let c = c.as_ref().expect("the layer keeps a cache");
        (
            flat(&c.k().unwrap().unwrap()),
            flat(&c.v().unwrap().unwrap()),
        )
    };
    let (mut here, mut there) = (None, None);
    for (i, x) in [&first, &second].into_iter().enumerate() {
        let pos = i * chunk;
        let mask = causal(chunk, pos + chunk);
        let want = lw
            .forward_attn(x, Some(&mask), pos, &mut here, 128, 0, None)
            .unwrap();
        let on_card = LayerOnTheCard::of(&lw, &device, pos, chunk).unwrap();
        let got = on_card
            .forward_attn(x, Some(&mask), pos, &mut there, 128, 0)
            .unwrap();
        assert_eq!(
            flat(&got),
            flat(&want),
            "chunk {i}, the layer itself, 8-bit {eight_bit}"
        );
        assert_eq!(
            kept(&there),
            kept(&here),
            "chunk {i}, the cache it kept, 8-bit {eight_bit}"
        );
        let held = here.as_ref().unwrap().k().unwrap().unwrap().dtype();
        assert_eq!(held == candle_core::DType::U8, eight_bit, "{held:?}");
    }
}

/// A model of Qwen 3.5's two kinds of layer on the processor, one recurrent and
/// one of attention, over the dense test model's embedding and head.
fn a_qwen35_test_model(hidden: usize) -> SplitModel {
    use crate::inference::layers::{
        DeltaNetWeights, OutputGate, Qwen35AttnWeights, ValueHeadOrder,
    };
    let device = Device::Cpu;
    let mut model = make_test_split_model(2, hidden);
    let LayerVariant::Dense(dense) = model.layers[0].clone() else {
        unreachable!("the test model is dense")
    };
    let norm = || make_rms_norm_dim(hidden, &device).into();
    let (nk, nv, d) = (2, 4, 16);
    let channels = 2 * nk * d + nv * d;
    let per_head = || Tensor::randn(0f32, 0.3, (nv,), &device).unwrap();
    model.layers[0] = LayerVariant::Qwen35Ssm {
        weights: DeltaNetWeights {
            wqkv: make_qmatmul(hidden, channels, &device),
            wz: make_qmatmul(hidden, nv * d, &device),
            w_beta: make_qmatmul(hidden, nv, &device),
            w_alpha: make_qmatmul(hidden, nv, &device),
            dt_bias: per_head(),
            a: per_head().abs().unwrap().neg().unwrap(),
            conv1d: Tensor::randn(0f32, 0.3, (channels, 4), &device).unwrap(),
            ssm_norm: make_rms_norm_dim(d, &device),
            ssm_out: make_qmatmul(nv * d, hidden, &device),
            n_k_heads: nk,
            k_head_dim: d,
            n_v_heads: nv,
            v_head_dim: d,
            conv_kernel: 4,
            eps: 1e-6,
            out_heads: ValueHeadOrder::Tiled,
            out_gate: OutputGate::Silu,
        },
        words: None,
        ffn: dense.ffn.clone(),
        attention_norm: norm(),
        post_attention_norm: norm(),
    };
    let (heads, head_dim) = (dense.n_head, dense.head_dim);
    model.layers[1] = LayerVariant::Qwen35Attn {
        weights: Qwen35AttnWeights {
            wq_gate: make_qmatmul(hidden, 2 * heads * head_dim, &device),
            wk: make_qmatmul(hidden, heads * head_dim, &device),
            wv: make_qmatmul(hidden, heads * head_dim, &device),
            wo: make_qmatmul(heads * head_dim, hidden, &device),
            q_norm: make_rms_norm_dim(head_dim, &device),
            k_norm: make_rms_norm_dim(head_dim, &device),
            n_head: heads,
            n_kv_head: heads,
            head_dim,
            cos: dense.cos.clone(),
            sin: dense.sin.clone(),
            rope_dim: dense.rope_dim,
            index: None,
        },
        ffn: dense.ffn.clone(),
        attention_norm: norm(),
        post_attention_norm: norm(),
    };
    model
}

/// What a request's layers keep, all of it: each cache's rows and each
/// recurrent state with the one its last step read, and where they are.
fn what_a_request_keeps(store: &KvCacheStore, model: &SplitModel, request: &str) -> Vec<Vec<f32>> {
    let flat = |t: &Tensor| -> Vec<f32> {
        assert!(t.device().is_cpu(), "kept at home");
        let t = t.flatten_all().unwrap();
        let t = t.to_dtype(candle_core::DType::F32).unwrap();
        t.to_vec1().unwrap()
    };
    let entry = store.get_or_create(model.kv_model_key(), request, 2);
    let mut all = Vec::new();
    for c in entry.layers.iter().flatten() {
        all.push(flat(&c.k().unwrap().unwrap()));
        all.push(flat(&c.v().unwrap().unwrap()));
    }
    for s in entry.ssm_states.iter().flatten() {
        let mut s = s.clone();
        all.push(vec![s.positions() as f32]);
        all.push(flat(&s.current().recurrent_state));
        all.push(flat(&s.current().conv_state));
        // Taken back to where its last step began, and what stands there.
        let last = s.positions() - 1;
        if s.rewind_to(last).unwrap() {
            all.push(flat(&s.current().recurrent_state));
        }
    }
    all
}

/// Qwen 3.5's two kinds of processor-held layer read a prompt chunk whole on
/// the card, as a dense one does (#138 (1c)): the same answers and the same
/// kept cache and state to the bit with the processor standing in for the
/// card, over a chunk from the start, one that goes on and a word.
#[test]
fn a_recurrent_models_prompt_read_whole_on_the_card_gives_the_processors_answer() {
    use crate::inference::layers::{
        let_processor_layers_read_prompts_on, PROMPT_ON_CARD_MIN_TOKENS,
    };
    let (device, hidden, chunk) = (Device::Cpu, 128, PROMPT_ON_CARD_MIN_TOKENS + 8);
    let mut model = a_qwen35_test_model(hidden);
    model.layer_devices = vec![device.clone(); 2];
    let store = KvCacheStore::new(std::time::Duration::from_secs(600));
    let rows = |n: usize| Tensor::randn(0f32, 1.0, (1, n, hidden), &device).unwrap();
    let steps = [(rows(chunk), 0), (rows(chunk), chunk), (rows(1), 2 * chunk)];
    let run = |model: &mut SplitModel, request: &str| -> Vec<Vec<f32>> {
        let mut all = Vec::new();
        for (x, at) in &steps {
            let y = model.forward(x, *at, &store, request).unwrap();
            all.push(y.flatten_all().unwrap().to_vec1().unwrap());
            all.extend(what_a_request_keeps(&store, model, request));
        }
        all
    };
    let processor = run(&mut model, "processor");
    for layer in &model.layers {
        assert!(layer.card_for_a_prompt(chunk, false).is_none());
    }
    let given = let_processor_layers_read_prompts_on(&mut model.layers, &device, true, true);
    assert_eq!(given.projection_layers, 2);
    for layer in &model.layers {
        assert!(layer.card_for_a_prompt(chunk, false).is_some());
        assert!(layer.card_for_a_prompt(chunk, true).is_none(), "an adapter");
        let few = PROMPT_ON_CARD_MIN_TOKENS - 1;
        assert!(layer.card_for_a_prompt(few, false).is_none());
        assert!(layer.readied_on(&device, chunk).is_ok());
    }
    let ran = crate::inference::split::executor::layers_run_whole_on_the_card();
    assert_eq!(run(&mut model, "card"), processor);
    // Two layers, two chunks; other tests may add to the count.
    let now = crate::inference::split::executor::layers_run_whole_on_the_card();
    assert!(now >= ran + 4, "{ran} -> {now}");
}

/// A recurrent layer's state is LENT to a chunk run on the card: whatever
/// became of the chunk, the layer's own state stands as it did, and a step
/// from it on the processor answers as if none had been tried.
#[test]
fn a_chunk_the_card_refused_left_the_recurrent_state_alone() {
    let device = Device::Cpu;
    let model = a_qwen35_test_model(128);
    let LayerVariant::Qwen35Ssm { weights, .. } = &model.layers[0] else {
        unreachable!("the first layer is recurrent")
    };
    let rows = |n: usize| Tensor::randn(0f32, 1.0, (1, n, 128), &device).unwrap();
    let flat = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let (first, refused, second) = (rows(40), rows(40), rows(40));
    let mut own = None;
    weights.forward_deltanet(&first, None, &mut own, 0).unwrap();
    let stood = flat(&own.as_ref().unwrap().current().recurrent_state);
    let mut plain = own.clone();

    let mut lent = Some(own.as_ref().unwrap().lent_to(&device).unwrap());
    weights
        .forward_deltanet(&refused, None, &mut lent, 40)
        .unwrap();
    drop(lent);
    let own_now = own.as_ref().unwrap();
    assert_eq!(flat(&own_now.current().recurrent_state), stood);
    assert_eq!(own_now.positions(), 40);

    // The next chunk lent and brought home, beside one that never left.
    let mut lent = Some(own_now.lent_to(&device).unwrap());
    let there = weights
        .forward_deltanet(&second, None, &mut lent, 40)
        .unwrap();
    SsmState::bring_home(&mut own, lent.unwrap(), 40, &device).unwrap();
    let here = weights
        .forward_deltanet(&second, None, &mut plain, 40)
        .unwrap();
    assert_eq!(flat(&there), flat(&here));
    let (mut own, mut plain) = (own.unwrap(), plain.unwrap());
    let state = |s: &SsmState| flat(&s.current().recurrent_state);
    assert_eq!(state(&own), state(&plain));
    // And both are taken back to where that chunk began.
    own.rewind_to(40).unwrap();
    plain.rewind_to(40).unwrap();
    assert_eq!((state(&own), state(&plain)), (stood.clone(), stood));
}

/// The same on a real card: a model whose layers the processor holds answers a
/// prompt chunk within a card's rounding of the processor's own, its caches
/// and states kept at home.
#[cfg(feature = "candle-cuda")]
#[test]
fn a_recurrent_models_prompt_goes_to_the_card_whole_and_comes_home() {
    use crate::inference::layers::let_processor_layers_read_prompts_on;
    let _card = crate::inference::cuda_graph::card_to_itself();
    let Ok(card) = Device::new_cuda(0) else {
        return;
    };
    let (device, hidden) = (Device::Cpu, 128);
    let mut model = a_qwen35_test_model(hidden);
    model.layer_devices = vec![device.clone(); 2];
    let store = KvCacheStore::new(std::time::Duration::from_secs(600));
    let rows = |n: usize| Tensor::randn(0f32, 1.0, (1, n, hidden), &device).unwrap();
    let steps = [(rows(40), 0), (rows(45), 40), (rows(1), 85)];
    let run = |model: &mut SplitModel, request: &str| -> Vec<Vec<f32>> {
        let mut all = Vec::new();
        for (x, at) in &steps {
            let y = model.forward(x, *at, &store, request).unwrap();
            let y = y.to_device(&device).unwrap();
            all.push(y.flatten_all().unwrap().to_vec1().unwrap());
            all.extend(what_a_request_keeps(&store, model, request));
        }
        all
    };
    let processor = run(&mut model, "processor");
    let_processor_layers_read_prompts_on(&mut model.layers, &card, true, true);
    let ran = crate::inference::split::executor::layers_run_whole_on_the_card();
    let on_card = run(&mut model, "card");
    let now = crate::inference::split::executor::layers_run_whole_on_the_card();
    assert_eq!(now, ran + 4, "two layers of two chunks, none refused");
    assert_eq!(on_card.len(), processor.len());
    for (i, (a, b)) in on_card.iter().zip(&processor).enumerate() {
        assert_eq!(a.len(), b.len(), "{i}");
        let size = b.iter().fold(1e-6f32, |m, x| m.max(x.abs()));
        let apart = a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
        assert!(apart <= 2e-3 * size, "{i}: {apart} of {size}");
    }
}

/// A range ending the model serves from the output head its model process
/// already holds — the very weight, never a second copy — and only where the
/// lend IS the file's `output.weight` on the load's device (#458: a second
/// 994 MB copy of a 27B's head refused a near-full card and pinned the model
/// to the processor). Red with `SWARMLLM_SHARE_OUTPUT_HEAD=0`.
#[test]
fn a_range_ending_the_model_shares_the_output_head_its_process_holds() {
    use candle_core::quantized::{gguf_file, GgmlDType};
    let device = Device::Cpu;
    let quantized = |rows: usize| {
        let w = Tensor::randn(0f32, 0.02, (rows, 64), &device).unwrap();
        QTensor::quantize(&w, GgmlDType::Q8_0).unwrap()
    };
    let head_of_file = |rows: usize| {
        let mut buf = std::io::Cursor::new(Vec::new());
        gguf_file::write(&mut buf, &[], &[("output.weight", &quantized(rows))]).unwrap();
        buf.set_position(0);
        let ct = gguf_file::Content::read(&mut buf).unwrap();
        let info = &ct.tensor_infos["output.weight"];
        gguf_file::TensorInfo {
            ggml_dtype: info.ggml_dtype,
            shape: info.shape.clone(),
            offset: info.offset,
            stored: info.stored.clone(),
        }
    };
    let info = head_of_file(64);

    // Nothing lent: the file's head is read.
    assert!(lent_output_head(&info, &device).is_none());

    // A first segment holding the head for its guesses lends it ...
    let mut first = make_test_split_model(1, 64);
    let held = QMatMul::from_qtensor(quantized(64)).unwrap();
    first.drafter_head = Some(held.clone());
    {
        let _lent = OutputHeadLent::of([&first]).expect("a held head is lent");
        let shared =
            lent_output_head(&info, &device).expect("the range ending the model borrows it");
        assert!(std::sync::Arc::ptr_eq(
            shared.quantized_weight().unwrap(),
            held.quantized_weight().unwrap()
        ));
        // ... never as another tensor: a head of another shape is read.
        assert!(lent_output_head(&head_of_file(96), &device).is_none());
        // A processor-held head never moves a load: only a CARD lend hands the
        // load the lender's device (the card half is checked on a card —
        // `docs/invariants/memory.md` § "A model process holds one copy").
        assert!(crate::inference::split::device_of_the_lent_head().is_none());
    }
    // The lend ends with its guard.
    assert!(lent_output_head(&info, &device).is_none());
    // A range holding no head lends nothing.
    assert!(OutputHeadLent::of([&make_test_split_model(1, 64)]).is_none());
}
