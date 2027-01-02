use super::*;
use crate::config::Config;
use crate::daemon::state::split_rounds::{ReplyKind, YieldPrior};
use crate::identity::Identity;
use crate::inference::executor::ModelExecutor;
use crate::storage::db::Database;
use crate::types::*;
use std::sync::Arc;
use tokio::sync::Mutex;

fn make_shared_state() -> Arc<SharedState> {
    make_shared_state_with(|_| {})
}

/// Model id for peer-speed tests. The speed map is keyed by node; the model
/// only marks the (peer, model) pair warm, which these tests don't assert on.
/// Mark a (peer, model) pair as already having the model resident.
///
/// The first segment to a pair is COLD — it paid to load the model — and no
/// longer feeds the ranking figure, so tests about the EMA arithmetic have to
/// say the peer is warm. Done directly rather than with a warm-up sample, which
/// would perturb the very numbers these tests assert.
fn mark_model_warm(state: &std::sync::Arc<crate::daemon::SharedState>, node: &NodeId) {
    state.metrics.peer_model_warm_at.insert(
        (node.clone(), speed_test_model()),
        std::time::Instant::now(),
    );
}

fn speed_test_model() -> ModelId {
    ModelId("peer-speed-test-model".into())
}

/// `make_shared_state` with a hook to tweak the config before the state is
/// built. Needed for tensor parallelism, which is opt-in (`inference.
/// tensor_parallel`, default false) since R146.
fn make_shared_state_with(tweak: impl FnOnce(&mut Config)) -> Arc<SharedState> {
    make_shared_state_on(None, tweak)
}

/// `make_shared_state_with` on a node whose graphics card is `card`.
fn make_shared_state_on(
    card: Option<crate::inference::executor::GpuInfo>,
    tweak: impl FnOnce(&mut Config),
) -> Arc<SharedState> {
    let mut config = Config::default();
    tweak(&mut config);
    let identity = Identity::generate();
    let temp = tempfile::tempdir().unwrap();
    let db = Database::open(temp.path()).unwrap();
    let executor = Arc::new(Mutex::new(ModelExecutor::new()));
    let (state, _, _) = SharedState::new(config, identity, db, executor, card);
    state.shares_enough_to_use_the_swarm();
    state
}

fn make_manifest(model_id: &str, num_layers: u32, shards: Vec<ShardInfo>) -> ModelManifest {
    ModelManifest {
        id: ModelId(model_id.into()),
        name: "Test Model".into(),
        architecture: ModelArchitecture::Llama,
        num_layers,
        num_params_billions: 7.0,
        quantization: Quantization::Q4KM,
        total_size_bytes: 4_000_000_000,
        shard_count: shards.len() as u32,
        shards,
        tokenizer_hash: [0u8; 32],
        manifest_hash: [0u8; 32],
        publisher: NodeId([0u8; 32]),
        publish_date: chrono::Utc::now(),
        license: "MIT".into(),
        mmproj: None,
        context_length: None,
        header: None,
    }
}

#[test]
fn assemble_single_node_pipeline() {
    let state = make_shared_state();
    let local_id = state.identity.node_id().clone();

    let shards = vec![ShardInfo {
        index: 0,
        layer_range: (0, 32),
        size_bytes: 4_000_000_000,
        hash: [0u8; 32],
        tensors: vec![],
    }];
    let manifest = make_manifest("test-model", 32, shards);
    state.model_registry.register_manifest(manifest);

    // Register local node as shard holder
    let shard_id = ShardId {
        model_id: ModelId("test-model".into()),
        index: 0,
    };
    state
        .model_registry
        .record_shard_holder(shard_id, local_id.clone());

    let scheduler = PipelineScheduler::new(state);
    let assignment = scheduler
        .assemble_pipeline(&ModelId("test-model".into()), &local_id)
        .unwrap();

    assert_eq!(assignment.segments.len(), 1);
    assert_eq!(assignment.segments[0].layer_range, (0, 32));
    assert_eq!(assignment.segments[0].node_id, local_id);
}

/// A model refused for want of room names another upload of the SAME model that
/// would be given a route now (#791), and only one that would: not one nobody
/// holds all of, not another model, not the refused upload itself.
#[test]
fn a_refused_model_names_the_upload_of_it_that_has_a_route() {
    let state = make_shared_state();
    let local_id = state.identity.node_id().clone();
    let whole = |id: &str| {
        let shard = ShardInfo {
            index: 0,
            layer_range: (0, 32),
            size_bytes: 4_000_000_000,
            hash: [0u8; 32],
            tensors: vec![],
        };
        state
            .model_registry
            .register_manifest(make_manifest(id, 32, vec![shard]));
    };
    let held = |id: &str| {
        let shard = ShardId {
            model_id: ModelId(id.into()),
            index: 0,
        };
        state
            .model_registry
            .record_shard_holder(shard, local_id.clone());
    };
    let refused = ModelId("qwen3.6-35b-a3b-q4-k-m".into());
    for id in [
        refused.0.as_str(),
        "qwen-qwen3.6-35b-a3b-q4-k-m",
        "qwen3.6-35b-a3b-ud-q4-k-m",
        "qwen3.6-27b-q4-k-m",
    ] {
        whole(id);
    }
    held("qwen3.6-27b-q4-k-m");
    held(&refused.0);
    let asked = uuid::Uuid::new_v4();
    let named = || {
        PipelineScheduler::new(state.clone()).another_build_with_a_route(
            &refused,
            asked,
            crate::types::KeepAsked::Unasked,
        )
    };
    assert_eq!(named(), None, "its other uploads have no holder");
    held("qwen3.6-35b-a3b-ud-q4-k-m");
    assert_eq!(named(), Some(ModelId("qwen3.6-35b-a3b-ud-q4-k-m".into())));
    // The computer that turned this request down is not the room for it, and the
    // question leaves nothing behind.
    let refusal = crate::daemon::state::LocalMemoryRefusal {
        layers_refused: Some(32),
        layers_fitting: None,
    };
    state.local_memory_refusals.insert(asked, refusal);
    assert_eq!(named(), None, "its one holder refused this request");
    assert_eq!(state.local_memory_refusals.len(), 1);
}

/// The log a reader opens to ask "was that peer passed over for my request?"
/// must tie each priced candidate to the request, so it can be read beside the
/// `Pipeline segment` lines that name where the request went.
#[test]
fn every_candidate_a_request_prices_names_the_request_in_the_log() {
    #[derive(Clone, Default)]
    struct Captured(Arc<std::sync::Mutex<Vec<u8>>>);
    impl std::io::Write for Captured {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let state = make_shared_state();
    let local_id = state.identity.node_id().clone();
    let model = ModelId("test-model".into());
    state.model_registry.register_manifest(make_manifest(
        "test-model",
        32,
        vec![ShardInfo {
            index: 0,
            layer_range: (0, 32),
            size_bytes: 4_000_000_000,
            hash: [0u8; 32],
            tensors: vec![],
        }],
    ));
    state.model_registry.record_shard_holder(
        ShardId {
            model_id: model.clone(),
            index: 0,
        },
        local_id.clone(),
    );
    let scheduler = PipelineScheduler::new(state);
    let request_id = uuid::Uuid::new_v4();
    let log = Captured::default();
    let writer = log.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_max_level(tracing::Level::INFO)
        .with_writer(move || writer.clone())
        .finish();
    crate::test_log::capture(subscriber, || {
        scheduler
            .assemble_pipeline_for(
                &model,
                &local_id,
                request_id,
                Purpose::Route,
                None,
                crate::types::KeepAsked::Unasked,
            )
            .expect("a plan");
    });
    let text = String::from_utf8(log.0.lock().unwrap().clone()).unwrap();
    let candidates: Vec<&str> = text
        .lines()
        .filter(|l| l.contains("DIAG: pipeline candidate"))
        .collect();
    assert!(!candidates.is_empty(), "no candidate line logged:\n{text}");
    let named = format!("request_id={request_id}");
    for line in candidates {
        assert!(
            line.contains(&named),
            "a candidate line that does not name its request: {line}"
        );
    }
}

#[test]
fn assemble_multi_node_pipeline() {
    let state = make_shared_state();
    let local_id = state.identity.node_id().clone();
    let node_b = NodeId([2u8; 32]);
    let node_c = NodeId([3u8; 32]);

    let shards = vec![
        ShardInfo {
            index: 0,
            layer_range: (0, 16),
            size_bytes: 2_000_000_000,
            hash: [0u8; 32],
            tensors: vec![],
        },
        ShardInfo {
            index: 1,
            layer_range: (16, 32),
            size_bytes: 2_000_000_000,
            hash: [0u8; 32],
            tensors: vec![],
        },
    ];
    let manifest = make_manifest("test-model", 32, shards);
    state.model_registry.register_manifest(manifest);

    // Node B has shard 0, Node C has shard 1
    state.model_registry.record_shard_holder(
        ShardId {
            model_id: ModelId("test-model".into()),
            index: 0,
        },
        node_b.clone(),
    );
    state.model_registry.record_shard_holder(
        ShardId {
            model_id: ModelId("test-model".into()),
            index: 1,
        },
        node_c.clone(),
    );

    // Add peer info so latencies are known
    state.peer_registry.insert(
        node_b.clone(),
        PeerInfo {
            node_id: node_b.clone(),
            addresses: vec![],
            capability: None,
            last_seen: chrono::Utc::now(),
            latency_ms: Some(10),
            trust_score: 0.8,
            peer_id_bytes: None,
            ack_srtt_ms: None,
            active_request_count: 0,
            first_seen: 0,
            verified_transaction_count: 0,
            is_lan_peer: false,
            goodput_bytes_per_sec: None,
            goodput_samples: 0,
        },
    );
    state.connected_node_ids.insert(node_b.clone());
    state.peer_registry.insert(
        node_c.clone(),
        PeerInfo {
            node_id: node_c.clone(),
            addresses: vec![],
            capability: None,
            last_seen: chrono::Utc::now(),
            latency_ms: Some(15),
            trust_score: 0.9,
            peer_id_bytes: None,
            ack_srtt_ms: None,
            active_request_count: 0,
            first_seen: 0,
            verified_transaction_count: 0,
            is_lan_peer: false,
            goodput_bytes_per_sec: None,
            goodput_samples: 0,
        },
    );
    state.connected_node_ids.insert(node_c.clone());

    let scheduler = PipelineScheduler::new(state);
    let assignment = scheduler
        .assemble_pipeline(&ModelId("test-model".into()), &local_id)
        .unwrap();

    assert_eq!(assignment.segments.len(), 2);
    assert_eq!(assignment.segments[0].layer_range, (0, 16));
    assert_eq!(assignment.segments[1].layer_range, (16, 32));
}

/// The plan for a 32-layer model cut into `parts`, whose header names
/// `tensors` and `shared_kv_layers`, over peers that hold those `holders`
/// names and nothing here.
fn plan_over(
    parts: &[(u32, u32)],
    tensors: &[&str],
    shared_kv_layers: usize,
    holders: &[(NodeId, Vec<u32>)],
) -> Result<PipelineAssignment, SwarmError> {
    let state = make_shared_state();
    let local_id = state.identity.node_id().clone();
    let model = ModelId("planned".into());
    let shard = |index: u32, layer_range: (u32, u32)| ShardInfo {
        index,
        layer_range,
        size_bytes: 1_000_000_000,
        hash: [0u8; 32],
        tensors: vec![],
    };
    let shards = (0..).zip(parts).map(|(i, &part)| shard(i, part));
    state
        .model_registry
        .register_manifest(make_manifest("planned", 32, shards.collect()));
    let named = |name: &&str| {
        let at = crate::inference::split::TensorLocation {
            offset: 0,
            size: 64,
        };
        (name.to_string(), at)
    };
    state.gguf_meta.insert(
        model.clone(),
        crate::inference::split::GgufTensorMeta {
            tensors: tensors.iter().map(named).collect(),
            tensor_data_offset: 0,
            model_name: None,
            head_count: 8,
            head_count_kv: 1,
            block_count: 32,
            embedding_length: 1536,
            head_dim: 256,
            rope_dim: 256,
            rope_freq_base: 10_000.0,
            rms_norm_eps: 1e-6,
            expert_count: 0,
            expert_used_count: 0,
            architecture: "gemma4".into(),
            context_length: 8192,
            pooling_type: 0,
            kv_layout: None,
            unbuilt_part: None,
            turned: false,
            shared_kv_layers,
        },
    );
    for (node, held) in holders {
        for &index in held {
            state.model_registry.record_shard_holder(
                ShardId {
                    model_id: model.clone(),
                    index,
                },
                node.clone(),
            );
        }
        state.peer_registry.insert(
            node.clone(),
            PeerInfo {
                node_id: node.clone(),
                addresses: vec![],
                capability: None,
                last_seen: chrono::Utc::now(),
                latency_ms: Some(10),
                trust_score: 0.8,
                peer_id_bytes: None,
                ack_srtt_ms: None,
                active_request_count: 0,
                first_seen: 0,
                verified_transaction_count: 0,
                is_lan_peer: false,
                goodput_bytes_per_sec: None,
                goodput_samples: 0,
            },
        );
        state.connected_node_ids.insert(node.clone());
    }
    PipelineScheduler::new(state).assemble_pipeline(&model, &local_id)
}

/// **A model whose layers share caches and read per-layer inputs is never
/// split** (Gemma 4 E2B/E4B, `GgufTensorMeta::runs_only_whole`, #115 (3c)).
/// Two peers each hold half of it: an ordinary model of the same shape is
/// planned across them (the control), this one is refused — and once a third
/// peer holds all of it, that peer is given the whole model, alone.
#[test]
fn a_model_that_runs_only_whole_is_never_split_across_computers() {
    let plan = |shared_kv_layers: usize, whole_holder: bool| {
        let mut holders = vec![(NodeId([2u8; 32]), vec![0]), (NodeId([3u8; 32]), vec![1])];
        if whole_holder {
            holders.push((NodeId([4u8; 32]), vec![0, 1]));
        }
        plan_over(&[(0, 16), (16, 32)], &[], shared_kv_layers, &holders)
    };

    let ordinary = plan(0, false).expect("the control splits across the two halves");
    assert_eq!(ordinary.segments.len(), 2);

    let err = plan(8, false).expect_err("a model that runs only whole was split");
    assert!(
        matches!(err, SwarmError::InsufficientCapacity(_)),
        "refused as {err:?}"
    );

    let whole = plan(8, true).expect("the whole holder serves it");
    assert_eq!(whole.segments.len(), 1, "{:?}", whole.segments);
    assert_eq!(whole.segments[0].node_id, NodeId([4u8; 32]));
    assert_eq!(whole.segments[0].layer_range, (0, 32));
    assert!(whole.tp_groups.is_empty());
}

/// **A model whose layer 1 reads the prompt's words is never cut in front of
/// it** (Qwen4, `GgufTensorMeta::first_cut`, #788). One peer holds layer 0 and
/// another the rest: an ordinary model is planned across them (the control),
/// this one is refused. Once the first peer holds layer 1 too, it splits
/// behind it.
#[test]
fn a_model_is_not_cut_in_front_of_the_layer_that_reads_the_words() {
    let words = ["per_layer_token_embd.weight", "blk.1.ple_key.weight"];
    let plan = |tensors: &[&str], first_holds: Vec<u32>| {
        let holders = [
            (NodeId([2u8; 32]), first_holds),
            (NodeId([3u8; 32]), vec![1, 2]),
        ];
        plan_over(&[(0, 1), (1, 2), (2, 32)], tensors, 0, &holders).map(|plan| {
            let ranges = plan.segments.iter().map(|s| s.layer_range);
            ranges.collect::<Vec<_>>()
        })
    };
    assert_eq!(
        plan(&[], vec![0]).unwrap(),
        [(0, 1), (1, 32)],
        "the control"
    );
    let err = plan(&words, vec![0]).expect_err("cut in front of the layer that reads the words");
    assert!(
        matches!(err, SwarmError::InsufficientCapacity(_)),
        "refused as {err:?}"
    );
    assert_eq!(plan(&words, vec![0, 1]).unwrap(), [(0, 2), (2, 32)]);
}

/// **A card's room is charged only the weights the card holds** (#296).
/// Gemma 4 E2B's shape (its file's MB figures, as MiB): 3,447 over 35 layers, 1,927 of it the
/// per-layer table its loader keeps in the machine's memory. A card peer with
/// 3,000 MiB free holds all 35 layers; a processor peer with the same room
/// does not (it holds the table too), nor does the card once the header names
/// no such table (the control) — and a plan handed to the card books it the
/// card's share, not the file.
#[test]
fn a_cards_room_is_charged_only_the_weights_the_card_holds() {
    const MIB: u64 = 1024 * 1024;
    let run = |table_mib: u64| {
        let state = make_shared_state();
        let local_id = state.identity.node_id().clone();
        let model = ModelId("e2b".into());
        let mut manifest = make_manifest(
            "e2b",
            35,
            vec![ShardInfo {
                index: 0,
                layer_range: (0, 35),
                size_bytes: 3_447 * MIB,
                hash: [0u8; 32],
                tensors: vec![],
            }],
        );
        manifest.total_size_bytes = 3_447 * MIB;
        state.model_registry.register_manifest(manifest);
        let mut tensors = std::collections::HashMap::new();
        if table_mib > 0 {
            tensors.insert(
                "per_layer_token_embd.weight".to_string(),
                crate::inference::split::TensorLocation {
                    offset: 0,
                    size: table_mib * MIB,
                },
            );
        }
        state.gguf_meta.insert(
            model.clone(),
            crate::inference::split::GgufTensorMeta {
                tensors,
                tensor_data_offset: 0,
                model_name: None,
                head_count: 8,
                head_count_kv: 1,
                block_count: 35,
                embedding_length: 1536,
                head_dim: 256,
                rope_dim: 256,
                rope_freq_base: 10_000.0,
                rms_norm_eps: 1e-6,
                expert_count: 0,
                expert_used_count: 0,
                architecture: "gemma4".into(),
                context_length: 8192,
                pooling_type: 0,
                kv_layout: None,
                unbuilt_part: None,
                turned: false,
                shared_kv_layers: 20,
            },
        );
        let card = NodeId([2u8; 32]);
        let processor = NodeId([3u8; 32]);
        for node in [&card, &processor] {
            state.model_registry.record_shard_holder(
                ShardId {
                    model_id: model.clone(),
                    index: 0,
                },
                node.clone(),
            );
            let mut cap = if *node == card {
                capability_with_gpu(Some(3_000))
            } else {
                let mut cap = capability_with_gpu(None);
                cap.ram_available_mb = 3_000;
                cap
            };
            cap.node_id = node.clone();
            state.peer_registry.insert(
                node.clone(),
                PeerInfo {
                    node_id: node.clone(),
                    addresses: vec![],
                    capability: Some(cap),
                    last_seen: chrono::Utc::now(),
                    latency_ms: Some(10),
                    trust_score: 0.8,
                    peer_id_bytes: None,
                    ack_srtt_ms: None,
                    active_request_count: 0,
                    first_seen: 0,
                    verified_transaction_count: 0,
                    is_lan_peer: false,
                    goodput_bytes_per_sec: None,
                    goodput_samples: 0,
                },
            );
            state.connected_node_ids.insert(node.clone());
        }
        let manifest = state.model_registry.get_manifest(&model).unwrap();
        let scheduler = PipelineScheduler::new(state.clone());
        let cands = scheduler.gather_candidates(
            &manifest,
            &local_id,
            uuid::Uuid::new_v4(),
            None.into(),
            super::Purpose::Route,
            &|| false,
            crate::types::KeepAsked::Unasked,
        );
        let bound = |n: &NodeId| {
            cands
                .iter()
                .find(|c| &c.node_id == n)
                .unwrap()
                .max_hostable_layers
        };
        let (on_card, on_processor) = (bound(&card), bound(&processor));
        // The card's booking for a plan handed to it whole.
        let booked = scheduler
            .assemble_pipeline(&model, &local_id)
            .ok()
            .filter(|a| a.segments.len() == 1 && a.segments[0].node_id == card)
            .map(|a| {
                scheduler.record_peer_commitments(&a, &local_id, None);
                state.committed_peer_vram_mb(&card, uuid::Uuid::new_v4())
            });
        (on_card, on_processor, booked)
    };

    let (on_card, on_processor, booked) = run(1_927);
    assert_eq!(on_card, Some(35), "a 4 GB card holds the E2B whole");
    assert!(
        on_processor.is_some_and(|l| l < 35),
        "the processor holds the table too: {on_processor:?}"
    );
    assert_eq!(booked, Some((3_447 - 1_927) * MIB / 35 * 35 / MIB));

    let (control, _, _) = run(0);
    assert!(
        control.is_some_and(|l| l < 35),
        "the control: a file the card holds whole does not fit: {control:?}"
    );
}

/// **A card node stating the processor's room beside its card is offered its
/// card's layers PLUS the layers that room buys, the latter at its processor's
/// speed** (2026-10-25). A 12 GB card nearly full, with 24 GB of system memory
/// free beside it, offered room for 2 of a 70B's 80 layers, and no route
/// fitted. The control: the same node not stating it — an older build — is
/// held to its card, priced at its card, as before.
#[test]
fn a_card_node_offers_its_processors_room_beside_the_card() {
    const MIB: u64 = 1024 * 1024;
    let peer = NodeId([2u8; 32]);
    let run = |states: bool| {
        let state = make_shared_state();
        let local_id = state.identity.node_id().clone();
        let model = ModelId("seventy".into());
        let mut manifest = make_manifest(
            "seventy",
            80,
            vec![ShardInfo {
                index: 0,
                layer_range: (0, 80),
                size_bytes: 40_000 * MIB,
                hash: [0u8; 32],
                tensors: vec![],
            }],
        );
        manifest.total_size_bytes = 40_000 * MIB;
        state.model_registry.register_manifest(manifest);
        state.model_registry.record_shard_holder(
            ShardId {
                model_id: model.clone(),
                index: 0,
            },
            peer.clone(),
        );
        let mut cap = capability_with_gpu(Some(1_300));
        cap.node_id = peer.clone();
        cap.est_tokens_per_sec_7b = 45.0;
        if states {
            cap.machine_room_beside_card_mb = Some(24_000);
            cap.processor_tokens_per_sec_7b = Some(6.0);
        }
        state.peer_registry.insert(
            peer.clone(),
            PeerInfo {
                node_id: peer.clone(),
                addresses: vec![],
                capability: Some(cap),
                last_seen: chrono::Utc::now(),
                latency_ms: Some(10),
                trust_score: 0.8,
                peer_id_bytes: None,
                ack_srtt_ms: None,
                active_request_count: 0,
                first_seen: 0,
                verified_transaction_count: 0,
                is_lan_peer: false,
                goodput_bytes_per_sec: None,
                goodput_samples: 0,
            },
        );
        state.connected_node_ids.insert(peer.clone());
        let manifest = state.model_registry.get_manifest(&model).unwrap();
        PipelineScheduler::new(state.clone())
            .gather_candidates(
                &manifest,
                &local_id,
                uuid::Uuid::new_v4(),
                None.into(),
                super::Purpose::Route,
                &|| false,
                crate::types::KeepAsked::Unasked,
            )
            .into_iter()
            .find(|c| c.node_id == peer)
            .unwrap()
    };

    let older = run(false);
    let card = older.max_hostable_layers.expect("fixture: a card bound");
    assert!(card <= 2, "fixture: a nearly full card, room for {card}");
    assert_eq!(older.card_layers, None);
    assert_eq!(older.processor_tokens_per_sec, 0.0);

    let stating = run(true);
    let beside = |margin: f64| (24_000.0 / margin / 500.0) as u32;
    assert_eq!(
        stating.card_layers,
        Some(card),
        "priced at its card for the card's layers"
    );
    assert_eq!(stating.processor_tokens_per_sec, 6.0);
    assert_eq!(
        stating.max_hostable_layers,
        Some(card + beside(super::DELEGATE_VRAM_MARGIN))
    );
    assert_eq!(
        stating.max_hostable_layers_at_face_value,
        Some(older.max_hostable_layers_at_face_value.unwrap() + beside(1.0))
    );
    // And the layers past the card cost the processor's time.
    let past_the_card = stating.prior_ms_per_layer_over((0, card + 10), 0);
    assert!(
        past_the_card > 4.0 * stating.prior_ms_per_layer(),
        "{past_the_card} against the card's {}",
        stating.prior_ms_per_layer()
    );
}

/// **A head that declined to lead a model is not priced as leading it until
/// the wait ends** (`declined_leads`, 2026-10-29). The Australian RTX 3060 held
/// a 70B whole and advertised `DELEGATED_SPLIT`; the planner priced a chain as
/// led by it on every request, the head declined every time, and this node
/// drove a chain chosen only for being led. The hand-off asks the same
/// question (`a_head_that_declined_to_lead_is_not_handed_the_model_again`).
#[test]
fn a_head_that_declined_to_lead_is_not_priced_as_leading_the_model() {
    use crate::types::features::DELEGATED_SPLIT;
    let state = make_shared_state();
    let local_id = state.identity.node_id().clone();
    let head = NodeId([0xaa; 32]);
    let model = ModelId("seventy".into());
    let manifest = make_manifest(
        "seventy",
        80,
        vec![ShardInfo {
            index: 0,
            layer_range: (0, 80),
            size_bytes: 1 << 30,
            hash: [0u8; 32],
            tensors: vec![],
        }],
    );
    state.model_registry.register_manifest(manifest);
    state.model_registry.record_shard_holder(
        ShardId {
            model_id: model.clone(),
            index: 0,
        },
        head.clone(),
    );
    let mut cap = capability_with_gpu(Some(12_000));
    cap.node_id = head.clone();
    cap.features = DELEGATED_SPLIT;
    state.peer_registry.insert(
        head.clone(),
        PeerInfo {
            node_id: head.clone(),
            addresses: vec![],
            capability: Some(cap),
            last_seen: chrono::Utc::now(),
            latency_ms: Some(420),
            trust_score: 0.8,
            peer_id_bytes: None,
            ack_srtt_ms: None,
            active_request_count: 0,
            first_seen: 0,
            verified_transaction_count: 0,
            is_lan_peer: false,
            goodput_bytes_per_sec: None,
            goodput_samples: 0,
        },
    );
    state.connected_node_ids.insert(head.clone());
    let manifest = state.model_registry.get_manifest(&model).unwrap();
    let leads = || {
        let prompt: cached_prefix::PromptPlan = None.into();
        PipelineScheduler::new(state.clone())
            .gather_candidates(
                &manifest,
                &local_id,
                uuid::Uuid::new_v4(),
                prompt.with_head_leading(true, 0),
                super::Purpose::Route,
                &|| false,
                crate::types::KeepAsked::Unasked,
            )
            .into_iter()
            .find(|c| c.node_id == head)
            .expect("fixture: the head is a candidate")
            .ring
            .leads_splits
    };

    assert!(
        leads(),
        "fixture: a head advertising DELEGATED_SPLIT may lead"
    );
    state.note_head_declined_to_lead(
        &head,
        &model,
        &crate::error::SwarmError::ServiceUnavailable(
            "llama-3.3-70b-instruct-q4-k-m needs about 36798 MB of memory".into(),
        ),
    );
    assert!(
        !leads(),
        "a head that just declined is priced as the chain it will be: driven from here"
    );
    assert!(
        state.peer_may_lead(&head, &ModelId("fourteen".into()), DELEGATED_SPLIT),
        "the decline is that model's only"
    );
    state.note_head_led(&head, &model);
    assert!(leads(), "a split it leads forgets the decline");
}

/// **A peer running another model that has not given its memory back is a
/// candidate whose room may come back** (#479): the flag is copied from the
/// peer's own capability as the plan reads it, and only while that worker gives
/// no way — the router then reports a shortfall there as the holders' moment.
#[test]
fn a_peer_running_another_model_is_a_candidate_whose_room_may_come_back() {
    let state = make_shared_state();
    let local_id = state.identity.node_id().clone();
    let holder = NodeId([0xab; 32]);
    let model = ModelId("seventy".into());
    let manifest = make_manifest(
        "seventy",
        80,
        vec![ShardInfo {
            index: 0,
            layer_range: (0, 80),
            size_bytes: 1 << 30,
            hash: [0u8; 32],
            tensors: vec![],
        }],
    );
    state.model_registry.register_manifest(manifest);
    state.model_registry.record_shard_holder(
        ShardId {
            model_id: model.clone(),
            index: 0,
        },
        holder.clone(),
    );
    let install = |gives_way: Option<swarmllm_types::GivesWay>| {
        let mut cap = capability_with_gpu(Some(1_000));
        cap.node_id = holder.clone();
        cap.resident_layers = vec![swarmllm_types::ResidentModelLayers {
            model_id: "thirty-a3b".into(),
            layers: 48,
            ranges: Vec::new(),
            decode_us_per_layer: None,
            card_layers: Some(30),
            gives_way,
            card_free_at_load_mb: None,
            on_processor_because: None,
            expert_banks: None,
            end_guesser: None,
        }];
        state.peer_registry.insert(
            holder.clone(),
            PeerInfo {
                node_id: holder.clone(),
                addresses: vec![],
                capability: Some(cap),
                last_seen: chrono::Utc::now(),
                latency_ms: Some(190),
                trust_score: 0.8,
                peer_id_bytes: None,
                ack_srtt_ms: None,
                active_request_count: 0,
                first_seen: 0,
                verified_transaction_count: 0,
                is_lan_peer: false,
                goodput_bytes_per_sec: None,
                goodput_samples: 0,
            },
        );
    };
    state.connected_node_ids.insert(holder.clone());
    let manifest = state.model_registry.get_manifest(&model).unwrap();
    let busy = || {
        let prompt: cached_prefix::PromptPlan = None.into();
        PipelineScheduler::new(state.clone())
            .gather_candidates(
                &manifest,
                &local_id,
                uuid::Uuid::new_v4(),
                prompt,
                super::Purpose::Route,
                &|| false,
                crate::types::KeepAsked::Unasked,
            )
            .into_iter()
            .find(|c| c.node_id == holder)
            .expect("fixture: the holder is a candidate")
            .room_held_by_other_models
    };

    // What the plan's log says of it (#484): the line naming the model that
    // holds the room, only while that model gives no way.
    #[derive(Clone, Default)]
    struct Captured(Arc<std::sync::Mutex<Vec<u8>>>);
    impl std::io::Write for Captured {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let logged = |check: &dyn Fn() -> bool| {
        let log = Captured::default();
        let writer = log.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_max_level(tracing::Level::DEBUG)
            .with_writer(move || writer.clone())
            .finish();
        let answer = crate::test_log::capture(subscriber, check);
        let text = String::from_utf8(log.0.lock().unwrap().clone()).unwrap();
        let line = text
            .lines()
            .find(|l| l.contains("gives no way yet"))
            .map(str::to_owned);
        (answer, line)
    };

    install(None);
    let (held, line) = logged(&busy);
    assert!(
        held,
        "another model's worker that gives no way: room that may come back"
    );
    let line = line.expect("the plan's log names the room another model holds");
    assert!(
        line.contains("thirty-a3b") && line.contains("None"),
        "it names the model and that it gives no way: {line}"
    );
    install(Some(swarmllm_types::GivesWay {
        card_mb: 9_000,
        machine_mb: 0,
    }));
    let (held, line) = logged(&busy);
    assert!(
        !held,
        "once it gives way, its memory is room already, not a moment"
    );
    assert_eq!(line, None, "and nothing is said of it");
}

/// **A peer's room another model's worker holds is read past by this node's
/// own use of that worker** (FUTURE_WORK #484): the peer says the worker gives
/// way only 30 s into its idle, at its next round; this node knows it sent the
/// worker's last request. Idle past the peer's floor since then, with a
/// capability built before that idle could show, the room is counted from the
/// model's header; in use by this node, a stale `gives_way` is struck. The
/// whole planning path is asked (`gather_candidates`), so a room reading that
/// went around the one copy would leave the figure where it was.
#[test]
fn a_peers_room_held_by_this_nodes_own_last_use_is_counted_once_its_floor_has_passed() {
    use std::time::{Duration, Instant};
    const MIB: u64 = 1024 * 1024;
    let state = make_shared_state();
    let local_id = state.identity.node_id().clone();
    let holder = NodeId([0xac; 32]);
    let planned = ModelId("seventy".into());
    let other = ModelId("thirty-a3b".into());
    state.model_registry.register_manifest(make_manifest(
        "seventy",
        80,
        vec![ShardInfo {
            index: 0,
            layer_range: (0, 80),
            size_bytes: 1 << 30,
            hash: [0u8; 32],
            tensors: vec![],
        }],
    ));
    state.model_registry.record_shard_holder(
        ShardId {
            model_id: planned.clone(),
            index: 0,
        },
        holder.clone(),
    );
    // The other model's header: 100 MiB a layer.
    let mut thirty = make_manifest("thirty-a3b", 48, vec![]);
    thirty.total_size_bytes = 4_800 * MIB;
    state.model_registry.register_manifest(thirty);
    let install = |gives_way: Option<swarmllm_types::GivesWay>| {
        let mut cap = capability_with_gpu(Some(1_000));
        cap.node_id = holder.clone();
        cap.resident_layers = vec![swarmllm_types::ResidentModelLayers {
            model_id: other.0.clone(),
            layers: 48,
            ranges: Vec::new(),
            decode_us_per_layer: None,
            card_layers: Some(30),
            gives_way,
            card_free_at_load_mb: None,
            on_processor_because: None,
            expert_banks: None,
            end_guesser: None,
        }];
        state.peer_registry.insert(
            holder.clone(),
            PeerInfo {
                node_id: holder.clone(),
                addresses: vec![],
                capability: Some(cap),
                last_seen: chrono::Utc::now(),
                latency_ms: Some(190),
                trust_score: 0.8,
                peer_id_bytes: None,
                ack_srtt_ms: None,
                active_request_count: 0,
                first_seen: 0,
                verified_transaction_count: 0,
                is_lan_peer: false,
                goodput_bytes_per_sec: None,
                goodput_samples: 0,
            },
        );
    };
    state.connected_node_ids.insert(holder.clone());
    let manifest = state.model_registry.get_manifest(&planned).unwrap();
    let candidate = || {
        let prompt: cached_prefix::PromptPlan = None.into();
        let c = PipelineScheduler::new(state.clone())
            .gather_candidates(
                &manifest,
                &local_id,
                uuid::Uuid::new_v4(),
                prompt,
                super::Purpose::Route,
                &|| false,
                crate::types::KeepAsked::Unasked,
            )
            .into_iter()
            .find(|c| c.node_id == holder)
            .expect("fixture: the holder is a candidate");
        (c.max_hostable_layers, c.room_held_by_other_models)
    };
    let ago = |secs: u64| {
        Instant::now()
            .checked_sub(Duration::from_secs(secs))
            .expect("the test machine has been up a minute")
    };

    // The peer's word alone: its 1,000 MB free.
    install(None);
    let (by_its_word, held) = candidate();
    assert!(held, "fixture: a worker that gives no way yet");
    let by_its_word = by_its_word.expect("fixture: a bound");

    // This node's last use ended 10 s ago, and the capability was heard
    // before it: the worker's card layers count (3,000 MB more).
    let uses = &state.metrics.peer_worker_uses;
    uses.note_ended_at(&holder, &other, ago(10));
    uses.note_heard_at(&holder, ago(11));
    let (known, still_held) = candidate();
    let known = known.expect("a bound");
    assert!(
        known > by_its_word,
        "room this node's own use explains is counted: {known} against {by_its_word}"
    );
    assert!(
        still_held,
        "by the peer's word it may still come back, should the peer refuse"
    );

    // Inside the peer's 5 s floor: the thrash protection's, not room.
    uses.note_ended_at(&holder, &other, ago(2));
    assert_eq!(candidate().0, Some(by_its_word), "inside the floor");

    // A capability built 30 s into the idle speaks for the worker itself.
    uses.note_ended_at(&holder, &other, ago(40));
    uses.note_heard_at(&holder, ago(5));
    assert_eq!(candidate().0, Some(by_its_word), "the peer's newer word");

    // In use by this node now: a stale `gives_way` from before is struck.
    install(Some(swarmllm_types::GivesWay {
        card_mb: 3_000,
        machine_mb: 0,
    }));
    let (offered, _) = candidate();
    assert!(
        offered.expect("a bound") > by_its_word,
        "fixture: the offer counts"
    );
    let using = state.using_peer_workers(&other, [holder.clone()]);
    assert_eq!(
        candidate(),
        (Some(by_its_word), true),
        "a worker this node is using gives no way"
    );
    drop(using);
}

/// **A run inside a range a peer has LOADED is charged no load where the peer
/// serves slices** (FUTURE_WORK #449, `features::SERVES_SLICES`): it runs that
/// run on the weights it holds (`split::view`). An older peer reads the run
/// from disk again beside its copy — the 14B's `[0..25)` beside a resident
/// `[0..48)`, first token 4.4-4.6 s (2026-11-13) — so it is charged the load,
/// as before. The range itself is warm for both.
#[test]
fn a_run_inside_a_peers_loaded_range_costs_no_load_where_it_serves_slices() {
    const MIB: u64 = 1024 * 1024;
    let peer = NodeId([2u8; 32]);
    let run = |features: u64| {
        let state = make_shared_state();
        let local_id = state.identity.node_id().clone();
        let model = ModelId("fourteen".into());
        let mut manifest = make_manifest(
            "fourteen",
            48,
            vec![ShardInfo {
                index: 0,
                layer_range: (0, 48),
                size_bytes: 9_000 * MIB,
                hash: [0u8; 32],
                tensors: vec![],
            }],
        );
        manifest.total_size_bytes = 9_000 * MIB;
        state.model_registry.register_manifest(manifest);
        state.model_registry.record_shard_holder(
            ShardId {
                model_id: model.clone(),
                index: 0,
            },
            peer.clone(),
        );
        let mut cap = capability_with_gpu(Some(4_000));
        cap.gpu.as_mut().unwrap().vram_total_mb = 12_288;
        cap.node_id = peer.clone();
        cap.est_tokens_per_sec_7b = 45.0;
        cap.features = features;
        cap.model_load_ms_per_gib = Some(1_000);
        cap.resident_layers = vec![swarmllm_types::ResidentModelLayers {
            model_id: model.0.clone(),
            layers: 48,
            ranges: vec![swarmllm_types::ResidentLayerRange {
                start: 0,
                end: 48,
                releasable_layers: 0,
                card_layers: None,
            }],
            decode_us_per_layer: None,
            card_layers: Some(48),
            gives_way: None,
            card_free_at_load_mb: None,
            on_processor_because: None,
            expert_banks: None,
            end_guesser: None,
        }];
        state.peer_registry.insert(
            peer.clone(),
            PeerInfo {
                node_id: peer.clone(),
                addresses: vec![],
                capability: Some(cap),
                last_seen: chrono::Utc::now(),
                latency_ms: Some(140),
                trust_score: 0.8,
                peer_id_bytes: None,
                ack_srtt_ms: None,
                active_request_count: 0,
                first_seen: 0,
                verified_transaction_count: 0,
                is_lan_peer: false,
                goodput_bytes_per_sec: None,
                goodput_samples: 0,
            },
        );
        state.connected_node_ids.insert(peer.clone());
        let manifest = state.model_registry.get_manifest(&model).unwrap();
        PipelineScheduler::new(state.clone())
            .gather_candidates(
                &manifest,
                &local_id,
                uuid::Uuid::new_v4(),
                None.into(),
                super::Purpose::Route,
                &|| false,
                crate::types::KeepAsked::Unasked,
            )
            .into_iter()
            .find(|c| c.node_id == peer)
            .unwrap()
    };
    use swarmllm_types::features::{ALL, SERVES_SLICES};
    let serving = run(ALL | SERVES_SLICES);
    let older = run(ALL);
    assert_eq!(serving.layers_it_would_add((0, 25)), 0);
    assert_eq!(serving.cold_load_ms((0, 25)), 0.0);
    assert_eq!(
        older.layers_it_would_add((0, 25)),
        25,
        "read from disk again"
    );
    assert!(older.cold_load_ms((0, 25)) > 0.0);
    for c in [&serving, &older] {
        assert_eq!(c.layers_it_would_add((0, 48)), 0, "the range itself");
        assert_eq!(c.cold_load_ms((0, 48)), 0.0);
    }
}

/// **A peer idle since THIS node's own use is offered a fresh slice** (FUTURE_WORK
/// #574, #484). Every plan of the 12-18 field A/B followed another of ours on
/// the same peer within its capability round, so its copy as it arrived said
/// the worker was in use — by us — and the 3060 in Australia, a 47-layer copy
/// over a 45-layer card, was never offered one (`read_past=[GivesWay]` on every
/// plan, no slice priced). The offer reads the copy this node's own use read
/// past, as every room reading does (`capability_as_this_node_knows_it`).
#[test]
fn a_peer_idle_since_our_own_use_is_offered_a_fresh_slice() {
    const MIB: u64 = 1024 * 1024;
    use std::time::{Duration, Instant};
    use swarmllm_types::features::{ALL, FRESH_SLICE, SERVES_SLICES};
    let peer = NodeId([2u8; 32]);
    let model = ModelId("seventy".into());
    let state = make_shared_state();
    let local_id = state.identity.node_id().clone();
    let mut manifest = make_manifest(
        "seventy",
        80,
        vec![ShardInfo {
            index: 0,
            layer_range: (0, 80),
            size_bytes: 40_000 * MIB,
            hash: [0u8; 32],
            tensors: vec![],
        }],
    );
    manifest.total_size_bytes = 40_000 * MIB;
    state.model_registry.register_manifest(manifest);
    state.model_registry.record_shard_holder(
        ShardId {
            model_id: model.clone(),
            index: 0,
        },
        peer.clone(),
    );
    let mut cap = capability_with_gpu(Some(1_300));
    cap.gpu.as_mut().unwrap().vram_total_mb = 12_288;
    cap.node_id = peer.clone();
    cap.est_tokens_per_sec_7b = 45.0;
    cap.machine_room_beside_card_mb = Some(4_000);
    cap.processor_tokens_per_sec_7b = Some(6.0);
    cap.features = ALL | SERVES_SLICES | FRESH_SLICE;
    // Its word, built while our last request ran: no `gives_way`.
    cap.resident_layers = vec![swarmllm_types::ResidentModelLayers {
        model_id: model.0.clone(),
        layers: 57,
        ranges: vec![swarmllm_types::ResidentLayerRange {
            start: 23,
            end: 80,
            releasable_layers: 0,
            card_layers: None,
        }],
        decode_us_per_layer: None,
        card_layers: Some(20),
        gives_way: None,
        card_free_at_load_mb: None,
        on_processor_because: None,
        expert_banks: None,
        end_guesser: None,
    }];
    state.peer_registry.insert(
        peer.clone(),
        PeerInfo {
            node_id: peer.clone(),
            addresses: vec![],
            capability: Some(cap),
            last_seen: chrono::Utc::now(),
            latency_ms: Some(10),
            trust_score: 0.8,
            peer_id_bytes: None,
            ack_srtt_ms: None,
            active_request_count: 0,
            first_seen: 0,
            verified_transaction_count: 0,
            is_lan_peer: false,
            goodput_bytes_per_sec: None,
            goodput_samples: 0,
        },
    );
    state.connected_node_ids.insert(peer.clone());
    let manifest = state.model_registry.get_manifest(&model).unwrap();
    let candidate = || {
        PipelineScheduler::new(state.clone())
            .asking_for_fresh_slices()
            .gather_candidates(
                &manifest,
                &local_id,
                uuid::Uuid::new_v4(),
                None.into(),
                super::Purpose::Route,
                &|| false,
                crate::types::KeepAsked::Unasked,
            )
            .into_iter()
            .find(|c| c.node_id == peer)
            .expect("fixture: the holder is a candidate")
    };
    let ago = |secs: u64| {
        Instant::now()
            .checked_sub(Duration::from_secs(secs))
            .expect("the test machine has been up a minute")
    };

    // The peer's word alone: its worker gives no way, so nothing is asked.
    let by_its_word = candidate();
    assert!(
        by_its_word.card_layers.is_some_and(|k| k > 0 && k < 57),
        "fixture: a copy wider than its card: {:?}",
        by_its_word.card_layers
    );
    assert!(!by_its_word.fresh_slice_offered, "in use, by its word");

    // Our own use ended 10 s ago and its word predates that: idle past the
    // peer's floor, so its worker gives way and the slice is offered.
    let uses = &state.metrics.peer_worker_uses;
    uses.note_ended_at(&peer, &model, ago(10));
    uses.note_heard_at(&peer, ago(11));
    assert!(
        candidate().fresh_slice_offered,
        "idle since our own use: offered a fresh slice"
    );

    // Inside the peer's floor the worker is still ours: nothing asked.
    uses.note_ended_at(&peer, &model, ago(2));
    assert!(!candidate().fresh_slice_offered, "inside the floor");
}

/// **A warm peer's layers are the card's only as far as its card runs them**
/// (FUTURE_WORK #361). The RTX 3060 in Australia (12 GB) held 57 of a 70B's 80
/// layers, about 20 on its card, and read `card_layers=Some(59)`: every held
/// layer priced at the card's speed (02:08Z 2026-10-27). Stating its card's
/// share, it is priced by that share plus what the card's free memory adds; an
/// older peer stating none is held to what its whole card could hold. Neither
/// changes what it may be GIVEN — only the speed its layers are priced at.
#[test]
fn a_warm_peers_card_layers_are_the_ones_its_card_runs() {
    const MIB: u64 = 1024 * 1024;
    let peer = NodeId([2u8; 32]);
    let run = |card_share: Option<u32>| {
        let state = make_shared_state();
        let local_id = state.identity.node_id().clone();
        let model = ModelId("seventy".into());
        let mut manifest = make_manifest(
            "seventy",
            80,
            vec![ShardInfo {
                index: 0,
                layer_range: (0, 80),
                size_bytes: 40_000 * MIB,
                hash: [0u8; 32],
                tensors: vec![],
            }],
        );
        manifest.total_size_bytes = 40_000 * MIB;
        state.model_registry.register_manifest(manifest);
        state.model_registry.record_shard_holder(
            ShardId {
                model_id: model.clone(),
                index: 0,
            },
            peer.clone(),
        );
        let mut cap = capability_with_gpu(Some(1_300));
        cap.gpu.as_mut().unwrap().vram_total_mb = 12_288;
        cap.node_id = peer.clone();
        cap.est_tokens_per_sec_7b = 45.0;
        cap.machine_room_beside_card_mb = Some(4_000);
        cap.processor_tokens_per_sec_7b = Some(6.0);
        cap.resident_layers = vec![swarmllm_types::ResidentModelLayers {
            model_id: model.0.clone(),
            layers: 57,
            ranges: vec![swarmllm_types::ResidentLayerRange {
                start: 23,
                end: 80,
                releasable_layers: 0,
                card_layers: None,
            }],
            decode_us_per_layer: None,
            card_layers: card_share,
            gives_way: None,
            card_free_at_load_mb: None,
            on_processor_because: None,
            expert_banks: None,
            end_guesser: None,
        }];
        state.peer_registry.insert(
            peer.clone(),
            PeerInfo {
                node_id: peer.clone(),
                addresses: vec![],
                capability: Some(cap),
                last_seen: chrono::Utc::now(),
                latency_ms: Some(10),
                trust_score: 0.8,
                peer_id_bytes: None,
                ack_srtt_ms: None,
                active_request_count: 0,
                first_seen: 0,
                verified_transaction_count: 0,
                is_lan_peer: false,
                goodput_bytes_per_sec: None,
                goodput_samples: 0,
            },
        );
        state.connected_node_ids.insert(peer.clone());
        let manifest = state.model_registry.get_manifest(&model).unwrap();
        PipelineScheduler::new(state.clone())
            .gather_candidates(
                &manifest,
                &local_id,
                uuid::Uuid::new_v4(),
                None.into(),
                super::Purpose::Route,
                &|| false,
                crate::types::KeepAsked::Unasked,
            )
            .into_iter()
            .find(|c| c.node_id == peer)
            .unwrap()
    };

    let stating = run(Some(20));
    let on_card = stating.card_layers.expect("a card node stating its room");
    assert!(
        (20..=22).contains(&on_card),
        "its card's 20 and what 1,300 MB free adds, not its 57: {on_card}"
    );
    // The first 20 of a range it holds at the card's speed, the rest at its
    // processor's — whatever its free room would take of a load yet to come:
    // the copy's layers do not move (#681).
    assert_eq!(stating.layers_by_device((23, 80), 0), (20, 37));

    // An older peer says nothing of its card's share: no more than 12 GB holds.
    let older = run(None);
    assert_eq!(
        older.card_layers,
        Some((12_288 / 500) as u32),
        "held to what its whole card could hold"
    );

    // What it may be given is its memory's, as before, in both.
    assert_eq!(stating.max_hostable_layers, older.max_hostable_layers);
    assert!(
        stating.max_hostable_layers.is_some_and(|n| n >= 57),
        "{:?}",
        stating.max_hostable_layers
    );
}

/// **A model kept on this computer is never planned onto a peer** (#251).
/// Two peers hold all of it; this node holds none. Unkept, the plan uses them
/// (the control); kept, the request is refused as `KeptOnThisComputer` — a
/// policy refusal naming the setting — rather than planned outside it.
#[test]
fn a_model_kept_on_this_computer_is_never_planned_onto_a_peer() {
    let state = make_shared_state();
    let local_id = state.identity.node_id().clone();
    let model = ModelId("kept-model".into());
    let shard = |index: u32, layer_range: (u32, u32)| ShardInfo {
        index,
        layer_range,
        size_bytes: 1_000_000_000,
        hash: [0u8; 32],
        tensors: vec![],
    };
    state.model_registry.register_manifest(make_manifest(
        "kept-model",
        32,
        vec![shard(0, (0, 16)), shard(1, (16, 32))],
    ));
    for (byte, index) in [(2u8, 0u32), (3, 1)] {
        let peer = NodeId([byte; 32]);
        state.model_registry.record_shard_holder(
            ShardId {
                model_id: model.clone(),
                index,
            },
            peer.clone(),
        );
        state.peer_registry.insert(
            peer.clone(),
            PeerInfo {
                node_id: peer.clone(),
                addresses: vec![],
                capability: None,
                last_seen: chrono::Utc::now(),
                latency_ms: Some(10),
                trust_score: 0.9,
                peer_id_bytes: None,
                ack_srtt_ms: None,
                active_request_count: 0,
                first_seen: 0,
                verified_transaction_count: 0,
                is_lan_peer: true,
                goodput_bytes_per_sec: None,
                goodput_samples: 0,
            },
        );
        state.connected_node_ids.insert(peer);
    }
    let scheduler = PipelineScheduler::new(state.clone());

    // THE CONTROL: not kept, the peers serve it.
    let plan = scheduler.assemble_pipeline(&model, &local_id).unwrap();
    assert!(plan.segments.iter().all(|s| s.node_id != local_id));

    // A request whose CALLER asked to keep it here (#251 (2b)) is refused
    // the same way, with its own advice: drop the instruction.
    let asked = |keep| {
        scheduler.assemble_pipeline_for(
            &model,
            &local_id,
            uuid::Uuid::new_v4(),
            Purpose::Route,
            None,
            keep,
        )
    };
    match asked(crate::types::KeepAsked::OnThisComputer) {
        Err(SwarmError::RequestKeptOnThisComputer { missing_shards, .. }) => {
            assert_eq!(missing_shards, vec![0, 1]);
        }
        other => panic!("a request kept here must be refused, not planned: {other:?}"),
    }

    state.keep_on_this_computer(&model, true).unwrap();
    match scheduler.assemble_pipeline(&model, &local_id) {
        Err(SwarmError::KeptOnThisComputer { .. }) => {}
        other => panic!("a kept model must be refused, not planned: {other:?}"),
    }
    // Both apply: the owner's setting is named, because dropping the
    // caller's instruction would not let the request out.
    match asked(crate::types::KeepAsked::OnThisComputer) {
        Err(SwarmError::KeptOnThisComputer { .. }) => {}
        other => panic!("the owner's setting must be named first: {other:?}"),
    }
}

/// **A model kept on this computer that this computer holds whole runs here,
/// registered or not** (field report 2026-10-13). A model bigger than the
/// graphics budget is never registered (`auto_manage::scan`), and the gate
/// asked for a registration: a 14B with all 16 parts on disk was refused in
/// 26 ms while it ran here with the setting off. A part gone from disk is
/// still refused, and the refusal names it. Each part is written at the size
/// its manifest names: a part cut short is not whole (#334 (1)).
#[test]
fn a_kept_model_held_whole_runs_here_without_a_registration() {
    const PART: &[u8] = b"part";
    let data = tempfile::tempdir().unwrap();
    let dir = data.path().to_path_buf();
    let state = make_shared_state_with(|c| c.node.data_dir = dir);
    let local_id = state.identity.node_id().clone();
    let model = ModelId("big-14b".into());
    let shard = |index: u32, layer_range: (u32, u32)| ShardInfo {
        index,
        layer_range,
        size_bytes: PART.len() as u64,
        hash: [0u8; 32],
        tensors: vec![],
    };
    state.model_registry.register_manifest(make_manifest(
        "big-14b",
        40,
        vec![shard(0, (0, 20)), shard(1, (20, 40))],
    ));
    let store = state.shard_store();
    for index in [0u32, 1] {
        let id = ShardId {
            model_id: model.clone(),
            index,
        };
        let path = store.shard_path(&model, index);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, PART).unwrap();
        state
            .model_registry
            .record_shard_holder(id, local_id.clone());
    }
    assert!(
        !state.has_complete_split_model(&model),
        "the reported shape: every part here, no registration"
    );
    state.keep_on_this_computer(&model, true).unwrap();
    let scheduler = PipelineScheduler::new(state.clone());

    let plan = scheduler
        .assemble_pipeline(&model, &local_id)
        .expect("every part is here: the kept model must be planned here");
    assert_eq!(plan.segments.len(), 1);
    assert_eq!(plan.segments[0].node_id, local_id);
    assert_eq!(plan.segments[0].layer_range, (0, 40));

    std::fs::remove_file(store.shard_path(&model, 1)).unwrap();
    match scheduler.assemble_pipeline(&model, &local_id) {
        Err(e @ SwarmError::KeptOnThisComputer { .. }) => {
            assert!(
                e.to_string().contains("does not hold part 2"),
                "the refusal names the part as the activity feed numbers it (index 1): {e}"
            );
        }
        other => panic!("a part gone from disk must be refused: {other:?}"),
    }
}

/// Routing prices a peer by what forwarding to it has actually cost when it
/// has that figure, and by the health ping only until then. The ping is
/// taken idle; the acknowledgement latency is taken on real work and sees a
/// loaded peer's queueing (gotcha #386). Two holders of the same shard: the
/// one whose ping looks worse but whose forwards come back faster wins —
/// and without the measured figure the ping decides, as before.
#[test]
fn a_measured_ack_latency_outranks_the_health_ping_when_choosing_a_holder() {
    fn holder(latency_ms: u32, ack_srtt_ms: Option<u32>, id: u8) -> (NodeId, PeerInfo) {
        let node = NodeId([id; 32]);
        (
            node.clone(),
            PeerInfo {
                node_id: node,
                addresses: vec![],
                capability: None,
                last_seen: chrono::Utc::now(),
                latency_ms: Some(latency_ms),
                trust_score: 0.8,
                peer_id_bytes: None,
                ack_srtt_ms,
                active_request_count: 0,
                first_seen: 0,
                verified_transaction_count: 0,
                is_lan_peer: false,
                goodput_bytes_per_sec: None,
                goodput_samples: 0,
            },
        )
    }
    fn chosen(slow_ping_ack: Option<u32>) -> NodeId {
        let state = make_shared_state();
        let local_id = state.identity.node_id().clone();
        let shard = ShardId {
            model_id: ModelId("test-model".into()),
            index: 0,
        };
        let manifest = make_manifest(
            "test-model",
            32,
            vec![ShardInfo {
                index: 0,
                layer_range: (0, 32),
                size_bytes: 2_000_000_000,
                hash: [0u8; 32],
                tensors: vec![],
            }],
        );
        state.model_registry.register_manifest(manifest);
        // Slow ping (400 ms) but, when given one, a fast measured ACK (20 ms).
        let (slow_ping, slow_info) = holder(400, slow_ping_ack, 2);
        // Fast ping (50 ms), never forwarded to, so no measured figure.
        let (fast_ping, fast_info) = holder(50, None, 3);
        for (node, info) in [
            (slow_ping.clone(), slow_info),
            (fast_ping.clone(), fast_info),
        ] {
            state
                .model_registry
                .record_shard_holder(shard.clone(), node.clone());
            state.peer_registry.insert(node.clone(), info);
            state.connected_node_ids.insert(node);
        }
        let scheduler = PipelineScheduler::new(state);
        let assignment = scheduler
            .assemble_pipeline(&ModelId("test-model".into()), &local_id)
            .unwrap();
        assert_eq!(assignment.segments.len(), 1);
        assignment.segments[0].node_id.clone()
    }
    assert_eq!(
        chosen(Some(20)),
        NodeId([2u8; 32]),
        "the measured 20 ms must beat a 50 ms ping"
    );
    // Control: with no measured figure the ping decides, and the 50 ms peer wins.
    assert_eq!(chosen(None), NodeId([3u8; 32]));
}

#[test]
fn fails_when_model_not_found() {
    let state = make_shared_state();
    let local_id = state.identity.node_id().clone();
    let scheduler = PipelineScheduler::new(state);

    let result = scheduler.assemble_pipeline(&ModelId("nonexistent".into()), &local_id);
    assert!(result.is_err());
}

#[test]
fn fails_when_no_shard_holders() {
    let state = make_shared_state();
    let local_id = state.identity.node_id().clone();

    let manifest = make_manifest(
        "orphan-model",
        32,
        vec![ShardInfo {
            index: 0,
            layer_range: (0, 32),
            size_bytes: 4_000_000_000,
            hash: [0u8; 32],
            tensors: vec![],
        }],
    );
    state.model_registry.register_manifest(manifest);

    let scheduler = PipelineScheduler::new(state);
    let result = scheduler.assemble_pipeline(&ModelId("orphan-model".into()), &local_id);
    assert!(result.is_err());
}

#[test]
fn merge_contiguous_segments_same_node() {
    let node = NodeId([1u8; 32]);
    let shard = ShardId {
        model_id: ModelId("m".into()),
        index: 0,
    };
    let segments = vec![
        PipelineSegment {
            node_id: node.clone(),
            shard_id: shard.clone(),
            layer_range: (0, 2),
            fresh_slice: false,
        },
        PipelineSegment {
            node_id: node.clone(),
            shard_id: shard.clone(),
            layer_range: (2, 4),
            fresh_slice: false,
        },
    ];
    let merged = PipelineScheduler::merge_contiguous(segments);
    assert_eq!(merged.len(), 1);
    assert_eq!(merged[0].layer_range, (0, 4));
}

/// **A mixture-of-experts layer beside the card is priced as its card part
/// plus the processor reading the experts a token is routed to** (#481 (1),
/// Fiddler, arXiv 2402.07033): its loader keeps such a layer on the card with
/// only its routed experts in the machine's memory. Priced as a whole
/// processor layer, Qwen3.6-35B-A3B on a 3060 holding it whole read 1.39 ms a
/// layer where it delivers ~0.7, and its 35 tok/s hand-off lost to a 4.5 tok/s
/// split (2026-11-19). A dense layer beside the card stays the processor's
/// whole. Red with `decode_ms_by_device`'s mixture-of-experts arm dropped.
#[test]
fn a_moe_layer_beside_the_card_is_priced_by_the_experts_a_token_reads() {
    let mut c = simple_candidate(1, vec![(0, 40)]);
    c.has_gpu = true;
    c.est_tokens_per_sec = 45.0;
    c.processor_tokens_per_sec = 6.0;
    c.layer_work = 0.41;
    c.card_layers = Some(15);
    let card = c.prior_ms_per_layer();
    let processor = c.processor_prior_ms_per_layer();
    assert!(
        processor > 5.0 * card,
        "fixture: {processor} against {card}"
    );

    let dense = c.prior_ms_per_layer_over((0, 40), 0);
    let expected_dense = (15.0 * card + 25.0 * processor) / 40.0;
    assert!(
        (dense - expected_dense).abs() < 1e-4,
        "{dense} against {expected_dense}"
    );

    c.experts_share = 0.45;
    let moe = c.prior_ms_per_layer_over((0, 40), 0);
    let beside = card * 0.55 + processor * 0.45;
    let expected_moe = (15.0 * card + 25.0 * beside) / 40.0;
    assert!(
        (moe - expected_moe).abs() < 1e-4,
        "{moe} against {expected_moe}"
    );
    assert!(
        moe < 0.7 * dense && moe > card,
        "between the card's {card} and the dense blend's {dense}: {moe}"
    );
    let (on_card, on_processor) = c.decode_ms_by_device((0, 40), 0);
    assert!(
        (on_processor - 25.0 * processor * 0.45).abs() < 1e-3,
        "the processor reads only the routed experts' share: {on_processor}"
    );
    assert!((on_card + on_processor - 40.0 * moe).abs() < 1e-3);
    // A range the card holds whole is the card's, experts or not.
    assert!((c.prior_ms_per_layer_over((0, 15), 0) - card).abs() < 1e-6);
}

/// Minimal candidate for the greedy tests — everything neutral so the field
/// under test is the only thing that varies.
fn simple_candidate(byte: u8, ranges: Vec<(u32, u32)>) -> NodeCandidate {
    NodeCandidate {
        node_id: NodeId([byte; 32]),
        shard_id: ShardId {
            model_id: ModelId("test".into()),
            index: 0,
        },
        available_ranges: ranges,
        reach: super::ReachTier::DirectMeasured,
        latency_ms: 10,
        load: 0.0,
        trust_score: 1.0,
        can_be_first: true,
        can_be_last: true,
        region_score: 1.0,
        est_tokens_per_sec: 0.0,
        layer_work: 1.0,
        experts_share: 0.0,
        guesses_only_in_a_flow: false,
        yields_without_the_drafter: Default::default(),
        activation_bytes_per_token: parallax::ACTIVATION_BYTES_PER_TOKEN as f32,
        observed_latency_ms_per_layer: None,
        observed_latency_timed_on: None,
        observed_fixed_ms_per_visit: None,
        observed_delegated_ms_per_layer: None,
        expected_attempts: 1.0,
        is_pool_member: false,
        gpu_vram_available_mb: None,
        max_hostable_layers: None,
        max_hostable_layers_at_face_value: None,
        max_hostable_layers_at_ceiling: None,
        observed_prompt_rate: None,
        observed_whole_prompt_floor_ms_per_layer_token: None,
        observed_tail_round: None,
        has_gpu: false,
        held_ranges: Vec::new(),
        ran_for_us: Vec::new(),
        published_room: None,
        cached_prefix_tokens: 0,
        split_openings: Vec::new(),
        cold_load_ms_per_layer: 0.0,
        load_waived_ms: 0.0,
        reply_tokens_at_most: None,
        reply_tokens_expected: None,
        split_tokens_per_round: None,
        split_tokens_per_round_far_tail: None,
        split_tokens_per_round_far_head: None,
        split_tokens_per_round_far_head_far_tail: None,
        split_tokens_per_round_led: None,
        ring: Default::default(),
        stated_ms_per_layer: None,
        fresh_run_layers: None,
        first_cut: 1,
        flow_cap: None,
        card_layers: None,
        processor_run_first: false,
        fresh_slice_offered: false,
        room_held_by_other_models: false,
        processor_tokens_per_sec: 0.0,
        range_weights: None,
        prompt_memory_refused: false,
        prompt_fit_counts_caches: false,
        memory_refused_this_request: false,
        goodput_bytes_per_sec: None,
    }
}

/// **The greedy fallback used to hand a node every layer it HELD, which is a
/// different question from how many it can fit in memory at once.** Measured on
/// the live swarm 2026-08-31: a 6 GB card was assigned all 48 layers of an
/// 8,571 MB model as one segment and failed at segment 0, about one request in
/// four. `parallax_assign` has always honoured the cap; the fallback beneath it
/// never did — and the fallback runs precisely when the model is awkward enough
/// for parallax to give up, so the guard was missing exactly where it mattered.
#[test]
fn greedy_never_hands_a_node_more_layers_than_it_can_hold() {
    let state = make_shared_state();
    let scheduler = PipelineScheduler::new(state);

    // One node declares every layer of a 48-layer model but can hold 12.
    let mut big = simple_candidate(1, vec![(0, 48)]);
    big.max_hostable_layers = Some(12);
    // A second node can take the rest, so a correct assignment exists.
    let mut rest = simple_candidate(2, vec![(0, 48)]);
    rest.max_hostable_layers = Some(48);

    let segments = scheduler
        .greedy_assign(48, &[big, rest], None, false, false, super::Purpose::Route)
        .expect("a valid assignment exists");

    let first = &segments[0];
    assert!(
        first.layer_range.1 - first.layer_range.0 <= 12,
        "the capped node was handed {} layers, cap is 12",
        first.layer_range.1 - first.layer_range.0
    );
    assert_eq!(
        segments.last().unwrap().layer_range.1,
        48,
        "the whole model must still be covered"
    );
}

/// **The cap is a preference, not a gate.** If honouring every node's memory
/// bound leaves layers uncovered, assigning anyway beats refusing the request —
/// which is the same judgement `parallax_assign` makes when it logs "no route
/// fits the peers' advertised memory". A swarm exists precisely for models its
/// members cannot comfortably hold; declining to try would make the capacity
/// check worse than not having one.
#[test]
fn a_model_that_fits_nobody_is_still_assigned_rather_than_refused() {
    let state = make_shared_state();
    let scheduler = PipelineScheduler::new(state);
    // One holder, 48 layers, and it admits to holding only 8 at a time.
    let mut only = simple_candidate(1, vec![(0, 48)]);
    only.max_hostable_layers = Some(8);

    let segments = scheduler
        .greedy_assign(48, &[only], None, false, false, super::Purpose::Route)
        .expect("must fall back to an unbounded route rather than refuse");
    assert_eq!(
        segments.last().unwrap().layer_range.1,
        48,
        "the whole model must be covered by the fallback"
    );
}

/// A full holder met before a layer NOBODY holds is the holders not all being
/// known yet, never "not enough memory": the field's candidate set 3 min after
/// a restart (2026-10-26, Llama 3.3 70B) — this node holding 0-28, a peer
/// holding 0-54 in pieces capped at 23, and the peer with all 80 not yet seen.
/// Answered as the gap, which the router waits on and plans again.
#[test]
fn a_full_holder_before_a_layer_nobody_holds_is_the_gap_not_a_shortage() {
    let scheduler = PipelineScheduler::new(make_shared_state());
    let mut here = simple_candidate(1, vec![(0, 28)]);
    here.max_hostable_layers = Some(12);
    let mut peer = simple_candidate(2, vec![(0, 54), (55, 57), (61, 62), (72, 74)]);
    peer.max_hostable_layers = Some(12);
    peer.max_hostable_layers_at_ceiling = Some(23);

    let err = scheduler
        .greedy_assign(80, &[here, peer], None, false, false, super::Purpose::Route)
        .expect_err("nobody is known to hold layer 54");
    match err {
        crate::error::SwarmError::ModelIncompleteInSwarm { layer, .. } => {
            assert_eq!(layer, 54, "the first layer nobody holds")
        }
        other => panic!("the gap, not a shortage: {other:?}"),
    }

    let held = |ranges: Vec<(u32, u32)>| {
        let c = simple_candidate(3, ranges);
        super::first_layers_held_by_nobody(std::slice::from_ref(&c), 80)
    };
    assert_eq!(held(vec![(0, 80)]), None);
    assert_eq!(held(vec![(0, 10), (10, 80)]), None);
    assert_eq!(held(vec![(0, 90)]), None);
    assert_eq!(held(vec![(5, 80)]), Some((0, 5)));
    assert_eq!(held(vec![(0, 40), (50, 90)]), Some((40, 50)));
    assert_eq!(held(vec![(0, 40), (30, 70)]), Some((70, 80)));
    assert_eq!(held(vec![]), Some((0, 80)));
}

/// ...but never past what the holder could EVER hold (a tester's report,
/// 2026-10-07: a whole 9B to a peer capped below it, 46 of a 30B's 48 layers to a
/// 16 GB machine). The relaxed pass lifts a holder's CURRENT figure — stale, or
/// low because of an idle model admission will reclaim — to its ceiling, not
/// past it. A model past every holder's ceiling is refused at once as
/// `SwarmShortOfMemory`, whose advice says retrying cannot help, instead of being
/// sent to a holder that refuses it a round trip later.
#[test]
fn a_model_past_every_holders_ceiling_is_refused_before_anyone_is_asked() {
    let scheduler = PipelineScheduler::new(make_shared_state());
    let mut only = simple_candidate(1, vec![(0, 48)]);
    only.max_hostable_layers = Some(8);
    only.max_hostable_layers_at_ceiling = Some(30);

    let err = scheduler
        .greedy_assign(
            48,
            &[only.clone()],
            None,
            false,
            false,
            super::Purpose::Route,
        )
        .expect_err("no holder could ever take layers 30-47");
    assert!(
        matches!(err, crate::error::SwarmError::SwarmShortOfMemory { .. }),
        "{err:?}"
    );
    assert!(
        err.to_string()
            .contains("room for about 30 of its 48 layers"),
        "the caller is told what the holders could hold: {err}"
    );

    // Its current figure unknown, its ceiling known: the ceiling alone is a
    // cap, so the second pass still runs and says what it is — not a generic
    // planner error read as "a peer went offline" (review of #230).
    let mut ceiling_only = only.clone();
    ceiling_only.max_hostable_layers = None;
    let err = scheduler
        .greedy_assign(
            48,
            &[ceiling_only],
            None,
            false,
            false,
            super::Purpose::Route,
        )
        .expect_err("past the ceiling either way");
    assert!(
        matches!(err, crate::error::SwarmError::SwarmShortOfMemory { .. }),
        "{err:?}"
    );

    // Short only of what it can reclaim: still assigned, past its current
    // figure, up to its ceiling (report #025's rescue).
    only.max_hostable_layers_at_ceiling = Some(48);
    let segments = scheduler
        .greedy_assign(48, &[only], None, false, false, super::Purpose::Route)
        .expect("a holder whose ceiling holds the model is still the route");
    assert_eq!(segments.last().unwrap().layer_range.1, 48);
}

/// The Qwen3-30B-A3B holders as the live swarm offered them on 2026-10-04 —
/// what each holds and what it said it could take — and the plan that was
/// refused: all 48 layers to the computer offering 0 (FUTURE_WORK #218).
fn qwen3_30b_holders() -> Vec<NodeCandidate> {
    let holder = |byte, ranges: Vec<(u32, u32)>, offer| {
        let mut c = simple_candidate(byte, ranges);
        c.max_hostable_layers = Some(offer);
        c.max_hostable_layers_at_face_value = Some(offer);
        c
    };
    vec![
        holder(1, vec![(0, 48)], 0),
        holder(2, vec![(5, 7), (13, 15), (17, 19), (29, 33), (39, 47)], 11),
        holder(3, vec![(19, 27), (33, 39), (42, 43)], 5),
        holder(4, vec![(0, 3), (7, 13), (27, 29), (47, 48)], 1),
    ]
}

fn segment(byte: u8, range: (u32, u32)) -> PipelineSegment {
    PipelineSegment {
        node_id: NodeId([byte; 32]),
        shard_id: ShardId {
            model_id: ModelId("test".into()),
            index: 0,
        },
        layer_range: range,
        fresh_slice: false,
    }
}

/// What the caller is told is the figure the plan was checked against: each
/// computer once, at the smaller of what it holds and what it offered.
#[test]
fn the_room_the_holders_offer_is_counted_once_each_and_capped_by_what_they_hold() {
    let elsewhere = NodeId([0xEE; 32]);
    assert_eq!(
        super::rooms_offered(&qwen3_30b_holders(), &elsewhere).0,
        Some(17)
    );
    // Overlapping ranges are layers held once, not twice.
    let mut twice = simple_candidate(9, vec![(0, 10), (5, 15)]);
    twice.max_hostable_layers_at_face_value = Some(40);
    assert_eq!(
        super::rooms_offered(&[twice.clone(), twice], &elsewhere).0,
        Some(15)
    );
    // A holder that did not say leaves no total to state.
    let mut holders = qwen3_30b_holders();
    holders[2].max_hostable_layers_at_face_value = None;
    assert_eq!(super::rooms_offered(&holders, &elsewhere).0, None);

    // A holder whose memory another model's worker holds is named so (#479),
    // and only that holder: the router reads it to tell a moment from a size.
    let mut holders = qwen3_30b_holders();
    holders[1].room_held_by_other_models = true;
    let (_, rooms) = super::rooms_offered(&holders, &elsewhere);
    let busy: Vec<&str> = rooms
        .iter()
        .filter(|r| r.room_held_by_other_models)
        .map(|r| r.holder.as_str())
        .collect();
    assert_eq!(busy, vec![holders[1].node_id.to_string().as_str()]);
}

/// **This node's room is beside what its worker holds** (FUTURE_WORK #350):
/// a full card offers no NEW layers, and still carries the 13 its worker has
/// loaded. Counted as its room alone, the 70B's re-plan refusal read "room for
/// about 67 of its 80 layers" — and so "retrying cannot help" — while the
/// layers were all there. A peer's figure is already a total: unchanged.
#[test]
fn this_nodes_offer_counts_the_layers_its_worker_holds() {
    let mut me = simple_candidate(1, vec![(0, 28)]);
    me.max_hostable_layers_at_face_value = Some(0);
    me.held_ranges = vec![crate::inference::process_pool::HeldRange {
        range: (0, 13),
        releasable_layers: 13,
        serves_slices: false,
        card_layers: None,
    }];
    let mut rest = simple_candidate(2, vec![(13, 80)]);
    rest.max_hostable_layers_at_face_value = Some(67);
    let local = me.node_id.clone();
    me.max_hostable_layers = Some(0);
    let holders = [me.clone(), rest.clone()];
    assert_eq!(super::rooms_offered(&holders, &local).0, Some(80));
    // Null control: the same node seen as a peer offers its figure, a total.
    assert_eq!(
        super::rooms_offered(&holders, &NodeId([0xEE; 32])).0,
        Some(67)
    );

    // Where the figure is already a total it is not added to again (the
    // pre-release review of v0.3.255). The rest offers 50, so a double count
    // shows: this node's 0..28 is the only other holder of 13..28.
    rest.max_hostable_layers_at_face_value = Some(50);
    // A fresh worker's run of 20 (its offer is the larger of room and run):
    // 20 here, not 20 + 13.
    let mut fresh = me.clone();
    fresh.max_hostable_layers_at_face_value = Some(20);
    assert_eq!(
        super::rooms_offered(&[fresh, rest.clone()], &local).0,
        Some(70)
    );
    // Its conversation memory refused the prompt: the figure is
    // `min(held + room, fit)` (#263), every layer here — 10, not 10 + 13.
    let mut refused = me;
    refused.prompt_memory_refused = true;
    refused.max_hostable_layers = Some(10);
    refused.max_hostable_layers_at_face_value = Some(10);
    assert_eq!(super::rooms_offered(&[refused, rest], &local).0, Some(60));
}

/// **A shortfall names the holder that is short** (field report 2026-10-31,
/// (c)): a 70B held 0-17 by a peer that had lost its card to a driver fault,
/// 17-80 here, was refused for over an hour as "do not have room for all 80
/// of its layers" — this node has no ceiling, and that dropped the total and
/// every figure with it. This node now counts as able to take what it holds,
/// and each holder's own room is named, the short one first.
#[test]
fn a_shortfall_at_the_ceilings_names_the_holder_that_is_short() {
    let mut here = simple_candidate(1, vec![(17, 80)]);
    here.max_hostable_layers_at_ceiling = None; // its loader decides
    here.max_hostable_layers = Some(10);
    let local = here.node_id.clone();
    let mut peer = simple_candidate(2, vec![(0, 17)]);
    peer.max_hostable_layers_at_ceiling = Some(9);
    let err = super::short_of_memory(&[here.clone(), peer.clone()], 80, &local);
    let text = err.to_string();
    assert!(
        matches!(err, SwarmError::SwarmShortOfMemory { .. }),
        "got {text}"
    );
    assert!(
        text.contains("room for about 72 of its 80 layers"),
        "{text}"
    );
    let short = format!("{} has room for 9 of the 17 layers it holds", peer.node_id);
    let whole = "this computer has room for all 63 it holds";
    assert!(text.contains(&short) && text.contains(whole), "{text}");
    assert!(
        text.find(&short) < text.find(whole),
        "the short holder comes first: {text}"
    );

    // Its memory refused this request: every planner then holds it to its
    // room, and so does the refusal.
    let mut refused = here.clone();
    refused.memory_refused_this_request = true;
    let text = super::short_of_memory(&[refused, peer.clone()], 80, &local).to_string();
    assert!(
        text.contains("room for about 19 of its 80 layers"),
        "{text}"
    );
    assert!(
        text.contains("this computer has room for 10 of the 63 layers it holds"),
        "{text}"
    );

    // A PEER that did not say still leaves no total — but the others are named.
    peer.max_hostable_layers_at_ceiling = None;
    let text = super::short_of_memory(&[here, peer], 80, &local).to_string();
    assert!(text.contains("do not have room for all 80"), "{text}");
    assert!(text.contains("did not say how much room it has"), "{text}");
}

/// A layer held by several computers is carried once (#346): what they carry
/// is the most layers each given to ONE holder of it, none past what it
/// could take — never the sum of their own figures.
#[test]
fn a_layer_held_by_several_computers_is_carried_once() {
    use super::layers_carried;
    // Three hold the same ten layers; one holds the other eighteen and could
    // take ten of them. The sum said 40 of 28.
    let same_ten = || (vec![(0, 10)], 10);
    assert_eq!(
        layers_carried([same_ten(), same_ten(), same_ten(), (vec![(10, 28)], 10)]),
        20
    );
    // The 70B's holders on 2026-10-25 at their ceilings — the card node's at
    // its face value, since the 80 its ceiling claimed was #344's defect: the
    // sum said all 80 layers.
    let seventy_b = [
        (vec![(0, 13), (43, 44), (73, 80)], 23),
        (vec![(0, 17)], 22),
        (vec![(13, 73)], 35),
        (vec![(17, 43), (44, 80)], 7),
    ];
    assert_eq!(layers_carried(seventy_b), 67);
    // Holders that could take what they hold carry every layer held, once.
    assert_eq!(
        layers_carried([(vec![(0, 50), (40, 80)], 80), (vec![(0, 80)], 80)]),
        80
    );
    // A's room goes where nobody else can serve: B holds 10..20, so A's ten
    // layers are 0..10.
    assert_eq!(
        layers_carried([(vec![(0, 20)], 10), (vec![(10, 20)], 10)]),
        20
    );
    // Nobody and no room carry nothing.
    assert_eq!(layers_carried(Vec::<(Vec<(u32, u32)>, u32)>::new()), 0);
    assert_eq!(layers_carried([(vec![(0, 10)], 0)]), 0);
}

#[test]
fn a_plan_past_a_peers_offer_is_recognised_and_one_inside_it_is_not() {
    let holders = qwen3_30b_holders();
    let local = NodeId([7; 32]);
    // The refused plan: every layer to the computer that offered none.
    assert!(super::plan_exceeds_offered_memory(
        &[segment(1, (0, 48))],
        &holders,
        &local
    ));
    // Inside every offer.
    assert!(!super::plan_exceeds_offered_memory(
        &[segment(2, (5, 7)), segment(3, (19, 24))],
        &holders,
        &local
    ));
    // Per COMPUTER, not per segment: two segments that each fit, together do not.
    assert!(super::plan_exceeds_offered_memory(
        &[segment(3, (19, 22)), segment(3, (33, 36))],
        &holders,
        &local
    ));
    // Unknown is never "no room".
    let mut unknown = holders.clone();
    unknown[0].max_hostable_layers_at_face_value = None;
    assert!(!super::plan_exceeds_offered_memory(
        &[segment(1, (0, 48))],
        &unknown,
        &local
    ));
    // This node's figure is room to ADD, not a total — never read as an offer.
    assert!(!super::plan_exceeds_offered_memory(
        &[segment(1, (0, 48))],
        &holders,
        &NodeId([1; 32])
    ));
}

/// `None` means UNKNOWN and must never exclude — an unreadable capability is
/// not evidence that a node is small, which is the distinction
/// [`max_hostable_layers`] exists to preserve.
#[test]
fn an_unknown_capacity_still_takes_the_whole_range() {
    let state = make_shared_state();
    let scheduler = PipelineScheduler::new(state);
    let mut only = simple_candidate(1, vec![(0, 48)]);
    only.max_hostable_layers = None;
    let segments = scheduler
        .greedy_assign(48, &[only], None, false, false, super::Purpose::Route)
        .unwrap();
    assert_eq!(segments.len(), 1, "unknown capacity must not fragment");
    assert_eq!(segments[0].layer_range, (0, 48));
}

#[test]
fn greedy_assign_multi_range_candidate() {
    // Test that a candidate with multiple non-contiguous ranges can
    // serve multiple pipeline segments for the same model.
    let state = make_shared_state();
    let scheduler = PipelineScheduler::new(state);

    // Candidate A: layers [0,2) and [10,14)
    // Candidate B: layers [2,10)
    let candidates = vec![
        NodeCandidate {
            node_id: NodeId([1u8; 32]),
            shard_id: ShardId {
                model_id: ModelId("test".into()),
                index: 0,
            },
            available_ranges: vec![(0, 2), (10, 14)],
            reach: super::ReachTier::Local,
            latency_ms: 0,
            load: 0.0,
            trust_score: 1.0,
            can_be_first: true,
            can_be_last: true,
            region_score: 1.0,
            est_tokens_per_sec: 0.0,
            layer_work: 1.0,
            experts_share: 0.0,
            guesses_only_in_a_flow: false,
            yields_without_the_drafter: Default::default(),
            activation_bytes_per_token: parallax::ACTIVATION_BYTES_PER_TOKEN as f32,
            observed_latency_ms_per_layer: None,
            observed_latency_timed_on: None,
            observed_fixed_ms_per_visit: None,
            observed_delegated_ms_per_layer: None,
            expected_attempts: 1.0,
            is_pool_member: false,
            gpu_vram_available_mb: None,
            max_hostable_layers: None,
            max_hostable_layers_at_face_value: None,
            max_hostable_layers_at_ceiling: None,
            observed_prompt_rate: None,
            observed_whole_prompt_floor_ms_per_layer_token: None,
            observed_tail_round: None,
            has_gpu: false,
            held_ranges: Vec::new(),
            ran_for_us: Vec::new(),
            published_room: None,
            cached_prefix_tokens: 0,
            split_openings: Vec::new(),
            cold_load_ms_per_layer: 0.0,
            load_waived_ms: 0.0,
            reply_tokens_at_most: None,
            reply_tokens_expected: None,
            split_tokens_per_round: None,
            split_tokens_per_round_far_tail: None,
            split_tokens_per_round_far_head: None,
            split_tokens_per_round_far_head_far_tail: None,
            split_tokens_per_round_led: None,
            ring: Default::default(),
            stated_ms_per_layer: None,
            fresh_run_layers: None,
            first_cut: 1,
            flow_cap: None,
            card_layers: None,
            processor_run_first: false,
            fresh_slice_offered: false,
            room_held_by_other_models: false,
            processor_tokens_per_sec: 0.0,
            range_weights: None,
            prompt_memory_refused: false,
            prompt_fit_counts_caches: false,
            memory_refused_this_request: false,
            goodput_bytes_per_sec: None,
        },
        NodeCandidate {
            node_id: NodeId([2u8; 32]),
            shard_id: ShardId {
                model_id: ModelId("test".into()),
                index: 1,
            },
            available_ranges: vec![(2, 10)],
            reach: super::ReachTier::DirectMeasured,
            latency_ms: 10,
            load: 0.0,
            trust_score: 0.8,
            can_be_first: false,
            can_be_last: false,
            region_score: 0.7,
            est_tokens_per_sec: 0.0,
            layer_work: 1.0,
            experts_share: 0.0,
            guesses_only_in_a_flow: false,
            yields_without_the_drafter: Default::default(),
            activation_bytes_per_token: parallax::ACTIVATION_BYTES_PER_TOKEN as f32,
            observed_latency_ms_per_layer: None,
            observed_latency_timed_on: None,
            observed_fixed_ms_per_visit: None,
            observed_delegated_ms_per_layer: None,
            expected_attempts: 1.0,
            is_pool_member: false,
            gpu_vram_available_mb: None,
            max_hostable_layers: None,
            max_hostable_layers_at_face_value: None,
            max_hostable_layers_at_ceiling: None,
            observed_prompt_rate: None,
            observed_whole_prompt_floor_ms_per_layer_token: None,
            observed_tail_round: None,
            has_gpu: false,
            held_ranges: Vec::new(),
            ran_for_us: Vec::new(),
            published_room: None,
            cached_prefix_tokens: 0,
            split_openings: Vec::new(),
            cold_load_ms_per_layer: 0.0,
            load_waived_ms: 0.0,
            reply_tokens_at_most: None,
            reply_tokens_expected: None,
            split_tokens_per_round: None,
            split_tokens_per_round_far_tail: None,
            split_tokens_per_round_far_head: None,
            split_tokens_per_round_far_head_far_tail: None,
            split_tokens_per_round_led: None,
            ring: Default::default(),
            stated_ms_per_layer: None,
            fresh_run_layers: None,
            first_cut: 1,
            flow_cap: None,
            card_layers: None,
            processor_run_first: false,
            fresh_slice_offered: false,
            room_held_by_other_models: false,
            processor_tokens_per_sec: 0.0,
            range_weights: None,
            prompt_memory_refused: false,
            prompt_fit_counts_caches: false,
            memory_refused_this_request: false,
            goodput_bytes_per_sec: None,
        },
    ];

    let segments = scheduler
        .greedy_assign(14, &candidates, None, false, false, super::Purpose::Route)
        .unwrap();
    // Should produce 3 segments: [0,2) on A, [2,10) on B, [10,14) on A
    assert_eq!(segments.len(), 3);
    assert_eq!(segments[0].layer_range, (0, 2));
    assert_eq!(segments[0].node_id, NodeId([1u8; 32]));
    assert_eq!(segments[1].layer_range, (2, 10));
    assert_eq!(segments[1].node_id, NodeId([2u8; 32]));
    assert_eq!(segments[2].layer_range, (10, 14));
    assert_eq!(segments[2].node_id, NodeId([1u8; 32]));

    // After merging, same-node contiguous segments collapse
    let merged = PipelineScheduler::merge_contiguous(segments);
    // A's [0,2) and [10,14) are NOT contiguous → no merge → still 3 segments
    assert_eq!(merged.len(), 3);
}

#[test]
fn prefers_lower_load_node() {
    // Two nodes with identical latency and trust but different load.
    // The scheduler should prefer the node with lower load.
    let state = make_shared_state();
    let local_id = state.identity.node_id().clone();
    let node_a = NodeId([10u8; 32]);
    let node_b = NodeId([11u8; 32]);

    let shards = vec![ShardInfo {
        index: 0,
        layer_range: (0, 16),
        size_bytes: 2_000_000_000,
        hash: [0u8; 32],
        tensors: vec![],
    }];
    let manifest = make_manifest("load-test", 16, shards);
    state.model_registry.register_manifest(manifest);

    // Both nodes hold shard 0
    let shard_id = ShardId {
        model_id: ModelId("load-test".into()),
        index: 0,
    };
    state
        .model_registry
        .record_shard_holder(shard_id.clone(), node_a.clone());
    state
        .model_registry
        .record_shard_holder(shard_id, node_b.clone());

    // Same latency and trust, but different load via active_request_count
    state.peer_registry.insert(
        node_a.clone(),
        PeerInfo {
            node_id: node_a.clone(),
            addresses: vec![],
            capability: None,
            last_seen: chrono::Utc::now(),
            latency_ms: Some(20),
            trust_score: 0.8,
            peer_id_bytes: None,
            ack_srtt_ms: None,
            active_request_count: 10, // high load
            first_seen: 0,
            verified_transaction_count: 0,
            is_lan_peer: false,
            goodput_bytes_per_sec: None,
            goodput_samples: 0,
        },
    );
    state.connected_node_ids.insert(node_a.clone());
    state.peer_registry.insert(
        node_b.clone(),
        PeerInfo {
            node_id: node_b.clone(),
            addresses: vec![],
            capability: None,
            last_seen: chrono::Utc::now(),
            latency_ms: Some(20),
            trust_score: 0.8,
            peer_id_bytes: None,
            ack_srtt_ms: None,
            active_request_count: 1, // low load
            first_seen: 0,
            verified_transaction_count: 0,
            is_lan_peer: false,
            goodput_bytes_per_sec: None,
            goodput_samples: 0,
        },
    );
    state.connected_node_ids.insert(node_b.clone());

    let scheduler = PipelineScheduler::new(state);
    let assignment = scheduler
        .assemble_pipeline(&ModelId("load-test".into()), &local_id)
        .unwrap();

    // Node B (low load) should be selected over Node A (high load)
    assert_eq!(assignment.segments.len(), 1);
    assert_eq!(assignment.segments[0].node_id, node_b);
}

/// Two-shard topology in which the local node holds only the first half of
/// the model: local + `node_b` cover layers 0..16, `node_c` covers 16..32.
///
/// This is the only shape where a tensor-parallel group is worth considering.
/// When the local node covers every layer it can serve alone, and pulling a
/// peer in can only add latency and a failure mode.
/// `detect_tp_groups` only forms a group for a segment assigned to US, so these
/// tests silently depend on the local node winning layers 0-16.
///
/// Asserted explicitly because when that premise broke on CI the failure read
/// `left: 0, right: 1` — true, and useless. It said nothing about the local node
/// having been outbid, which is what had actually happened.
fn assert_local_holds_the_first_segment(
    assignment: &crate::inference::scheduler::PipelineAssignment,
    local_id: &NodeId,
) {
    let first = assignment
        .segments
        .first()
        .expect("pipeline assembled no segments at all");
    assert_eq!(
        &first.node_id, local_id,
        "layers {:?} went to {} rather than the local node, so no tensor-parallel \
         group can form — the peer fixture is no longer slow enough to lose, or \
         local pricing has moved (gotcha #429)",
        first.layer_range, first.node_id
    );
}

/// A peer slow enough that **no machine can lose to it**, so local-versus-peer
/// selection in these tests is deterministic.
///
/// The local node is priced from `mem_bandwidth`, i.e. from whatever hardware
/// the test runs on, and the comparison is
/// `local_ms_per_layer = 1000 / (bw/4.4*0.75) / 32 = 187.5 / bw`. So a peer at
/// `t` tok/s costs `1000/t/32` ms per layer and the local node only loses below
/// `bw = 187.5 * t * 32 / 1000` GB/s.
///
/// **0.5 tok/s put that break-even at 3.0 GB/s and CI fell under it** — a shared
/// runner, under build load, on an unoptimised build that measures its own loop
/// rather than the memory (gotcha #427). It passed on both machines here and
/// failed on GitHub, which is the whole failure mode gotcha #429 describes: a
/// test that prices the local node is testing the machine it runs on, and
/// picking a *closer* threshold only moves where it breaks.
///
/// 0.01 tok/s puts the break-even at **0.06 GB/s**, and that is not merely a
/// distant threshold — it is unreachable. `measured_gbps` refuses to report
/// anything below **1.0 GB/s**, returning `None` for an implausible reading, and
/// `None` prices the local node at the `UNKNOWN_COMPUTE_MS` prior of 25 ms per
/// layer. So both arms are covered: a measurement that lands gives at worst
/// 187.5 ms per layer, and one that does not gives 25, against the peer's 3125.
/// The local node cannot lose, on any machine, in any build profile.
///
/// These tests are about tensor-parallel GROUPING; the pricing contest is
/// scenery, and it should be scenery that cannot fall over.
fn slow_peer_capability(node: &NodeId) -> crate::types::NodeCapability {
    crate::types::NodeCapability {
        issued_at_ms: 0,
        inference_held_because: None,
        coord: None,
        node_id: node.clone(),
        cpu: None,
        gpu: None,
        ram_total_mb: 16_384,
        ram_available_mb: 16_384,
        ram_model_budget_mb: None,
        ram_room_stood_mb: None,
        host_asked: None,
        apple_graphics: None,
        disk_available_mb: 100_000,
        bandwidth_mbps: 100.0,
        hosted_shards: Default::default(),
        max_contribution: crate::types::ContributionLevel::Moderate,
        part_upload_mbps: None,
        home_parts_unlimited: false,
        uptime_seconds: 3600,
        version: "0.1.0".into(),
        region: None,
        est_tokens_per_sec_7b: 0.01,
        os: None,
        observed_latencies: vec![],
        relay_capable: false,
        protocol_version: 0,
        features: 0,
        features_more: Default::default(),
        relay_reservations: vec![],
        anchor_mode: false,
        can_serve_inference: true,
        auto_manage: None,
        updates_itself: None,
        update_trouble: None,
        card_unread: None,
        last_run: None,
        storage: None,
        models_served: None,
        resident_layers: Vec::new(),
        worker_ends: Vec::new(),
        part_moves: Vec::new(),
        planned_runs: Vec::new(),
        rtt_minima: Vec::new(),
        context_ceiling_tokens: None,
        model_load_ms_per_gib: None,
        model_memory_ceiling_mb: None,
        machine_room_beside_card_mb: None,
        card_room_mb: None,
        card_budget_mb: None,
        processor_tokens_per_sec_7b: None,
    }
}

fn setup_tp_split_topology(
    state: &Arc<SharedState>,
    model_id: &str,
    node_b: &NodeId,
    node_b_is_lan: bool,
    node_b_latency_ms: u32,
) {
    let local_id = state.identity.node_id().clone();
    let node_c = NodeId([99u8; 32]);

    let shards = vec![
        ShardInfo {
            index: 0,
            layer_range: (0, 16),
            size_bytes: 2_000_000_000,
            hash: [0u8; 32],
            tensors: vec![],
        },
        ShardInfo {
            index: 1,
            layer_range: (16, 32),
            size_bytes: 2_000_000_000,
            hash: [1u8; 32],
            tensors: vec![],
        },
    ];
    state
        .model_registry
        .register_manifest(make_manifest(model_id, 32, shards));

    let shard0 = ShardId {
        model_id: ModelId(model_id.into()),
        index: 0,
    };
    let shard1 = ShardId {
        model_id: ModelId(model_id.into()),
        index: 1,
    };
    state
        .model_registry
        .record_shard_holder(shard0.clone(), local_id);
    state
        .model_registry
        .record_shard_holder(shard0, node_b.clone());
    state
        .model_registry
        .record_shard_holder(shard1, node_c.clone());

    for (node, is_lan, latency) in [
        (node_b.clone(), node_b_is_lan, node_b_latency_ms),
        (node_c, false, 50),
    ] {
        state.peer_registry.insert(
            node.clone(),
            PeerInfo {
                node_id: node.clone(),
                addresses: vec![],
                // Pinned rather than left `None`, so which node wins layers
                // 0-16 does not depend on the host's memory bandwidth.
                //
                // The local node is now priced from `mem_bandwidth`, which is a
                // real measurement of whatever machine the test runs on — and
                // an unoptimised build measures its own loop rather than the
                // memory (gotcha #427), so it reads ~5 GB/s here against ~30 in
                // release. A peer left at `None` falls back to
                // `UNKNOWN_COMPUTE_MS`, and against that prior the local node
                // won in a release build and lost in a debug one. These tests
                // are about TENSOR-PARALLEL GROUPING, not about who wins a
                // pricing contest, so the peer is given a speed slow enough
                // that the local node takes the segment on any machine.
                capability: Some(slow_peer_capability(&node)),
                last_seen: chrono::Utc::now(),
                latency_ms: Some(latency),
                trust_score: 0.9,
                peer_id_bytes: None,
                ack_srtt_ms: None,
                active_request_count: 0,
                first_seen: 0,
                verified_transaction_count: 0,
                is_lan_peer: is_lan,
                goodput_bytes_per_sec: None,
                goodput_samples: 0,
            },
        );
        state.connected_node_ids.insert(node);
    }
}

#[test]
fn no_tp_group_when_local_node_covers_every_layer() {
    // Regression (user bug report 2026-07-21 #1): a fully-replicated model on
    // two LAN peers used to form a tensor-parallel group anyway. The local
    // node could have answered alone; instead the request died with
    // "AllReduce timeout after 10s for layer 0" when the peer went quiet.
    // Full local coverage must take the single-local-segment fast path with
    // NO TP group — even with tensor parallelism explicitly enabled.
    let state = make_shared_state_with(|c| c.inference.tensor_parallel = true);
    let local_id = state.identity.node_id().clone();
    let node_b = NodeId([20u8; 32]);

    let shards = vec![ShardInfo {
        index: 0,
        layer_range: (0, 32),
        size_bytes: 4_000_000_000,
        hash: [0u8; 32],
        tensors: vec![],
    }];
    state
        .model_registry
        .register_manifest(make_manifest("tp-full-model", 32, shards));

    let shard_id = ShardId {
        model_id: ModelId("tp-full-model".into()),
        index: 0,
    };
    state
        .model_registry
        .record_shard_holder(shard_id.clone(), local_id.clone());
    state
        .model_registry
        .record_shard_holder(shard_id, node_b.clone());

    state.peer_registry.insert(
        node_b.clone(),
        PeerInfo {
            node_id: node_b.clone(),
            addresses: vec![],
            capability: None,
            last_seen: chrono::Utc::now(),
            latency_ms: Some(1),
            trust_score: 0.9,
            peer_id_bytes: None,
            ack_srtt_ms: None,
            active_request_count: 0,
            first_seen: 0,
            verified_transaction_count: 0,
            is_lan_peer: true,
            goodput_bytes_per_sec: None,
            goodput_samples: 0,
        },
    );
    state.connected_node_ids.insert(node_b);

    // Pinned, not `new`: this test is about tensor-parallel GROUPING, and
    // `node_b` above carries `capability: None` — an UNPRICED peer. Since
    // gotcha #479 an unpriced peer competes on the `UNKNOWN_COMPUTE_MS` prior
    // instead of being vetoed outright, and that prior beats a local node
    // below ~1.25 tok/s. A debug build measures its own loop rather than the
    // memory (gotcha #427) and reads ~0.85 tok/s here against ~5 in release,
    // so without the pin this test would assert a routing verdict that
    // depends on the build profile.
    let scheduler = PipelineScheduler::with_local_processor_speed(state, LOCAL_PROCESSOR_TPS);
    let assignment = scheduler
        .assemble_pipeline(&ModelId("tp-full-model".into()), &local_id)
        .unwrap();

    assert_eq!(assignment.segments.len(), 1);
    assert_eq!(assignment.segments[0].node_id, local_id);
    assert!(
        assignment.tp_groups.is_empty(),
        "local node holds every layer — no peer should be pulled into the request"
    );
}

#[test]
fn detects_tp_group_for_lan_peers_when_enabled() {
    let state = make_shared_state_with(|c| c.inference.tensor_parallel = true);
    let local_id = state.identity.node_id().clone();
    let node_b = NodeId([20u8; 32]);
    setup_tp_split_topology(&state, "tp-lan-model", &node_b, true, 1);

    let scheduler = PipelineScheduler::new(state);
    let assignment = scheduler
        .assemble_pipeline(&ModelId("tp-lan-model".into()), &local_id)
        .unwrap();

    assert_local_holds_the_first_segment(&assignment, &local_id);
    assert_eq!(assignment.tp_groups.len(), 1);
    assert_eq!(assignment.tp_groups[0].nodes.len(), 2);
    assert!(assignment.tp_groups[0].nodes.contains(&local_id));
    assert!(assignment.tp_groups[0].nodes.contains(&node_b));
    assert_eq!(assignment.tp_groups[0].layer_range, (0, 16));
}

#[test]
fn no_tp_group_when_tensor_parallel_disabled() {
    // Same topology as the test above, but with the default config. TP is
    // opt-in: per-layer AllReduce over Ethernet costs more than the compute
    // it splits for anything short of a large model on a very fast LAN.
    let state = make_shared_state();
    assert!(
        !state.config.inference.tensor_parallel,
        "tensor parallelism must default to off"
    );
    let local_id = state.identity.node_id().clone();
    let node_b = NodeId([20u8; 32]);
    setup_tp_split_topology(&state, "tp-off-model", &node_b, true, 1);

    let scheduler = PipelineScheduler::new(state);
    let assignment = scheduler
        .assemble_pipeline(&ModelId("tp-off-model".into()), &local_id)
        .unwrap();

    assert!(assignment.tp_groups.is_empty());
}

#[test]
fn no_tp_group_for_wan_peers() {
    // Even with TP enabled and a genuinely split model, a high-latency peer
    // is excluded — AllReduce round trips would dominate.
    let state = make_shared_state_with(|c| c.inference.tensor_parallel = true);
    let local_id = state.identity.node_id().clone();
    let node_b = NodeId([21u8; 32]);
    setup_tp_split_topology(&state, "wan-model", &node_b, false, 100);

    let scheduler = PipelineScheduler::new(state);
    let assignment = scheduler
        .assemble_pipeline(&ModelId("wan-model".into()), &local_id)
        .unwrap();

    assert!(assignment.tp_groups.is_empty());
}

#[test]
fn tp_group_from_low_latency_only() {
    // TP group should form when the peer has low measured latency but was NOT
    // discovered via mDNS (is_lan_peer = false).
    let state = make_shared_state_with(|c| c.inference.tensor_parallel = true);
    let local_id = state.identity.node_id().clone();
    let node_b = NodeId([22u8; 32]);
    setup_tp_split_topology(&state, "latency-tp-model", &node_b, false, 2);

    let scheduler = PipelineScheduler::new(state);
    let assignment = scheduler
        .assemble_pipeline(&ModelId("latency-tp-model".into()), &local_id)
        .unwrap();

    assert_local_holds_the_first_segment(&assignment, &local_id);
    assert_eq!(assignment.tp_groups.len(), 1);
    assert_eq!(assignment.tp_groups[0].nodes.len(), 2);
}

#[test]
fn tp_group_rank_of() {
    let group = TensorParallelGroup {
        nodes: vec![NodeId([1u8; 32]), NodeId([2u8; 32]), NodeId([3u8; 32])],
        layer_range: (0, 32),
        shard_ids: vec![],
    };
    assert_eq!(group.rank_of(&NodeId([1u8; 32])), Some(0));
    assert_eq!(group.rank_of(&NodeId([2u8; 32])), Some(1));
    assert_eq!(group.rank_of(&NodeId([3u8; 32])), Some(2));
    assert_eq!(group.rank_of(&NodeId([4u8; 32])), None);
    assert_eq!(group.tp_size(), 3);
}

#[test]
fn encrypted_pipeline_forces_local_first_and_last() {
    // With encrypted_pipeline=true, the local node MUST be assigned
    // both the first and last segments (boomerang topology).
    let state = make_shared_state();
    let local_id = state.identity.node_id().clone();
    let node_b = NodeId([30u8; 32]);

    // 3 shards: local has shard 0 + shard 2, remote has shard 1
    let shards = vec![
        ShardInfo {
            index: 0,
            layer_range: (0, 10),
            size_bytes: 1_000_000_000,
            hash: [0u8; 32],
            tensors: vec![],
        },
        ShardInfo {
            index: 1,
            layer_range: (10, 20),
            size_bytes: 1_000_000_000,
            hash: [0u8; 32],
            tensors: vec![],
        },
        ShardInfo {
            index: 2,
            layer_range: (20, 30),
            size_bytes: 1_000_000_000,
            hash: [0u8; 32],
            tensors: vec![],
        },
    ];
    let manifest = make_manifest("encrypted-model", 30, shards);
    state.model_registry.register_manifest(manifest);

    // Local node has first and last shards
    state.model_registry.record_shard_holder(
        ShardId {
            model_id: ModelId("encrypted-model".into()),
            index: 0,
        },
        local_id.clone(),
    );
    state.model_registry.record_shard_holder(
        ShardId {
            model_id: ModelId("encrypted-model".into()),
            index: 2,
        },
        local_id.clone(),
    );
    // Remote node has middle shard
    state.model_registry.record_shard_holder(
        ShardId {
            model_id: ModelId("encrypted-model".into()),
            index: 1,
        },
        node_b.clone(),
    );

    state.peer_registry.insert(
        node_b.clone(),
        PeerInfo {
            node_id: node_b.clone(),
            addresses: vec![],
            capability: None,
            last_seen: chrono::Utc::now(),
            latency_ms: Some(10),
            trust_score: 0.8,
            peer_id_bytes: None,
            ack_srtt_ms: None,
            active_request_count: 0,
            first_seen: 0,
            verified_transaction_count: 0,
            is_lan_peer: false,
            goodput_bytes_per_sec: None,
            goodput_samples: 0,
        },
    );
    state.connected_node_ids.insert(node_b.clone());

    // Enable encrypted pipeline for this model
    state
        .encrypted_pipeline_models
        .insert(ModelId("encrypted-model".into()), true);

    let scheduler = PipelineScheduler::new(state);
    let assignment = scheduler
        .assemble_pipeline(&ModelId("encrypted-model".into()), &local_id)
        .unwrap();

    // Pipeline should be: local [0,10) → remote [10,20) → local [20,30)
    assert_eq!(assignment.segments.len(), 3);
    assert_eq!(assignment.segments[0].node_id, local_id);
    assert_eq!(assignment.segments[0].layer_range, (0, 10));
    assert_eq!(assignment.segments[1].node_id, node_b);
    assert_eq!(assignment.segments[1].layer_range, (10, 20));
    assert_eq!(assignment.segments[2].node_id, local_id);
    assert_eq!(assignment.segments[2].layer_range, (20, 30));
}

#[test]
fn encrypted_pipeline_fails_without_first_shard() {
    // If the local node doesn't have shard 0, encrypted pipeline should fail.
    let state = make_shared_state();
    let local_id = state.identity.node_id().clone();
    let node_b = NodeId([31u8; 32]);

    let shards = vec![
        ShardInfo {
            index: 0,
            layer_range: (0, 16),
            size_bytes: 2_000_000_000,
            hash: [0u8; 32],
            tensors: vec![],
        },
        ShardInfo {
            index: 1,
            layer_range: (16, 32),
            size_bytes: 2_000_000_000,
            hash: [0u8; 32],
            tensors: vec![],
        },
    ];
    let manifest = make_manifest("enc-fail", 32, shards);
    state.model_registry.register_manifest(manifest);

    // Remote has both shards, local has neither
    state.model_registry.record_shard_holder(
        ShardId {
            model_id: ModelId("enc-fail".into()),
            index: 0,
        },
        node_b.clone(),
    );
    state.model_registry.record_shard_holder(
        ShardId {
            model_id: ModelId("enc-fail".into()),
            index: 1,
        },
        node_b.clone(),
    );

    state.peer_registry.insert(
        node_b.clone(),
        PeerInfo {
            node_id: node_b.clone(),
            addresses: vec![],
            capability: None,
            last_seen: chrono::Utc::now(),
            latency_ms: Some(10),
            trust_score: 0.8,
            peer_id_bytes: None,
            ack_srtt_ms: None,
            active_request_count: 0,
            first_seen: 0,
            verified_transaction_count: 0,
            is_lan_peer: false,
            goodput_bytes_per_sec: None,
            goodput_samples: 0,
        },
    );
    state.connected_node_ids.insert(node_b.clone());

    state
        .encrypted_pipeline_models
        .insert(ModelId("enc-fail".into()), true);

    let scheduler = PipelineScheduler::new(state);
    let result = scheduler.assemble_pipeline(&ModelId("enc-fail".into()), &local_id);

    assert!(result.is_err());
    let err_msg = format!("{}", result.unwrap_err());
    assert!(
        err_msg.contains("first part"),
        "Error should name the model's first part (shard 0): {err_msg}"
    );
}

#[test]
fn parallax_flag_picks_low_latency_peer_end_to_end() {
    // Integration: flag enabled → scheduler uses parallax routing and picks
    // the lower-latency peer when two remotes both cover all layers.
    let mut config = Config::default();
    config.inference.parallax_routing = true;
    let identity = Identity::generate();
    let temp = tempfile::tempdir().unwrap();
    let db = Database::open(temp.path()).unwrap();
    let executor = Arc::new(Mutex::new(ModelExecutor::new()));
    let (state, _, _) = SharedState::new(config, identity, db, executor, None);
    state.shares_enough_to_use_the_swarm();
    let local_id = state.identity.node_id().clone();

    let shards = vec![ShardInfo {
        index: 0,
        layer_range: (0, 32),
        size_bytes: 4_000_000_000,
        hash: [0u8; 32],
        tensors: vec![],
    }];
    let manifest = make_manifest("test-model", 32, shards);
    state.model_registry.register_manifest(manifest);

    let slow = NodeId([2u8; 32]);
    let fast = NodeId([3u8; 32]);
    state.model_registry.record_shard_holder(
        ShardId {
            model_id: ModelId("test-model".into()),
            index: 0,
        },
        slow.clone(),
    );
    state.model_registry.record_shard_holder(
        ShardId {
            model_id: ModelId("test-model".into()),
            index: 0,
        },
        fast.clone(),
    );

    state.peer_registry.insert(
        slow.clone(),
        PeerInfo {
            node_id: slow.clone(),
            addresses: vec![],
            capability: None,
            last_seen: chrono::Utc::now(),
            latency_ms: Some(200),
            trust_score: 0.8,
            peer_id_bytes: None,
            ack_srtt_ms: None,
            active_request_count: 0,
            first_seen: 0,
            verified_transaction_count: 0,
            is_lan_peer: false,
            goodput_bytes_per_sec: None,
            goodput_samples: 0,
        },
    );
    state.connected_node_ids.insert(slow.clone());
    state.peer_registry.insert(
        fast.clone(),
        PeerInfo {
            node_id: fast.clone(),
            addresses: vec![],
            capability: None,
            last_seen: chrono::Utc::now(),
            latency_ms: Some(10),
            trust_score: 0.8,
            peer_id_bytes: None,
            ack_srtt_ms: None,
            active_request_count: 0,
            first_seen: 0,
            verified_transaction_count: 0,
            is_lan_peer: false,
            goodput_bytes_per_sec: None,
            goodput_samples: 0,
        },
    );
    state.connected_node_ids.insert(fast.clone());

    let scheduler = PipelineScheduler::new(state);
    let assignment = scheduler
        .assemble_pipeline(&ModelId("test-model".into()), &local_id)
        .unwrap();
    assert_eq!(assignment.segments.len(), 1);
    assert_eq!(assignment.segments[0].node_id, fast);
}

#[test]
fn peer_segment_latency_ema_math() {
    // Verify the EMA formula: new = 0.3 * sample + 0.7 * old.
    let state = make_shared_state();
    let node = NodeId([7u8; 32]);
    mark_model_warm(&state, &node);
    // First sample: 20 ms over 4 layers → 5 ms/layer. No prior → EMA = 5.
    state.record_peer_segment_latency(
        &node,
        &speed_test_model(),
        crate::daemon::state::WorkKind::Decode,
        20,
        4,
        0,
        None,
        true,
    );
    let v1 = state
        .observed_latency_ms_per_layer(&node, &speed_test_model())
        .unwrap();
    assert!((v1 - 5.0).abs() < 1e-5, "first sample EMA = {v1}");
    // Second sample: 40 ms over 4 layers → 10 ms/layer. EMA = 0.3*10 + 0.7*5 = 6.5.
    state.record_peer_segment_latency(
        &node,
        &speed_test_model(),
        crate::daemon::state::WorkKind::Decode,
        40,
        4,
        0,
        None,
        true,
    );
    let v2 = state
        .observed_latency_ms_per_layer(&node, &speed_test_model())
        .unwrap();
    assert!((v2 - 6.5).abs() < 1e-5, "second sample EMA = {v2}");
    // Width-normalised: a 2-layer segment at 20 ms → 10 ms/layer.
    state.record_peer_segment_latency(
        &node,
        &speed_test_model(),
        crate::daemon::state::WorkKind::Decode,
        20,
        2,
        0,
        None,
        true,
    );
    let v3 = state
        .observed_latency_ms_per_layer(&node, &speed_test_model())
        .unwrap();
    // EMA = 0.3*10 + 0.7*6.5 = 7.55.
    assert!((v3 - 7.55).abs() < 1e-5, "third sample EMA = {v3}");
    // Zero-layer guard: no panic, no update.
    state.record_peer_segment_latency(
        &node,
        &speed_test_model(),
        crate::daemon::state::WorkKind::Decode,
        100,
        0,
        0,
        None,
        true,
    );
    let v4 = state
        .observed_latency_ms_per_layer(&node, &speed_test_model())
        .unwrap();
    assert!((v4 - 7.55).abs() < 1e-5, "zero-layer update = {v4}");
    // Unknown peer: None.
    let unknown = NodeId([8u8; 32]);
    assert!(state
        .observed_latency_ms_per_layer(&unknown, &speed_test_model())
        .is_none());
}

/// #250: a peer timed on one model is unmeasured for another — neither its
/// price nor its deadline comes from the first model's layers.
#[test]
fn a_peer_measured_on_one_model_is_unmeasured_for_another() {
    let state = make_shared_state();
    let node = NodeId([21u8; 32]);
    mark_model_warm(&state, &node);
    for _ in 0..2 {
        state.record_peer_segment_latency(
            &node,
            &speed_test_model(),
            crate::daemon::state::WorkKind::Decode,
            20,
            4,
            0,
            None,
            true,
        );
    }
    let other = ModelId("a-much-larger-model".into());
    assert!(state
        .observed_latency_ms_per_layer(&node, &speed_test_model())
        .is_some());
    assert!(state.observed_latency_ms_per_layer(&node, &other).is_none());
    assert!(state
        .predict_segment_ms(&node, &other, crate::daemon::state::WorkKind::Decode, 4, 0)
        .is_none());
}

// ---------------------------------------------------------------------------
// Reachability tier + cost-based segment selection.
//
// Both pin behaviour that was found wrong on 2026-08-01 against a live swarm.
// ---------------------------------------------------------------------------

fn cost_cand(
    byte: u8,
    ranges: Vec<(u32, u32)>,
    reach: super::ReachTier,
    latency_ms: u32,
    load: f32,
    ms_per_layer: Option<f32>,
) -> NodeCandidate {
    NodeCandidate {
        node_id: NodeId([byte; 32]),
        shard_id: ShardId {
            model_id: ModelId("m".into()),
            index: 0,
        },
        available_ranges: ranges,
        reach,
        latency_ms,
        load,
        trust_score: 1.0,
        can_be_first: true,
        can_be_last: true,
        region_score: 1.0,
        est_tokens_per_sec: 0.0,
        layer_work: 1.0,
        experts_share: 0.0,
        guesses_only_in_a_flow: false,
        yields_without_the_drafter: Default::default(),
        activation_bytes_per_token: parallax::ACTIVATION_BYTES_PER_TOKEN as f32,
        observed_latency_ms_per_layer: ms_per_layer,
        observed_latency_timed_on: None,
        observed_fixed_ms_per_visit: None,
        observed_delegated_ms_per_layer: None,
        expected_attempts: 1.0,
        is_pool_member: false,
        gpu_vram_available_mb: None,
        max_hostable_layers: None,
        max_hostable_layers_at_face_value: None,
        max_hostable_layers_at_ceiling: None,
        observed_prompt_rate: None,
        observed_whole_prompt_floor_ms_per_layer_token: None,
        observed_tail_round: None,
        has_gpu: false,
        held_ranges: Vec::new(),
        ran_for_us: Vec::new(),
        published_room: None,
        cached_prefix_tokens: 0,
        split_openings: Vec::new(),
        cold_load_ms_per_layer: 0.0,
        load_waived_ms: 0.0,
        reply_tokens_at_most: None,
        reply_tokens_expected: None,
        split_tokens_per_round: None,
        split_tokens_per_round_far_tail: None,
        split_tokens_per_round_far_head: None,
        split_tokens_per_round_far_head_far_tail: None,
        split_tokens_per_round_led: None,
        ring: Default::default(),
        stated_ms_per_layer: None,
        fresh_run_layers: None,
        first_cut: 1,
        flow_cap: None,
        card_layers: None,
        processor_run_first: false,
        fresh_slice_offered: false,
        room_held_by_other_models: false,
        processor_tokens_per_sec: 0.0,
        range_weights: None,
        prompt_memory_refused: false,
        prompt_fit_counts_caches: false,
        memory_refused_this_request: false,
        goodput_bytes_per_sec: None,
    }
}

/// The documented guarantee — "a directly-connected holder always outranks a
/// relayed one" — used to be an additive 150ms penalty, which a 570ms direct
/// peer defeated. As an ordering key it holds for any latency at all.
#[test]
fn a_direct_holder_outranks_a_relayed_one_at_any_latency() {
    assert!(super::ReachTier::DirectMeasured < super::ReachTier::RelayedMeasured);
    assert!(super::ReachTier::DirectUnmeasured < super::ReachTier::RelayedMeasured);
    assert!(super::ReachTier::Local < super::ReachTier::DirectMeasured);

    // The live shape: a relay-only peer we never timed vs a measured direct
    // peer at 570 ms. Under the old additive penalty the relayed peer scored
    // 100 + 150 = 250 and won.
    let mut v = [
        cost_cand(
            1,
            vec![(0, 8)],
            super::ReachTier::RelayedUnmeasured,
            450,
            0.0,
            None,
        ),
        cost_cand(
            2,
            vec![(0, 8)],
            super::ReachTier::DirectMeasured,
            570,
            0.0,
            None,
        ),
    ];
    v.sort_by(|a, b| {
        a.reach
            .cmp(&b.reach)
            .then_with(|| a.latency_ms.cmp(&b.latency_ms))
    });
    assert_eq!(
        v[0].node_id,
        NodeId([2u8; 32]),
        "the measured direct peer must rank first despite being slower"
    );
}

/// An unmeasured peer must not be treated as better than a measured mediocre
/// one. The old `unwrap_or(100)` made "we know nothing" score better than most
/// real peers.
#[test]
fn an_unmeasured_peer_ranks_behind_a_measured_one_in_its_tier() {
    assert!(super::ReachTier::DirectMeasured < super::ReachTier::DirectUnmeasured);
    assert!(super::ReachTier::RelayedMeasured < super::ReachTier::RelayedUnmeasured);
    // The old default was a flat 100ms, which flattered an unknown peer over
    // most measured ones. Compare against a mid-range real peer rather than
    // the literal, so this reads as the property it is defending.
    let typical_measured_peer_ms: u32 = 100;
    assert!(
        super::UNMEASURED_PEER_LATENCY_MS > typical_measured_peer_ms,
        "an unknown peer must not be assumed faster than a typical real one"
    );
}

/// The reported defect: `load` is a whole-request integer compared BEFORE
/// latency, so one in-flight request on a 4ms LAN peer diverted the segment to
/// a peer 100x further away.
#[test]
fn one_busy_request_does_not_divert_a_segment_to_a_far_peer() {
    let lan_busy = cost_cand(
        1,
        vec![(0, 8)],
        super::ReachTier::DirectMeasured,
        4,
        1.0, // one request in flight
        Some(20.0),
    );
    let far_idle = cost_cand(
        2,
        vec![(0, 8)],
        super::ReachTier::DirectMeasured,
        411,
        0.0,
        Some(20.0),
    );

    let lan = PipelineScheduler::estimated_cost_per_layer(&lan_busy, (0, 8), 0, 32, None);
    let far = PipelineScheduler::estimated_cost_per_layer(&far_idle, (0, 8), 0, 32, None);
    assert!(
        lan < far,
        "a busy 4ms peer should still beat an idle 411ms one (lan={lan}, far={far})"
    );
}

/// Load must still matter — it is a real penalty, just not one that outranks
/// everything. A heavily loaded peer loses to an equally-distant idle one.
#[test]
fn load_still_penalises_a_peer_when_distance_is_equal() {
    let busy = cost_cand(
        1,
        vec![(0, 8)],
        super::ReachTier::DirectMeasured,
        10,
        4.0,
        Some(20.0),
    );
    let idle = cost_cand(
        2,
        vec![(0, 8)],
        super::ReachTier::DirectMeasured,
        10,
        0.0,
        Some(20.0),
    );
    assert!(
        PipelineScheduler::estimated_cost_per_layer(&idle, (0, 8), 0, 32, None)
            < PipelineScheduler::estimated_cost_per_layer(&busy, (0, 8), 0, 32, None),
        "at equal distance the idle peer must win"
    );
}

/// A wide segment amortises its round trip; a narrow one cannot. This is what
/// lets coverage and latency be priced against each other instead of ranked.
#[test]
fn wider_coverage_amortises_a_distant_peers_round_trip() {
    let far_wide = cost_cand(
        1,
        vec![(0, 32)],
        super::ReachTier::DirectMeasured,
        400,
        0.0,
        Some(5.0),
    );
    let far_narrow = cost_cand(
        2,
        vec![(0, 2)],
        super::ReachTier::DirectMeasured,
        400,
        0.0,
        Some(5.0),
    );
    let wide = PipelineScheduler::estimated_cost_per_layer(&far_wide, (0, 32), 0, 32, None);
    let narrow = PipelineScheduler::estimated_cost_per_layer(&far_narrow, (0, 2), 0, 32, None);
    assert!(
        wide < narrow,
        "32 layers should amortise the RTT better than 2 (wide={wide}, narrow={narrow})"
    );
}

/// A genuinely faster peer wins when everything else is equal — the measured
/// per-layer cost has to actually count for something.
#[test]
fn a_faster_peer_wins_at_equal_distance_and_load() {
    let fast = cost_cand(
        1,
        vec![(0, 8)],
        super::ReachTier::DirectMeasured,
        10,
        0.0,
        Some(2.0),
    );
    let slow = cost_cand(
        2,
        vec![(0, 8)],
        super::ReachTier::DirectMeasured,
        10,
        0.0,
        Some(200.0),
    );
    assert!(
        PipelineScheduler::estimated_cost_per_layer(&fast, (0, 8), 0, 32, None)
            < PipelineScheduler::estimated_cost_per_layer(&slow, (0, 8), 0, 32, None)
    );
}

/// FUTURE_WORK #10, 2026-10-10. Greedy plans every split whose holders OVERLAP
/// (the priced search uses whole ranges only), and it priced a spare it had
/// never used on the speed the spare ADVERTISED, with nothing for reading the
/// layers in — so a conversation's second turn left the warm peer that served
/// the first (and holds its prompt) for a cold spare. The rig's own figures:
/// the warm peer measured at 7.08 ms a layer, the spare advertising 4.92 tok/s
/// (6.35 ms a layer), both loading at ~752 ms a layer.
#[test]
fn greedy_keeps_a_segment_on_the_warm_holder_over_a_cold_spare() {
    let state = make_shared_state();
    let local = state.identity.node_id().clone();
    let scheduler = PipelineScheduler::new(state);
    let mut head = simple_candidate(9, vec![(0, 21)]);
    head.node_id = local;
    head.can_be_last = false;
    let mut warm = cost_cand(
        1,
        vec![(3, 28)],
        super::ReachTier::DirectMeasured,
        1,
        0.0,
        Some(7.08),
    );
    warm.can_be_first = false;
    warm.held_ranges = vec![crate::inference::process_pool::HeldRange {
        range: (21, 28),
        releasable_layers: 0,
        serves_slices: false,
        card_layers: None,
    }];
    warm.cold_load_ms_per_layer = 752.0;
    let mut spare = cost_cand(
        2,
        vec![(3, 28)],
        super::ReachTier::DirectMeasured,
        2,
        0.0,
        None,
    );
    spare.can_be_first = false;
    spare.est_tokens_per_sec = 4.92;
    spare.cold_load_ms_per_layer = 752.0;

    let segments = scheduler
        .greedy_assign(
            28,
            &[head, warm, spare],
            None,
            false,
            false,
            super::Purpose::Route,
        )
        .expect("a route exists");
    let tail = segments.last().unwrap();
    assert_eq!(tail.layer_range, (21, 28));
    assert_eq!(
        tail.node_id,
        NodeId([1; 32]),
        "the warm holder keeps the segment; the spare would first load 7 layers"
    );
}

/// Head and two WARM peers that could take layers 21-28: what greedy plans for
/// the conversation's next turn. `holder` stored its opening last turn;
/// `other` advertises more speed and holds another conversation's. Listed
/// first so a tie goes to it.
fn greedy_next_turn(other_ms_per_layer: f32, other_has_gpu: bool) -> NodeId {
    let state = make_shared_state();
    let local = state.identity.node_id().clone();
    let scheduler = PipelineScheduler::new(state);
    let mut head = simple_candidate(9, vec![(0, 21)]);
    head.node_id = local;
    head.can_be_last = false;
    let warm = |byte: u8, ms: f32| {
        let mut c = cost_cand(
            byte,
            vec![(3, 28)],
            super::ReachTier::DirectMeasured,
            1,
            0.0,
            Some(ms),
        );
        c.can_be_first = false;
        c.held_ranges = vec![crate::inference::process_pool::HeldRange {
            range: (21, 28),
            releasable_layers: 0,
            serves_slices: false,
            card_layers: None,
        }];
        c.cold_load_ms_per_layer = 752.0;
        c
    };
    let mut other = warm(2, other_ms_per_layer);
    other.has_gpu = other_has_gpu;
    let mut holder = warm(1, 7.08);
    holder.split_openings = vec![((21, 28), 2_240)];
    let segments = scheduler
        .greedy_assign(
            28,
            &[head, other, holder],
            Some(2_306),
            false,
            false,
            super::Purpose::Route,
        )
        .expect("a route exists");
    let tail = segments.last().unwrap();
    assert_eq!(tail.layer_range, (21, 28));
    tail.node_id.clone()
}

/// FUTURE_WORK #10's residual, on the fallback that plans every split whose
/// holders overlap: two warm peers of the same class, and the one holding the
/// conversation's opening gets its next turn — the other, advertising 6.35 ms
/// a layer against the holder's measured 7.08, would read 2,306 tokens again.
#[test]
fn greedy_sends_the_next_turn_to_the_warm_peer_holding_its_opening() {
    assert_eq!(greedy_next_turn(6.35, false), NodeId([1; 32]));
}

/// A held opening is a price, never a pin: a card eight times faster reads the
/// whole prompt in less than the processor holder takes for what it still has
/// to do. A credit priced against a model that charges nobody for the prompt
/// would have kept the turn on the holder.
#[test]
fn greedy_does_not_keep_a_turn_on_a_holder_a_card_outpaces() {
    assert_eq!(greedy_next_turn(0.8, true), NodeId([2; 32]));
}

// ---------------------------------------------------------------------------
// Whole-model delegation: handing a model to a peer instead of falling back to
// the local CPU. See `delegation_target` for why this is a two-way choice
// rather than a price fed into the routing search.
// ---------------------------------------------------------------------------

/// A peer that could plausibly take a delegated model: nearby, measured,
/// trusted, holds everything, and advertises a roomy GPU.
fn willing_peer(byte: u8, layers: u32) -> NodeCandidate {
    let mut c = cost_cand(
        byte,
        vec![(0, layers)],
        super::ReachTier::DirectMeasured,
        5,
        0.0,
        None,
    );
    c.gpu_vram_available_mb = Some(24_000);
    c
}

const LAYERS: u32 = 28;
/// A model needing 4 GB, against peers advertising 24 GB free.
const MODEL_MB: u64 = 4_000;

fn local_id() -> NodeId {
    NodeId([0xAA; 32])
}

fn local_full_coverage() -> NodeCandidate {
    let mut c = cost_cand(
        0xAA,
        vec![(0, LAYERS)],
        super::ReachTier::Local,
        0,
        0.0,
        None,
    );
    c.node_id = local_id();
    c
}

#[test]
fn a_full_gpu_hands_the_model_to_a_nearby_peer() {
    let cands = vec![local_full_coverage(), willing_peer(0xBB, LAYERS)];
    let picked = super::delegation_target(
        &cands,
        &super::DelegationInput {
            local_node_id: &local_id(),
            num_layers: LAYERS,
            layers_to_assign: LAYERS,
            local_serves_on_cpu: true,
            model_vram_mb: MODEL_MB,
            local_cpu_tokens_per_sec: 0.0,
            prompt_tokens: None,
        },
        super::Purpose::Route,
    );
    assert_eq!(
        picked.map(|c| c.node_id.clone()),
        Some(NodeId([0xBB; 32])),
        "a model that does not fit our GPU should go to a peer whose GPU it fits"
    );
}

/// The condition that decides everything. A node that is not CPU-bound for
/// lack of VRAM — its GPU fits the model, or it has no usable GPU, or the user
/// asked for the CPU, or we simply could not tell — keeps the request. See
/// `ModelProcessPool::is_cpu_bound_for_lack_of_vram`.
#[test]
fn a_healthy_local_gpu_keeps_the_request_here() {
    let cands = vec![local_full_coverage(), willing_peer(0xBB, LAYERS)];
    assert!(
        super::delegation_target(
            &cands,
            &super::DelegationInput {
                local_node_id: &local_id(),
                num_layers: LAYERS,
                layers_to_assign: LAYERS,
                local_serves_on_cpu: false,
                model_vram_mb: MODEL_MB,
                local_cpu_tokens_per_sec: 0.0,
                prompt_tokens: None
            },
            super::Purpose::Route,
        )
        .is_none(),
        "a node that is not CPU-bound for lack of VRAM must not delegate"
    );
}

/// **The failure that caused the previous attempt to be reverted.** A machine
/// holding the model sent the whole request to another country while a peer
/// 5 ms away was available: five minutes, then failure. Distance is now a hard
/// bound, not a term in a score that something else can outweigh.
#[test]
fn a_distant_peer_is_never_handed_the_model() {
    let mut far = willing_peer(0xBB, LAYERS);
    far.latency_ms = super::DELEGATE_MAX_LATENCY_MS + 1;
    let cands = vec![local_full_coverage(), far];
    assert!(
        super::delegation_target(
            &cands,
            &super::DelegationInput {
                local_node_id: &local_id(),
                num_layers: LAYERS,
                layers_to_assign: LAYERS,
                local_serves_on_cpu: true,
                model_vram_mb: MODEL_MB,
                local_cpu_tokens_per_sec: 0.0,
                prompt_tokens: None
            },
            super::Purpose::Route,
        )
        .is_none(),
        "a peer beyond the latency bound must never be delegated to"
    );
}

/// The bound must admit the fleet this actually runs on. Until 2026-08-31 it
/// was 200 ms, chosen to mean "LAN or metro" — and on a swarm whose only GPU
/// peer sits at ~600 ms that made the whole feature unreachable, which is the
/// same way the original 50 ms value failed, one order of magnitude out.
///
/// Measured on that peer: a whole-model generation (the delegation shape) ran
/// at 21-25 tok/s where this node's own processor fallback does 9-10, so
/// delegating across ~600 ms was ~2.3x better than keeping the request. The
/// asserted latency here is that real peer's.
#[test]
fn a_peer_a_continent_away_is_still_worth_delegating_to() {
    let mut wan = willing_peer(0xBB, LAYERS);
    wan.latency_ms = 600;
    let cands = vec![local_full_coverage(), wan];
    assert_eq!(
        super::delegation_target(
            &cands,
            &super::DelegationInput {
                local_node_id: &local_id(),
                num_layers: LAYERS,
                layers_to_assign: LAYERS,
                local_serves_on_cpu: true,
                model_vram_mb: MODEL_MB,
                local_cpu_tokens_per_sec: 0.0,
                prompt_tokens: None
            },
            super::Purpose::Route,
        )
        .map(|c| c.node_id.clone()),
        Some(NodeId([0xBB; 32])),
        "a 600 ms GPU peer measured 2.3x faster than the local processor fallback \
         and must not be excluded by the distance bound"
    );
}

/// **The reported failure (2026-09-05).** A peer that looks fast on the decode
/// metric and is catastrophic on prefill must not be handed a long prompt.
///
/// `est_tokens_per_sec` is a memory-bandwidth estimate of how fast a machine
/// WRITES tokens. Prefill is compute-bound and its hardware spread is ~55x
/// against decode's ~6x, so on a long prompt the old gate compared machines on
/// the wrong axis. Live: an Apple M4 advertising 14.82 tok/s against a local
/// 6.46 cleared the processor branch twice and took 5-6 minutes to the first
/// token, while the routing search had priced it at ~234 minutes of prefill and
/// avoided it.
#[test]
fn a_peer_that_is_slow_at_reading_the_prompt_is_not_handed_a_long_one() {
    let mut slow_prefill = willing_peer(0xBB, LAYERS);
    slow_prefill.gpu_vram_available_mb = None; // processor-only, like the M4
    slow_prefill.est_tokens_per_sec = 14.82; // flattering decode figure
                                             // Measured: this peer is dreadful at reading a prompt —
                                             // ms a layer and token: 12,000 tokens over 32 layers, 13 min.
    slow_prefill.observed_prompt_rate = Some(crate::daemon::state::PromptRate::exactly(2.0));

    let mut local = local_full_coverage();
    local.est_tokens_per_sec = 6.46;
    local.observed_prompt_rate = Some(crate::daemon::state::PromptRate::exactly(0.16)); // the same prompt in a minute

    let cands = vec![local, slow_prefill];
    assert!(
        super::delegation_target(
            &cands,
            &super::DelegationInput {
                local_node_id: &local_id(),
                num_layers: LAYERS,
                layers_to_assign: LAYERS,
                local_serves_on_cpu: true,
                model_vram_mb: MODEL_MB,
                local_cpu_tokens_per_sec: 6.46,
                prompt_tokens: Some(12_000)
            },
            super::Purpose::Route,
        )
        .is_none(),
        "a peer priced slower than us for this prompt must not be delegated to, \
         however good its decode figure looks"
    );
}

/// The control. The same peer, the same flattering decode figure — but a SHORT
/// prompt, where prefill is not what dominates. It must still be delegated to,
/// or the gate has simply been turned off.
#[test]
fn a_short_prompt_still_goes_to_the_faster_processor() {
    let mut peer = willing_peer(0xBB, LAYERS);
    peer.gpu_vram_available_mb = None;
    peer.est_tokens_per_sec = 14.82;
    peer.observed_prompt_rate = Some(crate::daemon::state::PromptRate::exactly(0.16));

    let mut local = local_full_coverage();
    local.est_tokens_per_sec = 6.46;
    local.observed_prompt_rate = Some(crate::daemon::state::PromptRate::exactly(0.16));

    let cands = vec![local, peer];
    assert_eq!(
        super::delegation_target(
            &cands,
            &super::DelegationInput {
                local_node_id: &local_id(),
                num_layers: LAYERS,
                layers_to_assign: LAYERS,
                local_serves_on_cpu: true,
                model_vram_mb: MODEL_MB,
                local_cpu_tokens_per_sec: 6.46,
                prompt_tokens: Some(16)
            },
            super::Purpose::Route,
        )
        .map(|c| c.node_id.clone()),
        Some(NodeId([0xBB; 32])),
        "a genuinely faster machine must still get a short request"
    );
}

/// A peer nobody has measured is not evidence of anything. Refusing on missing
/// information would strand this node on its processor beside a machine that
/// may well be faster — the failure `delegation_target` exists to fix.
#[test]
fn an_unmeasured_peer_is_still_tried() {
    let mut peer = willing_peer(0xBB, LAYERS);
    peer.observed_prompt_rate = None;
    let cands = vec![local_full_coverage(), peer];
    assert_eq!(
        super::delegation_target(
            &cands,
            &super::DelegationInput {
                local_node_id: &local_id(),
                num_layers: LAYERS,
                layers_to_assign: LAYERS,
                local_serves_on_cpu: true,
                model_vram_mb: MODEL_MB,
                local_cpu_tokens_per_sec: 0.0,
                prompt_tokens: Some(12_000)
            },
            super::Purpose::Route,
        )
        .map(|c| c.node_id.clone()),
        Some(NodeId([0xBB; 32])),
        "unknown must not exclude — the first request is what produces the \
         measurement that would stop the second"
    );
}

/// Privacy's cost is REPORTED and never acted on — but the figure has to be
/// right, or the notice is noise. Keeping the two end layers on a machine that
/// is slow at reading a prompt must price as a real addition.
#[test]
fn keeping_the_ends_local_prices_as_a_real_cost_on_a_long_prompt() {
    let mut peer = willing_peer(0xBB, LAYERS);
    peer.observed_prompt_rate = Some(crate::daemon::state::PromptRate::exactly(0.016)); // a fast card, ms a layer and token

    let mut local = local_full_coverage();
    // A processor that is dreadful at reading a prompt — the reported shape.
    local.observed_prompt_rate = Some(crate::daemon::state::PromptRate::exactly(1.5));

    let cands = vec![local, peer.clone()];
    let extra = super::privacy_cost_ms(&peer, &cands, &local_id(), LAYERS, Some(10_000))
        .expect("both sides are priceable");
    assert!(
        extra > 0.0,
        "holding the first and last layers on a slow processor must cost \
         something against handing the whole model to the card, not nothing"
    );
}

/// The control: when the local machine reads a prompt as fast as the peer,
/// privacy is nearly free and must not produce a notice.
#[test]
fn privacy_is_not_reported_as_expensive_when_it_is_cheap() {
    let mut peer = willing_peer(0xBB, LAYERS);
    peer.observed_prompt_rate = Some(crate::daemon::state::PromptRate::exactly(0.016));

    let mut local = local_full_coverage();
    local.observed_prompt_rate = Some(crate::daemon::state::PromptRate::exactly(0.016));

    let cands = vec![local, peer.clone()];
    let extra = super::privacy_cost_ms(&peer, &cands, &local_id(), LAYERS, Some(10_000))
        .expect("priceable");
    assert!(
        extra < super::PRIVACY_COST_REPORT_MS,
        "an equally fast local machine must not trigger a notice — got {extra}"
    );
}

/// A short prompt cannot be priced into a privacy warning, and a model too
/// small to have a middle has no boomerang to price at all.
#[test]
fn there_is_nothing_to_report_without_a_prompt_or_a_middle() {
    let peer = willing_peer(0xBB, LAYERS);
    let cands = vec![local_full_coverage(), peer.clone()];
    assert!(super::privacy_cost_ms(&peer, &cands, &local_id(), LAYERS, None).is_none());
    assert!(super::privacy_cost_ms(&peer, &cands, &local_id(), LAYERS, Some(0)).is_none());
    assert!(super::privacy_cost_ms(&peer, &cands, &local_id(), 2, Some(10_000)).is_none());
}

/// Widening the bound must not change WHICH peer wins when several qualify.
/// `candidates` arrives sorted nearest-first, so a distant peer can only ever
/// be a fallback — that ordering is what makes raising the ceiling safe, and
/// it is the property the 2026-08-03 revert (`cbbed678`) existed to protect.
#[test]
fn a_nearer_peer_still_wins_over_a_distant_one() {
    // NOT 0xAA — that is `local_id()`, and the local node is never its own
    // delegate, which is what the first cut of this test tripped over.
    let mut near = willing_peer(0xCC, LAYERS);
    near.latency_ms = 5;
    let mut far = willing_peer(0xBB, LAYERS);
    far.latency_ms = 900;
    let cands = vec![local_full_coverage(), near, far];
    assert_eq!(
        super::delegation_target(
            &cands,
            &super::DelegationInput {
                local_node_id: &local_id(),
                num_layers: LAYERS,
                layers_to_assign: LAYERS,
                local_serves_on_cpu: true,
                model_vram_mb: MODEL_MB,
                local_cpu_tokens_per_sec: 0.0,
                prompt_tokens: None
            },
            super::Purpose::Route,
        )
        .map(|c| c.node_id.clone()),
        Some(NodeId([0xCC; 32])),
        "the nearest qualifying peer must still win; a wider bound only adds fallbacks"
    );
}

/// A relayed peer is reachable but not suitable: relaying a whole generation is
/// not what that path is sized for, and an unmeasured latency is not a bound.
#[test]
fn only_a_directly_measured_peer_qualifies() {
    for tier in [
        super::ReachTier::DirectUnmeasured,
        super::ReachTier::RelayedMeasured,
        super::ReachTier::RelayedUnmeasured,
    ] {
        let mut p = willing_peer(0xBB, LAYERS);
        p.reach = tier;
        let cands = vec![local_full_coverage(), p];
        assert!(
            super::delegation_target(
                &cands,
                &super::DelegationInput {
                    local_node_id: &local_id(),
                    num_layers: LAYERS,
                    layers_to_assign: LAYERS,
                    local_serves_on_cpu: true,
                    model_vram_mb: MODEL_MB,
                    local_cpu_tokens_per_sec: 0.0,
                    prompt_tokens: None
                },
                super::Purpose::Route,
            )
            .is_none(),
            "{tier:?} must not be delegated to"
        );
    }
}

/// A node with no card at all runs the model on its processor, and a peer
/// that would run it several times faster is worth handing it to — with the
/// same wide margin the speed branch has always demanded, so a nose ahead is
/// not enough (gotcha #442: a processor-only node holding every shard ran
/// the model itself with GPU peers idle beside it).
#[test]
fn a_node_with_no_card_hands_the_model_to_a_much_faster_processor_peer() {
    let mut faster = willing_peer(0xBB, LAYERS);
    faster.gpu_vram_available_mb = None; // a processor peer, no card advertised
    faster.est_tokens_per_sec = 12.0;
    let cands = vec![local_full_coverage(), faster];
    assert_eq!(
        super::delegation_target(
            &cands,
            &super::DelegationInput {
                local_node_id: &local_id(),
                num_layers: LAYERS,
                layers_to_assign: LAYERS,
                local_serves_on_cpu: true,
                model_vram_mb: MODEL_MB,
                local_cpu_tokens_per_sec: 4.0,
                prompt_tokens: None
            },
            super::Purpose::Route,
        )
        .map(|c| c.node_id.clone()),
        Some(NodeId([0xBB; 32])),
        "three times our processor speed is worth the hand-off"
    );
    let mut barely = willing_peer(0xBB, LAYERS);
    barely.gpu_vram_available_mb = None;
    barely.est_tokens_per_sec = 6.0;
    let cands = vec![local_full_coverage(), barely];
    assert!(
        super::delegation_target(
            &cands,
            &super::DelegationInput {
                local_node_id: &local_id(),
                num_layers: LAYERS,
                layers_to_assign: LAYERS,
                local_serves_on_cpu: true,
                model_vram_mb: MODEL_MB,
                local_cpu_tokens_per_sec: 4.0,
                prompt_tokens: None
            },
            super::Purpose::Route,
        )
        .is_none(),
        "1.5x is inside the margin a self-reported figure gets"
    );
    // And a node that would NOT run it on its processor never delegates.
    let mut faster = willing_peer(0xBB, LAYERS);
    faster.est_tokens_per_sec = 12.0;
    let cands = vec![local_full_coverage(), faster];
    assert!(super::delegation_target(
        &cands,
        &super::DelegationInput {
            local_node_id: &local_id(),
            num_layers: LAYERS,
            layers_to_assign: LAYERS,
            local_serves_on_cpu: false,
            model_vram_mb: MODEL_MB,
            local_cpu_tokens_per_sec: 4.0,
            prompt_tokens: None
        },
        super::Purpose::Route,
    )
    .is_none());
}

/// Delegation is whole-model or nothing. A peer holding part of the model is a
/// candidate for the routing search, not for this — a split pays a round trip
/// per token and measured slower every time it was tried.
#[test]
fn a_peer_holding_only_some_layers_is_not_a_delegate() {
    let cands = vec![
        local_full_coverage(),
        willing_peer(0xBB, LAYERS - 1), // one layer short
    ];
    assert!(super::delegation_target(
        &cands,
        &super::DelegationInput {
            local_node_id: &local_id(),
            num_layers: LAYERS,
            layers_to_assign: LAYERS,
            local_serves_on_cpu: true,
            model_vram_mb: MODEL_MB,
            local_cpu_tokens_per_sec: 0.0,
            prompt_tokens: None
        },
        super::Purpose::Route,
    )
    .is_none());
}

/// The peer's free VRAM is self-reported, so it is used only as a yes/no gate —
/// and with a margin, because it is a moment out of date and our size estimate
/// is for OUR placement. A peer with no GPU, or a tight one, keeps the request
/// local where the outcome is merely slow.
#[test]
fn a_peer_without_room_to_spare_is_not_a_delegate() {
    for free in [None, Some(0), Some(MODEL_MB), Some(MODEL_MB + 1)] {
        let mut p = willing_peer(0xBB, LAYERS);
        p.gpu_vram_available_mb = free;
        let cands = vec![local_full_coverage(), p];
        assert!(
            super::delegation_target(
                &cands,
                &super::DelegationInput {
                    local_node_id: &local_id(),
                    num_layers: LAYERS,
                    layers_to_assign: LAYERS,
                    local_serves_on_cpu: true,
                    model_vram_mb: MODEL_MB,
                    local_cpu_tokens_per_sec: 0.0,
                    prompt_tokens: None
                },
                super::Purpose::Route,
            )
            .is_none(),
            "free={free:?} is not enough room for a {MODEL_MB} MB model"
        );
    }
    // Comfortably above the margin, so it qualifies — otherwise the assertions
    // above would pass for the wrong reason.
    let mut ok = willing_peer(0xBB, LAYERS);
    ok.gpu_vram_available_mb = Some((MODEL_MB as f64 * super::DELEGATE_VRAM_MARGIN) as u64 + 1);
    let cands = vec![local_full_coverage(), ok];
    assert!(super::delegation_target(
        &cands,
        &super::DelegationInput {
            local_node_id: &local_id(),
            num_layers: LAYERS,
            layers_to_assign: LAYERS,
            local_serves_on_cpu: true,
            model_vram_mb: MODEL_MB,
            local_cpu_tokens_per_sec: 0.0,
            prompt_tokens: None
        },
        super::Purpose::Route,
    )
    .is_some());
}

/// The boomerang gives its peer every layer but two, and until 2026-09-04 the
/// only memory check on that path was `boomerang_assignment`'s `covers()` —
/// which asks whether the peer HOLDS those layers, never whether it can run
/// them. Reported live on v0.3.153: a peer whose own bound read 2-15 layers was
/// handed 34 of a 36-layer model twice in a row, timing out once and answering
/// `CUDA_ERROR_OUT_OF_MEMORY` the second time (gotcha #454).
#[test]
fn a_peer_without_room_for_the_boomerangs_middle_is_not_given_it() {
    let middle = super::delegated_layer_span(LAYERS, true);
    let mut cramped = willing_peer(0xBB, LAYERS);
    cramped.max_hostable_layers = Some(middle - 1);
    let cands = vec![local_full_coverage(), cramped];
    assert!(
        super::delegation_target(
            &cands,
            &super::DelegationInput {
                local_node_id: &local_id(),
                num_layers: LAYERS,
                layers_to_assign: middle,
                local_serves_on_cpu: true,
                model_vram_mb: MODEL_MB,
                local_cpu_tokens_per_sec: 0.0,
                prompt_tokens: None
            },
            super::Purpose::Route,
        )
        .is_none(),
        "a peer one layer short of the middle must not be handed the middle"
    );

    // The control: room for exactly the middle qualifies, so the assertion
    // above cannot be passing because something else disqualified this peer.
    let mut exact = willing_peer(0xBB, LAYERS);
    exact.max_hostable_layers = Some(middle);
    let cands = vec![local_full_coverage(), exact];
    assert!(
        super::delegation_target(
            &cands,
            &super::DelegationInput {
                local_node_id: &local_id(),
                num_layers: LAYERS,
                layers_to_assign: middle,
                local_serves_on_cpu: true,
                model_vram_mb: MODEL_MB,
                local_cpu_tokens_per_sec: 0.0,
                prompt_tokens: None
            },
            super::Purpose::Route,
        )
        .is_some(),
        "room for exactly the layers it is given is enough"
    );

    // And the boomerang is genuinely smaller than the whole model, or the two
    // shapes would be checked against the same number and the span helper
    // would be pointless.
    assert!(middle < super::delegated_layer_span(LAYERS, false));
    assert_eq!(super::delegated_layer_span(LAYERS, false), LAYERS);
}

/// `delegated_layer_span` must equal what `boomerang_assignment` actually hands
/// over. The two being written out separately is how the boomerang came to be
/// admitted by a check that had never been told its span.
#[test]
fn the_span_the_peer_is_checked_against_is_the_span_it_is_given() {
    let local = local_full_coverage();
    let peer = willing_peer(0xBB, LAYERS);
    let segments = super::boomerang_assignment(&local, &peer, LAYERS).expect("boomerang builds");
    let middle = segments
        .iter()
        .find(|s| s.node_id == peer.node_id)
        .expect("the peer has the middle segment");
    assert_eq!(
        middle.layer_range.1 - middle.layer_range.0,
        super::delegated_layer_span(LAYERS, true),
        "the capacity gate and the assignment must agree on the layer count"
    );
    // A model too short to split three ways is not a boomerang at all, and the
    // span helper must say so rather than underflowing.
    assert!(super::boomerang_assignment(&local, &peer, 2).is_none());
    assert_eq!(super::delegated_layer_span(2, true), 2);
}

/// Free VRAM is a figure about the MODEL; `max_hostable_layers` is a figure
/// about this REQUEST, because it charges the prompt's KV cache per layer. A
/// card with room for the weights and none for an 18,000-token conversation
/// passes the first and must fail the second.
///
/// Reported live on v0.3.153 (gotcha #455): the acceptance check is priced at
/// `ADMISSION_KV_CONTEXT` — a fixed 4096 tokens — so the same peer accepted a
/// 29-token request (0.98 s), an 8841-token one (238 s) and an ~18,000-token
/// one that returned nothing at all for its full 600 s deadline.
#[test]
fn a_prompt_too_long_for_the_peers_card_is_not_delegated_to_it() {
    let mut roomy_for_weights = willing_peer(0xBB, LAYERS);
    // Far more free VRAM than the model needs — the old check's only input.
    roomy_for_weights.gpu_vram_available_mb = Some(MODEL_MB * 6);
    // But this prompt's KV leaves room for a fraction of the layers.
    roomy_for_weights.max_hostable_layers = Some(LAYERS / 2);
    let cands = vec![local_full_coverage(), roomy_for_weights];
    assert!(
        super::delegation_target(
            &cands,
            &super::DelegationInput {
                local_node_id: &local_id(),
                num_layers: LAYERS,
                layers_to_assign: LAYERS,
                local_serves_on_cpu: true,
                model_vram_mb: MODEL_MB,
                local_cpu_tokens_per_sec: 0.0,
                prompt_tokens: None
            },
            super::Purpose::Route,
        )
        .is_none(),
        "a card that cannot hold this prompt's KV cache must not be given the model"
    );

    // The control: the same peer, same free VRAM, a prompt that fits.
    let mut fits = willing_peer(0xBB, LAYERS);
    fits.gpu_vram_available_mb = Some(MODEL_MB * 6);
    fits.max_hostable_layers = Some(LAYERS);
    let cands = vec![local_full_coverage(), fits];
    assert!(super::delegation_target(
        &cands,
        &super::DelegationInput {
            local_node_id: &local_id(),
            num_layers: LAYERS,
            layers_to_assign: LAYERS,
            local_serves_on_cpu: true,
            model_vram_mb: MODEL_MB,
            local_cpu_tokens_per_sec: 0.0,
            prompt_tokens: None
        },
        super::Purpose::Route,
    )
    .is_some());
}

/// The processor-speed branch had no memory check of any kind either — it is
/// the branch a card-less peer takes, and a card-less peer's layers land in its
/// RAM, which is just as finite.
#[test]
fn the_processor_speed_branch_is_bounded_by_memory_too() {
    let mut fast_but_full = willing_peer(0xBB, LAYERS);
    fast_but_full.gpu_vram_available_mb = None;
    fast_but_full.est_tokens_per_sec = 12.0;
    fast_but_full.max_hostable_layers = Some(LAYERS - 1);
    let cands = vec![local_full_coverage(), fast_but_full];
    assert!(
        super::delegation_target(
            &cands,
            &super::DelegationInput {
                local_node_id: &local_id(),
                num_layers: LAYERS,
                layers_to_assign: LAYERS,
                local_serves_on_cpu: true,
                model_vram_mb: MODEL_MB,
                local_cpu_tokens_per_sec: 4.0,
                prompt_tokens: None
            },
            super::Purpose::Route,
        )
        .is_none(),
        "being three times faster does not create memory it does not have"
    );
}

/// Unknown capacity must never exclude — a peer that gossips no capability, or
/// gossips the zero every node before v0.3.103 sent, tells us nothing, and
/// reading that as "no room" would empty the candidate set during any rollout.
/// `max_hostable_layers` owns that contract; the delegation gate inherits it.
#[test]
fn a_peer_that_has_told_us_nothing_about_its_memory_is_still_eligible() {
    let mut silent = willing_peer(0xBB, LAYERS);
    silent.max_hostable_layers = None;
    let cands = vec![local_full_coverage(), silent];
    assert!(
        super::delegation_target(
            &cands,
            &super::DelegationInput {
                local_node_id: &local_id(),
                num_layers: LAYERS,
                layers_to_assign: LAYERS,
                local_serves_on_cpu: true,
                model_vram_mb: MODEL_MB,
                local_cpu_tokens_per_sec: 0.0,
                prompt_tokens: None
            },
            super::Purpose::Route,
        )
        .is_some(),
        "unknown is not the same fact as full"
    );
}

/// Delegation sends the plaintext prompt, so an unknown peer is not eligible.
#[test]
fn an_untrusted_peer_is_not_shown_the_prompt() {
    let mut p = willing_peer(0xBB, LAYERS);
    p.trust_score = super::DELEGATE_MIN_TRUST - 0.01;
    let cands = vec![local_full_coverage(), p];
    assert!(super::delegation_target(
        &cands,
        &super::DelegationInput {
            local_node_id: &local_id(),
            num_layers: LAYERS,
            layers_to_assign: LAYERS,
            local_serves_on_cpu: true,
            model_vram_mb: MODEL_MB,
            local_cpu_tokens_per_sec: 0.0,
            prompt_tokens: None
        },
        super::Purpose::Route,
    )
    .is_none());
}

/// Without a size for the model there is nothing to check a peer's room
/// against, and guessing is how the previous attempt went wrong.
#[test]
fn an_unknown_model_size_keeps_the_request_here() {
    let cands = vec![local_full_coverage(), willing_peer(0xBB, LAYERS)];
    assert!(super::delegation_target(
        &cands,
        &super::DelegationInput {
            local_node_id: &local_id(),
            num_layers: LAYERS,
            layers_to_assign: LAYERS,
            local_serves_on_cpu: true,
            model_vram_mb: 0,
            local_cpu_tokens_per_sec: 0.0,
            prompt_tokens: None
        },
        super::Purpose::Route,
    )
    .is_none());
}

/// With no peer able to help, the local node keeps the request and answers
/// slowly. Answering slowly beats not answering — which is what excluding the
/// local node outright would produce.
#[test]
fn with_no_willing_peer_the_request_stays_local() {
    let cands = vec![local_full_coverage()];
    assert!(super::delegation_target(
        &cands,
        &super::DelegationInput {
            local_node_id: &local_id(),
            num_layers: LAYERS,
            layers_to_assign: LAYERS,
            local_serves_on_cpu: true,
            model_vram_mb: MODEL_MB,
            local_cpu_tokens_per_sec: 0.0,
            prompt_tokens: None
        },
        super::Purpose::Route,
    )
    .is_none());
}

/// Never to ourselves, however the candidate list is ordered.
#[test]
fn the_local_node_is_never_its_own_delegate() {
    let mut me = local_full_coverage();
    me.reach = super::ReachTier::DirectMeasured;
    me.gpu_vram_available_mb = Some(80_000);
    let cands = vec![me];
    assert!(super::delegation_target(
        &cands,
        &super::DelegationInput {
            local_node_id: &local_id(),
            num_layers: LAYERS,
            layers_to_assign: LAYERS,
            local_serves_on_cpu: true,
            model_vram_mb: MODEL_MB,
            local_cpu_tokens_per_sec: 0.0,
            prompt_tokens: None
        },
        super::Purpose::Route,
    )
    .is_none());
}

/// Prompt privacy must NOT disqualify a peer. `delegation_target` answers "is
/// there a peer worth involving"; the caller turns that into a whole-model
/// hand-off or a boomerang. Refusing the peer here would strand a privacy-on
/// node on its CPU for no privacy gain — the boomerang keeps the guarantee in
/// full, because the peer only ever sees encrypted intermediate activations.
#[test]
fn privacy_is_the_callers_decision_not_a_peer_filter() {
    let cands = vec![local_full_coverage(), willing_peer(0xBB, LAYERS)];
    assert!(
        super::delegation_target(
            &cands,
            &super::DelegationInput {
                local_node_id: &local_id(),
                num_layers: LAYERS,
                layers_to_assign: LAYERS,
                local_serves_on_cpu: true,
                model_vram_mb: MODEL_MB,
                local_cpu_tokens_per_sec: 0.0,
                prompt_tokens: None
            },
            super::Purpose::Route,
        )
        .is_some(),
        "the peer is eligible regardless of privacy; the caller picks the shape"
    );
}

/// The boomerang keeps both ends here and gives the peer everything between.
/// Every layer left local is one running on the CPU we are trying to get off,
/// so the split is deliberately lopsided.
#[test]
fn the_boomerang_keeps_both_ends_local_and_gives_the_peer_the_middle() {
    let local = local_full_coverage();
    let peer = willing_peer(0xBB, LAYERS);
    let segs = super::boomerang_assignment(&local, &peer, LAYERS).expect("should build");
    assert_eq!(segs.len(), 3);
    assert_eq!(segs[0].node_id, local_id());
    assert_eq!(segs[0].layer_range, (0, 1), "embedding stays here");
    assert_eq!(segs[1].node_id, NodeId([0xBB; 32]));
    assert_eq!(segs[1].layer_range, (1, LAYERS - 1), "peer runs the middle");
    assert_eq!(segs[2].node_id, local_id());
    assert_eq!(
        segs[2].layer_range,
        (LAYERS - 1, LAYERS),
        "sampling stays here"
    );
    // Contiguous and complete: a gap would strand layers, an overlap would run
    // them twice.
    assert_eq!(segs[0].layer_range.1, segs[1].layer_range.0);
    assert_eq!(segs[1].layer_range.1, segs[2].layer_range.0);
    assert_eq!(segs[2].layer_range.1, LAYERS);
}

/// Prompt privacy is the WHOLE point of this shape, so a local node that cannot
/// own both ends must not get one — better to run slowly than to leak.
#[test]
fn a_local_node_missing_an_end_gets_no_boomerang() {
    let peer = willing_peer(0xBB, LAYERS);
    for (first, last) in [(false, true), (true, false)] {
        let mut local = local_full_coverage();
        local.can_be_first = first;
        local.can_be_last = last;
        assert!(
            super::boomerang_assignment(&local, &peer, LAYERS).is_none(),
            "can_be_first={first} can_be_last={last} must not boomerang"
        );
    }
}

/// A peer that does not cover the middle cannot be given it.
#[test]
fn a_peer_missing_the_middle_gets_no_boomerang() {
    let local = local_full_coverage();
    let mut peer = willing_peer(0xBB, LAYERS);
    peer.available_ranges = vec![(0, 2)]; // holds the start, not the middle
    assert!(super::boomerang_assignment(&local, &peer, LAYERS).is_none());
}

/// Too short to split three ways — one layer each end leaves nothing between.
#[test]
fn a_model_too_short_to_split_gets_no_boomerang() {
    let peer = willing_peer(0xBB, 2);
    let mut local = local_full_coverage();
    local.available_ranges = vec![(0, 2)];
    assert!(super::boomerang_assignment(&local, &peer, 2).is_none());
}

/// A peer with no graphics card can still take the work — but only if it is
/// measurably faster at the thing that limits generation. Until 2026-08-18
/// there was no honest way to check this: every processor-only node advertised
/// the same hardcoded 1.70 tokens/s, so the comparison would have been a
/// constant against itself.
#[test]
fn a_clearly_faster_processor_peer_can_take_the_work() {
    let mut peer = willing_peer(0xBB, LAYERS);
    peer.gpu_vram_available_mb = None; // no card at all
    peer.est_tokens_per_sec = 4.0;
    let cands = vec![local_full_coverage(), peer];
    // Ours is 1.0; theirs is 4x that.
    assert!(
        super::delegation_target(
            &cands,
            &super::DelegationInput {
                local_node_id: &local_id(),
                num_layers: LAYERS,
                layers_to_assign: LAYERS,
                local_serves_on_cpu: true,
                model_vram_mb: MODEL_MB,
                local_cpu_tokens_per_sec: 1.0,
                prompt_tokens: None
            },
            super::Purpose::Route,
        )
        .is_some(),
        "a peer 4x faster should take it"
    );
}

/// A nose ahead is not enough. Being wrong about a processor peer must leave
/// the request no worse off than staying here, so the margin is wide.
#[test]
fn a_marginally_faster_processor_peer_does_not() {
    let mut peer = willing_peer(0xBB, LAYERS);
    peer.gpu_vram_available_mb = None;
    peer.est_tokens_per_sec = 1.0 * super::DELEGATE_MIN_CPU_SPEEDUP - 0.01;
    let cands = vec![local_full_coverage(), peer];
    assert!(super::delegation_target(
        &cands,
        &super::DelegationInput {
            local_node_id: &local_id(),
            num_layers: LAYERS,
            layers_to_assign: LAYERS,
            local_serves_on_cpu: true,
            model_vram_mb: MODEL_MB,
            local_cpu_tokens_per_sec: 1.0,
            prompt_tokens: None
        },
        super::Purpose::Route,
    )
    .is_none());
}

/// With our own speed unknown there is nothing to compare against, so a peer
/// without a card is refused rather than guessed at.
#[test]
fn an_unknown_local_speed_refuses_a_processor_peer() {
    let mut peer = willing_peer(0xBB, LAYERS);
    peer.gpu_vram_available_mb = None;
    peer.est_tokens_per_sec = 999.0;
    let cands = vec![local_full_coverage(), peer];
    assert!(super::delegation_target(
        &cands,
        &super::DelegationInput {
            local_node_id: &local_id(),
            num_layers: LAYERS,
            layers_to_assign: LAYERS,
            local_serves_on_cpu: true,
            model_vram_mb: MODEL_MB,
            local_cpu_tokens_per_sec: 0.0,
            prompt_tokens: None
        },
        super::Purpose::Route,
    )
    .is_none());
}

/// A card with room still wins without any speed comparison — it is a clear
/// improvement over our processor fallback whatever the advertised rates say.
#[test]
fn a_card_with_room_needs_no_speed_comparison() {
    let mut peer = willing_peer(0xBB, LAYERS);
    peer.est_tokens_per_sec = 0.0; // says nothing about its speed
    let cands = vec![local_full_coverage(), peer];
    assert!(super::delegation_target(
        &cands,
        &super::DelegationInput {
            local_node_id: &local_id(),
            num_layers: LAYERS,
            layers_to_assign: LAYERS,
            local_serves_on_cpu: true,
            model_vram_mb: MODEL_MB,
            local_cpu_tokens_per_sec: 99.0,
            prompt_tokens: None
        },
        super::Purpose::Route,
    )
    .is_some());
}

/// The ACK fast-fail abandons a silent peer early, and is justified ONLY by the
/// failover it enables. It asked whether the REQUEST had any standby — but
/// standbys are per segment, so a plan with one standby was fast-failing the
/// four segments that had none, where giving up can only turn a slow success
/// into a 503.
#[test]
fn a_peer_whose_segment_has_no_backup_is_not_abandoned_early() {
    use crate::types::{ModelId, ShardId};
    let seg = |byte: u8, r: (u32, u32)| PipelineSegment {
        node_id: NodeId([byte; 32]),
        shard_id: ShardId {
            model_id: ModelId("m".into()),
            index: 0,
        },
        layer_range: r,
        fresh_slice: false,
    };
    let segments = vec![seg(10, (0, 16)), seg(11, (16, 32))];
    // One standby, and it covers only the FIRST segment.
    let standbys = vec![seg(20, (0, 16))];

    assert!(
        super::peer_segment_has_standby(&segments, &standbys, &NodeId([10u8; 32])),
        "segment 0 has a backup, so abandoning its holder can buy a failover"
    );
    assert!(
        !super::peer_segment_has_standby(&segments, &standbys, &NodeId([11u8; 32])),
        "segment 1 has none — abandoning its holder can only turn a slow \
         success into a 503, which is the whole reason this gate exists"
    );
}

/// A peer this plan cannot place — a chain hop, a tensor-parallel member —
/// keeps the behaviour it had before the standby gate existed, which is to
/// fast-fail. Same convention as a missing pipeline entry counting as "yes".
#[test]
fn a_peer_the_plan_cannot_place_keeps_the_old_behaviour() {
    use crate::types::{ModelId, ShardId};
    let seg = |byte: u8, r: (u32, u32)| PipelineSegment {
        node_id: NodeId([byte; 32]),
        shard_id: ShardId {
            model_id: ModelId("m".into()),
            index: 0,
        },
        layer_range: r,
        fresh_slice: false,
    };
    let segments = vec![seg(10, (0, 16))];
    assert!(
        super::peer_segment_has_standby(&segments, &[], &NodeId([99u8; 32])),
        "a stranger to this plan is not something we can reason about"
    );
    // And a holder we CAN place, with no standby anywhere, is still refused.
    assert!(!super::peer_segment_has_standby(
        &segments,
        &[],
        &NodeId([10u8; 32])
    ));
}

/// Gotcha #462, the routing half. A standby is chosen per segment and the local
/// node is sorted first for every one of them, so one machine became the
/// standby for all four remote segments of a 48-layer model it held 12 of.
/// Three failed over to it in turn and its worker was killed.
///
/// The plan said `standbys=4`; it had the capacity to be one.
#[test]
fn one_node_is_not_made_standby_for_more_layers_than_it_can_run() {
    use crate::inference::scheduler::{NodeCandidate, ReachTier};
    use crate::types::{ModelId, ShardId};

    let small = NodeId([1u8; 32]);

    // Holds the whole 48-layer model, but can only run 20 layers at once.
    let mk = |byte: u8, cap: Option<u32>| NodeCandidate {
        node_id: NodeId([byte; 32]),
        shard_id: ShardId {
            model_id: ModelId("m".into()),
            index: 0,
        },
        available_ranges: vec![(0, 48)],
        reach: ReachTier::DirectMeasured,
        latency_ms: 5,
        load: 0.0,
        trust_score: 1.0,
        can_be_first: true,
        can_be_last: true,
        region_score: 1.0,
        est_tokens_per_sec: 5.0,
        layer_work: 1.0,
        experts_share: 0.0,
        guesses_only_in_a_flow: false,
        yields_without_the_drafter: Default::default(),
        activation_bytes_per_token: parallax::ACTIVATION_BYTES_PER_TOKEN as f32,
        observed_latency_ms_per_layer: None,
        observed_latency_timed_on: None,
        observed_fixed_ms_per_visit: None,
        observed_delegated_ms_per_layer: None,
        expected_attempts: 1.0,
        is_pool_member: false,
        gpu_vram_available_mb: None,
        max_hostable_layers: cap,
        max_hostable_layers_at_face_value: cap,
        max_hostable_layers_at_ceiling: None,
        observed_prompt_rate: None,
        observed_whole_prompt_floor_ms_per_layer_token: None,
        observed_tail_round: None,
        has_gpu: false,
        held_ranges: Vec::new(),
        ran_for_us: Vec::new(),
        published_room: None,
        cached_prefix_tokens: 0,
        split_openings: Vec::new(),
        cold_load_ms_per_layer: 0.0,
        load_waived_ms: 0.0,
        reply_tokens_at_most: None,
        reply_tokens_expected: None,
        split_tokens_per_round: None,
        split_tokens_per_round_far_tail: None,
        split_tokens_per_round_far_head: None,
        split_tokens_per_round_far_head_far_tail: None,
        split_tokens_per_round_led: None,
        ring: Default::default(),
        stated_ms_per_layer: None,
        fresh_run_layers: None,
        first_cut: 1,
        flow_cap: None,
        card_layers: None,
        processor_run_first: false,
        fresh_slice_offered: false,
        room_held_by_other_models: false,
        processor_tokens_per_sec: 0.0,
        range_weights: None,
        prompt_memory_refused: false,
        prompt_fit_counts_caches: false,
        memory_refused_this_request: false,
        goodput_bytes_per_sec: None,
    };

    // Four remote primaries of 12 layers each; `small` is the only other
    // holder, so it is the only standby candidate for all four.
    let seg = |byte: u8, r: (u32, u32)| PipelineSegment {
        node_id: NodeId([byte; 32]),
        shard_id: ShardId {
            model_id: ModelId("m".into()),
            index: 0,
        },
        layer_range: r,
        fresh_slice: false,
    };
    let segments = vec![
        seg(10, (0, 12)),
        seg(11, (12, 24)),
        seg(12, (24, 36)),
        seg(13, (36, 48)),
    ];
    let candidates = vec![
        mk(10, Some(12)),
        mk(11, Some(12)),
        mk(12, Some(12)),
        mk(13, Some(12)),
        mk(1, Some(20)), // `small`
    ];

    let scheduler = PipelineScheduler::new(make_shared_state());
    let standbys = scheduler.find_standbys(&segments, &candidates, Some(100), 48, false);

    let taken = standbys.iter().filter(|s| s.node_id == small).count();
    assert_eq!(
        taken, 1,
        "a node that can run 20 layers may stand in for one 12-layer segment, \
         not four — before this it was named standby for every segment and its \
         worker was killed when three of them came home"
    );
    // And the plan is honest about what that leaves uncovered.
    assert_eq!(
        super::segments_without_standby(&segments, &standbys).len(),
        3,
        "the three it cannot cover must be reported, not counted as covered"
    );
}

/// The other side: the check must not be a blanket refusal. Raise the same
/// node's ceiling and it stands in for all four again.
///
/// This is deliberately NOT called a control — it fails without the fix too,
/// for a different reason (with no capacity check the tie-break hands the role
/// to whichever peer sorts first). The real control is
/// `a_standby_is_chosen_by_cost_not_by_ping`, whose candidates all carry
/// `max_hostable_layers: None`: the fix is inert there, and it must keep
/// passing unchanged.
///
/// Worth noting what excludes the peers here: each is primary for 12 layers
/// and can host 12, so its own segment uses its whole ceiling. That is correct
/// — it genuinely could not absorb another segment — and it is why this fix
/// reduces standby coverage on a tight swarm rather than only re-ordering it.
#[test]
fn a_node_with_room_still_stands_in_for_every_segment() {
    use crate::inference::scheduler::{NodeCandidate, ReachTier};
    use crate::types::{ModelId, ShardId};

    let big = NodeId([1u8; 32]);
    let mk = |byte: u8, cap: Option<u32>| NodeCandidate {
        node_id: NodeId([byte; 32]),
        shard_id: ShardId {
            model_id: ModelId("m".into()),
            index: 0,
        },
        available_ranges: vec![(0, 48)],
        reach: ReachTier::DirectMeasured,
        latency_ms: 5,
        load: 0.0,
        trust_score: 1.0,
        can_be_first: true,
        can_be_last: true,
        region_score: 1.0,
        est_tokens_per_sec: 5.0,
        layer_work: 1.0,
        experts_share: 0.0,
        guesses_only_in_a_flow: false,
        yields_without_the_drafter: Default::default(),
        activation_bytes_per_token: parallax::ACTIVATION_BYTES_PER_TOKEN as f32,
        observed_latency_ms_per_layer: None,
        observed_latency_timed_on: None,
        observed_fixed_ms_per_visit: None,
        observed_delegated_ms_per_layer: None,
        expected_attempts: 1.0,
        is_pool_member: false,
        gpu_vram_available_mb: None,
        max_hostable_layers: cap,
        max_hostable_layers_at_face_value: cap,
        max_hostable_layers_at_ceiling: None,
        observed_prompt_rate: None,
        observed_whole_prompt_floor_ms_per_layer_token: None,
        observed_tail_round: None,
        has_gpu: false,
        held_ranges: Vec::new(),
        ran_for_us: Vec::new(),
        published_room: None,
        cached_prefix_tokens: 0,
        split_openings: Vec::new(),
        cold_load_ms_per_layer: 0.0,
        load_waived_ms: 0.0,
        reply_tokens_at_most: None,
        reply_tokens_expected: None,
        split_tokens_per_round: None,
        split_tokens_per_round_far_tail: None,
        split_tokens_per_round_far_head: None,
        split_tokens_per_round_far_head_far_tail: None,
        split_tokens_per_round_led: None,
        ring: Default::default(),
        stated_ms_per_layer: None,
        fresh_run_layers: None,
        first_cut: 1,
        flow_cap: None,
        card_layers: None,
        processor_run_first: false,
        fresh_slice_offered: false,
        room_held_by_other_models: false,
        processor_tokens_per_sec: 0.0,
        range_weights: None,
        prompt_memory_refused: false,
        prompt_fit_counts_caches: false,
        memory_refused_this_request: false,
        goodput_bytes_per_sec: None,
    };
    let seg = |byte: u8, r: (u32, u32)| PipelineSegment {
        node_id: NodeId([byte; 32]),
        shard_id: ShardId {
            model_id: ModelId("m".into()),
            index: 0,
        },
        layer_range: r,
        fresh_slice: false,
    };
    let segments = vec![
        seg(10, (0, 12)),
        seg(11, (12, 24)),
        seg(12, (24, 36)),
        seg(13, (36, 48)),
    ];
    let candidates = vec![
        mk(10, Some(12)),
        mk(11, Some(12)),
        mk(12, Some(12)),
        mk(13, Some(12)),
        mk(1, Some(48)),
    ];

    let scheduler = PipelineScheduler::new(make_shared_state());
    let standbys = scheduler.find_standbys(&segments, &candidates, Some(100), 48, false);
    assert_eq!(
        standbys.iter().filter(|s| s.node_id == big).count(),
        4,
        "48 layers of room covers four 12-layer segments"
    );
}

/// Primary duty is part of the tally: a node running a segment must be able to
/// run that segment AND anything it stands in for, because a failover is when
/// it does both at once.
#[test]
fn being_primary_uses_up_the_room_a_standby_would_need() {
    assert!(
        super::standby_has_room(Some(20), 0, 12),
        "control: with nothing committed, 12 layers fit inside 20"
    );
    assert!(
        !super::standby_has_room(Some(20), 12, 12),
        "already holding 12 of its 20, it cannot also stand in for 12 more"
    );
    // Unknown never excludes — the contract `max_hostable_layers` sets, and
    // what keeps a mixed-version swarm working during a rollout.
    assert!(super::standby_has_room(None, 9_000, 9_000));
}

/// A standby serves the SAME request the primary was chosen for, so it has to be
/// priced by the same model. It used to be ranked on `latency_ms` alone — a
/// health-ping round trip, which says nothing about how fast a machine computes
/// — so a long prompt correctly steered to a fast node would fail over to
/// whichever node happened to answer a ping quickest.
#[test]
fn a_standby_is_chosen_by_cost_not_by_ping() {
    use crate::inference::scheduler::{NodeCandidate, ReachTier};
    use crate::types::{ModelId, ShardId};

    let local = NodeId([9u8; 32]);
    let near_slow = NodeId([1u8; 32]);
    let far_fast = NodeId([2u8; 32]);

    let mk = |byte: u8, latency_ms: u32, tps: f32, gpu: bool| NodeCandidate {
        node_id: NodeId([byte; 32]),
        shard_id: ShardId {
            model_id: ModelId("m".into()),
            index: 0,
        },
        available_ranges: vec![(0, 32)],
        reach: ReachTier::DirectMeasured,
        latency_ms,
        load: 0.0,
        trust_score: 1.0,
        can_be_first: true,
        can_be_last: true,
        region_score: 1.0,
        est_tokens_per_sec: tps,
        layer_work: 1.0,
        experts_share: 0.0,
        guesses_only_in_a_flow: false,
        yields_without_the_drafter: Default::default(),
        activation_bytes_per_token: parallax::ACTIVATION_BYTES_PER_TOKEN as f32,
        observed_latency_ms_per_layer: None,
        observed_latency_timed_on: None,
        observed_fixed_ms_per_visit: None,
        observed_delegated_ms_per_layer: None,
        expected_attempts: 1.0,
        is_pool_member: false,
        gpu_vram_available_mb: None,
        max_hostable_layers: None,
        max_hostable_layers_at_face_value: None,
        max_hostable_layers_at_ceiling: None,
        observed_prompt_rate: None,
        observed_whole_prompt_floor_ms_per_layer_token: None,
        observed_tail_round: None,
        has_gpu: gpu,
        held_ranges: Vec::new(),
        ran_for_us: Vec::new(),
        published_room: None,
        cached_prefix_tokens: 0,
        split_openings: Vec::new(),
        cold_load_ms_per_layer: 0.0,
        load_waived_ms: 0.0,
        reply_tokens_at_most: None,
        reply_tokens_expected: None,
        split_tokens_per_round: None,
        split_tokens_per_round_far_tail: None,
        split_tokens_per_round_far_head: None,
        split_tokens_per_round_far_head_far_tail: None,
        split_tokens_per_round_led: None,
        ring: Default::default(),
        stated_ms_per_layer: None,
        fresh_run_layers: None,
        first_cut: 1,
        flow_cap: None,
        card_layers: None,
        processor_run_first: false,
        fresh_slice_offered: false,
        room_held_by_other_models: false,
        processor_tokens_per_sec: 0.0,
        range_weights: None,
        prompt_memory_refused: false,
        prompt_fit_counts_caches: false,
        memory_refused_this_request: false,
        goodput_bytes_per_sec: None,
    };

    // The primary, plus two possible standbys: one very close and very slow,
    // one further away and much faster.
    let primary = mk(3, 10, 5.0, false);
    let candidates = vec![
        primary.clone(),
        mk(1, 2, 0.4, false),   // near_slow  — wins on ping by a mile
        mk(2, 120, 20.0, true), // far_fast   — the machine that can do the work
    ];
    let segments = vec![PipelineSegment {
        node_id: primary.node_id.clone(),
        shard_id: primary.shard_id.clone(),
        layer_range: (0, 32),
        fresh_slice: false,
    }];

    let scheduler = PipelineScheduler::new(make_shared_state());
    let standbys = scheduler.find_standbys(&segments, &candidates, Some(6000), 32, false);
    assert_eq!(standbys.len(), 1, "expected one standby");
    assert_eq!(
        standbys[0].node_id, far_fast,
        "a 6000-token prompt must fail over to the machine that can read it, not \
         the one with the shortest ping"
    );
    let _ = near_slow;
    let _ = local;
}

#[test]
fn a_plan_reports_which_segments_have_no_standby_not_just_how_many_it_found() {
    let node = |b: u8| NodeId([b; 32]);
    let seg = |n: u8, range: (u32, u32)| PipelineSegment {
        node_id: node(n),
        shard_id: ShardId {
            model_id: ModelId("m".into()),
            index: 0,
        },
        layer_range: range,
        fresh_slice: false,
    };
    // The shape the field report carried: local ends, one peer holding the
    // middle nobody else has, and a standby that covers only the tail.
    let segments = vec![seg(1, (0, 2)), seg(2, (2, 30)), seg(1, (30, 32))];
    let standbys = vec![seg(2, (30, 32))];

    assert_eq!(
        super::segments_without_standby(&segments, &standbys),
        vec![0, 1],
        "a standby for the tail covers neither of the other two segments"
    );
    // …and the plain count that used to be the only thing logged says "1",
    // which is what made the failure look like a contradiction.
    assert_eq!(standbys.len(), 1);

    // Control: a standby whose range spans the middle segment does cover it.
    let wide = vec![seg(3, (0, 32))];
    assert!(super::segments_without_standby(&segments, &wide).is_empty());
    assert!(super::standby_covers(&seg(3, (0, 32)), (2, 30)));
    assert!(!super::standby_covers(&seg(2, (30, 32)), (2, 30)));
}

/// A peer already serving this model must never be capped by its free memory.
///
/// `vram_available_mb` is what the card has spare RIGHT NOW, so a resident
/// model's own weights are missing from it — the one node that certainly can
/// hold the model advertises the least room for it. Capping on that figure
/// routes around the best-placed machine in the swarm, which is the opposite of
/// what the bound is for.
/// A capability announcement carrying a card with `free_mb` free.
fn capability_with_gpu(free_mb: Option<u64>) -> crate::types::NodeCapability {
    crate::types::NodeCapability {
        issued_at_ms: 0,
        inference_held_because: None,
        coord: None,
        node_id: NodeId([0u8; 32]),
        gpu: free_mb.map(|free| crate::types::GpuInfo {
            name: "test card".into(),
            vram_total_mb: 8192,
            vram_available_mb: free,
            compute_capability: None,
            memory_bandwidth_gbps: 0.0,
        }),
        cpu: None,
        ram_total_mb: 0,
        ram_available_mb: 0,
        ram_model_budget_mb: None,
        ram_room_stood_mb: None,
        host_asked: None,
        apple_graphics: None,
        disk_available_mb: 0,
        bandwidth_mbps: 0.0,
        hosted_shards: Default::default(),
        max_contribution: crate::types::ContributionLevel::Moderate,
        part_upload_mbps: None,
        home_parts_unlimited: false,
        uptime_seconds: 0,
        version: String::new(),
        region: None,
        est_tokens_per_sec_7b: 0.0,
        os: None,
        observed_latencies: vec![],
        relay_capable: false,
        protocol_version: 0,
        features: 0,
        features_more: Default::default(),
        relay_reservations: vec![],
        anchor_mode: false,
        can_serve_inference: true,
        auto_manage: None,
        updates_itself: None,
        update_trouble: None,
        card_unread: None,
        last_run: None,
        storage: None,
        models_served: None,
        resident_layers: Vec::new(),
        worker_ends: Vec::new(),
        part_moves: Vec::new(),
        planned_runs: Vec::new(),
        rtt_minima: Vec::new(),
        context_ceiling_tokens: None,
        model_load_ms_per_gib: None,
        model_memory_ceiling_mb: None,
        machine_room_beside_card_mb: None,
        card_room_mb: None,
        card_budget_mb: None,
        processor_tokens_per_sec_7b: None,
    }
}

/// What a range costs a peer that published its ranges, against its room for
/// NEW layers: the layers its loader would add, plus — for every layer it
/// already holds — this prompt's KV, which it has NOT paid for. Without that
/// second term a warm peer is planned a long prompt over layers it holds for
/// free and dies in attention (gotcha #447: a warm 6 GB card, 24 layers of an
/// 8,111-token prompt, `CUDA_ERROR_OUT_OF_MEMORY` 22 s in).
#[test]
fn a_layer_a_peer_already_holds_still_costs_this_prompts_kv() {
    let mut c = simple_candidate(2, vec![(0, 32)]);
    c.held_ranges = vec![crate::inference::process_pool::HeldRange {
        range: (0, 20),
        releasable_layers: 0,
        serves_slices: false,
        card_layers: None,
    }];
    let room = |reused_share: f64| super::PublishedRoom {
        new_layers: Some(8.0),
        new_layers_at_face_value: Some(8.0),
        reused_share,
    };

    // A short prompt: the held range is free, a disjoint one costs its width.
    c.published_room = Some(room(0.0));
    assert_eq!(c.capacity_charge((0, 20)), 0.0, "held exactly: nothing new");
    assert_eq!(c.capacity_charge((20, 28)), 8.0, "disjoint: all new");
    // Contained in the held range: the loader keys ranges exactly and loads
    // it again, so it is all new however much of it is resident.
    assert_eq!(c.capacity_charge((4, 12)), 8.0);

    // A long prompt whose KV is half a layer's full price: the same held range
    // now costs 20 × 0.5 = 10 layers of room, more than the 8 it has.
    c.published_room = Some(room(0.5));
    assert_eq!(c.capacity_charge((0, 20)), 10.0);
    // NOT rounded up to a whole layer: compared with an unrounded room, a
    // short prompt over held layers costs what its cache costs (#3 (e)).
    c.published_room = Some(room(0.01));
    assert!((c.capacity_charge((0, 20)) - 0.2).abs() < 1e-9);

    // A peer that published nothing is charged the width, as before.
    let plain = simple_candidate(3, vec![(0, 32)]);
    assert_eq!(plain.capacity_charge((0, 20)), 20.0);
}

/// **FUTURE_WORK #3 (e): a peer with less than one new layer free still runs
/// the range it holds.** Its room is weights + this prompt's KV per new layer;
/// a range it already holds costs the KV alone, a fraction of one. Rounded down
/// on one side and up on the other, a peer with 0.6 of a layer free was refused
/// its own held range for a 25-token prompt — measured on the live swarm
/// (2026-10-18): a Belgian peer holding [18..48) of Qwen3-30B-A3B read
/// `new_layer_room=Some(0)`, so no route fit the first two rungs and the plan
/// went to the one where "a peer may refuse".
#[test]
fn a_peer_with_less_than_a_layer_free_still_runs_the_range_it_holds() {
    let mut c = simple_candidate(2, vec![(0, 48)]);
    c.held_ranges = vec![crate::inference::process_pool::HeldRange {
        range: (18, 48),
        releasable_layers: 0,
        serves_slices: false,
        card_layers: None,
    }];
    // ~1.5 MB of KV over 30 layers of ~360 MB each: share ~1.4e-4.
    c.published_room = Some(super::PublishedRoom {
        new_layers: Some(0.6),
        new_layers_at_face_value: Some(0.75),
        reused_share: 1.4e-4,
    });
    let held = c.capacity_charge((18, 48));
    let cap = super::parallax::CapacityBound::Everyone
        .peer_cap(&c)
        .expect("a published room is a cap");
    assert!(held <= cap, "the held range fits: {held} of {cap}");
    // ...and one new layer does not.
    assert!(c.capacity_charge((17, 18)) > cap);
}

/// **FUTURE_WORK #99, gather half.** A peer that PUBLISHES the ranges behind
/// its resident count is handed them as `held_ranges`, with a room for NEW
/// layers — and its total (`max_hostable_layers`, which delegation, standbys
/// and the greedy fallback read) is the same as a count-only peer's, because
/// those consumers still mean TOTAL by it. A peer publishing only the count,
/// as every earlier build does, is priced exactly as before.
#[test]
fn a_peer_that_publishes_its_ranges_is_priced_by_them() {
    let state = make_shared_state();
    let local = state.identity.node_id().clone();
    let mid = ModelId("glm".into());
    state.model_registry.register_manifest(make_manifest(
        &mid.0,
        32,
        vec![ShardInfo {
            index: 0,
            layer_range: (0, 32),
            size_bytes: 3_000_000_000,
            hash: [0u8; 32],
            tensors: vec![],
        }],
    ));
    let with_ranges = NodeId([2u8; 32]);
    let count_only = NodeId([3u8; 32]);
    for (node, ranges) in [
        (
            &with_ranges,
            vec![swarmllm_types::ResidentLayerRange {
                start: 2,
                end: 14,
                releasable_layers: 0,
                card_layers: None,
            }],
        ),
        (&count_only, vec![]),
    ] {
        state.model_registry.record_shard_holder(
            ShardId {
                model_id: mid.clone(),
                index: 0,
            },
            node.clone(),
        );
        let mut cap = capability_with_gpu(Some(1024));
        cap.node_id = node.clone();
        cap.resident_layers = vec![swarmllm_types::ResidentModelLayers {
            model_id: mid.0.clone(),
            layers: 12,
            ranges,
            decode_us_per_layer: None,
            card_layers: None,
            gives_way: None,
            card_free_at_load_mb: None,
            on_processor_because: None,
            expert_banks: None,
            end_guesser: None,
        }];
        state.peer_registry.insert(
            node.clone(),
            PeerInfo {
                node_id: node.clone(),
                addresses: vec![],
                capability: Some(cap),
                last_seen: chrono::Utc::now(),
                latency_ms: Some(10),
                trust_score: 0.8,
                peer_id_bytes: None,
                ack_srtt_ms: None,
                active_request_count: 0,
                first_seen: 0,
                verified_transaction_count: 0,
                is_lan_peer: false,
                goodput_bytes_per_sec: None,
                goodput_samples: 0,
            },
        );
        state.connected_node_ids.insert(node.clone());
    }
    let manifest = state.model_registry.get_manifest(&mid).unwrap();
    let scheduler = PipelineScheduler::new(state);
    let cands = scheduler.gather_candidates(
        &manifest,
        &local,
        uuid::Uuid::new_v4(),
        None.into(),
        super::Purpose::Route,
        &|| false,
        crate::types::KeepAsked::Unasked,
    );
    let find = |n: &NodeId| cands.iter().find(|c| &c.node_id == n).unwrap();
    let (a, b) = (find(&with_ranges), find(&count_only));

    assert_eq!(
        a.held_ranges,
        vec![crate::inference::process_pool::HeldRange {
            range: (2, 14),
            releasable_layers: 0,
            serves_slices: false,
            card_layers: None,
        }]
    );
    let room = a
        .published_room
        .expect("a peer that published its ranges has a room for new layers");
    assert_eq!(
        a.max_hostable_layers, b.max_hostable_layers,
        "the TOTAL keeps its meaning for every consumer that reads it"
    );
    // No prompt, so no KV: the total is the room for new layers plus the 12
    // held — the same free memory, read two ways.
    assert_eq!(
        room.new_layers.map(|n| n.floor() as u32 + 12),
        a.max_hostable_layers,
        "room for new layers is the total less what is held"
    );
    assert_eq!(room.reused_share, 0.0, "no prompt, no KV for held layers");

    assert!(b.held_ranges.is_empty(), "a count is not a range");
    assert!(
        b.published_room.is_none(),
        "a peer that published only a count is priced as before"
    );
}

/// A peer that says how much of a model it is holding is charged full weight
/// for everything beyond that, instead of being handed the model for free.
///
/// The exemption is right for the layers a peer HAS resident — its advertised
/// free memory already excludes those weights — and wrong for the rest. Before
/// peers reported a count, "warm" was a bare flag and every layer was exempt,
/// so a peer warm for a slice of a model could be credited with the whole of it.
#[test]
fn only_the_layers_a_peer_actually_holds_are_exempt_from_their_weight() {
    // 1 GB free beside what is resident; 32 layers at ~94 MB each; no KV, so
    // the arithmetic is purely about weights.
    let cap = capability_with_gpu(Some(1024));
    let bytes_per_layer = 3_000u64 * 1_048_576 / 32;

    // Says it holds 8. It can keep those and buy what 1 GB pays for beyond.
    let reported = super::max_hostable_layers(
        32,
        Some(&cap),
        "test-model",
        bytes_per_layer,
        super::PeerResidency::Layers(8),
        1.0,
        0,
        0,
    );
    let bought = (1024u64 * 1_048_576) / bytes_per_layer;
    assert_eq!(
        reported,
        Some(8 + bought as u32),
        "resident layers are free; the rest are not"
    );
    assert!(
        reported.is_some_and(|k| k < 32),
        "it must NOT be credited with the whole model: {reported:?}"
    );

    // The control: the same peer saying nothing keeps the old, generous answer,
    // because charging an older build in full would route around it.
    let silent = super::max_hostable_layers(
        32,
        Some(&cap),
        "test-model",
        bytes_per_layer,
        super::PeerResidency::WarmAmountUnknown,
        1.0,
        0,
        0,
    );
    assert_eq!(silent, None, "no KV and nothing to charge means unknown");

    // And a cold peer pays for everything, exactly as before.
    let cold = super::max_hostable_layers(
        32,
        Some(&cap),
        "test-model",
        bytes_per_layer,
        super::PeerResidency::Cold,
        1.0,
        0,
        0,
    );
    assert_eq!(cold, Some(bought as u32));
}

/// Resident layers are free of WEIGHT, not of this prompt's KV cache — the peer
/// has not paid for that yet. A prompt whose KV will not fit beside the resident
/// weights reduces how many of those layers this request can use.
#[test]
fn a_resident_layer_still_pays_for_this_prompts_kv() {
    // 16 MB free, 8 resident layers, 4 MB of KV per layer: only 4 fit.
    let cap = capability_with_gpu(Some(16));
    let answer = super::max_hostable_layers(
        32,
        Some(&cap),
        "test-model",
        3_000u64 * 1_048_576 / 32,
        super::PeerResidency::Layers(8),
        1.0,
        4 * 1_048_576,
        0,
    );
    assert_eq!(
        answer,
        Some(4),
        "the KV of resident layers comes off the top: {answer:?}"
    );
}

/// A warm peer's bound is charged KV only, so a short prompt makes the divisor
/// a few hundred KB and the quotient absurd. Reported from the field on
/// 2026-09-11: the same peer read 97 layers cold and **14008 warm**, for a
/// 32-layer model.
///
/// The ceiling does not repair the exemption — `peer_model_is_warm` answers
/// about the MODEL, not which of its layers are resident, so a peer warm for
/// part of a model is still credited with weights it has not paid for. It stops
/// the figure being nonsense, and stops the capacity bound silently ceasing to
/// bound a warm peer at all.
#[test]
fn a_warm_peers_bound_cannot_exceed_the_layers_the_model_has() {
    // 4 GB free beside the resident model, and a prompt whose KV costs 256 KB
    // per layer — the shape that produced 14008.
    let cap = capability_with_gpu(Some(4096));
    let unclamped = super::max_hostable_layers(
        u32::MAX,
        Some(&cap),
        "test-model",
        3_000u64 * 1_048_576 / 32,
        super::PeerResidency::WarmAmountUnknown,
        super::DELEGATE_VRAM_MARGIN,
        256 * 1024,
        0,
    );
    assert!(
        unclamped.is_some_and(|k| k > 1000),
        "the field figure must still be reproducible without a ceiling: {unclamped:?}"
    );

    let clamped = super::max_hostable_layers(
        32,
        Some(&cap),
        "test-model",
        3_000u64 * 1_048_576 / 32,
        super::PeerResidency::WarmAmountUnknown,
        super::DELEGATE_VRAM_MARGIN,
        256 * 1024,
        0,
    );
    assert_eq!(
        clamped,
        Some(32),
        "nothing can host more layers of a model than the model has"
    );
}

#[test]
fn a_peer_already_serving_the_model_is_not_capped_by_its_free_memory() {
    // A 3 GB model over 32 layers, and a card reporting 200 MB free because it
    // is busy running that very model.
    let bytes_per_layer = 3_000u64 * 1_048_576 / 32;
    let cap = capability_with_gpu(Some(200));

    let cold = super::max_hostable_layers(
        u32::MAX,
        Some(&cap),
        "test-model",
        bytes_per_layer,
        super::PeerResidency::Cold,
        super::DELEGATE_VRAM_MARGIN,
        0,
        0,
    );
    assert!(
        cold.is_some_and(|k| k < 32),
        "a COLD peer with 200 MB free cannot take a 3 GB model: {cold:?}"
    );

    let warm = super::max_hostable_layers(
        u32::MAX,
        Some(&cap),
        "test-model",
        bytes_per_layer,
        super::PeerResidency::WarmAmountUnknown,
        super::DELEGATE_VRAM_MARGIN,
        0,
        0,
    );
    assert_eq!(
        warm, None,
        "a peer already serving this model has already paid for it — the free \
         figure excludes the weights it is running"
    );
}

/// The prompt's KV cache is part of what a peer must hold for THIS request, and
/// the bound used to price weights only (gotcha #447): a warm 6 GB card 500 ms
/// away was handed 24 layers of an 8,111-token prompt, ~2.4 GB of KV it did not
/// have, and its worker died in attention. Gemma-2 geometry: 4 KV heads × 256,
/// f32 plus the f16 mirror = 12 KB per position per layer, 295 KB over 24 layers.
#[test]
fn a_long_prompt_shrinks_the_layers_a_peer_may_take() {
    let bytes_per_layer = 1_600u64 * 1_048_576 / 26; // a 1.6 GB Q4 over 26 layers
    let cap = capability_with_gpu(Some(3_000));
    let per_position_per_layer = 2 * 4 * 256 * 6; // K+V, 4 heads × 256, f32 + f16 mirror
    let short = super::max_hostable_layers(
        u32::MAX,
        Some(&cap),
        "test-model",
        bytes_per_layer,
        super::PeerResidency::Cold,
        super::DELEGATE_VRAM_MARGIN,
        per_position_per_layer * 19,
        0,
    );
    let long = super::max_hostable_layers(
        u32::MAX,
        Some(&cap),
        "test-model",
        bytes_per_layer,
        super::PeerResidency::Cold,
        super::DELEGATE_VRAM_MARGIN,
        per_position_per_layer * 8_111,
        0,
    );
    assert!(short.is_some() && long.is_some());
    assert!(
        long.unwrap() < short.unwrap(),
        "an 8k prompt must leave room for fewer layers than a 19-token one: {long:?} vs {short:?}"
    );
    // 3000 MB / 1.1 margin ≈ 2727 MB usable; each layer costs ~63 MB of weights
    // plus ~99.6 MB of KV for 8,111 positions → 16 layers, not 26.
    assert!(
        long.unwrap() < 26,
        "the whole model no longer 'fits': {long:?}"
    );
}

/// A WARM peer has paid for its weights but not for this prompt's cache: its
/// free memory bounds the layers by the KV term alone. Before, warm meant
/// uncapped, which is exactly the #447 card.
#[test]
fn a_warm_peer_is_still_bounded_by_the_prompts_kv() {
    let bytes_per_layer = 1_600u64 * 1_048_576 / 26;
    let cap = capability_with_gpu(Some(1_000)); // 1 GB free beside the resident weights
    let per_position_per_layer = 2 * 4 * 256 * 6;
    // Unknown prompt: warm stays uncapped, as it always was.
    assert_eq!(
        super::max_hostable_layers(
            u32::MAX,
            Some(&cap),
            "test-model",
            bytes_per_layer,
            super::PeerResidency::WarmAmountUnknown,
            super::DELEGATE_VRAM_MARGIN,
            0,
            0
        ),
        None
    );
    // 8,111 positions × 12 KB ≈ 99.6 MB per layer against ~909 MB usable → 9 layers.
    let capped = super::max_hostable_layers(
        u32::MAX,
        Some(&cap),
        "test-model",
        bytes_per_layer,
        super::PeerResidency::WarmAmountUnknown,
        super::DELEGATE_VRAM_MARGIN,
        per_position_per_layer * 8_111,
        0,
    );
    assert!(
        capped.is_some_and(|k| k < 24),
        "a warm card with 1 GB free cannot take 24 layers of an 8k prompt: {capped:?}"
    );
}

/// When this node keeps a request a peer was priced far cheaper for, the
/// decision has to name that peer.
///
/// The candidate list is logged with a cost per node, so three reports in one
/// day reduced to "a peer priced 55x cheaper was right there and nothing says
/// why it was not used" — twice with the reporter reasonably inferring a
/// penalty mechanism that does not exist. The reason was always logged; what it
/// was a reason ABOUT was not.
#[test]
fn the_cheapest_peer_that_was_passed_over_can_be_named() {
    let local = local_full_coverage();
    let mut near = willing_peer(0xBB, LAYERS);
    near.latency_ms = 5;
    near.est_tokens_per_sec = 40.0;
    let mut far = willing_peer(0xCC, LAYERS);
    far.latency_ms = 400;
    far.est_tokens_per_sec = 3.0;
    // Holds only half the model, so it is not a whole-model alternative at all.
    let partial = willing_peer(0xDD, LAYERS / 2);

    let cands = vec![local, far, near, partial];
    let p = super::cheapest_whole_model_peer(&cands, &local_id(), LAYERS, Some(4_000), false)
        .expect("a peer");
    assert_eq!(
        p.candidate.node_id,
        NodeId([0xBB; 32]),
        "the nearest, fastest whole-model holder is the one a reader will ask about"
    );
    assert!(p.cost_ms > 0.0);
    assert_eq!(p.unusable_because, None, "and it really was usable");

    // The local node is never its own alternative, and a node holding only part
    // of the model is not one either.
    let alone = vec![local_full_coverage(), willing_peer(0xDD, LAYERS / 2)];
    assert!(
        super::cheapest_whole_model_peer(&alone, &local_id(), LAYERS, Some(4_000), false).is_none()
    );
}

/// **A peer's idle workers of OTHER models are room for this one** (#447).
/// After serving ten models in turn, a computer's card read 3 free layers of a
/// 14B to every coordinator while its own admission would have reclaimed the
/// rest. The bound counts what those workers give way — and never a worker of
/// the model being planned, whose layers are held ranges.
#[test]
fn a_peers_idle_workers_of_other_models_are_room_for_this_one() {
    let mut cap = capability_with_gpu(Some(300));
    cap.resident_layers = vec![swarmllm_types::ResidentModelLayers {
        model_id: "idle-other".into(),
        layers: 26,
        ranges: Vec::new(),
        decode_us_per_layer: None,
        card_layers: Some(26),
        gives_way: Some(swarmllm_types::GivesWay {
            card_mb: 4_000,
            machine_mb: 0,
        }),
        card_free_at_load_mb: None,
        on_processor_because: None,
        expert_banks: None,
        end_guesser: None,
    }];
    let bytes_per_layer = 100 * 1_048_576;
    let bound = |model: &str| {
        super::max_hostable_layers(
            u32::MAX,
            Some(&cap),
            model,
            bytes_per_layer,
            super::PeerResidency::Cold,
            1.0,
            0,
            0,
        )
        .unwrap()
    };
    assert_eq!(
        bound("a-14b"),
        43,
        "300 MB free + 4,000 given way, 100 MB a layer"
    );
    assert_eq!(
        bound("idle-other"),
        3,
        "a worker of the model itself is never room for it"
    );
}

/// Two requests scheduled inside one 30-second gossip window must not both be
/// told the peer has all its memory free.
///
/// Live on v0.3.153/.154 (gotcha #457): two requests 3 ms apart, both accepted
/// whole onto one peer against the identical `peer_free_vram_mb=Some(4598)`.
/// Sixteen seconds later one died with a driver-level out-of-memory inside
/// `mlp` while the other went on decoding — and the loser, resent alone
/// afterwards, completed cleanly in 62 s.
#[test]
fn memory_already_booked_on_a_peer_is_not_offered_twice() {
    let cap = capability_with_gpu(Some(4_600));
    // 100 MB per layer, no prompt term — the arithmetic is not what is under
    // test here, the deduction is.
    let bytes_per_layer = 100 * 1_048_576;

    let free = super::max_hostable_layers(
        u32::MAX,
        Some(&cap),
        "test-model",
        bytes_per_layer,
        super::PeerResidency::Cold,
        super::DELEGATE_VRAM_MARGIN,
        0,
        0,
    )
    .expect("an advertised card yields a bound");
    let booked = super::max_hostable_layers(
        u32::MAX,
        Some(&cap),
        "test-model",
        bytes_per_layer,
        super::PeerResidency::Cold,
        super::DELEGATE_VRAM_MARGIN,
        0,
        4_000,
    )
    .expect("still a bound, just a smaller one");
    assert!(
        booked < free,
        "memory this node has already committed must not be offered again: \
         {free} layers free, {booked} after booking 4000 MB"
    );

    // Over-committed reads as no room, never as all of it — the subtraction
    // saturates rather than wrapping.
    assert_eq!(
        super::max_hostable_layers(
            u32::MAX,
            Some(&cap),
            "test-model",
            bytes_per_layer,
            super::PeerResidency::Cold,
            super::DELEGATE_VRAM_MARGIN,
            0,
            99_999
        ),
        Some(0)
    );

    // And a peer that has told us NOTHING is still unknown, not full: our own
    // commitments cannot manufacture information the peer never sent.
    let silent = capability_with_gpu(None);
    assert_eq!(
        super::max_hostable_layers(
            u32::MAX,
            Some(&silent),
            "test-model",
            bytes_per_layer,
            super::PeerResidency::Cold,
            super::DELEGATE_VRAM_MARGIN,
            0,
            4_000
        ),
        None
    );
}

/// A peer's room for a prompt is charged each layer of a Gemma model by its
/// own shape, and a windowed layer at most its window only where the peer
/// says its caches slide — read as wide as such a peer reads a prompt
/// (`COPIED_CHUNK_MAX_TOKENS`). Gemma 4 12B on a processor at 32,768
/// positions: 4.2 GiB, where the bound charged 24 GiB (#281 (4)).
#[test]
fn a_peers_room_for_a_prompt_charges_a_windowed_layer_its_window() {
    let meta = crate::inference::split::tests::gemma2::gemma4_12b_geometry();
    assert!(meta.kv_layout.is_some(), "the header's layout is read");
    let positions = 32_768u32;
    let processor = |slides_windows| super::KvDevice {
        slides_windows,
        ..super::KvDevice::PROCESSOR
    };
    // f32 K and V a position: 40 windowed layers of 8 x 256, 8 global of 1 x 512.
    let (windowed, global) = (40 * 2 * 8 * 256 * 4u64, 8 * 2 * 512 * 4u64);
    let held = crate::inference::split::kv_cache::most_positions_a_window_holds(
        1024,
        crate::inference::layers::kv_growth_quantum(meta.context_length.max(1)),
        crate::inference::prefill_pacer::COPIED_CHUNK_MAX_TOKENS,
    ) as u64;
    let p = u64::from(positions);
    let slides = super::prompt_kv_bytes_per_layer(&meta, processor(true), positions);
    assert_eq!(slides, (global * p + windowed * held).div_ceil(48));
    // A peer that does not say so keeps every position — each layer still
    // at its own shape.
    let keeps_all = super::prompt_kv_bytes_per_layer(&meta, processor(false), positions);
    assert_eq!(keeps_all, ((global + windowed) * p).div_ceil(48));
    assert!(
        keeps_all > 5 * slides,
        "{keeps_all} per layer flat against {slides} windowed"
    );
    // Shorter than what a window holds, the window saves nothing.
    assert_eq!(
        super::prompt_kv_bytes_per_layer(&meta, processor(true), 1000),
        super::prompt_kv_bytes_per_layer(&meta, processor(false), 1000)
    );
    // A card keeping f32 plus the f16 mirror never slides it, whatever it says.
    let mirrored = |slides_windows| super::KvDevice {
        on_card: true,
        keeps_half: false,
        keeps_8bit: false,
        slides_windows,
    };
    assert_eq!(
        super::prompt_kv_bytes_per_layer(&meta, mirrored(true), positions),
        super::prompt_kv_bytes_per_layer(&meta, mirrored(false), positions)
    );
    // Geometry without the layout (a serialized copy) is charged flat: every
    // layer at the first layer's shape, every position.
    let unread = crate::inference::split::GgufTensorMeta {
        kv_layout: None,
        unbuilt_part: None,
        turned: false,
        ..meta.clone()
    };
    assert_eq!(
        super::prompt_kv_bytes_per_layer(&unread, processor(true), positions),
        super::kv_bytes_per_position_per_layer(&unread, processor(true)) * p
    );
}

/// The coordinator prices a position the way the worker charges it: the half
/// cache on a card that keeps one, f32 plus the mirror on one that does not,
/// f32 alone on a processor.
#[test]
fn a_prompt_position_is_priced_like_the_worker_charges_it() {
    let card_f32 = super::KvDevice {
        on_card: true,
        keeps_half: false,
        keeps_8bit: false,
        slides_windows: false,
    };
    let card_half = super::KvDevice {
        on_card: true,
        keeps_half: true,
        keeps_8bit: false,
        slides_windows: false,
    };
    let meta = crate::inference::split::GgufTensorMeta {
        tensors: Default::default(),
        tensor_data_offset: 0,
        model_name: None,
        head_count: 8,
        head_count_kv: 4,
        block_count: 26,
        embedding_length: 2304,
        head_dim: 256,
        rope_dim: 256,
        rope_freq_base: 10_000.0,
        rms_norm_eps: 1e-6,
        expert_count: 0,
        expert_used_count: 0,
        architecture: "gemma2".into(),
        context_length: 8192,
        pooling_type: 0,
        kv_layout: None,
        unbuilt_part: None,
        turned: false,
        shared_kv_layers: 0,
    };
    // GQA on a card that keeps the half cache: f16 alone → 2 bytes per element.
    assert_eq!(
        super::kv_bytes_per_position_per_layer(&meta, card_half),
        2 * 4 * 256 * 2
    );
    // GQA on a card that does not (every build before it): f32 + f16 mirror → 6.
    assert_eq!(
        super::kv_bytes_per_position_per_layer(&meta, card_f32),
        2 * 4 * 256 * 6
    );
    // On a processor there is no mirror, whatever the node keeps on a card.
    assert_eq!(
        super::kv_bytes_per_position_per_layer(&meta, super::KvDevice::PROCESSOR),
        2 * 4 * 256 * 4
    );
    // A processor advertising 8-bit rows (#606): 17 bytes for every 16 values.
    let processor_8bit = super::KvDevice {
        keeps_half: true,
        keeps_8bit: true,
        ..super::KvDevice::PROCESSOR
    };
    assert_eq!(
        super::kv_bytes_per_position_per_layer(&meta, processor_8bit),
        2 * 4 * 256 * 17 / 16
    );
    let capability = |features| crate::types::NodeCapability {
        features,
        ..slow_peer_capability(&NodeId([7; 32]))
    };
    use swarmllm_types::features::{KV_HALF_ON_PROCESSOR, KV_Q8_ON_PROCESSOR};
    assert_eq!(
        super::KvDevice::advertised(Some(&capability(KV_HALF_ON_PROCESSOR | KV_Q8_ON_PROCESSOR))),
        processor_8bit
    );
    // An MHA model keeps no mirror on a card without the half cache, and the
    // half cache on one with it.
    let mha = crate::inference::split::GgufTensorMeta {
        head_count: 8,
        head_count_kv: 8,
        ..meta.clone()
    };
    assert_eq!(
        super::kv_bytes_per_position_per_layer(&mha, card_f32),
        2 * 8 * 256 * 4
    );
    assert_eq!(
        super::kv_bytes_per_position_per_layer(&mha, card_half),
        2 * 8 * 256 * 2
    );
    // A head the card's decode kernel does not cover keeps the f32 layout
    // even on a card with the half cache — the peer would, too.
    let wide = crate::inference::split::GgufTensorMeta {
        head_dim: 320,
        ..meta.clone()
    };
    assert_eq!(
        super::kv_bytes_per_position_per_layer(&wide, card_half),
        2 * 4 * 320 * 6
    );
    // DeepSeek-2's MLA keeps f32 wherever it runs, even on a peer advertising
    // the half cache, though its geometry would pass the decode kernel's — the
    // header's architecture is what says so (review of #194).
    let mla = crate::inference::split::GgufTensorMeta {
        architecture: "deepseek2".into(),
        head_count: 16,
        head_count_kv: 16,
        head_dim: 192,
        ..meta.clone()
    };
    assert_eq!(
        super::kv_bytes_per_position_per_layer(&mla, card_half),
        2 * 16 * 192 * 4
    );
    // Qwen 3.5's shape: three in four layers recurrent (`ssm_conv1d`), keeping
    // a fixed state rather than a cache — so a layer costs a quarter of an
    // attention layer on average (#228).
    let recurrent = (0..24u32)
        .filter(|il| (il + 1) % 4 != 0)
        .map(|il| {
            (
                format!("blk.{il}.ssm_conv1d.weight"),
                crate::inference::split::TensorLocation { offset: 0, size: 1 },
            )
        })
        .collect();
    let qwen35 = crate::inference::split::GgufTensorMeta {
        tensors: recurrent,
        block_count: 24,
        ..meta.clone()
    };
    assert_eq!(
        super::kv_bytes_per_position_per_layer(&qwen35, super::KvDevice::PROCESSOR),
        2 * 4 * 256 * 4 / 4
    );
}

/// Unknown must still mean unknown: a peer that gossips nothing, or gossips the
/// zero every node before v0.3.103 sent, is routed to exactly as before.
#[test]
fn an_unreadable_memory_figure_never_caps_a_peer() {
    assert_eq!(
        super::max_hostable_layers(
            u32::MAX,
            None,
            "test-model",
            1024,
            super::PeerResidency::Cold,
            super::DELEGATE_VRAM_MARGIN,
            0,
            0
        ),
        None
    );

    let zeroed = capability_with_gpu(Some(0));
    assert_eq!(
        super::max_hostable_layers(
            u32::MAX,
            Some(&zeroed),
            "test-model",
            1024,
            super::PeerResidency::Cold,
            super::DELEGATE_VRAM_MARGIN,
            0,
            0
        ),
        None,
        "zero free VRAM is what a pre-v0.3.103 node always advertised — it is \
         no information, not 'no room' (gotcha #330)"
    );
}

// ---------------------------------------------------------------------------
// A node holding every layer that would run the model on its PROCESSOR lets
// the priced search compete with its fast path (gotcha #444). In this build
// `ModelProcessPool::serves_on_cpu` is always true — there is no card — so
// every assembly below is on the processor side of that question.
// ---------------------------------------------------------------------------

/// What the local processor is said to manage on a 7B in these tests: the
/// tester's node (5.5 tok/s on its 14B, more on a 7B). Pinned, because the
/// real figure is measured on the machine running the test — a loaded CI
/// runner measured itself slow enough to send the short-prompt control to
/// cards 900 ms away (2026-09-03).
const LOCAL_PROCESSOR_TPS: f32 = 8.0;

/// #616: right after a restart no forward to any peer has been timed, so a
/// plan rests on the peers' exchanges alone — and one sample can read 3-7x the
/// link (Australia priced at 956 ms against the 128 it read three minutes
/// later). The planner prices the least of the last four; the raw sample stays
/// `latency_ms`, for the waits built from it.
#[test]
fn a_peer_no_forward_has_timed_is_priced_by_its_least_recent_exchange_not_a_lone_spike() {
    use crate::daemon::state::exchange_price::ExchangePrice;
    let state = make_shared_state();
    let local = state.identity.node_id().clone();
    let peer = NodeId([0x61; 32]);
    let mut info = gpu_holder_info(&peer, 956, 20.0);
    state.peer_registry.insert(peer.clone(), info.clone());
    state.connected_node_ids.insert(peer.clone());
    for ms in [131, 140, 956] {
        state.note_exchange_round_trip(&peer, ms);
    }

    let (reach, latency, _) = PipelineScheduler::new(state.clone()).get_peer_metrics(&peer, &local);
    assert!(matches!(reach, ReachTier::DirectMeasured));
    assert_eq!(latency, 131, "priced at the spike, not the link");
    assert_eq!(
        state.peer_registry.get(&peer).unwrap().latency_ms,
        Some(956),
        "the raw sample is kept for the waits built from it"
    );

    let now = std::time::Instant::now();
    assert_eq!(
        state.priced_round_trip_ms_as(&info, ExchangePrice::Last, now),
        Some(956),
        "the A/B arm prices the last sample, as before"
    );
    info.ack_srtt_ms = Some(180);
    assert_eq!(
        state.priced_round_trip_ms_as(&info, ExchangePrice::LeastOfRecent, now),
        Some(180),
        "a timed forward is what forwarding costs, whatever the exchanges read"
    );
}

/// A holder with a card advertising room, at `latency_ms`, stating a speed.
fn gpu_holder_info(node: &NodeId, latency_ms: u32, tokens_per_sec: f32) -> PeerInfo {
    let mut cap = capability_with_gpu(Some(24_000));
    cap.node_id = node.clone();
    cap.est_tokens_per_sec_7b = tokens_per_sec;
    PeerInfo {
        node_id: node.clone(),
        addresses: vec![],
        capability: Some(cap),
        last_seen: chrono::Utc::now(),
        latency_ms: Some(latency_ms),
        trust_score: 0.9,
        peer_id_bytes: None,
        ack_srtt_ms: None,
        active_request_count: 0,
        first_seen: 0,
        verified_transaction_count: 0,
        is_lan_peer: false,
        goodput_bytes_per_sec: None,
        goodput_samples: 0,
    }
}

/// The local node holds both halves of a two-shard model; peers B and C hold
/// one half each, on cards, `peer_latency_ms` away. No single peer holds the
/// whole model, so the whole-model hand-off cannot fire — only a pipeline can.
fn processor_holder_beside_two_gpu_halves(
    peer_latency_ms: u32,
    peer_tokens_per_sec: f32,
) -> (Arc<SharedState>, NodeId, NodeId, NodeId) {
    processor_holder_beside_two_gpu_halves_with(peer_latency_ms, peer_tokens_per_sec, |_| {})
}

/// As above, with a hook on the config — used to turn `parallax_routing` off,
/// which is what makes the gate's hand-off the whole decision rather than a
/// proposal the priced search then weighs.
fn processor_holder_beside_two_gpu_halves_with(
    peer_latency_ms: u32,
    peer_tokens_per_sec: f32,
    tweak: impl FnOnce(&mut Config),
) -> (Arc<SharedState>, NodeId, NodeId, NodeId) {
    let state = make_shared_state_with(|c| {
        // Written when prompt privacy came on by itself wherever this node held
        // both ends, and the tests on it are about the boomerang that rule
        // makes; it is off by default since 2026-11-09. The default's own route
        // here: `by_default_the_cards_read_the_prompt_with_no_ends_kept_here`.
        c.inference.encrypted_pipeline_auto = true;
        tweak(c)
    });
    let local = state.identity.node_id().clone();
    let b = NodeId([0xB1; 32]);
    let c = NodeId([0xC1; 32]);
    let model = "split-14b";
    let shards = vec![
        ShardInfo {
            index: 0,
            layer_range: (0, 16),
            size_bytes: 2_000_000_000,
            hash: [0u8; 32],
            tensors: vec![],
        },
        ShardInfo {
            index: 1,
            layer_range: (16, 32),
            size_bytes: 2_000_000_000,
            hash: [1u8; 32],
            tensors: vec![],
        },
    ];
    state
        .model_registry
        .register_manifest(make_manifest(model, 32, shards));
    let sid = |i: u32| ShardId {
        model_id: ModelId(model.into()),
        index: i,
    };
    state
        .model_registry
        .record_shard_holder(sid(0), local.clone());
    state
        .model_registry
        .record_shard_holder(sid(1), local.clone());
    state.model_registry.record_shard_holder(sid(0), b.clone());
    state.model_registry.record_shard_holder(sid(1), c.clone());
    for n in [&b, &c] {
        state.peer_registry.insert(
            n.clone(),
            gpu_holder_info(n, peer_latency_ms, peer_tokens_per_sec),
        );
        state.connected_node_ids.insert(n.clone());
    }
    (state, local, b, c)
}

/// The privacy notice fires for the route the SEARCH chose (#165). With the
/// priced search on — the default — the gate's notice was skipped, and nothing
/// else priced privacy, so a boomerang that more than doubled the wait went
/// unexplained (GLM-4-9B: five segments, 95 s for 48 tokens, 2026-10-04).
#[test]
fn the_search_s_boomerang_says_what_privacy_costs() {
    let (state, local, b, c) = processor_holder_beside_two_gpu_halves(5, 20.0);
    // Everyone loads instantly: this is about privacy's cost in steady state.
    // With every machine cold at the 10 s/GiB prior, ~37 s of loading lands
    // in the plan WITHOUT privacy too and the ratio falls under the notice's
    // threshold — true of a first request, not what this test is about.
    for n in [&b, &c] {
        state
            .peer_registry
            .get_mut(n)
            .unwrap()
            .capability
            .as_mut()
            .unwrap()
            .model_load_ms_per_gib = Some(1);
    }
    state.model_process_pool.observe_load_for_test(1 << 30, 1);
    let model = ModelId("split-14b".into());
    assert!(
        state.encrypted_pipeline_for(&model),
        "privacy is auto-on here"
    );
    assert!(
        state.config.inference.parallax_routing,
        "the search decides"
    );
    let scheduler =
        PipelineScheduler::with_local_processor_speed(state.clone(), LOCAL_PROCESSOR_TPS);
    let assignment = scheduler
        .assemble_pipeline_for(
            &model,
            &local,
            uuid::Uuid::new_v4(),
            super::Purpose::Route,
            Some(14_000),
            crate::types::KeepAsked::Unasked,
        )
        .unwrap();
    let segs = &assignment.segments;
    assert!(
        segs.first().unwrap().node_id == local
            && segs.last().unwrap().node_id == local
            && segs.iter().any(|s| s.node_id == b || s.node_id == c),
        "the control: the search must have chosen a boomerang, got {segs:?}"
    );

    // The figure, from the same cost model the search used.
    let manifest = state.model_registry.get_manifest(&model).unwrap();
    let cands = scheduler.gather_candidates(
        &manifest,
        &local,
        uuid::Uuid::new_v4(),
        Some(14_000).into(),
        super::Purpose::Preview,
        &|| true,
        crate::types::KeepAsked::Unasked,
    );
    let cost = super::privacy_cost_of_plan(segs, &cands, &local, 32, Some(14_000), false)
        .expect("a boomerang with a prompt is priced");
    assert!(
        super::privacy_cost_is_worth_saying(cost.extra_ms, cost.without_ms),
        "the fixture must be one worth saying: {cost:?}"
    );
    // And it was said: the once-per-model limit is already spent.
    assert!(
        !state.note_privacy_cost_reported(&model, std::time::Duration::from_secs(600)),
        "the notice did not fire for the route the search chose"
    );
}

/// A preview plans the same route and says nothing — it is nobody's request.
#[test]
fn a_route_preview_never_announces_a_privacy_cost() {
    let (state, local, _b, _c) = processor_holder_beside_two_gpu_halves(5, 20.0);
    let model = ModelId("split-14b".into());
    let scheduler =
        PipelineScheduler::with_local_processor_speed(state.clone(), LOCAL_PROCESSOR_TPS);
    scheduler
        .assemble_pipeline_for(
            &model,
            &local,
            uuid::Uuid::new_v4(),
            super::Purpose::Preview,
            Some(14_000),
            crate::types::KeepAsked::Unasked,
        )
        .unwrap();
    assert!(
        state.note_privacy_cost_reported(&model, std::time::Duration::from_secs(600)),
        "a preview spent the notice"
    );
}

/// Only a plan privacy SHAPED is priced: one that starts and ends here with
/// someone else in the middle. A plan that never leaves this node, or one that
/// does not start here, costs nothing by it.
#[test]
fn only_a_boomerang_is_priced_for_privacy() {
    let local = NodeId([7; 32]);
    let mut here = simple_candidate(7, vec![(0, 32)]);
    here.est_tokens_per_sec = 5.0;
    let mut peer = simple_candidate(2, vec![(0, 32)]);
    peer.est_tokens_per_sec = 40.0;
    let cands = vec![here, peer];
    let seg = |byte: u8, range| segment(byte, range);
    let p = |segs: &[PipelineSegment]| {
        super::privacy_cost_of_plan(segs, &cands, &local, 32, Some(2_000), false)
    };
    assert!(p(&[seg(7, (0, 32))]).is_none(), "never leaves this node");
    assert!(
        p(&[seg(2, (0, 31)), seg(7, (31, 32))]).is_none(),
        "does not start here"
    );
    assert!(
        p(&[seg(7, (0, 1)), seg(2, (1, 32))]).is_none(),
        "does not end here"
    );
    let boomerang =
        p(&[seg(7, (0, 1)), seg(2, (1, 31)), seg(7, (31, 32))]).expect("a boomerang is priced");
    assert!(
        boomerang.extra_ms >= 0.0 && boomerang.without_ms > 0.0,
        "{boomerang:?}"
    );
    // No prompt, no price — not a claim that privacy is free.
    assert!(super::privacy_cost_of_plan(
        &[seg(7, (0, 1)), seg(2, (1, 31)), seg(7, (31, 32))],
        &cands,
        &local,
        32,
        None,
        false
    )
    .is_none());
}

/// The tester's case (gotcha #442, second half): a processor-only node that
/// holds every shard of a model no single card holds, two GPU peers on the LAN
/// each holding half, and an agent-sized prompt. The day before it held the
/// last shard, a three-segment pipeline across those cards answered in seconds;
/// holding it turned every request into minutes on the processor, because full
/// local coverage ended the search. The priced search must win here.
///
/// Holding both ends turns prompt privacy on automatically, so the winning
/// shape is the boomerang: embedding here, the two cards for the middle,
/// sampling here. The peers see encrypted hidden states and never the prompt.
#[test]
fn a_processor_bound_holder_hands_a_long_prompt_to_a_pipeline_of_faster_cards() {
    let (state, local, b, c) = processor_holder_beside_two_gpu_halves(5, 20.0);
    assert!(
        state.encrypted_pipeline_for(&ModelId("split-14b".into())),
        "the fixture holds both ends, so privacy must be auto-on"
    );
    let scheduler = PipelineScheduler::with_local_processor_speed(state, LOCAL_PROCESSOR_TPS);
    let assignment = scheduler
        .assemble_pipeline_for(
            &ModelId("split-14b".into()),
            &local,
            uuid::Uuid::new_v4(),
            super::Purpose::Route,
            Some(14_000),
            crate::types::KeepAsked::Unasked,
        )
        .unwrap();
    let shape: Vec<(NodeId, (u32, u32))> = assignment
        .segments
        .iter()
        .map(|s| (s.node_id.clone(), s.layer_range))
        .collect();
    assert_eq!(
        shape,
        vec![
            (local.clone(), (0, 1)),
            (b, (1, 16)),
            (c, (16, 31)),
            (local, (31, 32)),
        ],
        "embedding and sampling stay home, the cards take the middle; got {:?}",
        assignment.segments
    );
}

/// The field report of 2026-09-26, on the fixture above: the SAME long prompt,
/// but this node's worker already holds all of it but the last block — an
/// agent's second turn. Running it here re-reads a few dozen tokens; the cards
/// would read all 14,000. Priced cold, the request went to a chain and took
/// 847 s against a cache hit. It must stay here, as a whole-model run, the one
/// shape that goes through the cache.
///
/// Fails without the credit in `vertex_cost`: the plan is the four-segment
/// boomerang of the test above.
#[test]
fn a_processor_holder_keeps_a_prompt_its_worker_already_holds() {
    let (state, local, _b, _c) = processor_holder_beside_two_gpu_halves(5, 20.0);
    let scheduler = PipelineScheduler::with_local_processor_speed(state, LOCAL_PROCESSOR_TPS);
    let assignment = scheduler
        .assemble_pipeline_for(
            &ModelId("split-14b".into()),
            &local,
            uuid::Uuid::new_v4(),
            super::Purpose::Route,
            super::cached_prefix::PromptPlan {
                tokens: Some(14_000),
                cached_locally: 13_952,
                ..Default::default()
            },
            crate::types::KeepAsked::Unasked,
        )
        .unwrap();
    let shape: Vec<(NodeId, (u32, u32))> = assignment
        .segments
        .iter()
        .map(|s| (s.node_id.clone(), s.layer_range))
        .collect();
    assert_eq!(
        shape,
        vec![(local, (0, 32))],
        "a warm prompt is read here, whole-model, through the cache; got {:?}",
        assignment.segments
    );
}

/// The control: a cache hit is a PRICE, never a pin. Holding only the opening
/// 1,024 tokens of that prompt still leaves ~13,000 to read on the processor,
/// and the cards are still the faster route — SGLang's lesson that affinity
/// must stay overridable (their `cache_threshold` + balance thresholds).
#[test]
fn a_small_cached_prefix_does_not_keep_a_long_prompt_off_faster_cards() {
    let (state, local, b, c) = processor_holder_beside_two_gpu_halves(5, 20.0);
    let scheduler = PipelineScheduler::with_local_processor_speed(state, LOCAL_PROCESSOR_TPS);
    let assignment = scheduler
        .assemble_pipeline_for(
            &ModelId("split-14b".into()),
            &local,
            uuid::Uuid::new_v4(),
            super::Purpose::Route,
            super::cached_prefix::PromptPlan {
                tokens: Some(14_000),
                cached_locally: 1_024,
                ..Default::default()
            },
            crate::types::KeepAsked::Unasked,
        )
        .unwrap();
    let nodes: Vec<NodeId> = assignment
        .segments
        .iter()
        .map(|s| s.node_id.clone())
        .collect();
    assert_eq!(
        nodes,
        vec![local.clone(), b, c, local],
        "{:?}",
        assignment.segments
    );
}

/// The default since 2026-11-09 (#427): holding a model's ends no longer
/// switches prompt privacy on, so nothing keeps the first and last layers on
/// this processor — the long prompt is read on the cards from the first layer.
/// With the automatic rule on, the same layout is the boomerang above.
#[test]
fn by_default_the_cards_read_the_prompt_with_no_ends_kept_here() {
    let (state, local, b, c) = processor_holder_beside_two_gpu_halves_with(5, 20.0, |c| {
        c.inference.encrypted_pipeline_auto = false;
    });
    let model = ModelId("split-14b".into());
    assert!(
        !state.encrypted_pipeline_for(&model),
        "fixture: the default leaves prompt privacy off though both ends are held"
    );
    let scheduler = PipelineScheduler::with_local_processor_speed(state, LOCAL_PROCESSOR_TPS);
    let assignment = scheduler
        .assemble_pipeline_for(
            &model,
            &local,
            uuid::Uuid::new_v4(),
            super::Purpose::Route,
            super::cached_prefix::PromptPlan {
                tokens: Some(14_000),
                ..Default::default()
            },
            crate::types::KeepAsked::Unasked,
        )
        .unwrap();
    let nodes: Vec<NodeId> = assignment
        .segments
        .iter()
        .map(|s| s.node_id.clone())
        .collect();
    assert_ne!(
        nodes.first(),
        Some(&local),
        "the first layers go to a card: {:?}",
        assignment.segments
    );
    assert!(
        nodes.contains(&b) && nodes.contains(&c),
        "both cards: {:?}",
        assignment.segments
    );
}

/// The credit applies to a WHOLE-MODEL run and nothing else. A segment of a
/// split never looks the cache up, so pricing one as warm would promise a
/// saving the chain cannot deliver.
#[test]
fn a_cached_prefix_is_credited_only_to_a_whole_model_run() {
    let mut warm = local_full_coverage();
    let local = warm.node_id.clone();
    let cold = warm.clone();
    warm.cached_prefix_tokens = 8_000;
    let price = |c: &NodeCandidate, range: (u32, u32)| {
        super::parallax::vertex_cost(c, range, &local, 32, Some(10_000)).prefill_ms
    };
    assert!(
        price(&warm, (0, 32)) < price(&cold, (0, 32)) / 4.0,
        "a whole-model run here reads only the 2,000 tokens it does not hold"
    );
    assert_eq!(
        price(&warm, (0, 16)),
        price(&cold, (0, 16)),
        "a segment of a split reads the whole prompt whatever the worker holds"
    );
}

/// A SPLIT segment is credited the opening this node believes it holds — for
/// exactly the range it held it for, never another (a worker keys its stored
/// prompts by its layer range), and never for a whole model, where the n-gram
/// path would take the request and deliver nothing (`cached_prefix`'s doc).
#[test]
fn a_split_segment_is_credited_only_for_the_range_it_holds() {
    let mut holder = local_full_coverage();
    let local = NodeId([0x5A; 32]);
    let cold = holder.clone();
    holder.split_openings = vec![((16, 32), 2_240)];
    let price = |c: &NodeCandidate, range: (u32, u32)| {
        super::parallax::vertex_cost(c, range, &local, 32, Some(2_306)).prefill_ms
    };
    let held = price(&holder, (16, 32));
    let whole = price(&cold, (16, 32));
    assert!(
        (held - whole * 66.0 / 2_306.0).abs() < 1e-3 * whole,
        "the segment reads only the 66 tokens it does not hold: {held} of {whole}"
    );
    assert_eq!(
        price(&holder, (15, 32)),
        price(&cold, (15, 32)),
        "a wider range holds none of it"
    );
    assert_eq!(
        price(&holder, (0, 32)),
        price(&cold, (0, 32)),
        "a whole model is not a segment"
    );
}

/// FUTURE_WORK #10's residual, through the planner. This node holds the first
/// half; B and C both hold the second, C advertising more speed. B served the
/// conversation's last turn and stored its opening; C holds nothing of it. The
/// next turn must go to B and resume — priced on speed alone it went to C and
/// read the whole prompt again.
#[test]
fn the_next_turn_of_a_split_goes_to_the_peer_holding_its_opening() {
    let state = make_shared_state();
    let local = state.identity.node_id().clone();
    let (b, c) = (NodeId([0xB2; 32]), NodeId([0xC2; 32]));
    let model = "split-held-opening";
    let shard = |index: u32, layer_range: (u32, u32)| ShardInfo {
        index,
        layer_range,
        size_bytes: 2_000_000_000,
        hash: [index as u8; 32],
        tensors: vec![],
    };
    state.model_registry.register_manifest(make_manifest(
        model,
        32,
        vec![shard(0, (0, 16)), shard(1, (16, 32))],
    ));
    let sid = |index: u32| ShardId {
        model_id: ModelId(model.into()),
        index,
    };
    state
        .model_registry
        .record_shard_holder(sid(0), local.clone());
    for (n, tps) in [(&b, 20.0), (&c, 25.0)] {
        state.model_registry.record_shard_holder(sid(1), n.clone());
        state
            .peer_registry
            .insert(n.clone(), gpu_holder_info(n, 5, tps));
        state.connected_node_ids.insert(n.clone());
    }
    let scheduler = PipelineScheduler::new(state);
    let plan = |split_openings| {
        scheduler
            .assemble_pipeline_for(
                &ModelId(model.into()),
                &local,
                uuid::Uuid::new_v4(),
                super::Purpose::Route,
                super::cached_prefix::PromptPlan {
                    tokens: Some(2_306),
                    counted: false,
                    cached_locally: 0,
                    split_openings,
                    reply_tokens_at_most: None,
                    head_may_lead: false,
                    head_features: 0,
                    handed_off: Vec::new(),
                    may_guess_ahead: false,
                    yield_prior: YieldPrior::None.into(),
                    reply_kind: ReplyKind::Unsure,
                    explores_nothing: false,
                },
                crate::types::KeepAsked::Unasked,
            )
            .unwrap()
            .segments
            .last()
            .map(|s| (s.node_id.clone(), s.layer_range))
            .unwrap()
    };
    assert_eq!(
        plan(vec![]),
        (c.clone(), (16, 32)),
        "the control: the faster peer, on speed alone"
    );
    let held = vec![crate::inference::pipeline::HeldOpening {
        node: b.clone(),
        range: (16, 32),
        tokens: 2_240,
    }];
    assert_eq!(plan(held), (b, (16, 32)));
}

/// A peer that owns a card but runs its models on its processor
/// (`gpu_layers = 0`) still gossips the card, and says where its models go by
/// stating a system-memory budget. Priced by the card, it read prompts ~9x
/// faster than it can and was offered card memory it never uses; it must be
/// priced as the processor it runs on. Fails with `has_gpu` read off
/// `gpu.is_some()`.
#[test]
fn a_peer_running_on_its_processor_is_not_priced_as_its_card() {
    let (state, local, b, c) = processor_holder_beside_two_gpu_halves(5, 20.0);
    if let Some(mut peer) = state.peer_registry.get_mut(&b) {
        if let Some(cap) = peer.capability.as_mut() {
            cap.ram_model_budget_mb = Some(8_000);
        }
    }
    let manifest = state
        .model_registry
        .get_manifest(&ModelId("split-14b".into()))
        .unwrap();
    let scheduler = PipelineScheduler::new(state);
    let cands = scheduler.gather_candidates(
        &manifest,
        &local,
        uuid::Uuid::new_v4(),
        Some(14_000).into(),
        super::Purpose::Route,
        &|| true,
        crate::types::KeepAsked::Unasked,
    );
    let find = |n: &NodeId| cands.iter().find(|x| &x.node_id == n).unwrap();
    assert!(!find(&b).has_gpu, "B runs its models on its processor");
    assert_eq!(
        find(&b).gpu_vram_available_mb,
        None,
        "and its card is no room for this model"
    );
    assert!(
        find(&c).has_gpu,
        "C states no RAM budget: its card is where it runs"
    );
}

/// The same node with prompt privacy switched off hands the two cards a half
/// each and keeps nothing.
#[test]
fn with_privacy_off_the_processor_bound_holder_hands_the_whole_model_to_the_cards() {
    let (state, local, b, c) = processor_holder_beside_two_gpu_halves(5, 20.0);
    state
        .encrypted_pipeline_models
        .insert(ModelId("split-14b".into()), false);
    assert!(!state.encrypted_pipeline_for(&ModelId("split-14b".into())));
    let scheduler = PipelineScheduler::with_local_processor_speed(state, LOCAL_PROCESSOR_TPS);
    let assignment = scheduler
        .assemble_pipeline_for(
            &ModelId("split-14b".into()),
            &local,
            uuid::Uuid::new_v4(),
            super::Purpose::Route,
            Some(14_000),
            crate::types::KeepAsked::Unasked,
        )
        .unwrap();
    let nodes: Vec<NodeId> = assignment
        .segments
        .iter()
        .map(|s| s.node_id.clone())
        .collect();
    assert_eq!(nodes, vec![b, c], "{:?}", assignment.segments);
}

/// The control, and the guard against the reverted `cbbed678`: distant cards
/// and a short prompt. Every remote hop is charged per token, so at 900 ms a
/// pipeline costs far more than any processor's decode — the request stays
/// here, in the fast path's shape with nobody else involved. The same fixture
/// with the cards 5 ms away goes to them, so it is the distance that decides,
/// not the absence of a route.
#[test]
fn a_short_prompt_stays_on_the_processor_when_the_cards_are_far_away() {
    let assemble = |peer_latency_ms: u32| {
        let (state, local, _b, _c) = processor_holder_beside_two_gpu_halves(peer_latency_ms, 20.0);
        let scheduler = PipelineScheduler::with_local_processor_speed(state, LOCAL_PROCESSOR_TPS);
        let assignment = scheduler
            .assemble_pipeline_for(
                &ModelId("split-14b".into()),
                &local,
                uuid::Uuid::new_v4(),
                super::Purpose::Route,
                None,
                crate::types::KeepAsked::Unasked,
            )
            .unwrap();
        (local, assignment)
    };
    let (local, far) = assemble(900);
    assert_eq!(far.segments.len(), 1, "{:?}", far.segments);
    assert_eq!(far.segments[0].node_id, local);
    assert!(
        far.standbys.is_empty() && far.tp_groups.is_empty(),
        "the fast path's shape: nobody else involved"
    );
    let (local, near) = assemble(5);
    assert!(
        near.segments.iter().any(|s| s.node_id != local),
        "with the same cards on the LAN the route exists and is taken: {:?}",
        near.segments
    );
}

/// The price decides, not a distance constant: a processor slow enough makes
/// even cards 900 ms away the better route for a short prompt. This is the
/// arm a loaded CI runner produced by accident when the local speed was still
/// measured rather than pinned — correct routing for the input it was given.
#[test]
fn a_slow_enough_processor_hands_even_a_short_prompt_to_distant_cards() {
    let (state, local, _b, _c) = processor_holder_beside_two_gpu_halves(900, 20.0);
    let scheduler = PipelineScheduler::with_local_processor_speed(state, 0.2);
    let assignment = scheduler
        .assemble_pipeline_for(
            &ModelId("split-14b".into()),
            &local,
            uuid::Uuid::new_v4(),
            super::Purpose::Route,
            None,
            crate::types::KeepAsked::Unasked,
        )
        .unwrap();
    assert!(
        assignment.segments.iter().any(|s| s.node_id != local),
        "at 0.2 tok/s the processor loses to distant cards: {:?}",
        assignment.segments
    );
}

/// Prices under which the comparison added for report #017 stands aside, so a
/// test about one of the OTHER grounds is not silently decided by it.
fn chain_is_cheaper() -> super::RoutePrices {
    super::RoutePrices {
        local_ms: 1000.0,
        chain_ms: 100.0,
        local_route_is_available: true,
    }
}

/// The gate is named for a comparison it did not make. It approved a chain
/// priced at 3.5x the local processor on a live node — 22117 ms against
/// 6313 ms — and logged "a pipeline across peers' cards is priced faster"
/// over its own numbers (report #017).
///
/// The DP does minimise, so this is not merely a redundant second opinion:
/// its capacity-respecting pass DROPS the "stay fully local" vertex when this
/// node cannot hold every layer, so what it returns is the cheapest FEASIBLE
/// chain, which is not the same claim.
#[test]
fn a_pipeline_priced_dearer_than_the_processor_does_not_take_the_request() {
    let mut local = local_full_coverage();
    local.est_tokens_per_sec = 20.0;
    let peer = willing_peer(0xBB, LAYERS);
    let remote_chain = vec![PipelineSegment {
        node_id: peer.node_id.clone(),
        shard_id: peer.shard_id.clone(),
        layer_range: (0, LAYERS),
        fresh_slice: false,
    }];
    let dearer = super::RoutePrices {
        local_ms: 6313.48,
        chain_ms: 22117.55,
        local_route_is_available: true,
    };
    assert!(
        !super::pipeline_may_replace_processor_route(
            &remote_chain,
            &[local.clone(), peer.clone()],
            &local_id(),
            dearer
        )
        .takes_the_pipeline(),
        "the observed live figures: a chain at 3.5x the processor is not faster"
    );

    // The control, on the identical fixture: the same chain priced cheaper is
    // still taken, so this refuses on the PRICE and not on the shape.
    assert!(
        super::pipeline_may_replace_processor_route(
            &remote_chain,
            &[local, peer],
            &local_id(),
            chain_is_cheaper()
        )
        .takes_the_pipeline(),
        "a genuinely cheaper chain must still displace the processor"
    );
}

/// ...and the case that makes the comparison safe to add. A node whose loader
/// will refuse the whole model has no local route to keep, so the chain wins
/// at any price — it is not competing with the processor, it is the only way
/// the request is answered at all. Without this, adding the comparison would
/// have sent report #018's request home to a 503.
#[test]
fn a_node_that_cannot_hold_every_layer_gives_the_chain_the_request_at_any_price() {
    let mut local = local_full_coverage();
    local.est_tokens_per_sec = 20.0;
    let peer = willing_peer(0xBB, LAYERS);
    let remote_chain = vec![PipelineSegment {
        node_id: peer.node_id.clone(),
        shard_id: peer.shard_id.clone(),
        layer_range: (0, LAYERS),
        fresh_slice: false,
    }];
    let dearer_but_the_only_route = super::RoutePrices {
        local_ms: 6313.48,
        chain_ms: 22117.55,
        local_route_is_available: false,
    };
    assert!(
        super::pipeline_may_replace_processor_route(
            &remote_chain,
            &[local, peer],
            &local_id(),
            dearer_but_the_only_route
        )
        .takes_the_pipeline(),
        "there is no local route to give up, so the price of one is not a reason to stay"
    );
}

/// Unknown never excludes, on the local node as on every peer: an unreadable
/// footprint or an unset budget must leave the plan exactly as it was.
///
/// The pool here holds no worker, so every answer comes from the bound —
/// which is the arm this test is about. The resident-worker arm is
/// `a_model_this_node_is_already_running_is_not_judged_too_big_for_it`.
#[test]
fn an_unreadable_local_capacity_still_lets_this_node_run_the_whole_model() {
    let pool = crate::inference::process_pool::ModelProcessPool::new(std::path::PathBuf::from(
        "/tmp/swarmllm-local-capacity-test",
    ));
    let model = ModelId("split-14b".into());
    let mut local = local_full_coverage();
    assert!(
        local.max_hostable_layers.is_none(),
        "fixture must start unbounded, or this asserts nothing"
    );
    assert!(super::local_can_hold_every_layer(
        &pool, &model, &local, LAYERS, false
    ));
    local.max_hostable_layers = Some(LAYERS);
    assert!(super::local_can_hold_every_layer(
        &pool, &model, &local, LAYERS, false
    ));
    local.max_hostable_layers = Some(LAYERS - 1);
    assert!(
        !super::local_can_hold_every_layer(&pool, &model, &local, LAYERS, false),
        "one layer short is short"
    );
}

/// The loader's verdict outranks both estimates, which is the whole reason the
/// re-plan produces a different answer.
///
/// Admission refuses BEFORE allocating anything, so every live figure the
/// second plan reads is the one the first plan read: without this the retry
/// re-derives the identical route and re-attempts the load that just failed —
/// retrying an exhausted resource, which is the amplification pattern behind
/// most metastable failures rather than the failover it is meant to be.
///
/// It has to beat BOTH arms. `hosts_whole_model` is the one that would
/// otherwise survive, since a worker holding the model is normally conclusive.
#[test]
fn a_refusal_already_recorded_outranks_both_estimates() {
    let pool = crate::inference::process_pool::ModelProcessPool::new(std::path::PathBuf::from(
        "/tmp/swarmllm-local-refusal-test",
    ));
    let model = ModelId("split-14b".into());
    let mut local = local_full_coverage();

    // Unbounded — "unknown never excludes" — normally yes.
    assert!(
        super::local_can_hold_every_layer(&pool, &model, &local, LAYERS, false),
        "control: an unbounded local node takes the whole model"
    );
    assert!(
        !super::local_can_hold_every_layer(&pool, &model, &local, LAYERS, true),
        "the loader has already refused this request; the estimate does not get to overrule it"
    );

    // And with room to spare by the bound, which is the case that made the
    // first plan commit to this node in the first place.
    local.max_hostable_layers = Some(LAYERS + 8);
    assert!(
        super::local_can_hold_every_layer(&pool, &model, &local, LAYERS, false),
        "control: comfortably within the bound"
    );
    assert!(
        !super::local_can_hold_every_layer(&pool, &model, &local, LAYERS, true),
        "a comfortable estimate is still just an estimate once the load has been refused"
    );
}

/// The two remaining grounds for keeping the request here, after gotcha #479
/// removed the third (a blanket veto on any chain containing an unmeasured
/// peer). The all-local arm is unchanged; the other is now about the BASELINE
/// being known rather than the peer.
#[test]
fn the_processor_route_is_kept_for_an_all_local_chain_or_an_unpriced_baseline() {
    let mut local = local_full_coverage();
    let peer = willing_peer(0xBB, LAYERS);
    assert_eq!(
        peer.est_tokens_per_sec, 0.0,
        "the fixture must start unpriced"
    );
    let remote_chain = vec![PipelineSegment {
        node_id: peer.node_id.clone(),
        shard_id: peer.shard_id.clone(),
        layer_range: (0, LAYERS),
        fresh_slice: false,
    }];

    // Our own speed unknown: nothing to compare, so stay.
    assert!(
        !super::pipeline_may_replace_processor_route(
            &remote_chain,
            &[local.clone(), peer.clone()],
            &local_id(),
            chain_is_cheaper()
        )
        .takes_the_pipeline(),
        "with no price for running it here there is nothing to give up"
    );

    // Our own speed known: the search's verdict stands, even though the peer
    // is priced at the prior — that prior is what makes it safe.
    local.est_tokens_per_sec = 0.4;
    assert!(
        super::pipeline_may_replace_processor_route(
            &remote_chain,
            &[local.clone(), peer.clone()],
            &local_id(),
            chain_is_cheaper()
        )
        .takes_the_pipeline(),
        "an unmeasured peer is priced pessimistically, not excluded"
    );

    // An all-local chain is the fast path by another name, whatever is known.
    let local_chain = vec![PipelineSegment {
        node_id: local.node_id.clone(),
        shard_id: local.shard_id.clone(),
        layer_range: (0, LAYERS),
        fresh_slice: false,
    }];
    assert!(
        !super::pipeline_may_replace_processor_route(
            &local_chain,
            &[local, peer],
            &local_id(),
            chain_is_cheaper()
        )
        .takes_the_pipeline(),
        "an all-local chain is the fast path by another name"
    );
}

/// The local candidate is priced by the device the REQUEST would use, not the
/// device the node owns: a card this model does not fit contributes neither
/// its speed nor its prefill prior.
#[test]
fn the_local_candidate_is_priced_by_the_device_the_request_would_use() {
    let identity = Identity::generate();
    let temp = tempfile::tempdir().unwrap();
    let db = Database::open(temp.path()).unwrap();
    let executor = Arc::new(Mutex::new(ModelExecutor::new()));
    let card = crate::inference::executor::GpuInfo {
        name: "NVIDIA GeForce RTX 3070".into(),
        vram_total_mb: 8192,
        backend: "cuda".into(),
    };
    let (state, _, _) = SharedState::new(Config::default(), identity, db, executor, Some(card));
    let local = state.identity.node_id().clone();
    let mid = ModelId("too-big-for-the-card".into());
    state.model_registry.register_manifest(make_manifest(
        &mid.0,
        32,
        vec![ShardInfo {
            index: 0,
            layer_range: (0, 32),
            size_bytes: 4_000_000_000,
            hash: [0u8; 32],
            tensors: vec![],
        }],
    ));
    state.model_registry.record_shard_holder(
        ShardId {
            model_id: mid.clone(),
            index: 0,
        },
        local.clone(),
    );
    let manifest = state.model_registry.get_manifest(&mid).unwrap();
    let scheduler = PipelineScheduler::new(state);
    let pick = |cands: Vec<NodeCandidate>| cands.into_iter().find(|c| c.node_id == local).unwrap();
    let on_card = pick(scheduler.gather_candidates(
        &manifest,
        &local,
        uuid::Uuid::new_v4(),
        None.into(),
        super::Purpose::Route,
        &|| false,
        crate::types::KeepAsked::Unasked,
    ));
    let on_processor = pick(scheduler.gather_candidates(
        &manifest,
        &local,
        uuid::Uuid::new_v4(),
        None.into(),
        super::Purpose::Route,
        &|| true,
        crate::types::KeepAsked::Unasked,
    ));
    assert!(
        on_card.has_gpu,
        "a request the card runs gets the card's prefill prior"
    );
    assert!(
        !on_processor.has_gpu,
        "a request the processor runs must not get the card's prefill prior"
    );
    assert!(on_card.est_tokens_per_sec > 0.0);
    assert!(
        on_processor.est_tokens_per_sec < on_card.est_tokens_per_sec,
        "the processor figure ({}) must not be the card's ({})",
        on_processor.est_tokens_per_sec,
        on_card.est_tokens_per_sec
    );
}

/// The live reproduction of gotcha #478, measured on the release pair
/// 2026-09-06: a processor-only node holding llama-3.2-1b whole, and an
/// otherwise perfectly good card 496 ms away.
///
/// Under prompt privacy the peer is given the MIDDLE, and a middle is entered
/// once per token — `vertex_cost` exempts only a remote range covering the
/// whole model from per-token network, and says so. So the shape actually
/// assigned pays `2 x 496 ms` per token, against a local processor decoding at
/// 4.28 tok/s (~234 ms/token). Handing it over is four times slower, and the
/// measured request took 9.1 s to return a single token.
///
/// The gate priced the peer at `(0, num_layers)` — the delegated shape, with
/// no per-token network at all — while assigning `(1, n-1)`. Same class as
/// gotcha #434: what was priced was not what was run.
fn boomerang_pair() -> (Vec<NodeCandidate>, u32) {
    const N: u32 = 16;
    let mut local = cost_cand(0xAA, vec![(0, N)], super::ReachTier::Local, 0, 0.0, None);
    local.node_id = local_id();
    local.est_tokens_per_sec = 4.279; // measured on the i5-10500T
    let mut peer = cost_cand(
        0xBB,
        vec![(0, N)],
        super::ReachTier::DirectMeasured,
        496,
        0.0,
        None,
    );
    peer.est_tokens_per_sec = 15.206; // the Mac mini, as it advertised itself
    peer.gpu_vram_available_mb = Some(24_000);
    (vec![local, peer], N)
}

#[test]
fn a_boomerangs_middle_is_priced_as_the_middle_it_will_be_given() {
    let (cands, n) = boomerang_pair();
    assert!(
        super::delegation_target(
            &cands,
            &super::DelegationInput {
                local_node_id: &local_id(),
                num_layers: n,
                // What prompt privacy actually hands over: the middle.
                layers_to_assign: super::delegated_layer_span(n, true),
                local_serves_on_cpu: true,
                model_vram_mb: 1_200,
                local_cpu_tokens_per_sec: 4.279,
                prompt_tokens: Some(16),
            },
            super::Purpose::Route,
        )
        .is_none(),
        "a middle segment half a second away is entered once per token; handing \
         it over must not be priced as though the peer ran the whole model"
    );
}

/// The control, and the thing that must not regress: the SAME peer, offered
/// the whole model, is a genuine improvement and is still taken. Without this
/// the fix above could be "never delegate", which is the failure
/// `delegation_target` exists to prevent.
#[test]
fn the_same_peer_still_gets_the_whole_model_when_that_is_the_shape() {
    let (cands, n) = boomerang_pair();
    assert_eq!(
        super::delegation_target(
            &cands,
            &super::DelegationInput {
                local_node_id: &local_id(),
                num_layers: n,
                layers_to_assign: super::delegated_layer_span(n, false),
                local_serves_on_cpu: true,
                model_vram_mb: 1_200,
                local_cpu_tokens_per_sec: 4.279,
                prompt_tokens: Some(16),
            },
            super::Purpose::Route,
        )
        .map(|c| c.node_id.clone()),
        Some(NodeId([0xBB; 32])),
        "delegating the whole model round-trips once for the request, not once \
         per token — that peer is still worth handing it to"
    );
}

/// A pipeline segment for the route-veto tests.
fn chain_seg(node_id: NodeId, layer_range: (u32, u32)) -> PipelineSegment {
    PipelineSegment {
        node_id,
        shard_id: crate::types::ShardId {
            model_id: crate::types::ModelId("m".into()),
            index: 0,
        },
        layer_range,
        fresh_slice: false,
    }
}

/// Gotcha #479. A chain the search priced cheaper is no longer refused merely
/// for containing a peer we have never measured — `UNKNOWN_COMPUTE_MS` already
/// prices that peer pessimistically, and refusing the outcome afterwards meant
/// the prior could never do the job it was raised from 0 to do.
#[test]
fn a_chain_with_an_unmeasured_peer_is_allowed_once_our_own_speed_is_known() {
    let mut local = local_full_coverage();
    local.est_tokens_per_sec = 0.4; // a processor that would take many minutes
    let unmeasured = cost_cand(
        0xBB,
        vec![(0, LAYERS)],
        super::ReachTier::DirectMeasured,
        20,
        0.0,
        None,
    );
    assert!(
        !super::priced_from_a_measurement(&unmeasured),
        "fixture must actually be unpriced, or this test asserts nothing"
    );
    let chain = vec![
        chain_seg(local_id(), (0, 1)),
        chain_seg(NodeId([0xBB; 32]), (1, LAYERS - 1)),
        chain_seg(local_id(), (LAYERS - 1, LAYERS)),
    ];
    assert!(
        super::pipeline_may_replace_processor_route(
            &chain,
            &[local, unmeasured],
            &local_id(),
            chain_is_cheaper()
        )
        .takes_the_pipeline(),
        "the search already priced this cheaper than a 0.4 tok/s processor; \
         the prior is the conservatism, not a veto on top of it"
    );
}

/// The baseline has to be known, because giving it up is the whole question.
#[test]
fn a_chain_is_kept_home_when_our_own_speed_is_not_yet_measured() {
    let local = local_full_coverage(); // est_tokens_per_sec stays 0.0
    assert!(
        !super::priced_from_a_measurement(&local),
        "fixture must be unpriced locally"
    );
    let mut peer = cost_cand(
        0xBB,
        vec![(0, LAYERS)],
        super::ReachTier::DirectMeasured,
        20,
        0.0,
        None,
    );
    peer.est_tokens_per_sec = 30.0;
    let chain = vec![chain_seg(NodeId([0xBB; 32]), (0, LAYERS))];
    assert!(
        !super::pipeline_may_replace_processor_route(
            &chain,
            &[local, peer],
            &local_id(),
            chain_is_cheaper()
        )
        .takes_the_pipeline(),
        "with no price for running it here there is nothing to compare against"
    );
}

/// The control that makes removing the veto safe: the prior alone keeps an
/// unmeasured peer from beating an ORDINARY processor, so the search only ever
/// reaches for one when staying here would be dire. If this ever fails, the
/// veto was load-bearing after all and the doc on
/// `pipeline_may_replace_processor_route` is wrong.
#[test]
fn the_unknown_prior_alone_outprices_an_unmeasured_peer_against_a_normal_processor() {
    let range = (0, LAYERS);
    let unmeasured = cost_cand(
        0xBB,
        vec![range],
        super::ReachTier::DirectMeasured,
        20,
        0.0,
        None,
    );
    let mut ordinary_local = local_full_coverage();
    ordinary_local.est_tokens_per_sec = 5.3; // this development machine, measured

    let peer_ms =
        super::parallax::vertex_cost(&unmeasured, range, &local_id(), LAYERS, Some(64)).total();
    let local_ms =
        super::parallax::vertex_cost(&ordinary_local, range, &local_id(), LAYERS, Some(64)).total();
    assert!(
        peer_ms > local_ms,
        "an unmeasured peer must not outprice an ordinary processor: \
         peer={peer_ms} local={local_ms}"
    );

    // ... and the crossover is where the doc says it is: a processor this slow
    // takes minutes, which is the case the search is now allowed to act on.
    let mut dire_local = local_full_coverage();
    dire_local.est_tokens_per_sec = 0.4;
    let dire_ms =
        super::parallax::vertex_cost(&dire_local, range, &local_id(), LAYERS, Some(64)).total();
    assert!(
        peer_ms < dire_ms,
        "against a 0.4 tok/s processor the unmeasured peer must finally win: \
         peer={peer_ms} dire={dire_ms}"
    );
}

/// Gotcha #485. The greedy fallback can return to a candidate it has already
/// used, and applied the memory cap fresh each time — so a node capped at N
/// could be handed several segments summing to more than N. That is the shape
/// the #452 field report showed (one node given 0..35 AND 47..48 of a 48-layer
/// model), and the invariant the DP has guarded since it was written.
///
/// Note what the sibling test above could not see: it asserts on
/// `segments[0]`, so it checks the per-SEGMENT cap and passes happily while
/// the per-NODE total is exceeded.
#[test]
fn the_greedy_fallback_does_not_hand_one_node_more_than_it_can_hold() {
    let state = make_shared_state();
    let scheduler = PipelineScheduler::new(state);

    // Node 1 declares every layer but can hold 12. Node 2 covers only the
    // middle, so a correct plan uses node 1, then node 2, and would otherwise
    // come back to node 1 for the tail — the return visit is the whole point.
    let mut wide = simple_candidate(1, vec![(0, 48)]);
    wide.max_hostable_layers = Some(12);
    let mut middle = simple_candidate(2, vec![(12, 30)]);
    middle.max_hostable_layers = Some(18);
    // A third node with room for the tail, so a plan that respects every
    // bound genuinely exists and the test is not asserting a refusal.
    let mut tail = simple_candidate(3, vec![(24, 48)]);
    tail.max_hostable_layers = Some(24);

    let segments = scheduler
        .greedy_assign(
            48,
            &[wide, middle, tail],
            None,
            false,
            false,
            super::Purpose::Route,
        )
        .expect("a plan respecting every bound exists");

    let mut per_node: std::collections::HashMap<NodeId, u32> = std::collections::HashMap::new();
    for seg in &segments {
        *per_node.entry(seg.node_id.clone()).or_insert(0) += seg.layer_range.1 - seg.layer_range.0;
    }
    let wide_total = per_node.get(&NodeId([1u8; 32])).copied().unwrap_or(0);
    assert!(
        wide_total <= 12,
        "node 1 is capped at 12 and was handed {wide_total} layers across \
         {} segments: {segments:?}",
        segments.len()
    );
    // And the plan is still a plan: every layer covered, contiguously.
    assert_eq!(segments.first().map(|s| s.layer_range.0), Some(0));
    assert_eq!(segments.last().map(|s| s.layer_range.1), Some(48));
}

/// When no assignment fits every bound, the constrained pass must FAIL so the
/// caller re-runs without the bound — never hand the layer over anyway, which
/// would fragment the overage into one-layer segments and still exceed it.
#[test]
fn an_impossible_bound_falls_through_to_the_relaxed_pass() {
    let state = make_shared_state();
    let scheduler = PipelineScheduler::new(state);

    // The only holder of the whole model can hold a third of it, and nobody
    // else covers anything.
    let mut only = simple_candidate(1, vec![(0, 48)]);
    only.max_hostable_layers = Some(16);

    let constrained = scheduler.greedy_assign_inner(48, &[only.clone()], None, false, false, true);
    assert!(
        constrained.is_err(),
        "no plan fits, so the constrained pass must say so: {constrained:?}"
    );

    // …and the public entry point recovers, because a served request beats a
    // refused one and the holder's own admission is the backstop.
    let segments = scheduler
        .greedy_assign(48, &[only], None, false, false, super::Purpose::Route)
        .expect("the relaxed pass routes it");
    assert_eq!(segments.last().map(|s| s.layer_range.1), Some(48));
}

/// The whole-model hand-off gate used to RETURN, so the priced search never
/// ran — and the one case where the gate is confidently wrong was the one case
/// nothing checked it. That is #447 (a card 500 ms away chosen over the LAN
/// cards it could not see), #478 (a shape priced as one it was not assigning)
/// and #479 (a veto on a term the search does not use): three fixes in two
/// releases, each teaching the gate one more thing the search already knew.
///
/// Here the far peer holds every layer and is genuinely faster than this
/// node's processor, so the gate accepts it — correctly, on its own terms. It
/// is still the wrong answer, because two cards 5 ms away can split the model
/// between them. The search must get to say so.
#[test]
fn a_whole_model_peer_no_longer_ends_the_search_before_it_runs() {
    let (state, local, b, c) = processor_holder_beside_two_gpu_halves(5, 20.0);
    let far = NodeId([0xD1; 32]);
    let model = ModelId("split-14b".into());
    for i in 0..2 {
        state.model_registry.record_shard_holder(
            ShardId {
                model_id: model.clone(),
                index: i,
            },
            far.clone(),
        );
    }
    // Faster than this node's processor (8.0), so the gate's own speed test
    // passes — and 400 ms away, which is what the gate cannot price and the
    // search can.
    state
        .peer_registry
        .insert(far.clone(), gpu_holder_info(&far, 400, 14.0));
    state.connected_node_ids.insert(far.clone());

    let scheduler = PipelineScheduler::with_delegation_footprint(state, LOCAL_PROCESSOR_TPS, 8_000);
    let assignment = scheduler
        .assemble_pipeline_for(
            &model,
            &local,
            uuid::Uuid::new_v4(),
            super::Purpose::Route,
            Some(14_000),
            crate::types::KeepAsked::Unasked,
        )
        .unwrap();
    let nodes: Vec<NodeId> = assignment
        .segments
        .iter()
        .map(|s| s.node_id.clone())
        .collect();
    assert!(
        !nodes.contains(&far),
        "the search must be allowed to pass over the peer the gate accepted; got {:?}",
        assignment.segments
    );
    assert!(
        nodes.contains(&b) && nodes.contains(&c),
        "the two nearby cards are the cheaper route; got {:?}",
        assignment.segments
    );
}

/// The control, and the one that matters most: this must not become "never
/// delegate". The same gate, the same fixture shape — but now the whole-model
/// peer is the near one and the halves are far, so the hand-off IS the cheapest
/// route and the search must choose it.
///
/// Privacy is auto-on because this node holds both ends, so the shape is the
/// boomerang: the peer takes the middle and never sees the prompt.
#[test]
fn the_whole_model_peer_is_still_chosen_when_it_is_genuinely_cheapest() {
    let (state, local, _b, _c) = processor_holder_beside_two_gpu_halves(600, 9.0);
    let near = NodeId([0xD1; 32]);
    let model = ModelId("split-14b".into());
    for i in 0..2 {
        state.model_registry.record_shard_holder(
            ShardId {
                model_id: model.clone(),
                index: i,
            },
            near.clone(),
        );
    }
    state
        .peer_registry
        .insert(near.clone(), gpu_holder_info(&near, 3, 40.0));
    state.connected_node_ids.insert(near.clone());

    let scheduler = PipelineScheduler::with_delegation_footprint(state, LOCAL_PROCESSOR_TPS, 8_000);
    let assignment = scheduler
        .assemble_pipeline_for(
            &model,
            &local,
            uuid::Uuid::new_v4(),
            super::Purpose::Route,
            Some(14_000),
            crate::types::KeepAsked::Unasked,
        )
        .unwrap();
    let nodes: Vec<NodeId> = assignment
        .segments
        .iter()
        .map(|s| s.node_id.clone())
        .collect();
    assert!(
        nodes.contains(&near),
        "a peer that really is the cheapest route must still get the work; got {:?}",
        assignment.segments
    );
}

/// `StayHere` and `NoComparison` were one `Err` while the only thing the caller
/// did with either was keep the request local. The hand-off is a fallback now,
/// and the two must part company: a search that PRICED this node and preferred
/// it has overruled the gate, while a search that could not price it has said
/// nothing at all and must not discard the peer the gate accepted.
#[test]
fn a_search_that_priced_nothing_leaves_the_hand_off_standing() {
    let mut local = local_full_coverage();
    let peer = willing_peer(0xBB, LAYERS);
    let remote_chain = vec![PipelineSegment {
        node_id: peer.node_id.clone(),
        shard_id: peer.shard_id.clone(),
        layer_range: (0, LAYERS),
        fresh_slice: false,
    }];

    // No measured local speed: nothing was compared.
    local.est_tokens_per_sec = 0.0;
    let verdict = super::pipeline_may_replace_processor_route(
        &remote_chain,
        &[local.clone(), peer.clone()],
        &local_id(),
        chain_is_cheaper(),
    );
    assert!(!verdict.takes_the_pipeline());
    assert!(
        verdict.leaves_room_for_a_hand_off(),
        "with no baseline the search has not overruled anything: {verdict:?}"
    );

    // Measured, and the chain is dearer: a real comparison, and this node won
    // it. The gate does not get a second vote.
    local.est_tokens_per_sec = 0.4;
    let verdict = super::pipeline_may_replace_processor_route(
        &remote_chain,
        &[local, peer],
        &local_id(),
        super::RoutePrices {
            local_ms: 100.0,
            chain_ms: 900.0,
            local_route_is_available: true,
        },
    );
    assert!(!verdict.takes_the_pipeline());
    assert!(
        !verdict.leaves_room_for_a_hand_off(),
        "the search compared the two and preferred this node: {verdict:?}"
    );
}

// ---------------------------------------------------------------------------
// The prompt-trust bar: one bar, every path that can assign layer 0, and a
// stand-down that is a statement about the ROUTE.
// ---------------------------------------------------------------------------

fn docked(byte: u8, ranges: Vec<(u32, u32)>) -> NodeCandidate {
    let mut c = simple_candidate(byte, ranges);
    c.trust_score = super::DELEGATE_MIN_TRUST - 0.01;
    c
}

/// **The stand-down used to ask whether a trusted source VERTEX existed**,
/// which is a different question and gets this shape wrong: a trusted peer
/// holding only the first four layers makes the bar "enforceable", the docked
/// peer holding the model whole is dropped from the sources, and with nothing
/// covering the rest the search fails a request it previously served.
///
/// Its own comment promised the opposite — that it would stand down rather than
/// fail a routable request. Deciding on the route keeps that promise.
#[test]
fn the_trust_bar_stands_down_on_the_route_not_on_a_vertex() {
    let local = local_id();
    // Trusted, but a prefix that leads nowhere.
    let mut prefix = simple_candidate(0xB1, vec![(0, 4)]);
    prefix.can_be_last = false;
    // Docked, and the only node that can actually carry the model.
    let whole = docked(0xB2, vec![(0, 28)]);

    let segs = super::parallax::route_shortest_path(
        28,
        &[prefix, whole],
        &local,
        false,
        false,
        super::parallax::CapacityBound::Everyone,
        None,
    )
    .expect("a docked peer is better than no answer when nothing else can route");

    assert_eq!(segs[0].node_id, NodeId([0xB2; 32]));
    assert_eq!(segs.last().unwrap().layer_range.1, 28);
}

/// The control, and the reason the bar exists at all: where a trusted route
/// DOES reach the sink, the docked peer must not be handed layer 0 — even when
/// it is the cheaper option, which is exactly when this matters.
#[test]
fn a_trusted_route_is_preferred_over_a_cheaper_docked_one() {
    let local = local_id();
    let mut cheap_but_docked = docked(0xC1, vec![(0, 28)]);
    cheap_but_docked.latency_ms = 1;
    let mut trusted = simple_candidate(0xC2, vec![(0, 28)]);
    trusted.latency_ms = 200;

    let segs = super::parallax::route_shortest_path(
        28,
        &[cheap_but_docked, trusted],
        &local,
        false,
        false,
        super::parallax::CapacityBound::Everyone,
        None,
    )
    .expect("a trusted route exists");

    assert_eq!(
        segs[0].node_id,
        NodeId([0xC2; 32]),
        "the segment that reads the plaintext prompt goes to the trusted node, \
         even though the docked one is priced cheaper"
    );
}

/// **The greedy fallback applied no trust check at all**, and it is reached
/// whenever `parallax_routing` is off or the search returns `Err`. The sharp
/// part is that the bar itself can CAUSE that `Err` by removing the only
/// layer-0 source — so tightening the search increased how often the unguarded
/// path was taken, and the docked peer got layer 0 anyway by a longer road.
#[test]
fn the_greedy_fallback_applies_the_prompt_trust_bar() {
    let scheduler = PipelineScheduler::new(make_shared_state());
    let mut cheap_but_docked = docked(0xD1, vec![(0, 28)]);
    cheap_but_docked.load = 0.0;
    let mut trusted = simple_candidate(0xD2, vec![(0, 28)]);
    trusted.load = 0.5;

    let segs = scheduler
        .greedy_assign(
            28,
            &[cheap_but_docked, trusted],
            None,
            false,
            false,
            super::Purpose::Route,
        )
        .expect("a valid assignment exists");

    assert_eq!(
        segs[0].node_id,
        NodeId([0xD2; 32]),
        "greedy must clear the same bar the search does for layer 0"
    );
}

/// ...and it must still ANSWER when every layer-0 holder is docked. A
/// confidentiality bar that makes a routable request fail outright is worse
/// than the exposure it prevents, which is why every one of these narrows only
/// when something survives.
#[test]
fn greedy_still_answers_when_every_layer_zero_holder_is_docked() {
    let scheduler = PipelineScheduler::new(make_shared_state());
    let segs = scheduler
        .greedy_assign(
            28,
            &[docked(0xD3, vec![(0, 28)])],
            None,
            false,
            false,
            super::Purpose::Route,
        )
        .expect("a docked peer is better than refusing the request");
    assert_eq!(segs[0].node_id, NodeId([0xD3; 32]));
}

/// **A standby is handed the segment's input on failover, so it needs every
/// check the primary needed.** `find_standbys` filtered on coverage and room
/// only, so a peer barred from being the layer-0 primary was named its standby
/// — and the guarantee held until the first failure, which is the moment least
/// likely to be noticed.
#[test]
fn a_standby_for_layer_zero_clears_the_prompt_trust_bar() {
    let scheduler = PipelineScheduler::new(make_shared_state());
    let segments = vec![PipelineSegment {
        node_id: NodeId([0xE1; 32]),
        shard_id: ShardId {
            model_id: ModelId("m".into()),
            index: 0,
        },
        layer_range: (0, 28),
        fresh_slice: false,
    }];
    let candidates = vec![
        simple_candidate(0xE1, vec![(0, 28)]),
        docked(0xE2, vec![(0, 28)]),
    ];

    let standbys = scheduler.find_standbys(&segments, &candidates, Some(100), 28, false);
    assert!(
        !standbys.iter().any(|s| s.node_id == NodeId([0xE2; 32])),
        "being second in line is not a reason to be shown the prompt"
    );
}

/// **This node's room is room to ADD; a range it holds loaded takes none of
/// it** (FUTURE_WORK #354 (a)). Its `max_hostable_layers` is what it could add
/// beside its worker (#95), but `find_standbys` charged every range its width
/// — the standby's and the primaries it was seeded with — so this node, with
/// layers 0-13 loaded and room for 7 more, spent its room on its own 13-20
/// and was never a standby for a peer's 0-13, which would have added nothing.
#[test]
fn this_node_stands_in_for_a_range_it_holds_loaded() {
    let state = make_shared_state();
    let local = state.identity.node_id().clone();
    let scheduler = PipelineScheduler::new(state);
    let seg = |node: NodeId, range| PipelineSegment {
        node_id: node,
        shard_id: ShardId {
            model_id: ModelId("test".into()),
            index: 0,
        },
        layer_range: range,
        fresh_slice: false,
    };
    let peer = NodeId([0xF1; 32]);
    let tail = NodeId([0xF2; 32]);
    let segments = vec![
        seg(peer.clone(), (0, 13)),
        seg(local.clone(), (13, 20)),
        seg(tail.clone(), (20, 28)),
    ];
    let mut here = simple_candidate(0, vec![(0, 28)]);
    here.node_id = local.clone();
    here.held_ranges = vec![crate::inference::process_pool::HeldRange {
        range: (0, 13),
        releasable_layers: 13,
        serves_slices: false,
        card_layers: None,
    }];
    here.max_hostable_layers = Some(7);
    let mut first = simple_candidate(0xF1, vec![(0, 13)]);
    first.max_hostable_layers = Some(13);
    let mut last = simple_candidate(0xF2, vec![(20, 28)]);
    last.max_hostable_layers = Some(8);
    let candidates = vec![first, here.clone(), last];
    let stands_in_for_the_peer = |candidates: &[NodeCandidate]| {
        scheduler
            .find_standbys(&segments, candidates, Some(100), 28, false)
            .iter()
            .any(|s| s.node_id == local && s.layer_range == (0, 13))
    };
    assert!(
        stands_in_for_the_peer(&candidates),
        "0-13 is loaded here: standing in for it adds nothing beside 13-20's seven"
    );
    // Null control: the same node with nothing loaded would add all 13.
    let mut cold = here;
    cold.held_ranges.clear();
    let candidates = vec![candidates[0].clone(), cold, candidates[2].clone()];
    assert!(!stands_in_for_the_peer(&candidates));
}

/// **Prompt privacy is structural: the ends stay here.** `find_standbys` took
/// no `encrypted_pipeline` parameter at all, so a remote node could be named
/// standby for the first segment (which reads the plaintext prompt) or the last
/// (which samples the tokens). One failover would have sent it exactly what the
/// boomerang exists to keep local.
///
/// Refusing means those segments may have NO standby. That is the trade the
/// user asked for when they turned privacy on, and `segments_without_standby`
/// reports it honestly.
#[test]
fn under_prompt_privacy_no_remote_node_stands_by_for_an_end() {
    let scheduler = PipelineScheduler::new(make_shared_state());
    let local = local_id();
    let seg = |id: NodeId, r: (u32, u32)| PipelineSegment {
        node_id: id,
        shard_id: ShardId {
            model_id: ModelId("m".into()),
            index: 0,
        },
        layer_range: r,
        fresh_slice: false,
    };
    let segments = vec![
        seg(local.clone(), (0, 1)),
        seg(NodeId([0xF2; 32]), (1, 27)),
        seg(local.clone(), (27, 28)),
    ];
    // A remote node that holds everything and would otherwise be an ideal
    // standby for all three.
    let candidates = vec![
        simple_candidate(0xF3, vec![(0, 28)]),
        simple_candidate(0xF2, vec![(0, 28)]),
    ];

    let standbys = scheduler.find_standbys(&segments, &candidates, Some(100), 28, true);

    for s in &standbys {
        let ends = s.layer_range.0 == 0 || s.layer_range.1 >= 28;
        assert!(
            !ends || s.node_id == local,
            "a remote node stood by for an end of an encrypted pipeline: {:?}",
            s.layer_range
        );
    }
    // Control: the MIDDLE segment is still backed up, or this would just be
    // "privacy disables failover".
    assert!(
        standbys.iter().any(|s| s.layer_range == (1, 27)),
        "the middle segment sees only encrypted activations and keeps its standby"
    );
}

// ---------------------------------------------------------------------------
// The passed-over-peer line names the fact that disqualifies its subject.
// ---------------------------------------------------------------------------

/// **#460's own fix reproduced #460 one level down.** The field exists so a
/// reader stops inventing mechanisms to explain a local decision; naming a
/// cheaper peer without the fact that rules it out invites exactly that.
///
/// Observed live on an 8B decision: `cheapest_peer_cost_ms=3801.9` against a
/// local 12929.0, where that peer advertised `max_hostable_layers=Some(30)` for
/// a 32-layer model. Reading the line, I believed the router had left 3.4x on
/// the table and spent real time on it.
#[test]
fn a_peer_that_cannot_hold_the_model_is_reported_as_unusable() {
    let mut small = simple_candidate(0x51, vec![(0, 32)]);
    small.max_hostable_layers = Some(30);
    let cands = [small];
    let p = super::cheapest_whole_model_peer(&cands, &local_id(), 32, Some(100), false)
        .expect("it is still named — hiding it would just move the mystery");
    assert_eq!(p.unusable_because, Some("cannot hold every layer at once"));
}

/// Prompt privacy disqualifies the whole-model SHAPE, whoever the peer is —
/// which is why it is reported as a property of the request rather than of the
/// candidate.
#[test]
fn under_prompt_privacy_no_peer_is_a_missed_whole_model_opportunity() {
    let cands = [simple_candidate(0x52, vec![(0, 32)])];
    let p = super::cheapest_whole_model_peer(&cands, &local_id(), 32, Some(100), true).unwrap();
    assert_eq!(
        p.unusable_because,
        Some("prompt privacy keeps the first and last layers on this node")
    );
}

/// A peer barred from seeing the prompt is not a missed opportunity either —
/// the same bar `delegation_target` and the search apply.
#[test]
fn a_docked_peer_is_reported_as_unusable_rather_than_as_a_bargain() {
    let cands = [docked(0x53, vec![(0, 32)])];
    let p = super::cheapest_whole_model_peer(&cands, &local_id(), 32, Some(100), false).unwrap();
    assert_eq!(
        p.unusable_because,
        Some("not trusted to be shown the plaintext prompt")
    );
}

/// The control, and the whole point: a genuinely usable cheaper peer must still
/// be reported as one, or this becomes a way to explain away every decision.
#[test]
fn a_genuinely_usable_cheaper_peer_is_still_named_without_excuse() {
    let cands = [simple_candidate(0x54, vec![(0, 32)])];
    let p = super::cheapest_whole_model_peer(&cands, &local_id(), 32, Some(100), false).unwrap();
    assert_eq!(p.unusable_because, None);
    assert!(p.cost_ms > 0.0);
}

/// A usable peer outranks an unusable one however they are priced — the line is
/// about the option that was really there, not the cheapest number on the page.
#[test]
fn a_usable_peer_outranks_a_cheaper_unusable_one() {
    let mut cheap_but_capped = simple_candidate(0x55, vec![(0, 32)]);
    cheap_but_capped.max_hostable_layers = Some(8);
    cheap_but_capped.latency_ms = 1;
    let mut usable = simple_candidate(0x56, vec![(0, 32)]);
    usable.latency_ms = 300;

    let cands = [cheap_but_capped, usable];
    let p = super::cheapest_whole_model_peer(&cands, &local_id(), 32, Some(100), false).unwrap();
    assert_eq!(p.candidate.node_id, NodeId([0x56; 32]));
    assert_eq!(p.unusable_because, None);
}

/// **`NoComparison` used to discard a chain the search had already priced.**
/// The verdict says only that this NODE could not be priced — the chain and the
/// gate's hand-off are both priced by the same cost model and are comparable to
/// each other without any local baseline. Taking the hand-off regardless is
/// #447's shape (the gate deciding where nothing checks it) surviving in the one
/// branch that fix left standing.
///
/// Reachability, corrected against the code rather than assumed: this is not a
/// fresh-boot window. `measured_gbps` measures on its FIRST CALL, and a card's
/// figure is a table lookup, so the local candidate is priced from the very
/// first request. The verdict needs `est_tokens_per_sec == 0.0`, i.e. the
/// bandwidth measurement itself failed — a machine too short of memory to
/// allocate its buffer, which is exactly the population that most needs work
/// handed to a peer.
#[test]
fn a_cheaper_priced_chain_is_not_discarded_for_an_unpriced_nodes_hand_off() {
    // Two cheap LAN cards each holding half, against one distant whole-model
    // peer the gate would accept. The chain is cheaper; the hand-off must lose.
    let mut near_a = simple_candidate(0x61, vec![(0, 16)]);
    near_a.latency_ms = 2;
    near_a.can_be_last = false;
    let mut near_b = simple_candidate(0x62, vec![(16, 32)]);
    near_b.latency_ms = 2;
    near_b.can_be_first = false;
    let mut far_whole = simple_candidate(0x63, vec![(0, 32)]);
    far_whole.latency_ms = 400;
    far_whole.est_tokens_per_sec = 1.0;

    let cands = vec![near_a, near_b, far_whole];
    let chain = super::parallax::route_shortest_path(
        32,
        &cands,
        &local_id(),
        false,
        false,
        super::parallax::CapacityBound::Everyone,
        Some(2_000),
    )
    .expect("the two-card chain routes");
    let chain_ms = super::parallax::chain_cost_ms(&chain, &cands, &local_id(), 32, Some(2_000));

    // What the hand-off would be: the whole model on the distant peer.
    let hand_off = vec![PipelineSegment {
        node_id: NodeId([0x63; 32]),
        shard_id: ShardId {
            model_id: ModelId("test".into()),
            index: 0,
        },
        layer_range: (0, 32),
        fresh_slice: false,
    }];
    let hand_off_ms =
        super::parallax::chain_cost_ms(&hand_off, &cands, &local_id(), 32, Some(2_000));

    assert!(
        chain_ms < hand_off_ms,
        "the premise: the search's chain really is the cheaper option \
         (chain={chain_ms} hand_off={hand_off_ms})"
    );
    assert!(
        !hand_off_ms.lt(&chain_ms),
        "so the guard `hand_off_ms < chain_ms` must refuse it — which is what \
         keeps the priced chain"
    );
}

/// The control, and the reason `NoComparison` exists at all: where the gate's
/// peer really is cheaper than anything the search assembled, it must still
/// win. Discarding it would strand a node whose own speed is merely unmeasured.
#[test]
fn a_genuinely_cheaper_hand_off_still_wins_when_this_node_is_unpriced() {
    let mut slow_far_a = simple_candidate(0x71, vec![(0, 16)]);
    slow_far_a.latency_ms = 400;
    slow_far_a.est_tokens_per_sec = 1.0;
    slow_far_a.can_be_last = false;
    let mut slow_far_b = simple_candidate(0x72, vec![(16, 32)]);
    slow_far_b.latency_ms = 400;
    slow_far_b.est_tokens_per_sec = 1.0;
    slow_far_b.can_be_first = false;
    let mut near_whole = simple_candidate(0x73, vec![(0, 32)]);
    near_whole.latency_ms = 2;
    near_whole.est_tokens_per_sec = 60.0;

    let cands = vec![slow_far_a, slow_far_b, near_whole.clone()];
    let chain = vec![
        PipelineSegment {
            node_id: NodeId([0x71; 32]),
            shard_id: ShardId {
                model_id: ModelId("test".into()),
                index: 0,
            },
            layer_range: (0, 16),
            fresh_slice: false,
        },
        PipelineSegment {
            node_id: NodeId([0x72; 32]),
            shard_id: ShardId {
                model_id: ModelId("test".into()),
                index: 0,
            },
            layer_range: (16, 32),
            fresh_slice: false,
        },
    ];
    let hand_off = vec![PipelineSegment {
        node_id: NodeId([0x73; 32]),
        shard_id: ShardId {
            model_id: ModelId("test".into()),
            index: 0,
        },
        layer_range: (0, 32),
        fresh_slice: false,
    }];

    let chain_ms = super::parallax::chain_cost_ms(&chain, &cands, &local_id(), 32, Some(2_000));
    let hand_off_ms =
        super::parallax::chain_cost_ms(&hand_off, &cands, &local_id(), 32, Some(2_000));
    assert!(
        hand_off_ms < chain_ms,
        "a whole-model delegation pays its network ONCE, so it should beat a \
         two-hop chain of equally distant peers (hand_off={hand_off_ms} \
         chain={chain_ms})"
    );
}

/// The reply a prior counts as — beside fewer than four finished replies
/// (`ReplyLengths::expected`) and as a split's pseudo-reply
/// (`split_rounds::YieldPrior`) — is the reply the planner assumes with
/// nothing written: one figure, so no price moves when a prior is dropped.
#[test]
fn every_prior_reply_is_the_planners_assumed_reply() {
    assert_eq!(
        crate::daemon::state::split_rounds::PRIOR_REPLY_TOKENS,
        f64::from(parallax::ASSUMED_FORWARD_PASSES)
    );
}

/// Every route the caller can be handed records what the cost model expected of
/// it — a whole-model hand-off included, not only a priced chain.
///
/// The instrumentation exists to answer one question: is
/// `ASSUMED_FORWARD_PASSES` right? The measurement that raised the doubt
/// (#447(iii)) was a boomerang priced ~5x apart from what ran at a dead heat —
/// a HAND-OFF. It shipped wired at the single point the DP path passes through,
/// and `assemble_pipeline_for` returns a plan from six places, four of them
/// ahead of that point. So the shape the question is about recorded nothing.
///
/// Measured on the live node 2026-09-09 before this was fixed: five peers, ten
/// hours of uptime, three deliberately-distributed requests across three
/// models, and not one `predicted_ms` in the log — every one was a `segments=1`
/// hand-off.
#[test]
fn a_hand_off_records_what_the_cost_model_expected_of_it() {
    // Parallax routing off, so `search_will_decide` is false and the gate's
    // plan IS the answer — the return that skipped the recording.
    let (state, local, _b, _c) = processor_holder_beside_two_gpu_halves_with(600, 9.0, |c| {
        c.inference.parallax_routing = false;
    });
    let near = NodeId([0xD1; 32]);
    let model = ModelId("split-14b".into());
    for i in 0..2 {
        state.model_registry.record_shard_holder(
            ShardId {
                model_id: model.clone(),
                index: i,
            },
            near.clone(),
        );
    }
    state
        .peer_registry
        .insert(near.clone(), gpu_holder_info(&near, 3, 40.0));
    state.connected_node_ids.insert(near.clone());

    // The recording is a no-op without a live trace — that is how the
    // dashboard's route preview is excluded — so the request needs one.
    let request_id = uuid::Uuid::new_v4();
    let trace = std::sync::Arc::new(crate::inference::trace::RequestTrace::new(
        request_id,
        "split-14b",
        "chat",
    ));
    state.active_traces.insert(request_id, trace.clone());

    let scheduler = PipelineScheduler::with_delegation_footprint(state, LOCAL_PROCESSOR_TPS, 8_000);
    let assignment = scheduler
        .assemble_pipeline_for(
            &model,
            &local,
            request_id,
            super::Purpose::Route,
            Some(14_000),
            crate::types::KeepAsked::Unasked,
        )
        .unwrap();

    // The control for the control: this really is a hand-off — prompt privacy
    // is auto-on here (this node holds both ends), so the gate builds the
    // boomerang, which is exactly the shape #447(iii) measured. A failure below
    // is then a missing recording rather than a different route.
    assert!(
        assignment.segments.iter().any(|s| s.node_id == near),
        "expected the peer to take the middle; got {:?}",
        assignment.segments
    );

    let snap = trace.snapshot();
    assert!(
        snap.predicted_ms.is_some(),
        "a hand-off must record what it was predicted to cost — that is the \
         shape the calibration question is about"
    );
    assert!(
        snap.assumed_forward_passes.is_some(),
        "the token assumption travels with the prediction it was used in"
    );
}

/// FUTURE_WORK #3, 2026-10-18: the reply's own budget reaches the price. The
/// router hands the plan the request's `max_tokens`
/// (`PromptPlan::with_reply_of_at_most`); every candidate is priced for no more
/// passes than that, and the recorded prediction says so — the line a fit over
/// ordinary logs reads to tell a 16-token price from a 64-token one.
#[test]
fn a_reply_allowed_sixteen_tokens_is_priced_for_sixteen_passes() {
    let (state, local, _b, _c) = processor_holder_beside_two_gpu_halves_with(600, 9.0, |c| {
        c.inference.parallax_routing = false;
    });
    let near = NodeId([0xD1; 32]);
    let model = ModelId("split-14b".into());
    for i in 0..2 {
        state.model_registry.record_shard_holder(
            ShardId {
                model_id: model.clone(),
                index: i,
            },
            near.clone(),
        );
    }
    state
        .peer_registry
        .insert(near.clone(), gpu_holder_info(&near, 3, 40.0));
    state.connected_node_ids.insert(near.clone());
    let scheduler =
        PipelineScheduler::with_delegation_footprint(state.clone(), LOCAL_PROCESSOR_TPS, 8_000);

    let passes_recorded = |plan: cached_prefix::PromptPlan| {
        let request_id = uuid::Uuid::new_v4();
        let trace = std::sync::Arc::new(crate::inference::trace::RequestTrace::new(
            request_id,
            "split-14b",
            "chat",
        ));
        state.active_traces.insert(request_id, trace.clone());
        let assignment = scheduler
            .assemble_pipeline_for(
                &model,
                &local,
                request_id,
                super::Purpose::Route,
                plan,
                crate::types::KeepAsked::Unasked,
            )
            .unwrap();
        assert!(
            assignment.segments.iter().any(|s| s.node_id == near),
            "control: a priced route through the peer; got {:?}",
            assignment.segments
        );
        trace.snapshot().assumed_forward_passes
    };

    let plan = || cached_prefix::PromptPlan::from(Some(14_000));
    assert_eq!(
        passes_recorded(plan()),
        Some(64),
        "control: with no request behind the plan, the assumption stands"
    );
    assert_eq!(
        passes_recorded(plan().with_reply_of_at_most(2_048)),
        Some(64),
        "a loose budget never RAISES the assumption"
    );
    assert_eq!(
        passes_recorded(plan().with_reply_of_at_most(16)),
        Some(16),
        "a reply allowed 16 tokens cannot take 64 passes"
    );

    // FUTURE_WORK #3 (b): once the model's replies have run 200 tokens, a
    // reply is priced for 200 — still capped by its own budget.
    for _ in 0..crate::daemon::state::recent_by_model::BEFORE_TRUSTED {
        state.metrics.reply_lengths.record("split-14b", 200);
    }
    assert_eq!(
        passes_recorded(plan().with_reply_of_at_most(2_048)),
        Some(200),
        "a model whose replies run 200 tokens is priced for 64"
    );
    assert_eq!(passes_recorded(plan().with_reply_of_at_most(16)), Some(16));
}

/// FUTURE_WORK #3 (d), 2026-10-19: a split driven from here runs its
/// segments and crosses its hops once a ROUND, and a round of a guess-check
/// path carries several tokens. Once this model's splits have yielded 3 tokens
/// a round, the per-token terms of a split are priced for a third of the
/// passes — and the prompt is not, and nothing changes for a request that may
/// not guess ahead. The recorded prediction says what it assumed. Before any
/// split has run, one with a drafter is priced from the drafter's prior
/// (#3 (j)), one without at a token a round.
#[test]
fn a_split_whose_rounds_carry_three_tokens_is_priced_for_a_third_of_the_rounds() {
    let (state, local, b, c) = processor_holder_beside_two_gpu_halves_with(600, 9.0, |c| {
        c.inference.parallax_routing = false;
    });
    let near = NodeId([0xD1; 32]);
    let model = ModelId("split-14b".into());
    for i in 0..2 {
        state.model_registry.record_shard_holder(
            ShardId {
                model_id: model.clone(),
                index: i,
            },
            near.clone(),
        );
    }
    state
        .peer_registry
        .insert(near.clone(), gpu_holder_info(&near, 3, 40.0));
    state.connected_node_ids.insert(near.clone());
    // Loads a trial waives (#767): the whole 4 GB in 3.7 s, everywhere.
    let peers_load_at = |ms_per_gib: u32| {
        for n in [&near, &b, &c] {
            let mut peer = state.peer_registry.get_mut(n).unwrap();
            peer.capability.as_mut().unwrap().model_load_ms_per_gib = Some(ms_per_gib);
        }
    };
    peers_load_at(1_000);
    state
        .model_process_pool
        .observe_load_for_test(1 << 30, 1_000);
    let scheduler =
        PipelineScheduler::with_delegation_footprint(state.clone(), LOCAL_PROCESSOR_TPS, 8_000);

    let priced = |plan: cached_prefix::PromptPlan| {
        let request_id = uuid::Uuid::new_v4();
        let trace = std::sync::Arc::new(crate::inference::trace::RequestTrace::new(
            request_id,
            "split-14b",
            "chat",
        ));
        state.active_traces.insert(request_id, trace.clone());
        let assignment = scheduler
            .assemble_pipeline_for(
                &model,
                &local,
                request_id,
                super::Purpose::Route,
                plan,
                crate::types::KeepAsked::Unasked,
            )
            .unwrap();
        assert!(
            assignment.segments.len() >= 2 && assignment.segments.iter().any(|s| s.node_id == near),
            "control: a split through the peer; got {:?}",
            assignment.segments
        );
        trace.snapshot()
    };
    let plan = || cached_prefix::PromptPlan::from(Some(14_000)).with_reply_of_at_most(2_048);

    let unmeasured = priced(plan().with_guessing_ahead(true, YieldPrior::None, ReplyKind::Unsure));
    assert_eq!(
        unmeasured.assumed_tokens_per_round, None,
        "control: nothing measured, no drafter — one round a token"
    );
    // #3 (j), 2026-11-13: where a drafter would guess for it, the split no
    // split of the model has run for is priced from the drafter's prior — 2.19
    // a round — and its compute with it, so it can win a plan and be measured.
    let cold = priced(plan().with_guessing_ahead(true, YieldPrior::Drafter, ReplyKind::Unsure));
    let prior = cold
        .assumed_tokens_per_round
        .expect("a split with a drafter is priced from the prior");
    assert!((prior - 2.19).abs() < 0.005, "{prior}");
    let (u, c) = (
        unmeasured.predicted_terms.unwrap(),
        cold.predicted_terms.unwrap(),
    );
    let ratio = u.compute_ms as f32 / c.compute_ms.max(1) as f32;
    assert!(
        (ratio - prior).abs() < 0.02,
        "compute is paid once a prior round: {} vs {} ({ratio})",
        u.compute_ms,
        c.compute_ms
    );
    // Now and then it is priced OPTIMISTICALLY (`YieldPrior::Explore`): at
    // the explored yield, and with the routes compared as they run once
    // loaded — a load of seconds is not charged to the one request that would
    // make it, one of minutes is (#767).
    assert!(c.cold_load_ms > 0, "control: the split loads layers here");
    let explored = priced(plan().with_guessing_ahead(true, YieldPrior::Explore, ReplyKind::Unsure));
    let optimistic = explored
        .assumed_tokens_per_round
        .expect("an explored split is priced from the optimistic prior");
    assert!(optimistic > 2.0 * prior, "{optimistic} against {prior}");
    assert_eq!(
        explored.predicted_terms.unwrap().cold_load_ms,
        0,
        "an explored request is priced as the routes run once loaded"
    );
    peers_load_at(100_000);
    let long = priced(plan().with_guessing_ahead(true, YieldPrior::Explore, ReplyKind::Unsure));
    assert!(
        long.predicted_terms.unwrap().cold_load_ms > 60_000,
        "minutes of loading are charged to a trial too: {:?}",
        long.predicted_terms
    );
    peers_load_at(1_000);
    for _ in 0..crate::daemon::state::recent_by_model::BEFORE_TRUSTED {
        // Both tails (#3 (j5)): the greedy fallback this test plans with prices
        // the near one, the plan's own price its own.
        for tail in crate::daemon::state::split_rounds::SplitTail::BOTH {
            state
                .metrics
                .split_rounds
                .record("split-14b", tail, ReplyKind::Unsure, 300, 100);
        }
    }
    assert_eq!(
        priced(plan().with_guessing_ahead(true, YieldPrior::Drafter, ReplyKind::Unsure))
            .assumed_tokens_per_round,
        Some(3.0),
        "the model's own splits, once trusted, replace the prior"
    );
    let plain = priced(plan());
    let guessing = priced(plan().with_guessing_ahead(true, YieldPrior::None, ReplyKind::Unsure));
    // Each plan books the route, so the queue term grows; the rest is fixed.
    let per_token = |t: &crate::inference::trace::TraceSnapshot| {
        t.predicted_terms
            .map(|t| (t.compute_ms, t.network_ms, t.prefill_ms))
    };
    assert_eq!(
        per_token(&plain),
        per_token(&unmeasured),
        "a request that may not guess ahead is priced as before"
    );
    assert_eq!(plain.assumed_tokens_per_round, None);
    assert_eq!(guessing.assumed_tokens_per_round, Some(3.0));
    assert_eq!(
        guessing.assumed_forward_passes, plain.assumed_forward_passes,
        "the reply is as long as it was; it takes fewer rounds"
    );
    let (p, g) = (
        plain.predicted_terms.unwrap(),
        guessing.predicted_terms.unwrap(),
    );
    assert!(p.compute_ms > 0, "control: the split has a compute term");
    let ratio = p.compute_ms as f32 / g.compute_ms.max(1) as f32;
    assert!(
        (ratio - 3.0).abs() < 0.01,
        "compute is paid once a round: {} vs {} ({ratio})",
        p.compute_ms,
        g.compute_ms
    );
    assert!(
        g.network_ms * 3 <= p.network_ms + 3,
        "every hop too: {} vs {}",
        p.network_ms,
        g.network_ms
    );
    assert_eq!(
        p.prefill_ms, g.prefill_ms,
        "the prompt is read once whatever the rounds"
    );

    // #469: each kind of reply is priced by its own splits. Code splits at 6 a
    // round and prose ones at 1.25 (the 14B over a 308 ms link, 2026-11-16:
    // code ran far faster split than alone, prose slower) — a prose plan reads
    // prose's figure, not the blend code pulled up; a plan that cannot tell
    // reads the blend.
    for _ in 0..crate::daemon::state::recent_by_model::BEFORE_TRUSTED {
        for tail in crate::daemon::state::split_rounds::SplitTail::BOTH {
            let rounds = &state.metrics.split_rounds;
            rounds.record("split-14b", tail, ReplyKind::Code, 600, 100);
            rounds.record("split-14b", tail, ReplyKind::Prose, 125, 100);
        }
    }
    let per_round = |kind| {
        priced(plan().with_guessing_ahead(true, YieldPrior::None, kind)).assumed_tokens_per_round
    };
    assert_eq!(per_round(ReplyKind::Prose), Some(1.25));
    assert_eq!(per_round(ReplyKind::Code), Some(6.0));
    // Every kind together, the earlier 300/100 splits too: 4,100 / 1,200.
    let blend = per_round(ReplyKind::Unsure).unwrap();
    assert!((blend - 4_100.0 / 1_200.0).abs() < 1e-3, "{blend}");
}

/// `DELEGATE_MIN_TRUST` decides who may be handed a user's prompt in cleartext;
/// `DEFAULT_TRUST` is the score a peer we have never observed starts on. They
/// are the same number today, which is what makes the bar admit every unknown
/// peer — a real routing-policy position, taken deliberately, and the open
/// question in `docs/FUTURE_WORK.md` § "The plaintext-prompt trust bar sits
/// exactly at the score an unknown peer starts on".
///
/// This test exists so that agreement stays a CHOICE. The bar used to be
/// written as `= DEFAULT_TRUST`, so the two could not be moved apart and
/// anything that raised the starting score would have moved the privacy bar
/// with it, silently and from another module. If this fails, the two decisions
/// have come apart: decide which one you meant to change.
#[test]
fn the_privacy_bar_and_the_starting_score_agree_by_choice() {
    assert!(
        (super::DELEGATE_MIN_TRUST - crate::credit::trust::DEFAULT_TRUST).abs() < f32::EPSILON,
        "DELEGATE_MIN_TRUST ({}) and DEFAULT_TRUST ({}) have come apart. That may be \
         correct — raising the bar above the starting score is one of the three options \
         costed in docs/FUTURE_WORK.md — but it is a decision about who reads user \
         prompts in cleartext, so make it on purpose and update this test.",
        super::DELEGATE_MIN_TRUST,
        crate::credit::trust::DEFAULT_TRUST
    );
}

/// A peer that has told the swarm it cannot run inference is not a candidate —
/// and one that has said nothing still is.
///
/// Two outages make a node useless for inference while leaving it answering its
/// own health checks normally: its graphics stack dying under it (no worker of
/// any kind starts, because the binary links `libcuda`), and its message
/// dispatcher going deaf (nothing inbound arrives at all). Peers cannot detect
/// either from outside, so the node says so itself in
/// `NodeCapability::can_serve_inference`, and this is where that claim is acted
/// on — `gather_candidates`, the one place a candidate is admitted.
///
/// **The second half is the one that matters on release day.** The field did
/// not exist before this change, so every node already in the swarm advertises
/// a capability without it. Reading that absence as a refusal would empty the
/// candidate set of every peer that had not upgraded yet.
///
/// `docs/FUTURE_WORK.md` #89 and #90.
#[test]
fn a_peer_that_cannot_serve_inference_is_not_a_candidate() {
    fn holder_with(can_serve: Option<bool>, id: u8) -> (NodeId, PeerInfo) {
        let node = NodeId([id; 32]);
        let capability = can_serve.map(|flag| {
            let mut cap = slow_peer_capability(&node);
            cap.can_serve_inference = flag;
            cap
        });
        (
            node.clone(),
            PeerInfo {
                node_id: node,
                addresses: vec![],
                capability,
                last_seen: chrono::Utc::now(),
                latency_ms: Some(10),
                trust_score: 0.8,
                peer_id_bytes: None,
                ack_srtt_ms: None,
                active_request_count: 0,
                first_seen: 0,
                verified_transaction_count: 0,
                is_lan_peer: false,
                goodput_bytes_per_sec: None,
                goodput_samples: 0,
            },
        )
    }

    // `can_serve` decides whether the ONLY holder of the model's second half
    // can be used, so the pipeline either assembles or it does not.
    fn assembles_with(can_serve: Option<bool>) -> bool {
        let state = make_shared_state();
        let local_id = state.identity.node_id().clone();

        let shards = vec![
            ShardInfo {
                index: 0,
                layer_range: (0, 16),
                size_bytes: 2_000_000_000,
                hash: [0u8; 32],
                tensors: vec![],
            },
            ShardInfo {
                index: 1,
                layer_range: (16, 32),
                size_bytes: 2_000_000_000,
                hash: [0u8; 32],
                tensors: vec![],
            },
        ];
        state
            .model_registry
            .register_manifest(make_manifest("test-model", 32, shards));

        // The local node holds the first half outright.
        state.model_registry.record_shard_holder(
            ShardId {
                model_id: ModelId("test-model".into()),
                index: 0,
            },
            local_id.clone(),
        );

        let (peer, info) = holder_with(can_serve, 2);
        state.model_registry.record_shard_holder(
            ShardId {
                model_id: ModelId("test-model".into()),
                index: 1,
            },
            peer.clone(),
        );
        state.peer_registry.insert(peer.clone(), info);
        // Liveness oracle — without this the peer is filtered for being
        // disconnected and the test would pass for the wrong reason (gotcha #86).
        state.connected_node_ids.insert(peer);

        PipelineScheduler::new(state)
            .assemble_pipeline(&ModelId("test-model".into()), &local_id)
            .is_ok()
    }

    assert!(
        assembles_with(Some(true)),
        "a peer that says it can serve must be usable — the control, without \
         which the negative case below proves nothing"
    );
    assert!(
        assembles_with(None),
        "a peer on a build predating the field advertises no capability at all, \
         and must stay usable: absence is unknown, never a refusal"
    );
    assert!(
        !assembles_with(Some(false)),
        "a peer that has withdrawn inference must not be routed to — it reports \
         itself healthy and would fail every request it was sent"
    );
}

/// **A holder left out before planning is named, with its reason** — one
/// census line a plan. On 2026-11-20 a 16 GB card holding Llama 3.3 70B was no
/// candidate for three asks in a row and no line said why (it was cooling); the
/// peer list from the same minute had to be read. The cooling holder is named
/// by its own key; a holder of the same part that IS a candidate, and one left
/// out of one part but admitted to another, are not; nothing left out, no line.
#[test]
fn a_holder_left_out_before_planning_is_named_with_its_reason() {
    #[derive(Clone, Default)]
    struct Captured(Arc<std::sync::Mutex<Vec<u8>>>);
    impl std::io::Write for Captured {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let peer = |id: u8, held_because: Option<&str>| {
        let node = NodeId([id; 32]);
        let mut cap = slow_peer_capability(&node);
        cap.can_serve_inference = held_because.is_none();
        cap.inference_held_because = held_because.map(str::to_owned);
        let info = PeerInfo {
            node_id: node.clone(),
            addresses: vec![],
            capability: Some(cap),
            last_seen: chrono::Utc::now(),
            latency_ms: Some(10),
            trust_score: 0.8,
            peer_id_bytes: None,
            ack_srtt_ms: None,
            active_request_count: 0,
            first_seen: 0,
            verified_transaction_count: 0,
            is_lan_peer: false,
            goodput_bytes_per_sec: None,
            goodput_samples: 0,
        };
        (node, info)
    };
    // The census line a plan logs, with `cooling` holding the second half
    // beside `serving`.
    let census = |cooling: Option<&str>| -> Option<String> {
        let state = make_shared_state();
        let local_id = state.identity.node_id().clone();
        let shard = |index, layer_range| ShardInfo {
            index,
            layer_range,
            size_bytes: 2_000_000_000,
            hash: [0u8; 32],
            tensors: vec![],
        };
        state.model_registry.register_manifest(make_manifest(
            "test-model",
            32,
            vec![shard(0, (0, 16)), shard(1, (16, 32))],
        ));
        let hold = |node: &NodeId, index| {
            state.model_registry.record_shard_holder(
                ShardId {
                    model_id: ModelId("test-model".into()),
                    index,
                },
                node.clone(),
            )
        };
        hold(&local_id, 0);
        let (serving, serving_info) = peer(2, None);
        let (held, held_info) = peer(3, cooling);
        for (node, info) in [(serving, serving_info), (held, held_info)] {
            hold(&node, 1);
            state.peer_registry.insert(node.clone(), info);
            state.connected_node_ids.insert(node);
        }
        // Not connected, but it holds the first half too — left out of both.
        let gone = NodeId([4; 32]);
        hold(&gone, 0);
        let log = Captured::default();
        let writer = log.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_max_level(tracing::Level::INFO)
            .with_writer(move || writer.clone())
            .finish();
        let scheduler = PipelineScheduler::new(state);
        crate::test_log::capture(subscriber, || {
            scheduler
                .assemble_pipeline_for(
                    &ModelId("test-model".into()),
                    &local_id,
                    uuid::Uuid::new_v4(),
                    Purpose::Route,
                    None,
                    crate::types::KeepAsked::Unasked,
                )
                .expect("a plan: the local half and the serving peer's");
        });
        let text = String::from_utf8(log.0.lock().unwrap().clone()).unwrap();
        text.lines()
            .find(|l| l.contains("DIAG: holders of this model left out before planning"))
            .map(str::to_owned)
    };

    let cooling = NodeId([3; 32]).to_string();
    let serving = NodeId([2; 32]).to_string();
    let gone = NodeId([4; 32]).to_string();
    let line = census(Some("cooling")).expect("a census line");
    assert!(line.contains(&format!("cooling: {cooling}")), "{line}");
    assert!(line.contains(&format!("not connected: {gone}")), "{line}");
    assert!(
        !line.contains(&serving),
        "a candidate is not left out: {line}"
    );
    // The same holders with the second one serving: only the unconnected one.
    let line = census(None).expect("the unconnected holder");
    assert!(!line.contains(&cooling) && line.contains(&gone), "{line}");
}

/// The census names a node only when it is left out of EVERY part it holds,
/// and names at most `IDS_PER_REASON` a reason, counting the rest.
#[test]
fn the_left_out_census_counts_past_its_named_holders() {
    let mut left_out = super::LeftOut::default();
    for id in 1..=6u8 {
        left_out.note(&NodeId([id; 32]), || "not connected".into());
    }
    left_out.note(&NodeId([1; 32]), || "cooling".into());
    left_out.note(&NodeId([9; 32]), || "updating".into());
    let admitted = NodeId([2; 32]);
    let census = left_out.census(|n| *n == admitted).expect("a census");
    let named = |id: u8| census.contains(&NodeId([id; 32]).to_string());
    assert!(!named(2), "admitted to a part: {census}");
    assert!(census.contains(" +1"), "five left, four named: {census}");
    assert!(
        census.contains(&format!("updating: {}", NodeId([9; 32]))),
        "{census}"
    );
    assert!(
        !census.contains("cooling"),
        "the first reason stands: {census}"
    );
    assert!(super::LeftOut::default().census(|_| false).is_none());
}

/// **Several nodes that cover a range between them can stand in for it.**
///
/// A stand-in used to have to hold the whole of a failed segment by itself. On
/// a swarm of many small holders that is often nobody, so a segment the swarm
/// could collectively have replaced had none and the reply ended
/// (`docs/FUTURE_WORK.md` #17).
///
/// The assertions that matter are the refusals: a cover with a HOLE in it must
/// answer `None`. Returning a partial cover would run the reply through layers
/// nobody executed, and nothing downstream could detect it — the same
/// silent-wrongness the mid-reply failover refuses a replay for.
#[test]
fn a_standby_can_be_assembled_from_several_nodes_covering_a_range_between_them() {
    let node = |b: u8| NodeId([b; 32]);
    let seg = |n: u8, range: (u32, u32)| PipelineSegment {
        node_id: node(n),
        shard_id: ShardId {
            model_id: ModelId("m".into()),
            index: 0,
        },
        layer_range: range,
        fresh_slice: false,
    };
    let ranges = |c: &Vec<&PipelineSegment>| c.iter().map(|s| s.layer_range).collect::<Vec<_>>();

    // Two holders, each with half of the failed segment's range.
    let split = vec![seg(2, (8, 20)), seg(3, (20, 32))];
    let cover = super::standby_cover_for(&split, (8, 32), &[])
        .expect("two nodes tile the range between them");
    assert_eq!(ranges(&cover), vec![(8, 20), (20, 32)]);

    // A single stand-in holding all of it is still preferred, and is returned
    // as a one-element cover so the common path is unchanged.
    let mut with_whole = split.clone();
    with_whole.insert(0, seg(9, (0, 32)));
    let cover = super::standby_cover_for(&with_whole, (8, 32), &[]).unwrap();
    assert_eq!(
        cover.len(),
        1,
        "one node holding the lot beats a chain of two"
    );
    assert_eq!(cover[0].node_id, node(9));

    // A HOLE is not a cover. 8-20 and 24-32 leave 20-24 unserved.
    let holed = vec![seg(2, (8, 20)), seg(3, (24, 32))];
    assert!(
        super::standby_cover_for(&holed, (8, 32), &[]).is_none(),
        "a cover with a gap would run the reply through layers nobody executed"
    );

    // Short of the end is not a cover either.
    let short = vec![seg(2, (8, 20)), seg(3, (20, 28))];
    assert!(
        super::standby_cover_for(&short, (8, 32), &[]).is_none(),
        "stopping before the segment ends leaves the tail unserved"
    );

    // A machine already tried for this request is not offered again — without
    // this a retry re-picks the node that just failed and waits for it twice.
    assert!(
        super::standby_cover_for(&split, (8, 32), &[node(3)]).is_none(),
        "the only holder of 20-32 has already failed, so there is no cover"
    );
    let cover = super::standby_cover_for(&with_whole, (8, 32), &[node(9)])
        .expect("the whole-range standby is barred, so the tiling is used");
    assert_eq!(ranges(&cover), vec![(8, 20), (20, 32)]);

    // Overlapping parts are fine, and the greedy step takes the one reaching
    // furthest so the chain is as short as it can be — every hop is a round
    // trip on the token path.
    let overlapping = vec![seg(2, (8, 16)), seg(3, (8, 24)), seg(4, (16, 32))];
    let cover = super::standby_cover_for(&overlapping, (8, 32), &[]).unwrap();
    assert_eq!(
        ranges(&cover),
        vec![(8, 24), (16, 32)],
        "prefer the part that reaches furthest rather than the first that fits"
    );

    // A wider-than-needed part is allowed: holding MORE than the range is what
    // `standby_covers` has always accepted.
    let wide = vec![seg(2, (0, 20)), seg(3, (18, 40))];
    assert!(super::standby_cover_for(&wide, (8, 32), &[]).is_some());
}

/// The whole-model check weighs the layers the model would ADD to what this
/// node's worker already holds, by the loader's own rule (#95). A worker holding
/// [0..2) (the spawn, recorded at zero) and [14..40) needs 40 - 26 = 14 more
/// layers of room for the whole model, not 40.
#[test]
fn holding_part_of_a_model_counts_toward_holding_all_of_it() {
    use crate::inference::process_pool::HeldRange;
    let pool = crate::inference::process_pool::ModelProcessPool::new(std::path::PathBuf::from(
        "/tmp/swarmllm-held-whole",
    ));
    let model = ModelId("half-served".into());
    let mut c = local_full_coverage();
    c.held_ranges = vec![
        HeldRange {
            range: (0, 2),
            releasable_layers: 0,
            serves_slices: false,
            card_layers: None,
        },
        HeldRange {
            range: (14, 40),
            releasable_layers: 26,
            serves_slices: false,
            card_layers: None,
        },
    ];
    c.max_hostable_layers = Some(14);
    assert!(super::local_can_hold_every_layer(
        &pool, &model, &c, 40, false
    ));
    c.max_hostable_layers = Some(13);
    assert!(!super::local_can_hold_every_layer(
        &pool, &model, &c, 40, false
    ));

    // THE CONTROL: the same room with nothing credited is 40 layers short.
    c.max_hostable_layers = Some(14);
    c.held_ranges.clear();
    assert!(!super::local_can_hold_every_layer(
        &pool, &model, &c, 40, false
    ));
}

/// A node holding every shard of a 32-layer model, whose own bound is room for
/// NO layers, beside a peer holding only the back half — so no route fits this
/// node's memory and the last rung is the one that plans past it.
fn a_full_holder_with_no_room(
    request_refused: bool,
    purpose: super::Purpose,
) -> (Result<PipelineAssignment, SwarmError>, NodeId) {
    // Room for nothing: a 40 MB budget against 50 MB of fixed terms. Set in
    // CONFIG, because a real `SharedState` installs a live budget provider that
    // `set_ram_budget_mb` does not reach — the first cut of this test set the
    // pool's figure, planned with the machine's whole RAM on both arms, and
    // passed its control for the wrong reason.
    let (state, local, _b, _c) =
        processor_holder_beside_two_gpu_halves_with(5, 20.0, |c| c.resources.max_ram_mb = 40);
    let model = ModelId("split-14b".into());
    state
        .model_process_pool
        .test_cost_curve
        .insert(model.clone(), (50, 100));
    assert_eq!(
        state.model_process_pool.max_local_hostable_layers(
            &model,
            false,
            crate::inference::process_pool::Requester::Swarm(None)
        ),
        Some(0),
        "fixture: this node's own bound must be zero, or the test measures nothing"
    );
    // Nobody but this node holds layer 0, so no route can avoid it.
    state.model_registry.remove_shard_holder(
        &ShardId {
            model_id: model.clone(),
            index: 0,
        },
        &NodeId([0xB1; 32]),
    );
    let rid = uuid::Uuid::new_v4();
    if request_refused {
        state.note_local_memory_refusal(rid);
    }
    let scheduler = PipelineScheduler::with_local_processor_speed(state, LOCAL_PROCESSOR_TPS);
    (
        scheduler.assemble_pipeline_for(
            &model,
            &local,
            rid,
            purpose,
            Some(64),
            crate::types::KeepAsked::Unasked,
        ),
        local,
    )
}

/// **A re-plan after the loader's refusal must not plan past the bound it
/// just corroborated** (#95's second half). The `LocalUnbounded` rung exists so
/// the loader decides and its refusal names the shortfall; on a request whose
/// loader has already refused, planning past our own bound again re-attempts
/// that load — the retry-on-overload the recorded refusal exists to prevent. The
/// router reports the ORIGINAL itemised refusal when this re-plan fails.
#[test]
fn a_replan_after_a_local_refusal_does_not_plan_past_the_local_bound_again() {
    // THE CONTROL: before any refusal the last rung plans past the bound, so
    // the loader can decide and name the shortfall — unchanged behaviour.
    let (first, local) = a_full_holder_with_no_room(false, Purpose::Route);
    let first = first.expect("before a refusal, the unbounded rung still lets the loader decide");
    let ours: u32 = first
        .segments
        .iter()
        .filter(|s| s.node_id == local)
        .map(|s| s.layer_range.1 - s.layer_range.0)
        .sum();
    assert!(
        ours > 1,
        "the control plans past a bound of zero: {:?}",
        first.segments
    );

    let (replan, _) = a_full_holder_with_no_room(true, Purpose::Route);
    assert!(
        replan.is_err(),
        "after the loader refused, no plan past its bound: {:?}",
        replan.map(|a| a.segments)
    );
}

/// Nobody is TOLD there is room on a plan that goes past it (#791): the last
/// rungs try because trying beats refusing, and a refusal that names a build
/// which is refused too sends its reader round in a circle. The control is the
/// same computer and the same model, asked for a request.
#[test]
fn a_build_is_not_named_on_a_plan_past_the_room_there_is() {
    let (tried, _) = a_full_holder_with_no_room(false, Purpose::Route);
    tried.expect("a request is tried past this node's own bound");
    let (promised, _) = a_full_holder_with_no_room(false, Purpose::WithinOffers);
    assert!(
        promised.is_err(),
        "room for nothing, promised: {:?}",
        promised.map(|a| a.segments)
    );
}

/// **`pretend_peer_holds` makes a two-machine split the only plan there is.**
/// Both this node and the peer hold every shard, so any unrestricted plan is one
/// machine — and a benchmark of what a split COSTS had nothing to measure
/// (2026-09-27, two GPUs each able to hold the model). Restricting us to shards
/// 0-3 and the peer to 4-7 leaves exactly one route; the search still makes it.
/// The control: with the peer unrestricted, the plan is not that split.
#[test]
fn restricting_a_peer_to_the_upper_shards_forces_a_two_machine_split() {
    let state = make_shared_state();
    let local_id = state.identity.node_id().clone();
    let model = ModelId("split-me".into());
    let shards: Vec<ShardInfo> = (0..8u32)
        .map(|i| ShardInfo {
            index: i,
            layer_range: (i * 4, i * 4 + 4),
            size_bytes: 500_000_000,
            hash: [0u8; 32],
            tensors: vec![],
        })
        .collect();
    state
        .model_registry
        .register_manifest(make_manifest("split-me", 32, shards));
    let mut peer_bytes = [0u8; 32];
    peer_bytes[0] = 0xbf;
    peer_bytes[1] = 0x7b;
    let peer = NodeId(peer_bytes);
    for i in 0..8u32 {
        for holder in [&local_id, &peer] {
            state.model_registry.record_shard_holder(
                ShardId {
                    model_id: model.clone(),
                    index: i,
                },
                holder.clone(),
            );
        }
    }
    state.peer_registry.insert(
        peer.clone(),
        PeerInfo {
            node_id: peer.clone(),
            addresses: vec![],
            capability: None,
            last_seen: chrono::Utc::now(),
            latency_ms: Some(40),
            trust_score: 0.8,
            peer_id_bytes: None,
            ack_srtt_ms: None,
            active_request_count: 0,
            first_seen: 0,
            verified_transaction_count: 0,
            is_lan_peer: false,
            goodput_bytes_per_sec: None,
            goodput_samples: 0,
        },
    );
    state.connected_node_ids.insert(peer.clone());
    let scheduler = PipelineScheduler::new(state.clone());
    let plan = |request_id: uuid::Uuid| {
        scheduler
            .assemble_pipeline_for(
                &model,
                &local_id,
                request_id,
                Purpose::Route,
                None,
                crate::types::KeepAsked::Unasked,
            )
            .unwrap()
            .segments
            .iter()
            .map(|s| (s.node_id.clone(), s.layer_range))
            .collect::<Vec<_>>()
    };
    let forced_split = vec![(local_id.clone(), (0, 16)), (peer.clone(), (16, 32))];

    // The control: we restrict only ourselves; the peer holds everything and
    // the search is free to choose something other than the split.
    let control = uuid::Uuid::new_v4();
    state.note_route_plan_override(
        control,
        crate::inference::route_override::RoutePlanOverride {
            pretend_local_holds: Some(crate::inference::route_override::PretendLocalHolds::Shards(
                0, 3,
            )),
            ..Default::default()
        },
    );
    assert_ne!(
        plan(control),
        forced_split,
        "fixture: without restricting the peer, the split is not the only plan"
    );

    let request = uuid::Uuid::new_v4();
    state.note_route_plan_override(
        request,
        crate::inference::route_override::RoutePlanOverride {
            pretend_local_holds: Some(crate::inference::route_override::PretendLocalHolds::Shards(
                0, 3,
            )),
            peer_holds: vec![(
                "bf7b".into(),
                crate::inference::route_override::PretendLocalHolds::Shards(4, 7),
            )],
            ..Default::default()
        },
    );
    assert_eq!(plan(request), forced_split);
}

/// **A request a peer delegated to us is led HERE** (`RoutePlanOverride::
/// lead_here`, FUTURE_WORK #143). The requester picked this node to read its
/// plaintext prompt; a peer holding layer 0 — even one able to run the whole
/// model alone — must neither lead the plan nor stand by for its first
/// segment, or the prompt reaches a node the requester never chose and the
/// request is handed on a second time.
///
/// The control: the same holdings planned for an ordinary request let the
/// peer lead, so the assertion below is the override's doing.
#[test]
fn a_request_delegated_to_us_is_led_here_and_never_handed_on() {
    let state = make_shared_state();
    let local_id = state.identity.node_id().clone();
    let model = ModelId("led-here".into());
    let shards: Vec<ShardInfo> = (0..8u32)
        .map(|i| ShardInfo {
            index: i,
            layer_range: (i * 4, i * 4 + 4),
            size_bytes: 500_000_000,
            hash: [0u8; 32],
            tensors: vec![],
        })
        .collect();
    state
        .model_registry
        .register_manifest(make_manifest("led-here", 32, shards));
    let peer = NodeId([0x5a; 32]);
    // This node holds the first shard only; the peer holds every shard.
    for i in 0..8u32 {
        let id = ShardId {
            model_id: model.clone(),
            index: i,
        };
        state
            .model_registry
            .record_shard_holder(id.clone(), peer.clone());
        if i == 0 {
            state
                .model_registry
                .record_shard_holder(id, local_id.clone());
        }
    }
    state.peer_registry.insert(
        peer.clone(),
        PeerInfo {
            node_id: peer.clone(),
            addresses: vec![],
            capability: None,
            last_seen: chrono::Utc::now(),
            latency_ms: Some(40),
            trust_score: 0.8,
            peer_id_bytes: None,
            ack_srtt_ms: None,
            active_request_count: 0,
            first_seen: 0,
            verified_transaction_count: 0,
            is_lan_peer: false,
            goodput_bytes_per_sec: None,
            goodput_samples: 0,
        },
    );
    state.connected_node_ids.insert(peer.clone());
    let scheduler = PipelineScheduler::new(state.clone());
    let plan = |request_id: uuid::Uuid| {
        scheduler
            .assemble_pipeline_for(
                &model,
                &local_id,
                request_id,
                Purpose::Route,
                None,
                crate::types::KeepAsked::Unasked,
            )
            .unwrap()
    };

    let ordinary = plan(uuid::Uuid::new_v4());
    assert_eq!(
        ordinary.segments[0].node_id, peer,
        "fixture: for an ordinary request the peer holding everything leads"
    );

    let request = uuid::Uuid::new_v4();
    state.note_route_plan_override(
        request,
        crate::inference::route_override::RoutePlanOverride::lead_here(),
    );
    let led = plan(request);
    assert_eq!(
        led.segments[0].node_id, local_id,
        "a delegated request's first segment is ours: {:?}",
        led.segments
    );
    assert_eq!(
        led.segments.last().map(|s| s.layer_range.1),
        Some(32),
        "and the plan still covers the model"
    );
    assert!(
        led.standbys
            .iter()
            .all(|s| s.layer_range.0 != 0 || s.node_id == local_id),
        "no peer stands by for the segment that reads the prompt: {:?}",
        led.standbys
    );
}

/// The greedy fallback beneath the search narrows "if anything survives" — a
/// confidentiality bar that fails a routable request is worse than the exposure
/// — EXCEPT for a request a peer delegated to us: refusing it costs nothing (the
/// requester runs the plan itself), and falling through would read its prompt to
/// a peer it never chose. The control: the same candidate, ordinary request,
/// still answers.
#[test]
fn greedy_never_hands_layer_zero_to_a_peer_for_a_request_led_here() {
    let scheduler = PipelineScheduler::new(make_shared_state());
    let mut peer = simple_candidate(0xE1, vec![(0, 28)]);
    // As `gather_candidates` leaves every peer of a request delegated to us.
    peer.can_be_first = false;
    let ordinary = scheduler.greedy_assign(
        28,
        &[peer.clone()],
        None,
        false,
        false,
        super::Purpose::Route,
    );
    assert_eq!(
        ordinary.expect("fixture: an ordinary request falls through to the peer")[0].node_id,
        NodeId([0xE1; 32])
    );
    assert!(
        scheduler
            .greedy_assign(28, &[peer], None, false, true, super::Purpose::Route)
            .is_err(),
        "a request led here must not fall through to a peer for layer 0"
    );
}

/// Field report 2026-10-01: a peer silent at the first decode step of every
/// request kept being picked for its layers, each pick a 30 s deadline, while
/// another holder of them was free. Two failures in a row eject it from the
/// model's plans (`daemon::state::peer_outliers`) — but an ejected peer that is
/// the only way to a part is still used (Envoy's panic threshold), so an
/// ejection can slow a plan and never make the model unroutable.
#[test]
fn a_peer_failing_a_model_every_time_is_left_out_unless_it_is_the_only_way() {
    let (state, local, _b, c) = processor_holder_beside_two_gpu_halves(5, 20.0);
    let model = ModelId("split-14b".into());
    let d = NodeId([0xD1; 32]);
    let sid1 = ShardId {
        model_id: model.clone(),
        index: 1,
    };
    state
        .model_registry
        .record_shard_holder(sid1.clone(), d.clone());
    state
        .peer_registry
        .insert(d.clone(), gpu_holder_info(&d, 5, 20.0));
    state.connected_node_ids.insert(d.clone());
    // This node does not hold part 1 here, so only C and D can serve it.
    state.model_registry.remove_shard_holder(&sid1, &local);

    let manifest = state.model_registry.get_manifest(&model).unwrap();
    let scheduler = PipelineScheduler::new(state.clone());
    let holders_of_part_1 = || {
        let mut v: Vec<NodeId> = scheduler
            .gather_candidates(
                &manifest,
                &local,
                uuid::Uuid::new_v4(),
                Some(1_000).into(),
                super::Purpose::Route,
                &|| true,
                crate::types::KeepAsked::Unasked,
            )
            .into_iter()
            .filter(|cand| cand.available_ranges.iter().any(|r| r.0 <= 16 && r.1 >= 32))
            .map(|cand| cand.node_id)
            .collect();
        v.sort_by_key(|n| n.0);
        v
    };
    assert_eq!(holders_of_part_1(), vec![c.clone(), d.clone()]);

    // One failure is a price, not an ejection.
    state.record_peer_delivery(&c, Some(&model), false);
    assert_eq!(holders_of_part_1(), vec![c.clone(), d.clone()]);
    // The second in a row ejects C: D serves part 1 alone.
    state.record_peer_delivery(&c, Some(&model), false);
    assert_eq!(holders_of_part_1(), vec![d.clone()]);
    // Another model is untouched by it.
    assert!(!state.peer_ejected_from_model(&c, &ModelId("other".into())));
    // D ejected too: nobody healthy holds part 1, so both are used anyway.
    state.record_peer_delivery(&d, Some(&model), false);
    state.record_peer_delivery(&d, Some(&model), false);
    assert_eq!(holders_of_part_1(), vec![c.clone(), d.clone()]);
    // A request C sees through forgives it.
    state.note_peer_completed_request(uuid::Uuid::new_v4(), &c, &model);
    assert!(!state.peer_ejected_from_model(&c, &model));
    assert_eq!(holders_of_part_1(), vec![c]);
}

/// **#129 on the path the planner takes**: a node whose card is in play, holding
/// all of a 32-layer model too big for that card but one the loader SPLITS, has
/// room for all 32 layers — whatever the speed answer says.
///
/// The field case (v0.3.225, 2026-10-05): with TinyLlama already on the 8 GB card
/// a cold Mistral-7B "did not fit", so `serves_on_cpu` said processor — rightly,
/// for its SPEED (#444). The planner passed that same answer to the room
/// question, was told RAM alone held 29 of 32 layers, called a pipeline "the
/// only route" and sent the request through Italy at 47 s. The pool's #129 fix
/// lived in the card branch, which this call never reached; its own test called
/// that branch directly. Here RAM alone holds fewer than 32 layers, so only the
/// split can answer 32.
#[test]
fn the_planner_weighs_a_local_model_the_loader_would_split_on_the_card() {
    let (state, local, mid) = a_card_holder_of_a_model_it_must_split();
    let pool = &state.model_process_pool;
    assert!(
        pool.serves_on_cpu(&mid, crate::inference::process_pool::Requester::Swarm(None)),
        "fixture: the speed answer must be 'processor', as in the field"
    );
    let in_ram_alone = pool
        .max_local_hostable_layers(
            &mid,
            false,
            crate::inference::process_pool::Requester::Swarm(None),
        )
        .unwrap_or(0);
    assert!(
        in_ram_alone < 32,
        "fixture: RAM alone holds {in_ram_alone} layers here, so only the split can answer 32"
    );
    let ours = local_candidate_for(&state, &local, &mid, uuid::Uuid::new_v4());
    assert!(!ours.has_gpu, "priced at the processor's speed (#444)");
    assert_eq!(
        ours.fresh_run_layers,
        Some(32),
        "but its room is the card's plus the split: all 32 layers, in one run"
    );
    assert_eq!(
        ours.max_hostable_layers,
        pool.max_local_hostable_layers(
            &mid,
            true,
            crate::inference::process_pool::Requester::Swarm(None)
        ),
        "and what a running worker can ADD is the card's room alone"
    );
    assert!(ours.max_hostable_layers.is_some_and(|k| k < 32));
}

/// This node as the planner sees it for `request_id`.
fn local_candidate_for(
    state: &Arc<SharedState>,
    local: &NodeId,
    model: &ModelId,
    request_id: uuid::Uuid,
) -> NodeCandidate {
    let manifest = state.model_registry.get_manifest(model).unwrap();
    PipelineScheduler::new(state.clone())
        .gather_candidates(
            &manifest,
            local,
            request_id,
            None.into(),
            super::Purpose::Route,
            &|| true,
            crate::types::KeepAsked::Unasked,
        )
        .into_iter()
        .find(|c| &c.node_id == local)
        .unwrap()
}

/// **This node's range is weighed as it loads, its output head included**
/// (#376, 2026-12-16 06:22Z). Its room counts layers at the model's average —
/// the cost curve spreads the tables over every layer — so a range ending the
/// model, which loads the head whole, was charged its width: a re-plan handed
/// this node a 27B's last layer on room for 2 beside the 21 it held, and its
/// loader refused the 1,405 MB the layer and head needed. Here 8 layers of
/// 100 MiB, a 100 MiB token table and a 300 MiB head; the curve's layer 150.
#[test]
fn this_nodes_candidate_weighs_a_range_ending_the_model_with_its_head() {
    const MIB: u64 = 1 << 20;
    let state = make_shared_state();
    let local = state.identity.node_id().clone();
    let model = ModelId("heavy-head-8".into());
    let mut manifest = make_manifest(
        &model.0,
        8,
        vec![ShardInfo {
            index: 0,
            layer_range: (0, 8),
            size_bytes: 1_200 * MIB,
            hash: [0u8; 32],
            tensors: vec![],
        }],
    );
    // The file's average layer is what its tensors add up to: 1,200 MiB / 8.
    manifest.total_size_bytes = 1_200 * MIB;
    state.model_registry.register_manifest(manifest);
    state.model_registry.record_shard_holder(
        ShardId {
            model_id: model.clone(),
            index: 0,
        },
        local.clone(),
    );
    let mut tensors = std::collections::HashMap::new();
    let mut offset = 0u64;
    let mut add = |name: String, mib: u64| {
        tensors.insert(
            name,
            crate::inference::split::TensorLocation {
                offset,
                size: mib * MIB,
            },
        );
        offset += mib * MIB;
    };
    for i in 0..8 {
        add(format!("blk.{i}.ffn_down.weight"), 100);
    }
    add("token_embd.weight".into(), 100);
    add("output.weight".into(), 300);
    state.gguf_meta.insert(
        model.clone(),
        crate::inference::split::GgufTensorMeta {
            tensors,
            tensor_data_offset: 0,
            model_name: None,
            head_count: 32,
            head_count_kv: 8,
            block_count: 8,
            embedding_length: 4096,
            head_dim: 128,
            rope_dim: 128,
            rope_freq_base: 10_000.0,
            rms_norm_eps: 1e-5,
            expert_count: 0,
            expert_used_count: 0,
            architecture: "llama".into(),
            context_length: 8192,
            pooling_type: 0,
            kv_layout: None,
            unbuilt_part: None,
            turned: false,
            shared_kv_layers: 0,
        },
    );
    state
        .model_process_pool
        .test_cost_curve
        .insert(model.clone(), (50, 150));

    let ours = local_candidate_for(&state, &local, &model, uuid::Uuid::new_v4());
    assert!(
        ours.range_weights.is_some(),
        "this node's ranges are weighed as a peer's are"
    );
    // Two middle layers: 200 MiB against 2 × 150 — their width.
    assert_eq!(ours.charge_in_bound((3, 5), &local), 2);
    // The last two load the 300 MiB head: 500 MiB, 3.3 layers of 150.
    assert_eq!(ours.charge_in_bound((6, 8), &local), 4);
    assert!(ours.capacity_charge((6, 8)) > 3.0);
    // Null control: unweighed, the tail costs its width — the refused shape.
    let mut unweighed = ours.clone();
    unweighed.range_weights = None;
    assert_eq!(unweighed.charge_in_bound((6, 8), &local), 2);
}

/// A node whose card is in play (3000 MB), holding all of a 32-layer model too
/// big for it that the loader SPLITS, with RAM for the split's processor share
/// but not for the whole model (since #250 a fresh split is offered only where
/// the spawn would admit that share — with RAM for nothing, it is not).
fn a_card_holder_of_a_model_it_must_split() -> (Arc<SharedState>, NodeId, ModelId) {
    a_card_holder_of_a_model_it_must_split_on(None)
}

/// The same node, with its card named to the pricing (`gpu_info`).
fn a_card_holder_of_a_model_it_must_split_on(
    card: Option<crate::inference::executor::GpuInfo>,
) -> (Arc<SharedState>, NodeId, ModelId) {
    use crate::inference::model_arch::ModelArch;
    use crate::inference::split::hybrid::arch_supports_hybrid;
    let state = make_shared_state_on(card, |c| c.resources.max_ram_mb = 4_000);
    let local = state.identity.node_id().clone();
    let mid = ModelId("seven-b-too-big-for-the-card".into());
    state.model_registry.register_manifest(make_manifest(
        &mid.0,
        32,
        vec![ShardInfo {
            index: 0,
            layer_range: (0, 32),
            size_bytes: 4_400_000_000,
            hash: [0u8; 32],
            tensors: vec![],
        }],
    ));
    state.model_registry.record_shard_holder(
        ShardId {
            model_id: mid.clone(),
            index: 0,
        },
        local.clone(),
    );
    let pool = &state.model_process_pool;
    pool.test_card_in_play
        .store(true, std::sync::atomic::Ordering::Relaxed);
    pool.set_gpu_layers(-1);
    pool.set_vram_budget_mb(3000);
    // The plan reads the card live (#250); without this it read the machine's
    // real card — a split here by chance, the whole model on CI's fake 8 GB.
    pool.set_vram_budget_source(Box::new(|| Some(3000)));
    // Nor the machine's real memory: GitHub's 7 GB Mac, busy with the other
    // tests, had less free than the split's processor share (2026-12-27).
    let machine = crate::model::auto_manage::vram::ram_budget_of(&state, 16_000, 12_000);
    let _ = pool.test_ram_budget.set(machine.expect("a budget"));
    pool.test_footprint_inputs.insert(
        mid.clone(),
        crate::model::auto_manage::vram::VramFootprintInputs {
            quantized_weight_bytes: 4_400 * 1024 * 1024,
            host_resident_bytes: 0,
            head_bytes: 0,
            unquantized_bytes_per_element: None,
            vocab_size: 32_768,
            embedding_length: 4096,
            segment_layers: 32,
            kv: crate::inference::split::kv_budget::KvPrice::uniform(
                32,
                8,
                32,
                128,
                crate::inference::layers::KvAttention::Standard,
            ),
            rope_dim: 128,
            effective_context: 8192,
            planned_context: 8192,
            is_first: true,
            embedding_gatherable: true,
            splits_across_devices: arch_supports_hybrid(&ModelArch::Llama),
        },
    );
    (state, local, mid)
}

/// A card/processor split is priced by its layers' devices: a token's time is
/// the sum over its layers, so the speeds combine harmonically by the card's
/// share. Unknown stays unknown, and no share leaves the processor's figure.
#[test]
fn a_split_is_priced_by_the_share_of_its_layers_on_each_device() {
    let half = super::split_tokens_per_sec(4.0, Some(40.0), Some((16, 32)));
    assert!(
        (half - 1.0 / (0.5 / 40.0 + 0.5 / 4.0)).abs() < 1e-4,
        "half the layers on a card ten times faster: {half}"
    );
    assert!(
        half > 4.0 && half < 2.0 * 4.0,
        "the processor's half dominates: {half}"
    );
    assert_eq!(
        super::split_tokens_per_sec(4.0, Some(40.0), Some((32, 32))),
        40.0
    );
    assert_eq!(
        super::split_tokens_per_sec(4.0, Some(40.0), Some((0, 32))),
        4.0
    );
    assert_eq!(super::split_tokens_per_sec(4.0, Some(40.0), None), 4.0);
    assert_eq!(super::split_tokens_per_sec(4.0, None, Some((16, 32))), 4.0);
    assert_eq!(
        super::split_tokens_per_sec(0.0, Some(40.0), Some((16, 32))),
        0.0,
        "an unmeasured processor stays unknown"
    );
}

/// **A model too big for the card is priced as the split the loader makes**
/// (FUTURE_WORK #129's last residual). The planner priced this node's route at
/// the processor's speed — `node_tokens_per_sec_7b(None)` — for any model that
/// does not fit the card whole, although the loader puts part of it on the
/// card. The search's local candidate and the whole-model hand-off gate both
/// read `local_speed_off_the_card`, so they price it alike.
#[test]
fn a_local_model_the_loader_splits_is_priced_with_the_cards_share() {
    const PROCESSOR_TPS: f32 = 4.0;
    let card = crate::inference::executor::GpuInfo {
        name: "NVIDIA GeForce RTX 3070".into(),
        vram_total_mb: 8192,
        backend: "cuda".into(),
    };
    let (state, local, mid) = a_card_holder_of_a_model_it_must_split_on(Some(card));
    let (on_card, total) = state
        .model_process_pool
        .card_share_for_planning(&mid, crate::inference::process_pool::Requester::Swarm(None))
        .expect("fixture: the loader splits this model");
    assert!(
        on_card > 0 && on_card < total,
        "fixture: a split, got {on_card} of {total}"
    );
    let card_tps =
        crate::model::auto_manage::vram::node_tokens_per_sec_7b(Some("NVIDIA GeForce RTX 3070"))
            .unwrap();

    let manifest = state.model_registry.get_manifest(&mid).unwrap();
    let scheduler = PipelineScheduler::with_local_processor_speed(state.clone(), PROCESSOR_TPS);
    let priced = scheduler
        .gather_candidates(
            &manifest,
            &local,
            uuid::Uuid::new_v4(),
            None.into(),
            super::Purpose::Route,
            &|| true,
            crate::types::KeepAsked::Unasked,
        )
        .into_iter()
        .find(|c| c.node_id == local)
        .unwrap();
    let expected =
        super::split_tokens_per_sec(PROCESSOR_TPS, Some(card_tps), Some((on_card, total)));
    // A range is priced per device: its first `on_card` layers at the card's
    // speed, the rest at the processor's (2026-10-25).
    assert_eq!(priced.card_layers, Some(on_card as u32));
    assert_eq!(priced.est_tokens_per_sec, card_tps);
    assert_eq!(priced.processor_tokens_per_sec, PROCESSOR_TPS);
    let at = |tps: f32| 1000.0 / tps / super::parallax::BASELINE_LAYER_COUNT * priced.layer_work;
    let whole = priced.prior_ms_per_layer_over((0, total as u32), 0);
    assert!(
        (whole - at(expected)).abs() / whole < 1e-4,
        "the whole model is the blend of the split the loader makes: {whole} against {}",
        at(expected)
    );
    assert!(
        expected > PROCESSOR_TPS && expected < card_tps,
        "a split runs {on_card} of {total} layers on the card: between the two ({expected})"
    );
    assert!(
        (scheduler.local_speed_off_the_card(
            &mid,
            crate::inference::process_pool::Requester::Swarm(None)
        ) - expected)
            .abs()
            < 1e-3,
        "the hand-off gate's baseline is the same blend"
    );
    // A segment the card holds — this node's share of a split — runs at the
    // card's speed, which the whole model's blend did not say.
    let card_part = priced.prior_ms_per_layer_over((0, on_card as u32), 0);
    assert!((card_part - at(card_tps)).abs() / card_part < 1e-4);
    assert!(
        priced.has_gpu,
        "the card's layers read a prompt at the card's rate; the processor's are priced \
         per device"
    );

    // The speed answer reading "card" — a resident split worker holds card
    // memory — prices the split as a split all the same, never at the card's
    // whole speed.
    let on_card_answer = scheduler
        .gather_candidates(
            &manifest,
            &local,
            uuid::Uuid::new_v4(),
            None.into(),
            super::Purpose::Route,
            &|| false,
            crate::types::KeepAsked::Unasked,
        )
        .into_iter()
        .find(|c| c.node_id == local)
        .unwrap();
    assert_eq!(
        (
            on_card_answer.est_tokens_per_sec,
            on_card_answer.card_layers
        ),
        (priced.est_tokens_per_sec, priced.card_layers),
        "a split is priced as a split, not at the card's {card_tps} for every layer"
    );
}

/// **A computer whose card holds only part of a model it holds whole lets a
/// peer's card take the rest** (FUTURE_WORK #3 (j1), 2026-11-13). With partial
/// ranges off, this node and a peer that both hold every layer offered one
/// indivisible range each, so the plan was this node's card/processor run or
/// the whole hand-off — the split between them was never on offer. Real link:
/// that split ran code at 34-37 tok/s where the hand-off ran 17-18 and this
/// node alone 13-15. Here the peer's card is slower than ours and our
/// processor slower still: our card's layers here and the rest there beats
/// both, and is chosen.
#[test]
fn a_card_short_of_the_whole_model_shares_the_rest_with_a_peers_card() {
    let card = crate::inference::executor::GpuInfo {
        name: "NVIDIA GeForce RTX 3070".into(),
        vram_total_mb: 8192,
        backend: "cuda".into(),
    };
    let (state, local, mid) = a_card_holder_of_a_model_it_must_split_on(Some(card));
    let (on_card, total) = state
        .model_process_pool
        .card_share_for_planning(&mid, crate::inference::process_pool::Requester::Swarm(None))
        .expect("fixture: the loader splits this model");
    assert!(
        on_card > 0 && on_card < total,
        "fixture: {on_card} of {total}"
    );
    let peer = NodeId([0xA3; 32]);
    let mut info = gpu_holder_info(&peer, 5, 10.0);
    // Everyone loads at once: this is about where the layers run.
    info.capability.as_mut().unwrap().model_load_ms_per_gib = Some(1);
    state.peer_registry.insert(peer.clone(), info);
    state.connected_node_ids.insert(peer.clone());
    state.model_registry.record_shard_holder(
        ShardId {
            model_id: mid.clone(),
            index: 0,
        },
        peer.clone(),
    );
    state.model_process_pool.observe_load_for_test(1 << 30, 1);
    assert!(
        !state.cfg().inference.parallax_partial_ranges && !state.encrypted_pipeline_for(&mid),
        "fixture: the default shape — partial ranges off, no ends kept here"
    );

    let scheduler = PipelineScheduler::with_local_processor_speed(state.clone(), 4.0);
    let assignment = scheduler
        .assemble_pipeline_for(
            &mid,
            &local,
            uuid::Uuid::new_v4(),
            super::Purpose::Route,
            Some(32),
            crate::types::KeepAsked::Unasked,
        )
        .unwrap();
    let plan: Vec<(NodeId, (u32, u32))> = assignment
        .segments
        .iter()
        .map(|s| (s.node_id.clone(), s.layer_range))
        .collect();
    assert_eq!(plan.len(), 2, "a split, not one computer's run: {plan:?}");
    let here = plan
        .iter()
        .find(|(n, _)| *n == local)
        .expect("this node takes part");
    let there = plan
        .iter()
        .find(|(n, _)| *n == peer)
        .expect("the peer takes part");
    // Either end: both are driven from here, a round trip a round either way.
    assert_eq!(
        here.1 .1 - here.1 .0,
        on_card as u32,
        "this node keeps exactly what its card runs ({on_card} of {total}): {plan:?}"
    );
    assert_eq!(
        there.1 .1 - there.1 .0,
        (total - on_card) as u32,
        "the peer's card takes the rest: {plan:?}"
    );
}

/// **A slice of a copy already loaded runs where that copy's layers are**
/// (2026-11-15): a computer that loaded a 27B `[0..64)` with 26 layers on its
/// card and serves slices (#449) runs `[15..63)` as a view of that copy — 11
/// layers on the card, 37 on its processor — and that split ran 2.5-3.1 tok/s
/// against 5.2-5.7 handed the whole model. Counted from the slice's own start
/// it read as 26 on the card. A fresh load (no copy, or one whose holder does
/// not serve slices) still fills the card from the run's first layer.
#[test]
fn a_slice_of_a_loaded_copy_is_priced_where_the_copys_layers_are() {
    let held = |serves_slices: bool| {
        let mut c = simple_candidate(0xA3, vec![(0, 64)]);
        c.card_layers = Some(26);
        c.held_ranges = vec![crate::inference::process_pool::HeldRange {
            range: (0, 64),
            releasable_layers: 0,
            serves_slices,
            card_layers: None,
        }];
        c
    };
    let copy = held(true);
    assert_eq!(
        copy.layers_by_device((15, 63), 0),
        (11, 37),
        "the copy's card holds [0..26): 11 of the slice"
    );
    assert_eq!(
        copy.layers_by_device((0, 64), 0),
        (26, 38),
        "the copy itself"
    );
    assert_eq!(copy.layers_by_device((30, 64), 0), (0, 34), "past its card");
    assert_eq!(
        copy.layers_by_device((10, 20), 5),
        (10, 0),
        "a run's second piece: still where the copy put it"
    );
    assert_eq!(
        held(false).layers_by_device((15, 63), 0),
        (26, 22),
        "a holder that loads the run again fills its card from the run's start"
    );
    let mut fresh = simple_candidate(0xA4, vec![(0, 64)]);
    fresh.card_layers = Some(26);
    assert_eq!(
        fresh.layers_by_device((15, 63), 0),
        (26, 22),
        "nothing loaded"
    );
    assert_eq!(
        fresh.layers_by_device((15, 63), 20),
        (6, 42),
        "a fresh run's second piece takes the card's rest, as before"
    );
}

/// **A loaded copy is priced by the card layers it HAS, not by those its card
/// would have room for** (2026-12-22): a 12 GB card ran 35 of a 27B's
/// `[21..64)`, and 3 GB free beside it read as ten more, so the range was
/// priced all on the card and each check took twice as long as its price. The
/// controls: a run no copy covers is a load, and fills the card's room; a copy
/// wholly on the processor may move to the card at its next request, so it
/// keeps the room's count. Fails with `SWARMLLM_COPY_CARD_COUNT=room`.
#[test]
fn a_loaded_copy_is_priced_by_the_card_layers_it_has() {
    let holding = |on_card: Option<u32>| {
        let mut c = simple_candidate(0xA7, vec![(0, 64)]);
        c.card_layers = Some(45);
        c.held_ranges = vec![crate::inference::process_pool::HeldRange {
            range: (21, 64),
            releasable_layers: 0,
            serves_slices: true,
            card_layers: on_card,
        }];
        c
    };
    let split = holding(Some(35));
    assert_eq!(split.layers_by_device((21, 64), 0), (35, 8), "as loaded");
    assert_eq!(
        split.layers_by_device((21, 56), 0),
        (35, 0),
        "its card part"
    );
    assert_eq!(split.layers_by_device((50, 64), 0), (6, 8), "a slice of it");
    assert_eq!(
        split.layers_by_device((10, 64), 0),
        (45, 9),
        "a run the copy does not cover is loaded, into the card's room"
    );
    assert_eq!(
        holding(Some(0)).layers_by_device((21, 64), 0),
        (43, 0),
        "a processor copy moves to a card with room when it is next asked"
    );
    assert_eq!(
        holding(None).layers_by_device((21, 64), 0),
        (43, 0),
        "a holder that does not say is read as before"
    );
}

/// **A copy loaded processor-first is priced where its card layers are**
/// (#461 (4)): a holder that gives a far range's processor its FIRST layers
/// (`features::PROCESSOR_RUN_FIRST`; this node by `hybrid::processor_run_first`)
/// keeps `[26..48)` of a loaded `[20..48)` on its card, so a slice is priced
/// by its share of THOSE; a copy starting the model still fills its card from
/// layer 0. A fresh run counts its card share the same in either order: a
/// piece of a run cannot know where the run ends, and the run's total holds.
#[test]
fn a_copy_loaded_processor_first_is_priced_where_its_card_layers_are() {
    let candidate = |range: (u32, u32), first: bool| {
        let mut c = simple_candidate(0xA5, vec![range]);
        c.card_layers = Some(22);
        c.processor_run_first = first;
        c.held_ranges = vec![crate::inference::process_pool::HeldRange {
            range,
            releasable_layers: 0,
            serves_slices: true,
            card_layers: None,
        }];
        c
    };
    let far = candidate((20, 48), true);
    assert_eq!(
        far.layers_by_device((20, 48), 0),
        (22, 6),
        "the copy itself"
    );
    assert_eq!(
        far.layers_by_device((30, 48), 0),
        (18, 0),
        "inside its card"
    );
    assert_eq!(
        far.layers_by_device((20, 30), 0),
        (4, 6),
        "its processor run and four more"
    );
    assert_eq!(
        candidate((20, 48), false).layers_by_device((30, 48), 0),
        (12, 6),
        "the same copy loaded card-first holds [20..42) there"
    );
    assert_eq!(
        candidate((0, 48), true).layers_by_device((10, 30), 0),
        (12, 8),
        "a copy starting the model keeps its card from layer 0"
    );
    let mut fresh = simple_candidate(0xA6, vec![(0, 48)]);
    fresh.card_layers = Some(22);
    fresh.processor_run_first = true;
    assert_eq!(fresh.layers_by_device((20, 48), 0), (22, 6), "a fresh run");
    assert_eq!(
        fresh.layers_by_device((30, 48), 10),
        (12, 6),
        "its second piece: the run's total on the card, counted from its start"
    );
}

/// **A card short of the model it holds whole leaves its drafter room on the
/// split it offers** (FUTURE_WORK #3 (j1)). Where this node runs every layer
/// with its processor beside a card too small for them, the search offers parts
/// of ranges, so its plan is a split from here; the drafter's room was left
/// only where this node could NOT run every layer, so both splits explored on
/// the real link (2026-11-13) put the drafter on the processor and no tree
/// flowed. The controls: a node that runs the whole model and offers no part
/// of it leaves none; one that cannot run every layer always did.
#[test]
fn a_split_offered_beside_a_short_card_leaves_the_drafter_room() {
    assert!(
        super::plans_room_for_the_drafter(true, true),
        "runs every layer, but its card is short and it offers parts: room for the drafter"
    );
    assert!(
        !super::plans_room_for_the_drafter(true, false),
        "runs the whole model and offers no part of it: nothing to leave room beside"
    );
    assert!(super::plans_room_for_the_drafter(false, false));
    assert!(super::plans_room_for_the_drafter(false, true));
}

/// **A re-plan after this node's loader refused part of a split gives it fewer
/// new layers than it refused** (2026-10-08). A tester's node holding 28 of a
/// 30B's 34 parts refused layers 19..27 and 43..48 — "another holder will have
/// to take that part" — and the re-plan handed it the same ranges, because the
/// recorded refusal only barred it from the WHOLE model. Here the refusal is of
/// 8 layers on a node whose card estimate would offer more: the re-plan may add
/// at most 7, and the fresh-worker split (what may itself have been refused) is
/// off the table.
#[test]
fn a_replan_after_a_refused_range_gives_this_node_fewer_new_layers() {
    let (state, local, mid) = a_card_holder_of_a_model_it_must_split();
    let pool = &state.model_process_pool;
    let rid = uuid::Uuid::new_v4();

    // THE CONTROL: before any refusal, the card's estimate and the split stand.
    let before = local_candidate_for(&state, &local, &mid, rid);
    let estimate = before.max_hostable_layers.expect("fixture: a card bound");
    assert!(
        estimate > 7,
        "fixture: the estimate must offer more than the re-plan may, got {estimate}"
    );
    assert_eq!(before.fresh_run_layers, Some(32));

    let refused: Result<(), crate::error::SwarmError> = Err(
        crate::error::SwarmError::LocalMemoryUnavailable("8 layers 20..28".into()),
    );
    pool.note_load_refusal(
        rid,
        &mid,
        (20, 28),
        &refused,
        crate::inference::process_pool::Requester::Swarm(None),
    );
    state.note_local_memory_refusal(rid);

    let after = local_candidate_for(&state, &local, &mid, rid);
    assert_eq!(after.max_hostable_layers, Some(7));
    assert_eq!(after.fresh_run_layers, None);
    assert!(!super::local_can_hold_every_layer(
        pool, &mid, &after, 32, true
    ));

    // Another request is planned as before: the record is this request's.
    let other = local_candidate_for(&state, &local, &mid, uuid::Uuid::new_v4());
    assert_eq!(other.max_hostable_layers, Some(estimate));
}

/// **A re-plan after this node's conversation memory refused the prompt holds
/// ALL its layers to what the cache fits** (#263), held and new alike — the
/// search then charges held layers their width
/// (`a_prompt_this_nodes_memory_refused_is_replanned_with_its_held_layers_counted`).
/// The load refusal's record bounds new layers only, which a node holding
/// the layers it was planned already satisfies.
#[test]
fn a_replan_after_a_refused_prompt_holds_this_node_to_the_layers_that_fit() {
    let (state, local, mid) = a_card_holder_of_a_model_it_must_split();
    let rid = uuid::Uuid::new_v4();

    // THE CONTROL: before any refusal, the card's estimate stands and held
    // layers are charged as before.
    let before = local_candidate_for(&state, &local, &mid, rid);
    let estimate = before.max_hostable_layers.expect("fixture: a card bound");
    assert!(
        estimate > 5,
        "fixture: the estimate must offer more, got {estimate}"
    );
    assert!(!before.prompt_memory_refused);
    assert!(!before.memory_refused_this_request);

    state.model_process_pool.note_layers_fitting(rid, 5);
    state.note_local_memory_refusal(rid);
    assert_eq!(state.local_layers_fitting_for_request(rid), Some(5));
    assert_eq!(state.local_layers_refused_for_request(rid), None);

    let after = local_candidate_for(&state, &local, &mid, rid);
    assert_eq!(after.max_hostable_layers, Some(5));
    assert!(after.prompt_memory_refused);
    assert!(after.memory_refused_this_request);
    assert_eq!(after.fresh_run_layers, None);

    // A second refusal can only tighten it, and a load refusal of the same
    // request keeps both facts.
    state.model_process_pool.note_layers_fitting(rid, 8);
    let refused: Result<(), crate::error::SwarmError> = Err(
        crate::error::SwarmError::LocalMemoryUnavailable("8 layers 20..28".into()),
    );
    state.model_process_pool.note_load_refusal(
        rid,
        &mid,
        (20, 28),
        &refused,
        crate::inference::process_pool::Requester::Swarm(None),
    );
    state.note_local_memory_refusal(rid);
    assert_eq!(state.local_layers_fitting_for_request(rid), Some(5));
    assert_eq!(state.local_layers_refused_for_request(rid), Some(8));

    let other = local_candidate_for(&state, &local, &mid, uuid::Uuid::new_v4());
    assert_eq!(other.max_hostable_layers, Some(estimate));
    assert!(!other.prompt_memory_refused, "the record is this request's");
    assert!(!other.memory_refused_this_request);
}

/// **Once this node's memory refused THIS request, greedy's relaxed pass keeps
/// its bound** (#263). The search's last rung already declines to plan past it;
/// the fallback beneath it dropped every bound on its second pass and rebuilt
/// the refused plan — two re-plans in under a second on `split_rig.sh latekv`,
/// each ending in the same refusal.
#[test]
fn a_relaxed_greedy_pass_keeps_this_nodes_bound_once_its_memory_refused_the_request() {
    let state = make_shared_state();
    let scheduler = PipelineScheduler::new(state);
    // A peer holds the head; only this node holds the tail, and its memory
    // fits 5 of the tail's 8 layers.
    let head = simple_candidate(2, vec![(0, 20)]);
    let mut here = simple_candidate(1, vec![(20, 28)]);
    here.max_hostable_layers = Some(5);

    // THE CONTROL: before any refusal the relaxed pass routes past the bound,
    // and this node's own admission decides.
    let unrefused = scheduler.greedy_assign(
        28,
        &[head.clone(), here.clone()],
        None,
        false,
        false,
        super::Purpose::Route,
    );
    assert!(unrefused.is_ok(), "{unrefused:?}");

    here.memory_refused_this_request = true;
    let refused =
        scheduler.greedy_assign(28, &[head, here], None, false, false, super::Purpose::Route);
    assert!(
        matches!(refused, Err(SwarmError::SwarmShortOfMemory { .. })),
        "a refused node must not be planned past its bound again: {refused:?}"
    );
}

/// **The drafter's room is taken only from what the peers OFFER** (#275). The
/// cut moves layers onto peers; a relaxed pass holds a peer to what it could
/// ever hold, not to what it offers now. Tried there on the live swarm, it gave
/// an Australian card peer 34 layers where it offered fewer than 20, the peer
/// refused for its conversation memory, and the re-plan — that peer barred —
/// found no route: a reply lost for a drafter. The relaxed pass is a gamble
/// taken because there is no other plan; the cut always has one.
#[test]
fn the_drafters_room_is_only_taken_from_what_the_peers_offer() {
    let state = make_shared_state();
    let local = state.identity.node_id().clone();
    let scheduler = PipelineScheduler::new(state);
    // Both hold the whole 48-layer model; this node has room for 28 more
    // layers, 10 beside its drafter.
    let mut here = simple_candidate(1, vec![(0, 48)]);
    here.node_id = local.clone();
    here.max_hostable_layers = Some(28);
    let layers_here = |plan: &[PipelineSegment]| -> u32 {
        plan.iter()
            .filter(|s| s.node_id == local)
            .map(|s| s.layer_range.1 - s.layer_range.0)
            .sum()
    };
    let plan_with_peer_offering = |offered: u32, cut_room: Option<u32>| {
        let mut peer = simple_candidate(2, vec![(0, 48)]);
        peer.max_hostable_layers = Some(offered);
        let uncut = [here.clone(), peer];
        let cut = cut_room.map(|room| {
            super::leaving_room_here(&uncut, 0, room, super::GuestIs::ToLoad).expect("a cut")
        });
        scheduler
            .greedy_assign_beside(
                cut.as_deref(),
                48,
                &uncut,
                None,
                false,
                false,
                super::Purpose::Route,
            )
            .expect("a plan exists")
    };

    // The peer offers 40: the room is left, within what it offers.
    let beside = plan_with_peer_offering(40, Some(10));
    assert_eq!(beside.last().map(|s| s.layer_range.1), Some(48));
    assert!(layers_here(&beside) <= 10, "{beside:?}");

    // The peer offers 5: no plan fits what anyone offers, so the relaxed pass
    // runs — and runs exactly as it would with no cut at all.
    let relaxed = plan_with_peer_offering(5, Some(10));
    let uncut = plan_with_peer_offering(5, None);
    assert!(layers_here(&uncut) > 10, "the control: {uncut:?}");
    assert_eq!(
        layers_here(&relaxed),
        layers_here(&uncut),
        "a relaxed pass must not move layers onto a peer for the drafter: {relaxed:?}"
    );
}

/// **A fresh worker's card/processor split gives way to the drafter's room
/// too** (#275 (4), 2026-10-22). That spawn fills the card to its budget
/// whatever room is left, so a plan using it put the drafter on the processor —
/// where a split's trees of guesses do not pay. Its offer alone calls for the
/// cut, and the cut withdraws it; the room is never RAISED past what this node
/// offered, and no cut is made where nothing fits beside the drafter or the
/// room already leaves enough.
#[test]
fn a_fresh_card_split_gives_way_to_the_drafters_room() {
    let with_room = |card: Option<u32>, fresh_run: Option<u32>| {
        let mut here = simple_candidate(1, vec![(0, 48)]);
        here.max_hostable_layers = card;
        here.fresh_run_layers = fresh_run;
        let mut peer = simple_candidate(2, vec![(0, 48)]);
        peer.max_hostable_layers = Some(40);
        peer.fresh_run_layers = Some(48);
        vec![here, peer]
    };
    let cut_to = |c: &[NodeCandidate], room: u32| {
        super::leaving_room_here(c, 0, room, super::GuestIs::ToLoad).map(|cut| {
            assert_eq!(
                (cut[1].max_hostable_layers, cut[1].fresh_run_layers),
                (Some(40), Some(48)),
                "a peer is never cut"
            );
            (cut[0].max_hostable_layers, cut[0].fresh_run_layers)
        })
    };

    // The card alone leaves the drafter room, but a fresh split is on offer.
    assert_eq!(
        cut_to(&with_room(Some(10), Some(30)), 14),
        Some((Some(10), None))
    );
    // The card alone would not leave it room.
    assert_eq!(
        cut_to(&with_room(Some(20), Some(30)), 14),
        Some((Some(14), None))
    );
    assert_eq!(
        cut_to(&with_room(Some(20), None), 14),
        Some((Some(14), None))
    );
    // The controls: the room already leaves enough, or nothing fits beside.
    assert_eq!(cut_to(&with_room(Some(10), None), 14), None);
    assert_eq!(cut_to(&with_room(Some(20), Some(30)), 0), None);
}

/// **A plan leaving the drafter room runs only where it is the cheaper**
/// (#463, 2026-11-16). The cut's plan used to run whenever it routed: a first
/// request after a start, room for 25 of the 26 layers held here, was planned
/// `[0..24)` here, ONE layer on a computer 263 ms away, `[25..26)` here again,
/// then the far end — and ran 2.1 tok/s where the plain plan ran 42.7. It is
/// now priced against the plan without the cut, and a plain plan that fills
/// the room is priced at a token a round: it leaves the drafter no room, and
/// the candidates' yield is the drafter's.
/// **A plain plan leaving the drafter no room is priced at what the model's
/// splits yielded WITHOUT it** (gotcha #1323). The control of
/// `a_plan_leaving_the_drafter_room_runs_only_where_it_is_the_cheaper` — the
/// third computer 1 ms away, the room's detour costing nothing — chose the
/// room because the plain plan was priced at a token a round. The 27B's plain
/// split wrote 3.1 tokens a round with the n-gram loop and the block drafter
/// (2026-12-17): priced at that, it wins. Its yield is no flow's, so a model
/// guessing ONLY in a flow keeps it on a far end that runs layers on its
/// processor (gotcha #1321's line holds the drafter's yield alone). Fails with
/// `SWARMLLM_YIELD_BY_GUESSER=0`.
#[test]
fn a_plain_plan_leaving_the_drafter_no_room_is_priced_at_its_own_guessers_yield() {
    use super::{BesideTheDrafter, YieldsWithoutTheDrafter};
    let local = NodeId([1; 32]);
    let guessing = |mut c: NodeCandidate, flow_only: bool, without: Option<f32>| {
        c.has_gpu = true;
        c.est_tokens_per_sec = 40.0;
        c.processor_tokens_per_sec = 20.0;
        c.split_tokens_per_round = Some(2.19);
        c.split_tokens_per_round_far_tail = Some(2.19);
        c.split_tokens_per_round_far_head = c.split_tokens_per_round;
        c.split_tokens_per_round_far_head_far_tail = c.split_tokens_per_round_far_tail;
        c.guesses_only_in_a_flow = flow_only;
        c.yields_without_the_drafter = YieldsWithoutTheDrafter {
            here_tail: without,
            far_tail: without,
            far_head: without,
            far_head_far_tail: without,
        };
        c
    };
    let room_plan = vec![
        segment(1, (0, 24)),
        segment(3, (24, 25)),
        segment(1, (25, 26)),
        segment(4, (26, 48)),
    ];
    let plain_plan = vec![segment(1, (0, 26)), segment(4, (26, 48))];
    let choose = |flow_only: bool, without: Option<f32>| {
        let mut here = guessing(simple_candidate(1, vec![(0, 26)]), flow_only, without);
        here.latency_ms = 0;
        here.max_hostable_layers = Some(32);
        // Its card holds 25 layers — the room's plan, all on it; the plain
        // plan's 26th runs on its processor, so a flow's yield would not hold
        // there (gotcha #1321) where the loop's does.
        here.card_layers = Some(25);
        let mut third = guessing(simple_candidate(3, vec![(0, 32)]), flow_only, without);
        third.latency_ms = 1;
        let mut far = guessing(simple_candidate(4, vec![(26, 48)]), flow_only, without);
        far.latency_ms = 130;
        let uncut = vec![here, third, far];
        let cut = super::leaving_room_here(&uncut, 0, 25, super::GuestIs::ToLoad).expect("a cut");
        super::the_plan_beside_the_drafter(
            room_plan.clone(),
            Some(plain_plan.clone()),
            &cut,
            &uncut,
            &local,
            48,
            Some(64),
        )
    };
    for flow_only in [false, true] {
        match choose(flow_only, Some(3.1)) {
            BesideTheDrafter::Plain {
                room_ms,
                plain_ms,
                leaves_room,
                ..
            } => {
                assert!(!leaves_room, "26 layers here fill a room of 25");
                assert!(plain_ms < room_ms, "{plain_ms} against {room_ms}");
            }
            other => panic!("flow only {flow_only}: the plain plan lost at 3.1 a round: {other:?}"),
        }
    }
    // Nothing measured without the drafter: a token a round, as before — the
    // room's plan wins, as in the control it was taken from.
    assert!(
        matches!(choose(false, None), BesideTheDrafter::Room { .. }),
        "{:?}",
        choose(false, None)
    );
}

#[test]
fn a_plan_leaving_the_drafter_room_runs_only_where_it_is_the_cheaper() {
    use super::BesideTheDrafter;
    let local = NodeId([1; 32]);
    let guessing = |mut c: NodeCandidate| {
        c.est_tokens_per_sec = 40.0;
        c.split_tokens_per_round = Some(2.19);
        c.split_tokens_per_round_far_tail = Some(2.19);
        c.split_tokens_per_round_far_head = c.split_tokens_per_round;
        c.split_tokens_per_round_far_head_far_tail = c.split_tokens_per_round_far_tail;
        c
    };
    let mut here = guessing(simple_candidate(1, vec![(0, 26)]));
    here.latency_ms = 0;
    here.max_hostable_layers = Some(32);
    let fleet = |third_ms: u32, far_from: u32| {
        let mut third = guessing(simple_candidate(3, vec![(0, 32)]));
        third.latency_ms = third_ms;
        let mut far = guessing(simple_candidate(4, vec![(far_from, 48)]));
        far.latency_ms = 130;
        vec![here.clone(), third, far]
    };
    let shape = |plan: &[PipelineSegment]| -> Vec<(u8, (u32, u32))> {
        plan.iter()
            .map(|s| (s.node_id.0[0], s.layer_range))
            .collect()
    };
    let room_plan = vec![
        segment(1, (0, 24)),
        segment(3, (24, 25)),
        segment(1, (25, 26)),
        segment(4, (26, 48)),
    ];
    let plain_plan = vec![segment(1, (0, 26)), segment(4, (26, 48))];
    let choose = |third_ms: u32, far_from: u32, plain: &[PipelineSegment]| {
        let uncut = fleet(third_ms, far_from);
        let cut = super::leaving_room_here(&uncut, 0, 25, super::GuestIs::ToLoad).expect("a cut");
        super::the_plan_beside_the_drafter(
            room_plan.clone(),
            Some(plain.to_vec()),
            &cut,
            &uncut,
            &local,
            48,
            Some(64),
        )
    };

    // 263 ms away, the detour's round trip costs more than the guesses the
    // room keeps — even with the plain plan priced at a token a round.
    match choose(263, 26, &plain_plan) {
        BesideTheDrafter::Plain {
            segments,
            room_ms,
            plain_ms,
            leaves_room,
        } => {
            assert_eq!(shape(&segments), shape(&plain_plan));
            assert!(!leaves_room, "26 layers here fill a room of 25");
            assert!(plain_ms < room_ms, "{plain_ms} against {room_ms}");
        }
        other => panic!("the one-layer detour ran: {other:?}"),
    }

    // A plain plan inside the room keeps the drafter's yield: with the far
    // end holding from layer 25 it needs no detour, where the room's plan
    // makes one. (A chain driven from here pays a round trip a peer visited,
    // so `[0..25)` + the third computer's `[25..26)` + the far end would cost
    // the room's plan exactly — and a tie keeps the room.)
    let inside = vec![segment(1, (0, 25)), segment(4, (25, 48))];
    match choose(263, 25, &inside) {
        BesideTheDrafter::Plain {
            segments,
            leaves_room,
            ..
        } => {
            assert_eq!(shape(&segments), shape(&inside));
            assert!(leaves_room);
        }
        other => panic!("the cheaper plan inside the room lost: {other:?}"),
    }

    // THE CONTROL: the third computer on the same network (1 ms), the
    // crossings cost nothing beside the guesses, and the plain plan — no
    // drafter beside its 26 layers — loses. Priced at the drafter's yield it
    // would win, so this half fails without the token-a-round price. The
    // room's choice carries the prices it won by, as the plain plan's does,
    // for its log line (FUTURE_WORK #616).
    match choose(1, 26, &plain_plan) {
        BesideTheDrafter::Room {
            room_ms: Some(room_ms),
            plain_ms: Some(plain_ms),
            plain_leaves_room: Some(false),
            ..
        } => assert!(room_ms <= plain_ms, "{room_ms} against {plain_ms}"),
        other => panic!("the room lost, or lost its prices: {other:?}"),
    }
}

/// **The completion line's prediction is the price that decided** (gotcha
/// #1323's residual, 2026-12-17). A plain plan leaving the drafter no room was
/// chosen at the yield WITHOUT the drafter, but the line priced it again from
/// the candidates as gathered — at the drafter's yield it could not get — so
/// a field read compared the reply against a figure nothing decided by. Each
/// choice now names the candidates it was priced on; priced on them, each
/// plan costs exactly what the choice weighed. Fails with `priced_on`
/// answering `candidates` for every choice.
#[test]
fn a_room_choice_hands_on_the_candidates_that_priced_its_plan() {
    use super::BesideTheDrafter;
    let local = NodeId([1; 32]);
    let guessing = |mut c: NodeCandidate| {
        c.est_tokens_per_sec = 40.0;
        c.split_tokens_per_round = Some(2.19);
        c.split_tokens_per_round_far_tail = Some(2.19);
        c.split_tokens_per_round_far_head = c.split_tokens_per_round;
        c.split_tokens_per_round_far_head_far_tail = c.split_tokens_per_round_far_tail;
        c
    };
    let mut here = guessing(simple_candidate(1, vec![(0, 26)]));
    here.latency_ms = 0;
    here.max_hostable_layers = Some(32);
    let fleet = |third_ms: u32| {
        let mut third = guessing(simple_candidate(3, vec![(0, 32)]));
        third.latency_ms = third_ms;
        let mut far = guessing(simple_candidate(4, vec![(26, 48)]));
        far.latency_ms = 130;
        vec![here.clone(), third, far]
    };
    let room_plan = vec![
        segment(1, (0, 24)),
        segment(3, (24, 25)),
        segment(1, (25, 26)),
        segment(4, (26, 48)),
    ];
    let plain_plan = vec![segment(1, (0, 26)), segment(4, (26, 48))];
    let cost = |plan: &[PipelineSegment], on: &[NodeCandidate]| {
        super::parallax::chain_cost_ms(plan, on, &local, 48, Some(64))
    };
    for third_ms in [263, 1] {
        let uncut = fleet(third_ms);
        let cut = super::leaving_room_here(&uncut, 0, 25, super::GuestIs::ToLoad).expect("a cut");
        let chosen = super::the_plan_beside_the_drafter(
            room_plan.clone(),
            Some(plain_plan.clone()),
            &cut,
            &uncut,
            &local,
            48,
            Some(64),
        );
        let on = chosen.priced_on(&cut, &uncut);
        match chosen {
            BesideTheDrafter::Plain {
                segments,
                plain_ms,
                leaves_room: false,
                ..
            } => {
                let noted = cost(&segments, &on);
                assert_eq!(
                    noted, plain_ms,
                    "noted {noted} against the deciding {plain_ms}"
                );
                assert!(
                    cost(&segments, &uncut) < plain_ms,
                    "the gathered candidates price it at the drafter's yield, below the choice"
                );
            }
            BesideTheDrafter::Room {
                segments,
                room_ms: Some(room_ms),
                ..
            } => assert_eq!(cost(&segments, &on), room_ms),
            other => panic!("unexpected choice at {third_ms} ms: {other:?}"),
        }
    }
}

/// **A model that guesses only in a flow is credited the flow's yield only by
/// a plan whose every segment runs all on its card** (gotcha #1321,
/// 2026-12-17). The 27B on the real fleet: the plan leaving the drafter room —
/// here `[0,1)`, Australia `[1,64)` with 31 layers on its card and 32 on its
/// processor — was priced at the 1.31 tokens a round flows had yielded over an
/// all-card far end, won against the plain `[0,21)` + `[21,64)`, and ran 0.66
/// a round: 3.6 tok/s where the plain split runs 4.43. Fails with
/// `SWARMLLM_YIELD_BY_PLACEMENT=0` (the room wins).
#[test]
fn a_flow_yield_is_credited_only_to_a_plan_whose_every_segment_runs_on_its_card() {
    use super::BesideTheDrafter;
    let local = NodeId([1; 32]);
    let flowing = |mut c: NodeCandidate, only_in_a_flow: bool| {
        c.has_gpu = true;
        c.est_tokens_per_sec = 40.0;
        c.processor_tokens_per_sec = 20.0;
        c.guesses_only_in_a_flow = only_in_a_flow;
        c.split_tokens_per_round = Some(1.31);
        c.split_tokens_per_round_far_tail = Some(1.31);
        c.split_tokens_per_round_far_head = c.split_tokens_per_round;
        c.split_tokens_per_round_far_head_far_tail = c.split_tokens_per_round_far_tail;
        c
    };
    let room_plan = vec![segment(1, (0, 1)), segment(2, (1, 64))];
    let plain_plan = vec![segment(1, (0, 21)), segment(2, (21, 64))];
    // `far_card`: how many layers Australia's card takes (`None`: all).
    let fleet = |far_card: Option<u32>, only_in_a_flow: bool| {
        let mut here = flowing(simple_candidate(1, vec![(0, 21)]), only_in_a_flow);
        here.latency_ms = 0;
        here.max_hostable_layers = Some(21);
        let mut far = flowing(simple_candidate(2, vec![(1, 64)]), only_in_a_flow);
        far.latency_ms = 131;
        far.card_layers = far_card;
        vec![here, far]
    };
    let choose = |far_card: Option<u32>, only_in_a_flow: bool| {
        let uncut = fleet(far_card, only_in_a_flow);
        // Room for the drafter beside 10 layers here, as on 12-16.
        let cut = super::leaving_room_here(&uncut, 0, 10, super::GuestIs::ToLoad).expect("a cut");
        super::the_plan_beside_the_drafter(
            room_plan.clone(),
            Some(plain_plan.clone()),
            &cut,
            &uncut,
            &local,
            64,
            Some(64),
        )
    };

    // The fleet's shape: the far end runs 32 layers of the room's range on
    // its processor, so no flow over that plan earns the yield it was
    // credited, and the plain split runs.
    match choose(Some(31), true) {
        BesideTheDrafter::Plain {
            room_ms,
            plain_ms,
            leaves_room,
            ..
        } => {
            assert!(!leaves_room, "21 layers here fill a room of 10");
            assert!(plain_ms < room_ms, "{plain_ms} against {room_ms}");
        }
        other => panic!("the room plan won on a yield it cannot have: {other:?}"),
    }
    // The controls, both keeping the credit: a far end that runs every layer
    // on its card, which is the shape the yield was measured on …
    let all_card = choose(None, true);
    assert!(
        matches!(all_card, BesideTheDrafter::Room { .. }),
        "an all-card room plan keeps the flow's yield: {all_card:?}"
    );
    // … and a model whose drafter guesses on every path, whose yield is not
    // a flow's.
    let drafter = choose(Some(31), false);
    assert!(
        matches!(drafter, BesideTheDrafter::Room { .. }),
        "a drafter's yield is not held to the flow's line: {drafter:?}"
    );

    // The two halves, apart (each alone would turn the choice above). A
    // vertex — the search's unit — not all on its card is charged a round a
    // token; the far end's last 24 layers fit its card and keep the credit.
    let [here, far] = <[NodeCandidate; 2]>::try_from(fleet(Some(31), true)).expect("two");
    let passes = far.forward_passes();
    assert_eq!(far.rounds_entered((1, 64), 0, 64), passes);
    assert!(far.rounds_entered((40, 64), 0, 64) < passes);
    // And the plan as a whole: its segment here runs on this card, yet a flow
    // over the plan runs no faster than its far end lets it, so the plan is
    // priced — and reported — at a token a round.
    assert!(here.rounds_entered((0, 1), 0, 64) < here.forward_passes());
    assert_eq!(
        parallax::chain_tokens_per_round(&room_plan, &[here, far], &local, 64),
        None
    );
}

/// **A peer that must LOAD the model is offered what its own spawn would
/// load** (#483 (b) D1). A cold card peer stating the card budget a new load
/// is admitted against (`card_room_mb`) is bounded, at both margins, by
/// `ModelProcessPool::fresh_load_room` over the rooms it states — fewer
/// layers than its driver figure bought at weights alone, which is how Llama
/// 3.3 70B was planned 60 layers on a 12 GB card whose load would take 54 and
/// was refused before every cold request's prompt pass. The control: the
/// same card stating no room (a node older than the field) is priced as
/// before.
#[test]
fn a_cold_peer_is_offered_what_its_own_load_would_take() {
    let (state, local, b, c, model) = two_whole_model_card_peers();
    price_the_4gb_model_from_its_geometry(&state, &model);
    // Both: 2,000 MB free on the card, 1,000 MB of system memory beside it.
    // `b` states the room its load is admitted against — the reserve off.
    let (card_room, machine_room) = (1_500u64, 1_000u64);
    for (n, states) in [(&b, Some(card_room)), (&c, None)] {
        let mut peer = state.peer_registry.get_mut(n).unwrap();
        let cap = peer.capability.as_mut().unwrap();
        cap.gpu.as_mut().unwrap().vram_available_mb = 2_000;
        cap.card_room_mb = states;
        cap.machine_room_beside_card_mb = Some(machine_room);
        cap.processor_tokens_per_sec_7b = Some(5.0);
    }
    let scheduler =
        PipelineScheduler::with_local_processor_speed(state.clone(), LOCAL_PROCESSOR_TPS);
    let manifest = state.model_registry.get_manifest(&model).unwrap();
    let cands = scheduler.gather_candidates(
        &manifest,
        &local,
        uuid::Uuid::new_v4(),
        None.into(),
        super::Purpose::Preview,
        &|| true,
        crate::types::KeepAsked::Unasked,
    );
    let cand = |n: &NodeId| cands.iter().find(|x| &x.node_id == n).unwrap();
    let its_load = |margin: f64| {
        state
            .model_process_pool
            .fresh_load_room(
                &model,
                Some((card_room as f64 / margin) as u64),
                (machine_room as f64 / margin) as u64,
                crate::model::auto_manage::vram::KvCharge::Typical,
            )
            .expect("priced from the geometry")
    };
    let (stating, older) = (cand(&b), cand(&c));
    assert_eq!(
        stating.max_hostable_layers_at_face_value,
        Some(its_load(1.0).layers),
        "at its word: what its own load would take"
    );
    assert_eq!(
        stating.max_hostable_layers,
        Some(its_load(super::DELEGATE_VRAM_MARGIN).layers),
        "with our margin on its rooms"
    );
    assert_eq!(
        stating.card_layers,
        Some(its_load(super::DELEGATE_VRAM_MARGIN).on_card),
        "its card's share, as its split would place it"
    );
    let (now, before) = (
        stating.max_hostable_layers_at_face_value.unwrap(),
        older.max_hostable_layers_at_face_value.unwrap(),
    );
    assert!(
        now > 0 && now < before,
        "the load's own figure ({now}) is below the driver figure's ({before})"
    );
}

/// The rooms a cold peer's load is weighed against (#483 (b) D1): a card node
/// stating its card budget gives that and its machine room beside it, each
/// less our bookings and over the margin; a processor node its stated budget.
/// What the peer did not state — an older card node, a processor node with no
/// budget (the system's free reading, never promised) — is `None`, priced as
/// before.
#[test]
fn a_cold_peers_rooms_are_the_ones_its_admission_weighs() {
    let mut card = capability_with_gpu(Some(9_000));
    card.machine_room_beside_card_mb = Some(4_000);
    card.processor_tokens_per_sec_7b = Some(5.0);
    assert_eq!(
        super::cold_load_rooms(Some(&card), "m", 1.0, 0),
        None,
        "an older card node: the driver figure, as before"
    );
    card.card_room_mb = Some(7_000);
    assert_eq!(
        super::cold_load_rooms(Some(&card), "m", 1.0, 1_000),
        Some((Some(6_000), 4_000)),
        "the card less our bookings; the machine room beside it"
    );
    assert_eq!(
        super::cold_load_rooms(Some(&card), "m", 2.0, 0),
        Some((Some(3_500), 2_000)),
        "both over the margin"
    );

    let mut processor = capability_with_gpu(None);
    processor.ram_available_mb = 30_000;
    assert_eq!(
        super::cold_load_rooms(Some(&processor), "m", 1.0, 0),
        None,
        "no stated budget: the system's free reading is no promise"
    );
    processor.ram_model_budget_mb = Some(20_000);
    assert_eq!(
        super::cold_load_rooms(Some(&processor), "m", 1.0, 2_000),
        Some((None, 18_000))
    );
    assert_eq!(super::cold_load_rooms(None, "m", 1.0, 0), None);
}

/// The geometry [`two_whole_model_card_peers`]' 4 GB, 32-layer model is priced
/// from — what its admission curve (`segment_cost_curve`) and a fresh load's
/// room (`fresh_load_room`) read.
fn price_the_4gb_model_from_its_geometry(state: &SharedState, model: &ModelId) {
    state.model_process_pool.test_footprint_inputs.insert(
        model.clone(),
        crate::model::auto_manage::vram::VramFootprintInputs {
            quantized_weight_bytes: 4_000_000_000,
            host_resident_bytes: 0,
            head_bytes: 0,
            unquantized_bytes_per_element: None,
            vocab_size: 32_000,
            embedding_length: 4096,
            segment_layers: 32,
            kv: crate::inference::split::kv_budget::KvPrice::uniform(
                32,
                8,
                32,
                128,
                crate::inference::layers::KvAttention::Standard,
            ),
            rope_dim: 128,
            effective_context: 4096,
            planned_context: 4096,
            is_first: true,
            embedding_gatherable: true,
            splits_across_devices: true,
        },
    );
}

/// A peer's ceiling is held to the room it has had lately or states now,
/// whichever holds more — never below its word now, and untouched where it
/// publishes no such room (2026-12-16).
#[test]
fn a_ceiling_is_held_to_the_room_a_peer_has_had_lately() {
    use super::ceiling_held_to_room_lately as held;
    assert_eq!(
        held(Some(23), None, Some(0)),
        Some(0),
        "no room now or lately"
    );
    assert_eq!(held(Some(23), Some(0), Some(12)), Some(12), "room lately");
    assert_eq!(
        held(Some(23), Some(16), Some(0)),
        Some(16),
        "never below its word now"
    );
    assert_eq!(
        held(Some(23), Some(16), Some(40)),
        Some(23),
        "never past its ceiling"
    );
    assert_eq!(
        held(Some(23), None, None),
        Some(23),
        "no room published: as before"
    );
    assert_eq!(held(None, None, Some(0)), None, "no ceiling: as before");
}

/// The speed a reader is told to expect (#711): of a plan that gives the whole
/// model to one computer, and of no other.
#[test]
fn a_whole_hand_off_says_how_fast_it_should_be_written() {
    let (state, local, _b, _c, model) = two_whole_model_card_peers();
    let scheduler = PipelineScheduler::new(state.clone());
    assert_eq!(scheduler.expected_whole_pace(), None, "nothing planned yet");
    let plan = |model: &ModelId| {
        scheduler.assemble_pipeline_for(
            model,
            &local,
            uuid::Uuid::new_v4(),
            super::Purpose::Preview,
            None,
            crate::types::KeepAsked::Unasked,
        )
    };
    assert_eq!(plan(&model).unwrap().segments.len(), 1);
    let pace = scheduler
        .expected_whole_pace()
        .expect("one computer runs it");
    assert!(pace > 0.0 && pace.is_finite(), "{pace}");
}

/// A model whose header is not here is weighed by its parts list, never as
/// "unknown": the route preview gave a 244 GB model whole to a computer with
/// 5 GB for models, and the picker offered it as ready (#711). A peer that
/// states no ceiling still says nothing.
#[test]
fn a_model_without_its_header_is_weighed_by_its_parts_list() {
    let (state, local, _b, c, model) = two_whole_model_card_peers();
    assert_eq!(
        state.model_process_pool.segment_cost_curve(&model, false),
        None,
        "the control: no header here"
    );
    let manifest = state.model_registry.get_manifest(&model).unwrap();
    let at_ceiling = |ceiling_mb: Option<u64>| {
        state
            .peer_registry
            .get_mut(&c)
            .unwrap()
            .capability
            .as_mut()
            .unwrap()
            .model_memory_ceiling_mb = ceiling_mb;
        PipelineScheduler::with_local_processor_speed(state.clone(), LOCAL_PROCESSOR_TPS)
            .gather_candidates(
                &manifest,
                &local,
                uuid::Uuid::new_v4(),
                None.into(),
                super::Purpose::Preview,
                &|| true,
                crate::types::KeepAsked::Unasked,
            )
            .into_iter()
            .find(|x| x.node_id == c)
            .unwrap()
            .max_hostable_layers_at_ceiling
    };
    // Two parts of 16 layers, 2 GB each: 119 MB a layer.
    assert_eq!(at_ceiling(Some(1_000)), Some(8));
    assert_eq!(
        at_ceiling(Some(100_000)),
        Some(32),
        "never more than it has"
    );
    assert_eq!(at_ceiling(None), None);
}

/// The live swarm's shape, 2026-12-16: a processor peer holding every part,
/// stating a model budget of 0 MB (`ram_model_budget_mb`), 72 MB the most room
/// it kept through any half hour of six (`ram_room_stood_mb`), and a ceiling
/// with room for 20 layers. A stated 0 reads as "told us nothing"
/// (`usable_bytes_for_layers`), so every rung held it to its ceiling — 20
/// layers it refused. It is held to none now; a peer with room NOW keeps its
/// own figure; one publishing no such room keeps its ceiling.
#[test]
fn a_peer_with_no_room_lately_is_not_planned_at_its_ceiling() {
    let (state, local, _b, c, model) = two_whole_model_card_peers();
    price_the_4gb_model_from_its_geometry(&state, &model);
    let (fixed_mb, per_layer_mb) = state
        .model_process_pool
        .segment_cost_curve(&model, false)
        .expect("priced from the geometry");
    let room_for = |layers: u64| fixed_mb + layers * per_layer_mb;
    let set = |budget_mb: u64, stood_mb: Option<u64>| {
        let mut peer = state.peer_registry.get_mut(&c).unwrap();
        let cap = peer.capability.as_mut().unwrap();
        cap.gpu = None;
        cap.ram_available_mb = 191;
        cap.ram_model_budget_mb = Some(budget_mb);
        cap.ram_room_stood_mb = stood_mb;
        cap.model_memory_ceiling_mb = Some(room_for(20));
    };
    let scheduler =
        PipelineScheduler::with_local_processor_speed(state.clone(), LOCAL_PROCESSOR_TPS);
    let manifest = state.model_registry.get_manifest(&model).unwrap();
    let candidate = || {
        scheduler
            .gather_candidates(
                &manifest,
                &local,
                uuid::Uuid::new_v4(),
                None.into(),
                super::Purpose::Preview,
                &|| true,
                crate::types::KeepAsked::Unasked,
            )
            .into_iter()
            .find(|x| x.node_id == c)
            .unwrap()
    };

    set(0, Some(72));
    let pressed = candidate();
    assert_eq!(
        (
            pressed.max_hostable_layers,
            pressed.max_hostable_layers_at_face_value,
            pressed.max_hostable_layers_at_ceiling,
        ),
        (Some(0), Some(0), Some(0)),
        "no room now or for six hours: no layer on any rung"
    );

    set(0, Some(room_for(12)));
    assert_eq!(
        candidate().max_hostable_layers_at_ceiling,
        Some(12),
        "room for 12 layers lately: the last rungs may plan 12, not 20"
    );

    set(room_for(16), Some(72));
    let roomy_now = candidate();
    let now = roomy_now.max_hostable_layers_at_face_value.unwrap();
    assert!(now > 0, "its own figure gives it layers now");
    assert_eq!(
        roomy_now.max_hostable_layers_at_ceiling,
        Some(now),
        "room now counts whatever its room lately"
    );

    set(0, None);
    assert_eq!(
        candidate().max_hostable_layers_at_ceiling,
        Some(20),
        "a peer publishing no room lately: its ceiling, as before"
    );
}

/// Two card peers holding every part of a 32-layer model (4 GB, so 125 MB a
/// layer), neither holding a part here. `b` is FASTER than `c`.
fn two_whole_model_card_peers() -> (Arc<SharedState>, NodeId, NodeId, NodeId, ModelId) {
    let state = make_shared_state();
    let local = state.identity.node_id().clone();
    let b = NodeId([0xB2; 32]);
    let c = NodeId([0xC2; 32]);
    let model = "cold-or-warm-7b";
    let shards = vec![
        ShardInfo {
            index: 0,
            layer_range: (0, 16),
            size_bytes: 2_000_000_000,
            hash: [0u8; 32],
            tensors: vec![],
        },
        ShardInfo {
            index: 1,
            layer_range: (16, 32),
            size_bytes: 2_000_000_000,
            hash: [1u8; 32],
            tensors: vec![],
        },
    ];
    state
        .model_registry
        .register_manifest(make_manifest(model, 32, shards));
    for (n, tps) in [(&b, 40.0), (&c, 30.0)] {
        for i in 0..2 {
            state.model_registry.record_shard_holder(
                ShardId {
                    model_id: ModelId(model.into()),
                    index: i,
                },
                n.clone(),
            );
        }
        state
            .peer_registry
            .insert(n.clone(), gpu_holder_info(n, 50, tps));
        state.connected_node_ids.insert(n.clone());
    }
    (state, local, b, c, ModelId(model.into()))
}

/// A tester's report, 2026-10-07, end to end: the model's real geometry and the
/// estimator every node's admission runs on it (`segment_cost_curve` — weights
/// from the header, so this node prices a peer as the peer prices itself, holding
/// none of the model).
///
/// - At a ceiling worth 24 layers to each: the model is SPLIT between them,
///   neither given more than 24 — where v0.3.229 handed one of them all 32 (the
///   report's whole 9B) or 46 of 48 (its 30B).
/// - At a ceiling worth 11 to each, 22 between them: the planner refuses the
///   request itself as `SwarmShortOfMemory`, before any holder is asked.
/// - The control: holders that advertise no ceiling (older than v0.3.230) are
///   planned exactly as before.
#[test]
fn a_model_no_holder_could_ever_hold_is_refused_by_the_planner() {
    let (state, local, b, c, model) = two_whole_model_card_peers();
    let geometry = crate::model::auto_manage::vram::VramFootprintInputs {
        quantized_weight_bytes: 4_000_000_000,
        host_resident_bytes: 0,
        head_bytes: 0,
        unquantized_bytes_per_element: None,
        vocab_size: 32_000,
        embedding_length: 4096,
        segment_layers: 32,
        kv: crate::inference::split::kv_budget::KvPrice::uniform(
            32,
            8,
            32,
            128,
            crate::inference::layers::KvAttention::Standard,
        ),
        rope_dim: 128,
        effective_context: 4096,
        planned_context: 4096,
        is_first: true,
        embedding_gatherable: true,
        splits_across_devices: true,
    };
    state
        .model_process_pool
        .test_footprint_inputs
        .insert(model.clone(), geometry);
    // What each holder's admission charges, from the model's own geometry.
    let (fixed, per_layer) = state
        .model_process_pool
        .segment_cost_curve(&model, false)
        .unwrap();
    let worth = |layers: u64| fixed + per_layer * layers;
    let advertise = |ceiling: Option<u64>| {
        for n in [&b, &c] {
            state
                .peer_registry
                .get_mut(n)
                .unwrap()
                .capability
                .as_mut()
                .unwrap()
                .model_memory_ceiling_mb = ceiling;
        }
    };
    let scheduler =
        PipelineScheduler::with_local_processor_speed(state.clone(), LOCAL_PROCESSOR_TPS);
    let manifest = state.model_registry.get_manifest(&model).unwrap();
    let plan = || {
        scheduler.assemble_pipeline_for(
            &model,
            &local,
            uuid::Uuid::new_v4(),
            super::Purpose::Route,
            None,
            crate::types::KeepAsked::Unasked,
        )
    };

    advertise(Some(worth(24)));
    let cands = scheduler.gather_candidates(
        &manifest,
        &local,
        uuid::Uuid::new_v4(),
        None.into(),
        super::Purpose::Preview,
        &|| true,
        crate::types::KeepAsked::Unasked,
    );
    for n in [&b, &c] {
        let cand = cands.iter().find(|x| &x.node_id == n).unwrap();
        assert_eq!(
            cand.max_hostable_layers_at_ceiling,
            Some(24),
            "the peer's own admission arithmetic, from the model's header"
        );
        // Every figure another path reads — delegation, the whole-model
        // disqualifier, the standbys read `max_hostable_layers` directly — is
        // held to it where the candidate is built, not only the search's rungs.
        for (what, figure) in [
            ("max_hostable_layers", cand.max_hostable_layers),
            ("at face value", cand.max_hostable_layers_at_face_value),
        ] {
            assert!(
                figure.is_some_and(|layers| layers <= 24),
                "{what} past the ceiling: {figure:?}"
            );
        }
    }
    let split = plan().expect("24 + 24 holds 32 layers");
    assert_eq!(split.segments.last().unwrap().layer_range.1, 32);
    for n in [&b, &c] {
        let given: u32 = split
            .segments
            .iter()
            .filter(|s| &s.node_id == n)
            .map(|s| s.layer_range.1 - s.layer_range.0)
            .sum();
        assert!(
            given <= 24,
            "a holder was given {given} of the 24 it could ever hold: {split:?}"
        );
    }

    advertise(Some(worth(11)));
    let err = plan().expect_err("11 + 11 can never hold 32 layers");
    assert!(
        matches!(err, SwarmError::SwarmShortOfMemory { .. }),
        "refused before anyone is asked, as the shortage it is: {err:?}"
    );
    assert!(
        err.to_string()
            .contains("room for about 22 of its 32 layers"),
        "{err}"
    );

    // THE CONTROL: no ceiling advertised — the same holders are planned as before.
    advertise(None);
    let assignment = plan().expect("an older holder is still the route");
    assert_eq!(assignment.segments.last().unwrap().layer_range.1, 32);
}

/// A holder paused for a moment — cooling (#440) or draining for an update
/// (#444) — is no candidate, and the planner's "not enough memory" used to
/// leave it out: a 70B was told "trying again won't help" while the 16 GB
/// laptop holding it cooled (#483 (b), 2026-11-20). Where its layers would
/// close the gap the refusal is the holders' moment — `HoldersDeclined`, try
/// again shortly — naming it and why; a holder held back for a reason that
/// lasts (a metered connection) changes nothing.
#[test]
fn a_shortfall_a_cooling_holder_would_close_is_the_holders_moment() {
    let (state, local, b, c, model) = two_whole_model_card_peers();
    let geometry = crate::model::auto_manage::vram::VramFootprintInputs {
        quantized_weight_bytes: 4_000_000_000,
        host_resident_bytes: 0,
        head_bytes: 0,
        unquantized_bytes_per_element: None,
        vocab_size: 32_000,
        embedding_length: 4096,
        segment_layers: 32,
        kv: crate::inference::split::kv_budget::KvPrice::uniform(
            32,
            8,
            32,
            128,
            crate::inference::layers::KvAttention::Standard,
        ),
        rope_dim: 128,
        effective_context: 4096,
        planned_context: 4096,
        is_first: true,
        embedding_gatherable: true,
        splits_across_devices: true,
    };
    state
        .model_process_pool
        .test_footprint_inputs
        .insert(model.clone(), geometry);
    let (fixed, per_layer) = state
        .model_process_pool
        .segment_cost_curve(&model, false)
        .unwrap();
    // `b` can only ever hold 11 of the 32 layers; `c`, which holds them all,
    // takes no work this minute.
    let set = |n: &crate::types::NodeId, f: &dyn Fn(&mut crate::types::NodeCapability)| {
        f(state
            .peer_registry
            .get_mut(n)
            .unwrap()
            .capability
            .as_mut()
            .unwrap())
    };
    set(&b, &|cap| {
        cap.model_memory_ceiling_mb = Some(fixed + per_layer * 11)
    });
    let hold_c = |because: Option<&str>| {
        set(&c, &|cap| {
            cap.can_serve_inference = because.is_none();
            cap.inference_held_because = because.map(str::to_string);
        })
    };
    let scheduler =
        PipelineScheduler::with_local_processor_speed(state.clone(), LOCAL_PROCESSOR_TPS);
    let plan = || {
        scheduler.assemble_pipeline_for(
            &model,
            &local,
            uuid::Uuid::new_v4(),
            super::Purpose::Route,
            None,
            crate::types::KeepAsked::Unasked,
        )
    };
    let c_short = c.to_string();

    hold_c(Some(
        crate::daemon::host_heat::PeerWorkHold::Heat {
            stops_running: false,
        }
        .key(),
    ));
    let err = plan().expect_err("c is cooling and b holds 11 of 32");
    assert!(
        matches!(err, SwarmError::HoldersDeclined { .. }),
        "c's 32 layers would close the gap when it has cooled: {err:?}"
    );
    let text = err.to_string();
    assert!(
        text.contains(&c_short) && text.contains("is cooling down"),
        "{text}"
    );

    hold_c(Some(crate::daemon::host_heat::PeerWorkHold::Updating.key()));
    let err = plan().expect_err("c is installing an update");
    assert!(matches!(err, SwarmError::HoldersDeclined { .. }), "{err:?}");
    assert!(err.to_string().contains("is installing an update"), "{err}");

    // THE CONTROL: held back for a reason that lasts — the shortfall it is.
    hold_c(Some(crate::daemon::host_heat::PeerWorkHold::Metered.key()));
    let err = plan().expect_err("c is on a metered connection");
    assert!(
        matches!(err, SwarmError::SwarmShortOfMemory { .. }),
        "a metered holder is no moment: {err:?}"
    );
    assert!(!err.to_string().contains(&c_short), "{err}");
}

fn publish_resident(state: &SharedState, node: &NodeId, model: &ModelId, range: (u32, u32)) {
    let mut p = state.peer_registry.get_mut(node).unwrap();
    let cap = p.capability.as_mut().unwrap();
    cap.resident_layers = vec![swarmllm_types::ResidentModelLayers {
        model_id: model.0.clone(),
        layers: range.1 - range.0,
        ranges: vec![swarmllm_types::ResidentLayerRange {
            start: range.0,
            end: range.1,
            releasable_layers: 0,
            card_layers: None,
        }],
        decode_us_per_layer: None,
        card_layers: None,
        gives_way: None,
        card_free_at_load_mb: None,
        on_processor_because: None,
        expert_banks: None,
        end_guesser: None,
    }];
}

/// FUTURE_WORK #3 (f): a peer's own timing of the model, published beside the
/// layers it holds, reaches its candidate — and prices it only where it says
/// the peer is slower than its stated speed does.
#[test]
fn a_peers_published_timing_reaches_its_candidate_as_a_floor_on_its_price() {
    let (state, local, b, c, model) = two_whole_model_card_peers();
    publish_resident(&state, &b, &model, (0, 32));
    publish_resident(&state, &c, &model, (0, 32));
    let publish_timing = |node: &NodeId, us: Option<u32>| {
        let mut p = state.peer_registry.get_mut(node).unwrap();
        p.capability.as_mut().unwrap().resident_layers[0].decode_us_per_layer = us;
    };
    let scheduler =
        PipelineScheduler::with_local_processor_speed(state.clone(), LOCAL_PROCESSOR_TPS);
    let manifest = state.model_registry.get_manifest(&model).unwrap();
    let cand = |node: &NodeId| {
        scheduler
            .gather_candidates(
                &manifest,
                &local,
                uuid::Uuid::new_v4(),
                None.into(),
                super::Purpose::Preview,
                &|| true,
                crate::types::KeepAsked::Unasked,
            )
            .into_iter()
            .find(|x| &x.node_id == node)
            .unwrap()
    };
    let compute =
        |x: &NodeCandidate| parallax::vertex_cost(x, (0, 32), &local, 32, None).compute_ms;

    // Nothing published: the stated speed alone, as before.
    let unpublished = cand(&c);
    assert_eq!(unpublished.stated_ms_per_layer, None);
    let stated_speed = compute(&unpublished);

    // A published 100 ms a layer is far slower than any card states.
    publish_timing(&c, Some(100_000));
    let slow = cand(&c);
    assert_eq!(slow.stated_ms_per_layer, Some(100.0));
    assert_eq!(compute(&slow), 100.0 * 32.0 * slow.forward_passes());
    assert!(compute(&slow) > stated_speed);
    assert_eq!(
        cand(&b).stated_ms_per_layer,
        None,
        "only the peer that published"
    );

    // One claiming to be faster than its stated speed is priced at that speed.
    publish_timing(&c, Some(1));
    assert_eq!(compute(&cand(&c)), stated_speed);
    // 0, which no timing produces, is no figure; a garbled giant is held to
    // the bound rather than dropped, which would price the peer FASTER.
    publish_timing(&c, Some(0));
    assert_eq!(cand(&c).stated_ms_per_layer, None);
    publish_timing(&c, Some(u32::MAX));
    assert_eq!(
        cand(&c).stated_ms_per_layer,
        Some(super::STATED_DECODE_US_PER_LAYER_MAX as f32 / 1000.0)
    );

    // Measured here, the peer is priced by what this node timed, whatever it
    // says. (Twice: the first sample on a peer is a cold one, which no decode
    // figure keeps.)
    publish_timing(&c, Some(100_000));
    for _ in 0..2 {
        state.record_peer_segment_latency(
            &c,
            &model,
            crate::daemon::state::peer_speed::WorkKind::Delegated,
            64,
            32,
            0,
            None,
            true,
        );
    }
    let measured = cand(&c);
    assert_eq!(measured.stated_ms_per_layer, Some(100.0));
    assert!(
        compute(&measured) < compute(&slow),
        "this node's own measurement outranks the peer's figure"
    );
}

/// **A measured prompt is priced at the time it took, whatever its hidden
/// states weigh on the wire** (2026-11-12). The figure was per byte of the
/// forward's result and priced at a nominal 16,384 bytes a token; hidden
/// states cross as Q8_0 by default, so a width of 8,192 (Llama-3.3-70B: 48
/// tokens as 417,812 bytes, this node's own segment on 2026-11-09) priced the
/// very prompt it timed at 1.88× its time — every measured split segment's
/// prompt over-priced against an unmeasured peer's prior.
#[test]
fn a_measured_prompt_is_priced_at_the_time_it_took() {
    let (state, local, b, _c, model) = two_whole_model_card_peers();
    let tokens: u32 = 48;
    let q8_bytes = 20 + tokens as usize * 8_192 * 34 / 32;
    // Twice: the first sample on a peer is a cold one, which prices nothing.
    for _ in 0..2 {
        state.record_peer_segment_latency(
            &b,
            &model,
            crate::daemon::state::peer_speed::WorkKind::Prefill,
            2_400,
            32,
            q8_bytes,
            Some(crate::daemon::state::PromptRead {
                positions: tokens,
                bytes: q8_bytes,
            }),
            true,
        );
    }
    let scheduler =
        PipelineScheduler::with_local_processor_speed(state.clone(), LOCAL_PROCESSOR_TPS);
    let manifest = state.model_registry.get_manifest(&model).unwrap();
    let got = scheduler.gather_candidates(
        &manifest,
        &local,
        uuid::Uuid::new_v4(),
        None.into(),
        super::Purpose::Preview,
        &|| true,
        crate::types::KeepAsked::Unasked,
    );
    let cand = got.iter().find(|x| x.node_id == b).unwrap();
    let prompt = parallax::vertex_cost(cand, (0, 32), &local, 32, Some(tokens)).prefill_ms;
    // Its time, less at most what the visit may have cost of it (#699).
    assert!(
        (1_500.0..=2_401.0).contains(&prompt),
        "the prompt it timed in 2,400 ms is priced {prompt} ms"
    );
    // And a prompt ten times as long, ten times as much.
    let longer = parallax::vertex_cost(cand, (0, 32), &local, 32, Some(10 * tokens)).prefill_ms;
    assert!((longer - 10.0 * prompt).abs() < 1.0, "{longer}");
}

/// **A prompt crossing to a segment is charged the bytes that cross**
/// (2026-11-12): the model's own width in the wire's Q8_0, never a nominal
/// 4,096 in f32 — the goodput it divides by was measured in the bytes that
/// crossed. A Llama-3.3-70B's 8,192 is 8,704 bytes a token; priced at the
/// nominal 16,384, its prompt's transfer was 1.88x what it carries.
#[test]
fn a_prompt_crossing_to_a_segment_is_charged_the_bytes_that_cross() {
    let (state, local, b, _c, model) = two_whole_model_card_peers();
    state.gguf_meta.insert(
        model.clone(),
        crate::inference::split::GgufTensorMeta {
            tensors: Default::default(),
            tensor_data_offset: 0,
            model_name: None,
            head_count: 64,
            head_count_kv: 8,
            block_count: 32,
            embedding_length: 8192,
            head_dim: 128,
            rope_dim: 128,
            rope_freq_base: 500_000.0,
            rms_norm_eps: 1e-5,
            expert_count: 0,
            expert_used_count: 0,
            architecture: "llama".into(),
            context_length: 8192,
            pooling_type: 0,
            kv_layout: None,
            unbuilt_part: None,
            turned: false,
            shared_kv_layers: 0,
        },
    );
    let scheduler =
        PipelineScheduler::with_local_processor_speed(state.clone(), LOCAL_PROCESSOR_TPS);
    let manifest = state.model_registry.get_manifest(&model).unwrap();
    let got = scheduler.gather_candidates(
        &manifest,
        &local,
        uuid::Uuid::new_v4(),
        None.into(),
        super::Purpose::Preview,
        &|| true,
        crate::types::KeepAsked::Unasked,
    );
    let mut cand = got.iter().find(|x| x.node_id == b).unwrap().clone();
    assert!(
        (cand.activation_bytes_per_token - 8_704.0).abs() < 0.5,
        "an 8,192-wide model crosses as 8,704 bytes a token in Q8_0, read {}",
        cand.activation_bytes_per_token
    );
    // A segment after the first receives the prompt's hidden states.
    let bps: u64 = 10 * 1024 * 1024;
    cand.goodput_bytes_per_sec = Some(bps);
    let tokens: u32 = 4_000;
    let transfer = parallax::vertex_cost(&cand, (8, 24), &local, 32, Some(tokens)).transfer_ms;
    let crossing_ms = tokens as f32 * 8_704.0 / bps as f32 * 1000.0;
    assert!(
        (transfer - crossing_ms).abs() < crossing_ms * 0.01,
        "{tokens} tokens of 8,704 bytes over {bps} B/s take {crossing_ms} ms, priced {transfer}"
    );
    // With compression off this node writes f32 — four bytes a value cross —
    // and the switch is read live (v0.3.282 review).
    let mut uncompressed = (**state.cfg()).clone();
    uncompressed.inference.activation_compression = false;
    state.apply_live_config(uncompressed);
    assert_eq!(
        super::PromptRowWidth::of(&state, &model).bytes_per_token_to(&state, Some(&b)),
        8_192.0 * 4.0,
        "with compression off a token crosses as f32"
    );
}

/// **A prompt crossing to a peer that reads rotated rows is charged the 5 bits
/// it crosses in** (#647's follow-up, 2026-12-20): the sender narrows a prompt
/// pass's rows to such a peer (`pipeline_stream::prompt_rows_bits_to`, the one
/// answer both read), so its crossing is 22 bytes a 32 values — 5,632 bytes a
/// token of an 8,192-wide model, not Q8_0's 8,704. A peer that does not read
/// them is still charged Q8_0, and with compression off nothing narrows: f32.
#[test]
fn a_prompt_crossing_to_a_peer_that_reads_rotated_rows_is_charged_its_narrow_bytes() {
    let (state, local, b, c, model) = two_whole_model_card_peers();
    state.gguf_meta.insert(
        model.clone(),
        crate::inference::split::GgufTensorMeta {
            tensors: Default::default(),
            tensor_data_offset: 0,
            model_name: None,
            head_count: 64,
            head_count_kv: 8,
            block_count: 32,
            embedding_length: 8192,
            head_dim: 128,
            rope_dim: 128,
            rope_freq_base: 500_000.0,
            rms_norm_eps: 1e-5,
            expert_count: 0,
            expert_used_count: 0,
            architecture: "llama".into(),
            context_length: 8192,
            pooling_type: 0,
            kv_layout: None,
            unbuilt_part: None,
            turned: false,
            shared_kv_layers: 0,
        },
    );
    if let Some(mut p) = state.peer_registry.get_mut(&b) {
        if let Some(cap) = p.capability.as_mut() {
            cap.features |= swarmllm_types::node::features::ROTATED_ROWS;
        }
    }
    let scheduler =
        PipelineScheduler::with_local_processor_speed(state.clone(), LOCAL_PROCESSOR_TPS);
    let manifest = state.model_registry.get_manifest(&model).unwrap();
    let got = scheduler.gather_candidates(
        &manifest,
        &local,
        uuid::Uuid::new_v4(),
        None.into(),
        super::Purpose::Preview,
        &|| true,
        crate::types::KeepAsked::Unasked,
    );
    let bytes_to = |n: &NodeId| {
        got.iter()
            .find(|x| &x.node_id == n)
            .unwrap()
            .activation_bytes_per_token
    };
    assert_eq!(
        bytes_to(&b),
        5_632.0,
        "a reader of rotated rows is sent 22 bytes a 32 values"
    );
    assert_eq!(
        bytes_to(&c),
        8_704.0,
        "a peer that does not read them, Q8_0"
    );
    // Gemma 4's rows never cross rotated (#672), so they are charged Q8_0 to a
    // reader too: the price is of the bytes that cross.
    let priced_as = |architecture: &str| {
        state.gguf_meta.get_mut(&model).unwrap().architecture = architecture.into();
        super::PromptRowWidth::of(&state, &model).bytes_per_token_to(&state, Some(&b))
    };
    assert_eq!(priced_as("gemma4"), 8_704.0);
    assert_eq!(priced_as("llama"), 5_632.0);
    let mut uncompressed = (**state.cfg()).clone();
    uncompressed.inference.activation_compression = false;
    state.apply_live_config(uncompressed);
    assert_eq!(
        super::PromptRowWidth::of(&state, &model).bytes_per_token_to(&state, Some(&b)),
        8_192.0 * 4.0,
        "with compression off nothing is narrowed, to a reader either"
    );
}

fn whole_model_cold_load_ms(cands: &[NodeCandidate], node: &NodeId, local: &NodeId) -> f32 {
    let c = cands.iter().find(|c| &c.node_id == node).unwrap();
    parallax::vertex_cost(c, (0, 32), local, 32, None).cold_load_ms
}

/// FUTURE_WORK #129: a candidate that must first read the model in is charged
/// for it — at ITS OWN measured rate where it reports one, at the prior where
/// it does not — and a candidate holding the layers is charged nothing.
#[test]
fn a_cold_candidate_is_charged_its_own_load_and_a_warm_one_nothing() {
    let (state, local, b, c, model) = two_whole_model_card_peers();
    // b is cold and reports loading at 2 s/GiB; c is cold and reports nothing.
    state
        .peer_registry
        .get_mut(&b)
        .unwrap()
        .capability
        .as_mut()
        .unwrap()
        .model_load_ms_per_gib = Some(2_000);
    let scheduler =
        PipelineScheduler::with_local_processor_speed(state.clone(), LOCAL_PROCESSOR_TPS);
    let manifest = state.model_registry.get_manifest(&model).unwrap();
    let cands = || {
        scheduler.gather_candidates(
            &manifest,
            &local,
            uuid::Uuid::new_v4(),
            None.into(),
            super::Purpose::Preview,
            &|| true,
            crate::types::KeepAsked::Unasked,
        )
    };
    let gib_per_model = 4_000_000_000f32 / (1u64 << 30) as f32;
    let at = |rate: f32| rate * gib_per_model;
    let got = cands();
    let b_ms = whole_model_cold_load_ms(&got, &b, &local);
    let c_ms = whole_model_cold_load_ms(&got, &c, &local);
    assert!((b_ms - at(2_000.0)).abs() < 1.0, "its own rate: {b_ms}");
    assert!(
        (c_ms - at(super::UNMEASURED_LOAD_MS_PER_GIB as f32)).abs() < 1.0,
        "no rate reported: the prior, {c_ms}"
    );

    // Holding every layer (published): nothing to load.
    publish_resident(&state, &c, &model, (0, 32));
    assert_eq!(whole_model_cold_load_ms(&cands(), &c, &local), 0.0);
    // Holding the first half: that half is free, the other half is charged.
    // (The whole model would be charged in full — a worker asked for [0..32)
    // while holding [0..16) drops it and reads all 32, the loader's own rule,
    // `layers_it_would_add`.)
    publish_resident(&state, &c, &model, (0, 16));
    let got = cands();
    let cand = got.iter().find(|x| x.node_id == c).unwrap();
    let cost = |range| parallax::vertex_cost(cand, range, &local, 32, None).cold_load_ms;
    assert_eq!(cost((0, 16)), 0.0);
    let half = cost((16, 32));
    assert!(
        (half - at(super::UNMEASURED_LOAD_MS_PER_GIB as f32) / 2.0).abs() < 1.0,
        "{half}"
    );
    assert!((cost((0, 32)) - at(super::UNMEASURED_LOAD_MS_PER_GIB as f32)).abs() < 1.0);

    // Seen serving it recently but publishing nothing: priced as resident,
    // as the memory bound prices it (`PeerResidency::WarmAmountUnknown`).
    state.record_peer_segment_latency(
        &b,
        &model,
        crate::daemon::state::peer_speed::WorkKind::Delegated,
        2_000,
        32,
        0,
        None,
        true,
    );
    assert_eq!(whole_model_cold_load_ms(&cands(), &b, &local), 0.0);

    // ...until this node knows WHICH layers it ran there (#695): the far half
    // of a split it has just driven is resident, the rest is a load, and a run
    // wider than that half reads all of itself. Australia served `[21, 48)`
    // of a 14B and was offered the whole of it at no load 10 s later, before
    // it had said what it holds (2026-12-22).
    state.note_peer_ran(&b, &model, vec![(16, 32)]);
    let got = cands();
    let cand = got.iter().find(|x| x.node_id == b).unwrap();
    let cost = |range| parallax::vertex_cost(cand, range, &local, 32, None).cold_load_ms;
    assert_eq!(cost((16, 32)), 0.0);
    assert!((cost((0, 16)) - at(2_000.0) / 2.0).abs() < 1.0);
    assert!((cost((0, 32)) - at(2_000.0)).abs() < 1.0);
    // What it says itself replaces that...
    publish_resident(&state, &b, &model, (0, 32));
    assert_eq!(whole_model_cold_load_ms(&cands(), &b, &local), 0.0);
    // ...and a whole model it was handed is all of it.
    state.note_peer_ran(&c, &model, vec![(0, 32)]);
    assert_eq!(
        state.ranges_peer_ran(&c, &model, std::time::Duration::from_secs(60)),
        vec![(0, 32)]
    );
    assert!(state
        .ranges_peer_ran(&c, &model, std::time::Duration::ZERO)
        .is_empty());
}

/// This node is charged its own figure too, from its own timed loads — or
/// the prior until it has one. Leaving it out would price a cold peer against
/// a free local load, the direction #129 already erred in.
#[test]
fn this_node_is_charged_its_own_load_rate() {
    let state = make_shared_state();
    let local = state.identity.node_id().clone();
    let mut here = simple_candidate(0, vec![(0, 32)]);
    here.node_id = local.clone();
    let bytes_per_layer = 125_000_000u64;
    here.cold_load_ms_per_layer =
        super::cold_load_ms_per_layer(state.model_process_pool.load_ms_per_gib(), bytes_per_layer);
    let prior = parallax::vertex_cost(&here, (0, 32), &local, 32, None).cold_load_ms;
    state
        .model_process_pool
        .observe_load_for_test(1 << 30, 1_500);
    here.cold_load_ms_per_layer =
        super::cold_load_ms_per_layer(state.model_process_pool.load_ms_per_gib(), bytes_per_layer);
    let measured = parallax::vertex_cost(&here, (0, 32), &local, 32, None).cold_load_ms;
    assert!(
        measured < prior / 5.0,
        "1.5 s/GiB measured must replace the 10 s/GiB prior: {measured} vs {prior}"
    );
}

/// The decision #129 got wrong, in miniature: a faster peer that must first
/// load the model against a slower one that holds it. Unpriced, the cold one
/// wins on speed; priced, the warm one does.
#[test]
fn a_warm_peer_beats_a_faster_cold_one_once_the_load_is_priced() {
    let (state, local, b, c, model) = two_whole_model_card_peers();
    publish_resident(&state, &c, &model, (0, 32));
    let scheduler =
        PipelineScheduler::with_local_processor_speed(state.clone(), LOCAL_PROCESSOR_TPS);
    let assignment = scheduler
        .assemble_pipeline_for(
            &model,
            &local,
            uuid::Uuid::new_v4(),
            super::Purpose::Preview,
            Some(200),
            crate::types::KeepAsked::Unasked,
        )
        .unwrap();
    let chosen: Vec<_> = assignment
        .segments
        .iter()
        .map(|s| s.node_id.clone())
        .collect();
    assert_eq!(
        chosen,
        vec![c.clone()],
        "the warm peer, not the faster cold one ({b:?}): got {chosen:?}"
    );
}

/// FUTURE_WORK #252 (b): a peer that refused this request's prompt when asked
/// before the pass is held, on the re-plan, to the layers it said its
/// conversation memory fits — held or not, on every rung, the relaxed greedy
/// pass included — rather than barred. Other requests, and other peers, are
/// untouched; a second refusal only tightens; the request's end forgets it.
#[test]
fn a_peer_that_refused_the_prompt_up_front_is_held_to_the_layers_it_said_fit() {
    let (state, local, b, c, model) = two_whole_model_card_peers();
    publish_resident(&state, &b, &model, (0, 32));
    publish_resident(&state, &c, &model, (0, 32));
    let scheduler =
        PipelineScheduler::with_local_processor_speed(state.clone(), LOCAL_PROCESSOR_TPS);
    let manifest = state.model_registry.get_manifest(&model).unwrap();
    let rid = uuid::Uuid::new_v4();
    let gather = |request_id: uuid::Uuid| {
        scheduler.gather_candidates(
            &manifest,
            &local,
            request_id,
            None.into(),
            super::Purpose::Route,
            &|| true,
            crate::types::KeepAsked::Unasked,
        )
    };
    let of = |cands: &[NodeCandidate], node: &NodeId| {
        cands.iter().find(|x| &x.node_id == node).unwrap().clone()
    };
    let layers_on = |plan: &[PipelineSegment], node: &NodeId| -> u32 {
        plan.iter()
            .filter(|s| &s.node_id == node)
            .map(|s| s.layer_range.1 - s.layer_range.0)
            .sum()
    };

    // THE CONTROL: unrefused, one peer takes the whole model.
    let before = gather(rid);
    assert!(!of(&before, &b).prompt_memory_refused);
    let unrefused = scheduler
        .greedy_assign(32, &before, None, false, false, super::Purpose::Route)
        .expect("a plan");
    assert!(
        layers_on(&unrefused, &b) == 32 || layers_on(&unrefused, &c) == 32,
        "{unrefused:?}"
    );

    let caches = |from, layers| crate::daemon::state::PeerPromptFit {
        from,
        layers,
        counted: swarmllm_types::LayersCounted::Caches,
    };
    state.note_peer_prompt_refusal(rid, &b, caches(0, 12));
    state.note_peer_prompt_refusal(rid, &c, caches(0, 20));
    let after = gather(rid);
    for (node, fit) in [(&b, 12), (&c, 20)] {
        let x = of(&after, node);
        assert!(x.prompt_memory_refused && x.memory_refused_this_request);
        assert_eq!(x.max_hostable_layers_at_ceiling, Some(fit));
        assert!(x.max_hostable_layers.is_some_and(|l| l <= fit), "{x:?}");
        assert!(x
            .max_hostable_layers_at_face_value
            .is_some_and(|l| l <= fit));
    }
    // The relaxed pass too: the two peers' verdicts hold, so the plan splits.
    let replanned = scheduler
        .greedy_assign(32, &after, None, false, false, super::Purpose::Route)
        .expect("12 + 20 layers still cover 32");
    assert!(layers_on(&replanned, &b) <= 12, "{replanned:?}");
    assert!(layers_on(&replanned, &c) <= 20, "{replanned:?}");

    // Another request is untouched; a looser second verdict does not loosen.
    assert!(!of(&gather(uuid::Uuid::new_v4()), &b).prompt_memory_refused);
    state.note_peer_prompt_refusal(rid, &b, caches(0, 25));
    assert_eq!(
        state.peer_prompt_fits_for_request(rid, &b),
        vec![caches(0, 12)]
    );
    state.note_peer_prompt_refusal(rid, &b, caches(0, 5));
    assert_eq!(
        state.peer_prompt_fits_for_request(rid, &b),
        vec![caches(0, 5)]
    );
    // A count from another start, or of another kind, is kept beside it:
    // which is tighter depends on the weights where each was counted.
    let loading = crate::daemon::state::PeerPromptFit {
        counted: swarmllm_types::LayersCounted::Loading,
        ..caches(0, 9)
    };
    state.note_peer_prompt_refusal(rid, &b, caches(16, 9));
    state.note_peer_prompt_refusal(rid, &b, loading);
    assert_eq!(
        state.peer_prompt_fits_for_request(rid, &b),
        vec![caches(0, 5), caches(16, 9), loading]
    );
    assert_eq!(
        of(&gather(rid), &b).max_hostable_layers_at_ceiling,
        Some(5),
        "the tightest verdict holds"
    );

    state.release_request_state(&rid);
    assert!(state.peer_prompt_fits_for_request(rid, &b).is_empty());
}

/// #378: a peer handed the WHOLE model that answered it cannot serve it is
/// held, on the re-plan, to fewer layers than the model has — still a
/// candidate, never barred, never handed the whole model again. Barred, a 70B's
/// only holder past this node's layers was lost and the request failed with
/// "no reachable node holds layers 16-79" (2026-10-30). Red with
/// `SWARMLLM_WHOLE_REFUSAL=bar`.
#[test]
fn a_peer_that_refused_the_whole_model_is_held_short_of_it_not_barred() {
    let (state, local, b, _c, model) = two_whole_model_card_peers();
    publish_resident(&state, &b, &model, (0, 32));
    let scheduler =
        PipelineScheduler::with_local_processor_speed(state.clone(), LOCAL_PROCESSOR_TPS);
    let manifest = state.model_registry.get_manifest(&model).unwrap();
    let rid = uuid::Uuid::new_v4();
    let gather = || {
        scheduler.gather_candidates(
            &manifest,
            &local,
            rid,
            None.into(),
            super::Purpose::Route,
            &|| true,
            crate::types::KeepAsked::Unasked,
        )
    };
    let peer = |cands: &[NodeCandidate]| cands.iter().find(|x| x.node_id == b).cloned();
    let before = peer(&gather()).expect("the peer is a candidate");
    assert!(
        before
            .max_hostable_layers_at_ceiling
            .is_none_or(|l| l >= 32),
        "the control: unrefused, nothing holds it below the whole model: {before:?}"
    );

    let handed = PipelineSegment {
        node_id: b.clone(),
        shard_id: ShardId {
            model_id: model.clone(),
            index: 0,
        },
        layer_range: (0, 32),
        fresh_slice: false,
    };
    crate::inference::pipeline::remote_generate::after_the_whole_model_was_refused(
        &state, rid, &handed,
    );
    assert!(
        !state.holder_blacklisted_for_request(rid, &b),
        "a peer that cannot hold all of a model may still serve part of it"
    );
    let after = peer(&gather()).expect("still a candidate on the re-plan");
    assert!(after.memory_refused_this_request, "{after:?}");
    assert!(
        after.max_hostable_layers_at_ceiling.is_some_and(|l| l < 32),
        "held short of the whole model: {after:?}"
    );
    assert!(
        after.max_hostable_layers.is_some_and(|l| l < 32),
        "{after:?}"
    );

    state.release_request_state(&rid);
    assert!(state.peer_prompt_fits_for_request(rid, &b).is_empty());
}

/// A peer whose worker had no room to GROW is still a candidate for as many
/// layers as it has loaded, and one that has nothing loaded, or refuses a
/// second time, is not held but barred by the caller (2026-12-26, the 35B whose
/// first holder ran 13 layers and was sent 16).
#[test]
fn a_peer_with_no_room_to_grow_keeps_the_layers_it_has_loaded() {
    let (state, local, b, c, model) = two_whole_model_card_peers();
    publish_resident(&state, &b, &model, (0, 13));
    let scheduler =
        PipelineScheduler::with_local_processor_speed(state.clone(), LOCAL_PROCESSOR_TPS);
    let manifest = state.model_registry.get_manifest(&model).unwrap();
    let rid = uuid::Uuid::new_v4();
    let words = crate::inference::process_pool::growth_refusal_words(&model.0, (0, 16), 5263, 7078);
    let held = |node: &NodeId| {
        crate::inference::pipeline::remote_generate::a_refused_part_is_held_to_what_fits(
            &state,
            rid,
            node,
            &model,
            (0, 16),
            &words,
        )
    };
    assert!(!held(&c), "nothing loaded there that it said: no count");
    publish_resident(&state, &c, &model, (16, 32));
    assert!(
        !held(&c),
        "as many layers as it was asked for: the same part would be sent again"
    );
    assert!(held(&b));
    let after = scheduler
        .gather_candidates(
            &manifest,
            &local,
            rid,
            None.into(),
            super::Purpose::Route,
            &|| true,
            crate::types::KeepAsked::Unasked,
        )
        .into_iter()
        .find(|x| x.node_id == b)
        .expect("still a candidate on the re-plan");
    assert_eq!(after.max_hostable_layers_at_ceiling, Some(13), "{after:?}");
    assert!(!held(&b), "a second refusal is not planned around again");
}

/// **A peer's count of what fits is weighed in its own unit** (2026-10-26,
/// v0.3.255's 70B field check). The bounds count AVERAGE layers and weigh a
/// range as what it loads (#353); a refusal's count is of REAL layers. Here a
/// model whose layers 8-12 are light (95 MB), 12-30 middling (115 MB), its
/// ends heavy (135 MB), averaging 125 MB with its tables. The peer was asked
/// [8..30) and said 18 would LOAD from 8 — [8..26), 1,990 MB.
///
/// - Counted as loading: held to the charge of that run (15.x → 15), so
///   [12..30), 2,070 MB of 115 MB layers, is out (charge 16.6) — read bare,
///   18 admitted it, the shape the field check was refused twice with — and a
///   lighter run of 15 layers from 8 is still in.
/// - Counted as caches: held to 18 layers wherever they are — none charged
///   below its width, so 19 light layers (charge 16.8 by weight) are out.
/// - Not said (an older peer): both.
#[test]
fn a_peers_count_of_what_fits_is_weighed_in_its_own_unit() {
    let (state, local, b, c, model) = two_whole_model_card_peers();
    publish_resident(&state, &b, &model, (0, 32));
    publish_resident(&state, &c, &model, (0, 32));
    // 4,000 MB (in 10^6 bytes) as the manifest says: 3,800 of layers, the
    // token table 80, the output head 120.
    const M: u64 = 1_000_000;
    let layer_mb = |i: u32| match i {
        8..12 => 95,
        12..30 => 115,
        _ => 135,
    };
    let mut tensors = std::collections::HashMap::new();
    let mut offset = 0u64;
    let mut add = |name: String, mb: u64| {
        tensors.insert(
            name,
            crate::inference::split::TensorLocation {
                offset,
                size: mb * M,
            },
        );
        offset += mb * M;
    };
    for i in 0..32 {
        add(format!("blk.{i}.ffn_down.weight"), layer_mb(i));
    }
    add("token_embd.weight".into(), 80);
    add("output.weight".into(), 120);
    state.gguf_meta.insert(
        model.clone(),
        crate::inference::split::GgufTensorMeta {
            tensors,
            tensor_data_offset: 0,
            model_name: None,
            head_count: 32,
            head_count_kv: 8,
            block_count: 32,
            embedding_length: 4096,
            head_dim: 128,
            rope_dim: 128,
            rope_freq_base: 10_000.0,
            rms_norm_eps: 1e-5,
            expert_count: 0,
            expert_used_count: 0,
            architecture: "llama".into(),
            context_length: 8192,
            pooling_type: 0,
            kv_layout: None,
            unbuilt_part: None,
            turned: false,
            shared_kv_layers: 0,
        },
    );
    let scheduler =
        PipelineScheduler::with_local_processor_speed(state.clone(), LOCAL_PROCESSOR_TPS);
    let manifest = state.model_registry.get_manifest(&model).unwrap();
    let candidate_after = |counted| {
        let rid = uuid::Uuid::new_v4();
        state.note_peer_prompt_refusal(
            rid,
            &b,
            crate::daemon::state::PeerPromptFit {
                from: 8,
                layers: 18,
                counted,
            },
        );
        scheduler
            .gather_candidates(
                &manifest,
                &local,
                rid,
                None.into(),
                super::Purpose::Route,
                &|| true,
                crate::types::KeepAsked::Unasked,
            )
            .into_iter()
            .find(|x| x.node_id == b)
            .unwrap()
    };
    let within = |x: &NodeCandidate, range: (u32, u32)| {
        let cap = x.max_hostable_layers_at_ceiling.expect("held to its word");
        x.capacity_charge(range) <= f64::from(cap) && x.width_in_bound(range) <= cap
    };

    let loading = candidate_after(swarmllm_types::LayersCounted::Loading);
    assert!(
        loading.range_weights.is_some(),
        "fixture: the header is read"
    );
    assert!(loading.prompt_memory_refused && !loading.prompt_fit_counts_caches);
    assert_eq!(loading.max_hostable_layers_at_ceiling, Some(15));
    assert!(!within(&loading, (12, 30)), "18 heavier layers than loaded");
    assert!(
        within(&loading, (8, 23)),
        "a lighter run from where it counted"
    );
    // The null control: the bare count is the shape the field check was
    // refused with, admitted by its charge.
    assert!(
        loading.capacity_charge((12, 30)) <= 18.0,
        "fixture: read bare, 18 admits [12..30) — {}",
        loading.capacity_charge((12, 30))
    );

    let caches = candidate_after(swarmllm_types::LayersCounted::Caches);
    assert!(caches.prompt_memory_refused && caches.prompt_fit_counts_caches);
    assert_eq!(caches.max_hostable_layers_at_ceiling, Some(18));
    assert!(within(&caches, (12, 30)), "18 layers' caches, wherever");
    assert!(!within(&caches, (8, 27)), "never 19, however light");
    // The null control: weighed by weight alone, 19 light layers pass.
    let mut by_weight = caches.clone();
    by_weight.prompt_fit_counts_caches = false;
    assert!(
        within(&by_weight, (8, 27)),
        "fixture: 19 light layers are light"
    );

    let unsaid = candidate_after(swarmllm_types::LayersCounted::Unsaid);
    assert!(unsaid.prompt_fit_counts_caches);
    assert_eq!(unsaid.max_hostable_layers_at_ceiling, Some(15));
    assert!(!within(&unsaid, (12, 30)) && !within(&unsaid, (8, 27)));
}

/// FUTURE_WORK #3 (c): a peer this node handed a prompt's opening is credited
/// it on the next turn — it reads only what is new, through its own
/// `Generate` — so the slower of two warm whole-model holders wins a long
/// prompt it already holds. Only while it still holds the WHOLE model: with
/// part of it, the cache the hand-off left is gone.
#[test]
fn a_peer_handed_a_prompt_is_credited_its_opening_while_it_holds_the_model() {
    let (state, local, b, c, model) = two_whole_model_card_peers();
    publish_resident(&state, &b, &model, (0, 32));
    publish_resident(&state, &c, &model, (0, 32));
    let scheduler =
        PipelineScheduler::with_local_processor_speed(state.clone(), LOCAL_PROCESSOR_TPS);
    let prompt = |handed_off: Vec<(NodeId, u32)>| super::cached_prefix::PromptPlan {
        tokens: Some(4_000),
        handed_off,
        ..Default::default()
    };
    let route = |p| {
        scheduler
            .assemble_pipeline_for(
                &model,
                &local,
                uuid::Uuid::new_v4(),
                super::Purpose::Route,
                p,
                crate::types::KeepAsked::Unasked,
            )
            .unwrap()
            .segments
            .iter()
            .map(|s| (s.node_id.clone(), s.layer_range))
            .collect::<Vec<_>>()
    };

    // The control: nobody holds it, and the faster peer reads it all.
    assert_eq!(route(prompt(Vec::new())), vec![(b.clone(), (0, 32))]);
    // The slower peer was handed its opening: it reads 32 tokens, not 4,000.
    assert_eq!(
        route(prompt(vec![(c.clone(), 3_968)])),
        vec![(c.clone(), (0, 32))]
    );

    let manifest = state.model_registry.get_manifest(&model).unwrap();
    let credited = |node: &NodeId| {
        scheduler
            .gather_candidates(
                &manifest,
                &local,
                uuid::Uuid::new_v4(),
                prompt(vec![(c.clone(), 3_968)]),
                super::Purpose::Preview,
                &|| true,
                crate::types::KeepAsked::Unasked,
            )
            .into_iter()
            .find(|x| &x.node_id == node)
            .unwrap()
            .cached_prefix_tokens
    };
    assert_eq!(credited(&c), 3_968);
    assert_eq!(credited(&b), 0, "only the peer it was handed to");
    // Holding part of the model, the worker that read it is gone.
    publish_resident(&state, &c, &model, (0, 16));
    assert_eq!(credited(&c), 0);
}

/// A prompt whose length was COUNTED goes to a holder that serves it, even a
/// slower one: a holder that has said it serves less is left out (#590).
/// Short enough for both, or only estimated, the faster takes it as before —
/// and with only the short holder in reach the door refuses it, naming it.
#[test]
fn a_counted_prompt_is_planned_onto_a_holder_that_serves_its_length() {
    let state = make_shared_state();
    let local_id = state.identity.node_id().clone();
    let model = ModelId("test-model".into());
    let shard = ShardId {
        model_id: model.clone(),
        index: 0,
    };
    state.model_registry.register_manifest(make_manifest(
        "test-model",
        32,
        vec![ShardInfo {
            index: 0,
            layer_range: (0, 32),
            size_bytes: 2_000_000_000,
            hash: [0u8; 32],
            tensors: vec![],
        }],
    ));
    // A fast holder that serves 8192, a slow one that serves 32768.
    for (id, latency_ms, served) in [(2u8, 50u32, 8192u32), (3, 400, 32_768)] {
        let node = NodeId([id; 32]);
        let mut capability = slow_peer_capability(&node);
        capability.context_ceiling_tokens = Some(served);
        state
            .model_registry
            .record_shard_holder(shard.clone(), node.clone());
        state.peer_registry.insert(
            node.clone(),
            PeerInfo {
                node_id: node.clone(),
                addresses: vec![],
                capability: Some(capability),
                last_seen: chrono::Utc::now(),
                latency_ms: Some(latency_ms),
                trust_score: 0.8,
                peer_id_bytes: None,
                ack_srtt_ms: None,
                active_request_count: 0,
                first_seen: 0,
                verified_transaction_count: 0,
                is_lan_peer: false,
                goodput_bytes_per_sec: None,
                goodput_samples: 0,
            },
        );
        state.connected_node_ids.insert(node);
    }
    let scheduler = PipelineScheduler::new(state.clone());
    let chosen = |tokens: u32, counted: bool| {
        let assignment = scheduler
            .assemble_pipeline_for(
                &model,
                &local_id,
                uuid::Uuid::new_v4(),
                super::Purpose::Route,
                super::cached_prefix::PromptPlan {
                    tokens: Some(tokens),
                    counted,
                    ..Default::default()
                },
                crate::types::KeepAsked::Unasked,
            )
            .unwrap();
        assert_eq!(assignment.segments.len(), 1);
        assignment.segments[0].node_id.clone()
    };
    assert_eq!(
        chosen(4_000, true),
        NodeId([2; 32]),
        "both serve it: the faster"
    );
    assert_eq!(
        chosen(20_000, true),
        NodeId([3; 32]),
        "the faster said 8192"
    );
    assert_eq!(
        chosen(20_000, false),
        NodeId([2; 32]),
        "an estimate is never weighed against a holder's limit"
    );
    // Only the short holder in reach: a counted 20,000 is refused at the door.
    state.connected_node_ids.remove(&NodeId([3; 32]));
    let parts =
        super::served_context::parts_in_reach(&state, &model, crate::types::KeepAsked::Unasked)
            .unwrap();
    assert_eq!(
        super::served_context::no_route_serves(&parts, 20_000),
        Some((8192, (0, 32)))
    );
    assert_eq!(super::served_context::no_route_serves(&parts, 8_000), None);
    // And the plan still has its holder: one that would refuse is never
    // dropped where it is the only way to the part.
    assert_eq!(chosen(20_000, true), NodeId([2; 32]));
}

/// **A holder that REFUSED a length is taken at its refusal, not its
/// advertisement** (FUTURE_WORK #598, field report 2026-12-13): Australia's card
/// advertised 65,536 and its worker loaded the 30B with 8,192 positions; the door,
/// the plan and `/v1/models` all read the advertisement, so every 40,191-token turn
/// was handed to it, loaded for 20 s and refused. Once it has refused, every
/// reader of `peer_served_context` sees the length it refused past.
#[test]
fn a_holder_that_refused_a_length_is_planned_by_its_refusal_not_its_advertisement() {
    let state = make_shared_state();
    let local_id = state.identity.node_id().clone();
    let model = ModelId("test-model".into());
    let shard = ShardId {
        model_id: model.clone(),
        index: 0,
    };
    state.model_registry.register_manifest(make_manifest(
        "test-model",
        32,
        vec![ShardInfo {
            index: 0,
            layer_range: (0, 32),
            size_bytes: 2_000_000_000,
            hash: [0u8; 32],
            tensors: vec![],
        }],
    ));
    // Both advertise 65,536; the fast one's worker serves 8,192.
    for (id, latency_ms) in [(2u8, 50u32), (3, 400)] {
        let node = NodeId([id; 32]);
        let mut capability = slow_peer_capability(&node);
        capability.context_ceiling_tokens = Some(65_536);
        state
            .model_registry
            .record_shard_holder(shard.clone(), node.clone());
        state.peer_registry.insert(
            node.clone(),
            PeerInfo {
                node_id: node.clone(),
                addresses: vec![],
                capability: Some(capability),
                last_seen: chrono::Utc::now(),
                latency_ms: Some(latency_ms),
                trust_score: 0.8,
                peer_id_bytes: None,
                ack_srtt_ms: None,
                active_request_count: 0,
                first_seen: 0,
                verified_transaction_count: 0,
                is_lan_peer: false,
                goodput_bytes_per_sec: None,
                goodput_samples: 0,
            },
        );
        state.connected_node_ids.insert(node);
    }
    let fast = NodeId([2; 32]);
    let scheduler = PipelineScheduler::new(state.clone());
    let chosen = |tokens: u32| {
        let assignment = scheduler
            .assemble_pipeline_for(
                &model,
                &local_id,
                uuid::Uuid::new_v4(),
                super::Purpose::Route,
                super::cached_prefix::PromptPlan {
                    tokens: Some(tokens),
                    counted: true,
                    ..Default::default()
                },
                crate::types::KeepAsked::Unasked,
            )
            .unwrap();
        assignment.segments[0].node_id.clone()
    };
    assert_eq!(chosen(40_191), fast, "taken at its word before it refused");
    assert_eq!(state.peer_served_context(&fast, &model), Some(65_536));

    state.note_peer_refused_past(&fast, &model, 8192);
    assert_eq!(state.peer_served_context(&fast, &model), Some(8192));
    assert_eq!(
        chosen(40_191),
        NodeId([3; 32]),
        "the one that refused is left out"
    );
    assert_eq!(
        chosen(4_000),
        fast,
        "a prompt it serves still goes to the faster"
    );
    // Per model: the same computer's advertisement still stands for another.
    assert_eq!(
        state.peer_served_context(&fast, &ModelId("other".into())),
        Some(65_536)
    );
    // With only the one that refused in reach, the door refuses at its figure.
    state.connected_node_ids.remove(&NodeId([3; 32]));
    let parts =
        super::served_context::parts_in_reach(&state, &model, crate::types::KeepAsked::Unasked)
            .unwrap();
    assert_eq!(
        super::served_context::no_route_serves(&parts, 40_191),
        Some((8192, (0, 32)))
    );
}

/// A split's yields are a flow's only where the model guesses only in a flow
/// AND this node leaves a drafter room for its splits: a node with no drafter
/// for a recurrent model records what the n-gram loop wrote, which no far end
/// queues, so its plans with a processor share keep that yield (pre-release
/// review 2026-12-17).
#[test]
fn a_split_yield_is_a_flows_only_where_a_drafter_has_room() {
    use crate::inference::pipeline::DrafterUse;
    assert!(super::yields_are_a_flows(
        Some(DrafterUse::ForARecurrentTarget),
        true
    ));
    assert!(
        !super::yields_are_a_flows(Some(DrafterUse::ForARecurrentTarget), false),
        "no drafter here: the loop's yield"
    );
    assert!(!super::yields_are_a_flows(Some(DrafterUse::Anywhere), true));
    assert!(!super::yields_are_a_flows(None, true));
}

/// A route preview — the dashboard's, or the warm-up while the owner types —
/// plans without moving the arm-without-the-drafter's exploration schedule:
/// three previews then a real request, and the third REAL request is the one
/// explored (pre-release review 2026-12-17: counted, the previews spent it).
/// Fails with the purpose check taken out of `without_the_drafter_prior`.
#[test]
fn a_route_preview_moves_no_exploration_of_the_arm_without_the_drafter() {
    use super::Purpose::{Preview, Route};
    let rounds = crate::daemon::state::split_rounds::SplitRounds::default();
    let plan = |purpose| {
        super::without_the_drafter_prior(
            purpose,
            true,
            Some(crate::inference::pipeline::DrafterUse::ForARecurrentTarget),
            || rounds.without_the_drafter_prior_for_request("m", uuid::Uuid::new_v4()),
        )
    };
    for _ in 0..3 {
        assert_eq!(
            plan(Preview),
            YieldPrior::None,
            "a preview is priced measured only"
        );
    }
    assert_eq!(plan(Route), YieldPrior::None, "the first real request");
    assert_eq!(plan(Route), YieldPrior::None, "the second");
    assert_eq!(
        plan(Route),
        YieldPrior::Explore,
        "the third real request explores, however many previews came first"
    );
    assert_eq!(
        super::without_the_drafter_prior(
            Route,
            false,
            Some(crate::inference::pipeline::DrafterUse::ForARecurrentTarget),
            || panic!("not asked")
        ),
        YieldPrior::None,
        "a model that leaves no drafter room is not asked"
    );
}

/// Beside a drafter already LIVE on this node's card, a room of zero is a
/// cut — "keep the layers held" — and the plain plan that grows past it is
/// priced at the yield measured without the drafter, so the room's plan keeps
/// the drafter's card. 2026-12-19 on the real link (`real_link_ab354f`, Qwen2.5
/// 14B beside its 1.5B drafter): no cut was made while the drafter was live,
/// this node's bound counted the idle drafter's card as room (25 layers), and
/// an explored request grew `[0,8)` to `[0,26)` at the DRAFTER's yield — the
/// drafter's card went with it and no later reply flowed. Beside a drafter
/// still to load, zero still means "it does not fit" and nothing is cut.
/// Fails with the `GuestIs::Live` arm taken out of `leaving_room_here` (no
/// cut, so no room choice at all).
#[test]
fn a_live_drafter_keeps_its_room_and_a_plain_plan_past_it_is_priced_without_it() {
    use super::{BesideTheDrafter, GuestIs, YieldsWithoutTheDrafter};
    let local = NodeId([1; 32]);
    let guessing = |mut c: NodeCandidate| {
        c.has_gpu = true;
        c.est_tokens_per_sec = 56.0;
        c.processor_tokens_per_sec = 20.0;
        c.split_tokens_per_round = Some(2.19);
        c.split_tokens_per_round_far_tail = Some(3.9);
        c.split_tokens_per_round_far_head = c.split_tokens_per_round;
        c.split_tokens_per_round_far_head_far_tail = c.split_tokens_per_round_far_tail;
        c.yields_without_the_drafter = YieldsWithoutTheDrafter::default();
        c
    };
    let mut here = guessing(simple_candidate(1, vec![(0, 26)]));
    here.latency_ms = 0;
    here.held_ranges = vec![crate::inference::process_pool::HeldRange {
        range: (0, 8),
        releasable_layers: 8,
        serves_slices: false,
        card_layers: None,
    }];
    // The bound as gathered: the idle drafter's card counted as room.
    here.max_hostable_layers = Some(25);
    here.fresh_run_layers = Some(48);
    let mut far = guessing(simple_candidate(4, vec![(8, 48)]));
    far.est_tokens_per_sec = 45.0;
    far.latency_ms = 300;
    let uncut = vec![here, far];

    assert!(
        super::leaving_room_here(&uncut, 0, 0, GuestIs::ToLoad).is_none(),
        "beside a drafter still to load, no room means it does not fit: no cut"
    );
    let cut = super::leaving_room_here(&uncut, 0, 0, GuestIs::Live).expect("a cut");
    assert_eq!(cut[0].max_hostable_layers, Some(0), "keep what is held");
    assert_eq!(
        cut[0].fresh_run_layers, None,
        "a fresh run would fill the card"
    );

    let room_plan = vec![segment(1, (0, 8)), segment(4, (8, 48))];
    let plain_plan = vec![segment(1, (0, 26)), segment(4, (26, 48))];
    match super::the_plan_beside_the_drafter(
        room_plan,
        Some(plain_plan),
        &cut,
        &uncut,
        &local,
        48,
        Some(64),
    ) {
        BesideTheDrafter::Room {
            plain_leaves_room, ..
        } => assert_eq!(
            plain_leaves_room,
            Some(false),
            "the plain plan's 18 new layers take the live drafter's room"
        ),
        other => panic!("the plain plan took the live drafter's card: {other:?}"),
    }
}

/// The plain plan is tried only for a drafter that guesses ONLY in a flow:
/// a drafter that also checks streams still guesses in a plain plan, from the
/// processor where the trial's growth left it, and the room plan was never
/// priced again (2026-12-19, Qwen2.5 14B on the real link: two flowing replies,
/// then every later one streamed at a third to half the speed). A real request
/// of such a model is priced measured only, its third included; one whose
/// drafter guesses only in a flow is explored there. Fails with the `using`
/// check taken out of `without_the_drafter_prior` (the third request of the
/// stream-checking drafter's model explores).
#[test]
fn the_plain_plan_is_tried_only_for_a_drafter_that_guesses_only_in_a_flow() {
    use crate::inference::pipeline::DrafterUse;
    let rounds = crate::daemon::state::split_rounds::SplitRounds::default();
    let plan = |model: &str, using| {
        super::without_the_drafter_prior(super::Purpose::Route, true, using, || {
            rounds.without_the_drafter_prior_for_request(model, uuid::Uuid::new_v4())
        })
    };
    for nth in 1..=12 {
        assert_eq!(
            plan("streams", Some(DrafterUse::Anywhere)),
            YieldPrior::None,
            "request {nth} of a model whose drafter also checks streams is priced measured only"
        );
    }
    assert_eq!(
        plan("flows", Some(DrafterUse::ForARecurrentTarget)),
        YieldPrior::None
    );
    assert_eq!(
        plan("flows", Some(DrafterUse::ForARecurrentTarget)),
        YieldPrior::None
    );
    assert_eq!(
        plan("flows", Some(DrafterUse::ForARecurrentTarget)),
        YieldPrior::Explore,
        "a flow-only drafter's model is tried on its third request"
    );
    assert_eq!(
        plan("none", None),
        YieldPrior::None,
        "no drafter guesses: nothing to try"
    );
    assert!(
        super::plain_plan_is_tried(Some(DrafterUse::Anywhere), true),
        "the A/B switch"
    );
    assert!(!super::plain_plan_is_tried(
        Some(DrafterUse::Anywhere),
        false
    ));
    assert!(!super::plain_plan_is_tried(None, true));
}

/// Exploring the arm without the drafter waives the cold load as exploring a
/// split's yield does: the one request that would measure the plain plan is
/// priced as it runs once loaded (pre-release review 2026-12-17).
#[test]
fn exploring_the_arm_without_the_drafter_waives_the_load() {
    use crate::daemon::state::split_rounds::YieldPriors;
    let none = YieldPriors::default();
    assert!(!super::exploring_waives_the_load(none, YieldPrior::None));
    assert!(super::exploring_waives_the_load(none, YieldPrior::Explore));
    let explored = YieldPriors {
        here: YieldPrior::Explore,
        ..YieldPriors::default()
    };
    assert!(super::exploring_waives_the_load(explored, YieldPrior::None));
    // Planned again, the request is an ordinary one (#692).
    let ordinary = explored.unexplored();
    assert_eq!(ordinary.here, YieldPrior::Drafter);
    assert_eq!(ordinary.far, explored.far, "a tail not explored is kept");
    assert!(!super::exploring_waives_the_load(
        ordinary,
        YieldPrior::None
    ));
}

/// A plan that keeps the request here records no prediction of its own, so what
/// an earlier plan of the same request predicted is dropped: the completion
/// line printed the hand-off the request did not take (#692's review).
#[test]
fn a_plan_that_stays_here_shows_no_earlier_plans_prediction() {
    // Peers far away and slow: the whole run here, on the processor, wins.
    let (state, local, ..) = processor_holder_beside_two_gpu_halves_with(900, 1.0, |c| {
        c.inference.encrypted_pipeline_auto = false;
    });
    let scheduler = PipelineScheduler::with_local_processor_speed(state.clone(), 50.0);
    let request_id = uuid::Uuid::new_v4();
    let trace = std::sync::Arc::new(crate::inference::trace::RequestTrace::new(
        request_id,
        "split-14b",
        "chat",
    ));
    state.active_traces.insert(request_id, trace.clone());
    trace.note_predicted_cost(6_064, 136, None, Default::default());
    let plan = scheduler
        .assemble_pipeline_for(
            &ModelId("split-14b".into()),
            &local,
            request_id,
            super::Purpose::Route,
            None,
            crate::types::KeepAsked::Unasked,
        )
        .unwrap();
    assert!(
        plan.segments.iter().all(|s| s.node_id == local),
        "control: the request stays here, got {:?}",
        plan.segments
    );
    assert_ne!(trace.snapshot().predicted_ms, Some(6_064));
}

/// FUTURE_WORK #692: a request that explores a split has its loads waived so an
/// untried split may win. Where the waived loads choose one computer for the
/// WHOLE model instead, nothing was explored: it is planned again as an
/// ordinary request, and the split already loaded keeps it. A computer
/// that already holds the whole model loaded has no load to charge and is still
/// handed it.
#[test]
fn an_exploration_that_chose_no_split_does_not_get_its_load_free() {
    use crate::daemon::state::split_rounds::YieldPriors;
    let (state, local, b, c) = processor_holder_beside_two_gpu_halves_with(20, 40.0, |c| {
        c.inference.encrypted_pipeline_auto = false;
    });
    let whole = NodeId([0xD1; 32]);
    let model = ModelId("split-14b".into());
    for i in 0..2 {
        state.model_registry.record_shard_holder(
            ShardId {
                model_id: model.clone(),
                index: i,
            },
            whole.clone(),
        );
    }
    state
        .peer_registry
        .insert(whole.clone(), gpu_holder_info(&whole, 20, 60.0));
    state.connected_node_ids.insert(whole.clone());
    // The two halves are loaded where they are; the whole model nowhere, and
    // reading it takes 9.3 s: a load the exploration waives (#767).
    state
        .peer_registry
        .get_mut(&whole)
        .unwrap()
        .capability
        .as_mut()
        .unwrap()
        .model_load_ms_per_gib = Some(2_500);
    publish_resident(&state, &b, &model, (0, 16));
    publish_resident(&state, &c, &model, (16, 32));
    let scheduler = PipelineScheduler::with_delegation_footprint(state.clone(), 1.0, 8_000);
    // The tail that would stay here is the one tried; the far one is priced
    // from the drafter's prior, as on a fresh node.
    let planned = |here: YieldPrior| {
        let plan = cached_prefix::PromptPlan::from(Some(40))
            .with_reply_of_at_most(2_048)
            .with_guessing_ahead(
                true,
                YieldPriors {
                    here,
                    ..YieldPriors::both(YieldPrior::Drafter)
                },
                ReplyKind::Unsure,
            );
        scheduler
            .assemble_pipeline_for(
                &model,
                &local,
                uuid::Uuid::new_v4(),
                super::Purpose::Route,
                plan,
                crate::types::KeepAsked::Unasked,
            )
            .unwrap()
            .segments
            .iter()
            .map(|s| (s.node_id.clone(), s.layer_range))
            .collect::<Vec<_>>()
    };
    let split = vec![(b.clone(), (0, 16)), (c.clone(), (16, 32))];
    assert_eq!(
        planned(YieldPrior::Drafter),
        split,
        "control: an ordinary request runs the split that is loaded"
    );
    assert_eq!(
        planned(YieldPrior::Explore),
        split,
        "the whole model was handed to a computer that must first load all of it, \
         because the request's exploration waived that load"
    );
    publish_resident(&state, &whole, &model, (0, 32));
    assert_eq!(
        planned(YieldPrior::Explore),
        vec![(whole, (0, 32))],
        "a computer holding the whole model loaded has nothing to charge"
    );
}

/// FUTURE_WORK #574: a peer is offered a fresh slice only by its own word on
/// every count — it reads the ask, its worker is idle, and it holds a copy
/// serving slices wider than its card.
#[test]
fn no_fresh_slice_without_gives_way_or_the_bit() {
    let copy = |range: (u32, u32), serves_slices: bool| crate::inference::process_pool::HeldRange {
        range,
        releasable_layers: range.1 - range.0,
        serves_slices,
        card_layers: None,
    };
    let wide = [copy((16, 64), true)];
    assert!(super::offers_a_fresh_slice(
        true,
        true,
        false,
        Some(31),
        &wide
    ));
    assert!(
        !super::offers_a_fresh_slice(false, true, false, Some(31), &wide),
        "no bit"
    );
    assert!(
        !super::offers_a_fresh_slice(true, false, false, Some(31), &wide),
        "not idle"
    );
    assert!(
        !super::offers_a_fresh_slice(true, true, false, None, &wide),
        "no card"
    );
    assert!(
        !super::offers_a_fresh_slice(true, true, false, Some(0), &wide),
        "no room on it"
    );
    assert!(
        !super::offers_a_fresh_slice(true, true, false, Some(48), &wide),
        "its card holds the copy whole"
    );
    assert!(
        !super::offers_a_fresh_slice(true, true, false, Some(31), &[copy((16, 64), false)]),
        "a copy serving no slices"
    );
    assert!(
        !super::offers_a_fresh_slice(true, true, true, Some(31), &wide),
        "it served the view when asked lately"
    );
}

/// A newcomer in private mode, asking for a model only a stranger holds, is
/// told private mode's refusal — the one no wait lifts — not the newcomer's,
/// which the router holds up to two minutes for this computer's own parts
/// before the switch refuses it anyway (pre-release review, 2026-12-21).
#[test]
fn a_newcomer_in_private_mode_hears_the_refusal_no_wait_lifts() {
    let state = make_shared_state();
    let local_id = state.identity.node_id().clone();
    let model = ModelId("held-by-a-stranger".into());
    let shard = |index: u32, layer_range: (u32, u32)| ShardInfo {
        index,
        layer_range,
        size_bytes: 1_000_000,
        hash: [0u8; 32],
        tensors: vec![],
    };
    state.model_registry.register_manifest(make_manifest(
        "held-by-a-stranger",
        2,
        vec![shard(0, (0, 1)), shard(1, (1, 2))],
    ));
    for index in 0..2 {
        state.model_registry.record_shard_holder(
            ShardId {
                model_id: model.clone(),
                index,
            },
            NodeId([9u8; 32]),
        );
    }
    state.models.own_shard_announce.store(None);
    let plan = || PipelineScheduler::new(state.clone()).assemble_pipeline(&model, &local_id);

    let err = plan().expect_err("a newcomer is refused");
    assert!(
        matches!(err, SwarmError::TooFewPartsToUseTheSwarm { .. }),
        "the control, private mode off: the newcomer's refusal, which a wait lifts; got {err:?}"
    );
    state
        .credits
        .private_mode
        .store(true, std::sync::atomic::Ordering::Relaxed);
    let err = plan().expect_err("a newcomer is refused");
    assert!(
        matches!(err, SwarmError::PrivateModeUnavailable { .. }),
        "private mode, no allowed computer holds it: refused as {err:?}"
    );
}

/// A prompt copies what a loaded copy keeps beside its card (#820): the
/// experts of its banked layers, or the layers its card does not run — in the
/// share of the layers asked for. A copy wholly on its card, and one the
/// processor reads, copy nothing.
#[test]
fn a_prompt_copies_what_the_loaded_copy_keeps_beside_its_card() {
    let state = make_shared_state();
    let model = ModelId("copies-a30".into());
    let mut manifest = make_manifest(
        &model.0,
        30,
        vec![ShardInfo {
            index: 0,
            layer_range: (0, 30),
            size_bytes: 30 << 30,
            hash: [0u8; 32],
            tensors: vec![],
        }],
    );
    manifest.total_size_bytes = 30 << 30;
    state.model_registry.register_manifest(manifest);
    let copied_gib = |card: Option<u32>, banked: Option<u32>, layers: (u32, u32)| {
        let resident = swarmllm_types::ResidentModelLayers {
            model_id: model.0.clone(),
            layers: 26,
            ranges: Vec::new(),
            decode_us_per_layer: None,
            card_layers: card,
            gives_way: None,
            card_free_at_load_mb: None,
            on_processor_because: None,
            expert_banks: banked.map(|banked_layers| swarmllm_types::ExpertBanks {
                banked_layers,
                slots: 40,
                ..Default::default()
            }),
            end_guesser: None,
        };
        bytes_a_prompt_copies(&state, &resident, &model, layers) >> 30
    };
    assert_eq!(copied_gib(Some(11), Some(22), (4, 30)), 22, "banked layers");
    assert_eq!(
        copied_gib(Some(20), None, (4, 30)),
        6,
        "layers beside the card"
    );
    assert_eq!(
        copied_gib(Some(11), Some(22), (4, 17)),
        11,
        "half the layers"
    );
    assert_eq!(copied_gib(Some(26), None, (4, 30)), 0, "all on its card");
    assert_eq!(
        copied_gib(Some(0), None, (4, 30)),
        0,
        "its processor reads it"
    );
    assert_eq!(copied_gib(None, None, (4, 30)), 0, "it does not say");
}
