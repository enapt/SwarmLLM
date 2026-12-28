//! The plan came back to this node: run it the way a local request runs.
//!
//! A node holding every shard of a model still goes through the router
//! whenever it would run that model on its PROCESSOR and has peers to ask —
//! [`SharedState::local_fast_path_for`](crate::daemon::state::SharedState::local_fast_path_for) stands the API fast path aside so the
//! scheduler gets to consider delegating. That is deliberate and right. Its
//! doc says the cost when nobody better is found is "only a scheduling pass".
//!
//! It was not. The plan came back naming this node for all of it, and the
//! pipeline then ran it as a single segment: a `LayerForward` per token into
//! our own worker, through the dispatcher, for the whole reply. Which loses
//! everything the `Generate` path does and the forward path does not —
//! **the prefix cache above all**, so a CPU node with peers recomputed the
//! full prompt on every turn of every conversation, for ever. Report #018
//! measured the consequence: `prefix-cache HIT` appears zero times in a week
//! of logs across several models, on a node holding a complete 14B.
//! Continuous batching, slot admission and n-gram speculation live on the same
//! path and were lost with it.
//!
//! So a single-segment plan naming this node is executed as the local generate
//! it is. Nothing about the scheduler's decision changes: it still runs, still
//! prices the swarm, and still delegates whenever a peer is worth it. This is
//! only about how its answer is carried out when the answer is "here".
//!
//! `remote_generate::eligible` has asserted this arrangement since it was
//! written — it excludes the local node with "local inference is handled by
//! `execute_local`, which has its own faster path". That was true only of
//! requests that never reached the router.

use crate::error::SwarmError;
use crate::inference::router::InferenceOutput;
use crate::inference::router::StreamingTokenTx;

use super::PipelineExecutor;

impl PipelineExecutor {
    /// Run the whole request on this node, as one generation, when the plan is
    /// a single segment naming this node and covering the complete model.
    ///
    /// `Ok(None)` means not eligible — the caller falls through to the ordinary
    /// per-token pipeline, which stays correct for every shape this declines.
    pub(super) async fn try_local_generate_fastpath(
        &mut self,
        token_tx: Option<StreamingTokenTx>,
    ) -> Result<Option<InferenceOutput>, SwarmError> {
        let Some(layer_range) = self.local_whole_model_segment() else {
            return Ok(None);
        };

        let request_id = self.request.id;
        let model_id = self.request.model_id.clone();
        // The prompt AND the stop strings its template implies, together. The
        // pairing is the point: a marker we do not pass is one nothing will
        // match, and the local worker truncates only the stop list it is
        // handed.
        let (prompt, sampling) = self.build_prompt_and_stops().await;

        tracing::info!(
            %request_id,
            model = %model_id,
            layer_start = layer_range.0,
            layer_end = layer_range.1,
            "DIAG: single-segment plan names this node — running it as a local generate"
        );

        // **Watched, not merely awaited.** This is a wait that runs for as long
        // as the whole reply takes — minutes on a processor — and
        // `generate_attempt` loops on the worker's messages until the worker
        // stops. It does not read the cancel flag and a closed token channel
        // does not end it (`let _ = tx.send(..)`), so nothing here would notice
        // a client that left: the API fast path drops the same future through a
        // `select!` on its disconnect watch, and this path had no equivalent.
        //
        // Dropping it is the mechanism, and it works because the pool's
        // `ResponseGuard` sends `CancelRequest` to the worker on drop.
        //
        // `session_id` is carried through so a multi-turn conversation keeps
        // its KV entry, exactly as it does on the API fast path.
        let pool = &self.shared_state.model_process_pool;
        let out = crate::inference::cancel::unless_cancelled(
            pool.generate(
                &model_id,
                layer_range,
                prompt,
                sampling,
                request_id,
                // A plan that came back here is the owner's, unless a peer
                // delegated the request to us (`worker_requester`).
                super::worker_requester(&self.request),
                self.request.requested_by,
                self.request.keep,
                self.request.session_id.clone(),
                token_tx,
                self.prompt_opened().await,
                crate::inference::worker_ipc::AfterTheReply::for_tools(
                    self.request.tools.as_deref(),
                ),
                super::beside_a_whole_model(
                    &self.shared_state,
                    &model_id,
                    super::worker_requester(&self.request),
                ),
            ),
            self.request.cancel.as_ref(),
        )
        .await?;
        Ok(Some(out))
    }

    /// The layer range to generate over, when the plan is one segment, on this
    /// node, spanning the complete local split model. `None` otherwise.
    ///
    /// The span must be checked rather than assumed. A segment that does not
    /// reach both ends produces hidden states, not tokens, and handing it to
    /// `generate` would silently answer with the output of a fraction of the
    /// model.
    fn local_whole_model_segment(&self) -> Option<(u32, u32)> {
        // Tensor-parallel groups, a LoRA adapter and images each need the
        // pipeline's own machinery; the remote fast path declines them for the
        // same reason.
        if super::fastpath_request_disqualified(self) {
            return None;
        }
        if self.assignment.segments.len() != 1 {
            return None;
        }
        let segment = &self.assignment.segments[0];
        if segment.node_id != *self.shared_state.identity.node_id() {
            return None;
        }
        // Prompt privacy is NOT a disqualifier here, and that is not an
        // oversight. What it guarantees is that the prompt and the sampled
        // tokens stay on this machine; a plan that runs every layer here
        // satisfies it completely, with no boomerang to build. The remote
        // sibling declines on it because that path puts the raw prompt on the
        // wire.
        // A registered entry answers directly, and is preferred: `is_complete`
        // is the strongest form of the question, and the lookup carries the
        // predicate so the decision and the range acted on cannot disagree
        // (gotcha #187).
        if let Some(meta) =
            crate::api::openai::get_split_model_meta(&self.shared_state, &self.request.model_id)
        {
            return (meta.layer_range == segment.layer_range).then_some(meta.layer_range);
        }

        // **The absence of a registration does not mean this node cannot run
        // the model.** `split_models` has one writer, `auto_manage::scan`, and
        // it refuses to register past a budget — a ceiling on what the node
        // OFFERS, sized as though every registered model were resident at once
        // even though the entry allocates nothing. On a node holding several
        // models the later ones therefore never get an entry, and reading that
        // absence as "not ours" left this fast path firing ZERO times in a full
        // day's log while the scheduler kept assigning this node single local
        // segments (report #018, reopened 2026-09-17). What is lost is the
        // prefix cache, continuous batching, slot admission and n-gram
        // speculation — exactly what #018 was filed about.
        //
        // A ceiling on what to OFFER must not decide how a request already
        // assigned here is EXECUTED. The pipeline is going to run this very
        // segment on this very node either way, so this adds no failure mode
        // the other branch does not already have — only the SPAN has to be
        // right, and a segment short of either end produces hidden states
        // rather than tokens.
        //
        // Everything below comes from the MANIFEST, which is also where
        // `scan.rs` derives `is_first`/`is_last`, so the fallback cannot
        // disagree with the registration it stands in for. Holding shard 0 and
        // the last shard is what makes the worker's embedding table and output
        // head present; without them a whole-model range would load a model
        // with no `tok_embeddings` and push token ids into the first block,
        // which is gotcha #187's crash.
        let registry = &self.shared_state.model_registry;
        let manifest = registry.get_manifest(&self.request.model_id)?;
        let held = registry.local_shard_indices_in(&manifest, self.shared_state.identity.node_id());
        // Part 0 and every part the model finishes on (the last layer's AND
        // the head's, which may be two — #408).
        if !crate::inference::split::parts_at_the_ends(&manifest)
            .iter()
            .all(|index| held.contains(index))
        {
            return None;
        }
        let total_layers = manifest.num_layers;
        (segment.layer_range == (0, total_layers)).then_some(segment.layer_range)
    }
}

#[cfg(test)]
mod tests {
    use crate::inference::pipeline::PipelineExecutor;
    use crate::inference::split::SplitModelEntry;
    use crate::types::*;
    use std::sync::Arc;

    fn complete_entry(layer_start: usize, layer_end: usize) -> SplitModelEntry {
        SplitModelEntry {
            last_used: std::sync::atomic::AtomicU64::new(0),
            estimated_vram_mb: 0,
            is_complete: true,
            eos_tokens: vec![],
            eos_token_str: String::new(),
            bos_token: String::new(),
            cached_chat_template: None,
            vocab: Default::default(),
            layer_start,
            layer_end,
        }
    }

    fn executor_for(
        state: Arc<crate::daemon::SharedState>,
        segments: Vec<PipelineSegment>,
    ) -> PipelineExecutor {
        let request = InferenceRequest {
            id: uuid::Uuid::new_v4(),
            model_id: ModelId("m".into()),
            messages: vec![ChatMessage {
                role: Role::User,
                content: "hello".into(),
                images: vec![],
                tool: Default::default(),
            }],
            sampling_params: SamplingParams::default(),
            stream: false,
            requester: state.identity.node_id().clone(),
            priority: PriorityTier::Silver,
            created_at: chrono::Utc::now(),
            session_id: None,
            lora_adapter: None,
            tools: None,
            template_vars: None,
            cancel: None,
            route_override: None,
            continuation: None,
            keep: Default::default(),
            requested_by: Default::default(),
        };
        let (tx, _rx) = tokio::sync::mpsc::channel::<NetworkCommand>(8);
        let assignment = PipelineAssignment {
            request_id: request.id,
            segments,
            standbys: vec![],
            tp_groups: vec![],
            supports_speculative: false,
        };
        PipelineExecutor::new(state, tx, request, assignment)
    }

    fn segment(node_id: NodeId, layer_range: (u32, u32)) -> PipelineSegment {
        PipelineSegment {
            node_id,
            shard_id: ShardId {
                model_id: ModelId("m".into()),
                index: 0,
            },
            layer_range,
            fresh_slice: false,
        }
    }

    /// **The whole-model hand-off and the n-gram loop agree about who runs a
    /// single remote segment** — and the hand-off agrees with the scheduler about
    /// privacy.
    ///
    /// The node holds both ends of `m` and the automatic rule is switched on (off
    /// by default since 2026-11-09), so prompt privacy is ON and the
    /// hand-off — which puts the raw prompt on the wire — must refuse (control).
    /// Under a `swarm_route` override releasing every shard, the scheduler plans
    /// with privacy OFF (the automatic default steps aside), and the hand-off
    /// must take the plan it was given: asking the model-only form refused it,
    /// and the request ran one round trip per token (2026-09-27). Whenever the
    /// hand-off takes a plan, the n-gram loop — which runs first — must not.
    #[tokio::test]
    async fn a_single_remote_segment_is_the_hand_offs_and_never_the_n_gram_loops() {
        let state = crate::inference::pipeline::tests::make_test_state();
        register_whole_model(&state, 32, 2);
        // A tokenizer, so the n-gram loop's own preconditions pass and a refusal
        // below is the hand-off check's, not "no tokenizer".
        let tokenizer = crate::inference::split::GgufTokenizerMeta {
            vocab: ["<unk>", "<s>", "</s>", "a", "b", "c"]
                .map(String::from)
                .to_vec(),
            scores: vec![0.0; 6],
            tokenizer_model: "llama".into(),
            ..Default::default()
        }
        .build_tokenizer()
        .expect("a sentencepiece vocabulary builds");
        state
            .standalone_tokenizers
            .insert(ModelId("m".into()), Arc::new(tokenizer));
        let peer = NodeId([7u8; 32]);
        let local = state.identity.node_id().clone();

        // The positive control for the n-gram assertion at the end: a SPLIT —
        // which the hand-off never takes — is the loop's to run in this fixture.
        let split = executor_for(
            state.clone(),
            vec![segment(local, (0, 16)), segment(peer.clone(), (16, 32))],
        );
        assert!(
            crate::inference::pipeline::ngram_only_spec::eligible(&split, false),
            "fixture: the n-gram loop's own preconditions are met"
        );

        let mut live = (**state.cfg()).clone();
        live.inference.encrypted_pipeline_auto = true;
        state.apply_live_config(live);
        let exec = executor_for(state.clone(), vec![segment(peer.clone(), (0, 32))]);
        assert!(
            state.encrypted_pipeline_for(&ModelId("m".into())),
            "fixture: this node holds both ends, so automatic privacy is on"
        );
        assert!(
            !crate::inference::pipeline::remote_generate::eligible(&exec),
            "the control: with privacy on, the raw prompt must not be handed over"
        );

        let exec = executor_for(state.clone(), vec![segment(peer, (0, 32))]);
        state.note_route_plan_override(
            exec.request.id,
            crate::inference::route_override::RoutePlanOverride {
                pretend_local_holds: Some(
                    crate::inference::route_override::PretendLocalHolds::Nothing,
                ),
                exclude_node_prefixes: vec![],
                peer_holds: vec![],
                lead_here: false,
            },
        );
        assert!(
            crate::inference::pipeline::remote_generate::eligible(&exec),
            "planned as if this node held nothing: the hand-off takes it, as the \
             scheduler that planned it assumed"
        );
        assert!(
            !crate::inference::pipeline::ngram_only_spec::eligible(&exec, false),
            "a plan the hand-off takes is never the per-round-trip loop's"
        );
    }

    /// A plan that names this node for the whole model is a local generate.
    /// Before this, it was a `LayerForward` per token into our own worker —
    /// the one path that never consults the prefix cache (report #018).
    #[tokio::test]
    async fn a_single_local_segment_spanning_the_model_is_a_local_generate() {
        let state = crate::inference::pipeline::tests::make_test_state();
        state
            .split_models
            .insert((ModelId("m".into()), 0, 48), complete_entry(0, 48));
        let local = state.identity.node_id().clone();
        let exec = executor_for(state, vec![segment(local, (0, 48))]);
        assert_eq!(exec.local_whole_model_segment(), Some((0, 48)));
    }

    /// Build a manifest for `m` and record this node as holding every shard.
    fn register_whole_model(
        state: &Arc<crate::daemon::SharedState>,
        num_layers: u32,
        shard_count: u32,
    ) {
        let model_id = ModelId("m".into());
        let shards: Vec<ShardInfo> = (0..shard_count)
            .map(|index| ShardInfo {
                index,
                layer_range: (0, num_layers),
                size_bytes: 1,
                hash: [0u8; 32],
                tensors: vec![],
            })
            .collect();
        state.model_registry.register_manifest(ModelManifest {
            id: model_id.clone(),
            name: "Test Model".into(),
            architecture: ModelArchitecture::Llama,
            num_layers,
            num_params_billions: 1.0,
            quantization: Quantization::Q4KM,
            total_size_bytes: 1,
            shard_count,
            shards,
            tokenizer_hash: [0u8; 32],
            manifest_hash: [0u8; 32],
            publisher: NodeId([0u8; 32]),
            publish_date: chrono::Utc::now(),
            license: "MIT".into(),
            mmproj: None,
            context_length: None,
            header: None,
        });
        for index in 0..shard_count {
            state.model_registry.record_shard_holder(
                ShardId {
                    model_id: model_id.clone(),
                    index,
                },
                state.identity.node_id().clone(),
            );
        }
    }

    /// **A model with no `split_models` entry is still ours to run.**
    ///
    /// `split_models` is written only by `auto_manage::scan`, which refuses to
    /// register past a budget sized as though every registered model were
    /// resident at once. So on a node holding several models the later ones
    /// have no entry at all — and requiring one left this fast path firing zero
    /// times in a full day's log on a node the scheduler kept assigning single
    /// local segments (report #018, reopened 2026-09-17). Without the fallback
    /// this returns `None` and the reply is computed a `LayerForward` at a
    /// time, with no prefix cache, no batching and no speculation.
    #[tokio::test]
    async fn an_unregistered_whole_model_is_still_a_local_generate() {
        let state = crate::inference::pipeline::tests::make_test_state();
        register_whole_model(&state, 48, 2);
        assert!(
            state.split_models.is_empty(),
            "the point of this test is the ABSENCE of a registration"
        );
        let local = state.identity.node_id().clone();
        let exec = executor_for(state, vec![segment(local, (0, 48))]);
        assert_eq!(exec.local_whole_model_segment(), Some((0, 48)));
    }

    /// The fallback must not hand `generate` a model whose ends are missing.
    ///
    /// Shard 0 carries `token_embd.weight` and the last shard the output head.
    /// A worker loading a whole-model range without them has no
    /// `tok_embeddings`, passes the input through unchanged, and pushes raw
    /// token ids into the first block's rms-norm — gotcha #187's crash
    /// (`shape mismatch in rms-norm [1, 128] [3072]`). Declining here is free:
    /// the pipeline simply runs the segment the way it did before.
    #[tokio::test]
    async fn the_fallback_declines_when_an_end_shard_is_missing() {
        let state = crate::inference::pipeline::tests::make_test_state();
        register_whole_model(&state, 48, 3);
        // Drop the LAST shard's holder record: the output head is not here.
        state.model_registry.remove_shard_holder(
            &ShardId {
                model_id: ModelId("m".into()),
                index: 2,
            },
            state.identity.node_id(),
        );
        let local = state.identity.node_id().clone();
        let exec = executor_for(state, vec![segment(local, (0, 48))]);
        assert_eq!(exec.local_whole_model_segment(), None);
    }

    /// A segment that does not reach both ends produces hidden states, not
    /// tokens. Handing it to `generate` would answer with the output of a
    /// fraction of the model, which is why the span is checked and not assumed
    /// from the segment count.
    #[tokio::test]
    async fn a_partial_local_segment_is_not() {
        let state = crate::inference::pipeline::tests::make_test_state();
        state
            .split_models
            .insert((ModelId("m".into()), 0, 48), complete_entry(0, 48));
        let local = state.identity.node_id().clone();
        let exec = executor_for(state, vec![segment(local, (0, 24))]);
        assert_eq!(exec.local_whole_model_segment(), None);
    }

    /// The work is somewhere else — this is the remote fast path's case, and
    /// taking it here would run the model on the wrong machine.
    #[tokio::test]
    async fn a_segment_on_a_peer_is_not() {
        let state = crate::inference::pipeline::tests::make_test_state();
        state
            .split_models
            .insert((ModelId("m".into()), 0, 48), complete_entry(0, 48));
        let exec = executor_for(state, vec![segment(NodeId([9u8; 32]), (0, 48))]);
        assert_eq!(exec.local_whole_model_segment(), None);
    }

    /// Several segments means a real pipeline, whichever nodes they name.
    #[tokio::test]
    async fn a_multi_segment_plan_is_not() {
        let state = crate::inference::pipeline::tests::make_test_state();
        state
            .split_models
            .insert((ModelId("m".into()), 0, 48), complete_entry(0, 48));
        let local = state.identity.node_id().clone();
        let exec = executor_for(
            state,
            vec![segment(local.clone(), (0, 24)), segment(local, (24, 48))],
        );
        assert_eq!(exec.local_whole_model_segment(), None);
    }

    /// Images need the pipeline's own vision machinery.
    #[tokio::test]
    async fn a_request_carrying_an_image_is_not() {
        let state = crate::inference::pipeline::tests::make_test_state();
        state
            .split_models
            .insert((ModelId("m".into()), 0, 48), complete_entry(0, 48));
        let local = state.identity.node_id().clone();
        let mut exec = executor_for(state, vec![segment(local, (0, 48))]);
        exec.request.messages[0].images = vec![ImageData {
            rgb_bytes: vec![0, 0, 0],
            width: 1,
            height: 1,
            rows: None,
        }];
        assert_eq!(exec.local_whole_model_segment(), None);
    }

    /// **A conversation with a picture is written by the computer that holds the
    /// model** (#741), whole or leading a split, with the picture's rows in the
    /// message: run from here it costs a round trip a word. Only where the head
    /// takes them, and is reached without a relay.
    #[tokio::test]
    async fn a_conversation_with_a_picture_is_led_where_the_model_is() {
        use crate::daemon::state::PeerLink;
        use crate::inference::pipeline::remote_generate::{
            delegation_eligible, request_may_be_led_by_its_head,
        };
        use crate::inference::pipeline::tests::peer_advertising;
        use swarmllm_types::node::features::{DELEGATED_SPLIT, IMAGES_AT_MARKERS};
        let state = crate::inference::pipeline::tests::make_test_state();
        let head = crate::identity::Identity::generate().node_id().clone();
        let features = DELEGATED_SPLIT | IMAGES_AT_MARKERS;
        state
            .peer_registry
            .insert(head.clone(), peer_advertising(&head, features));
        let runs = |release: &str| {
            state
                .peers_own_versions
                .insert(head.clone(), release.to_string())
        };
        let peer = crate::network::transport::node_id_to_peer_id(&head).unwrap();
        let link = |connection, relayed| PeerLink {
            connection: libp2p::swarm::ConnectionId::new_unchecked(connection),
            relayed,
            relayed_via: None,
            remote: "/ip4/192.0.2.1/tcp/8810".parse().unwrap(),
            we_dialled: true,
            site: None,
            since: std::time::Instant::now(),
        };
        let rows = std::sync::Arc::new(vec![1u8; 3_000]);
        let with_a_picture = |rows: &std::sync::Arc<Vec<u8>>| {
            let mut exec = executor_for(state.clone(), vec![segment(head.clone(), (0, 48))]);
            exec.request.messages[0].images = vec![ImageData {
                rgb_bytes: vec![],
                width: 0,
                height: 0,
                rows: Some(rows.clone()),
            }];
            exec
        };
        let led = || delegation_eligible(&with_a_picture(&rows));

        runs("0.3.359-alpha");
        state.metrics.peer_links.up(peer, link(1, true));
        assert!(!led(), "only through a relay");
        state.metrics.peer_links.up(peer, link(2, false));
        assert!(led(), "one computer holding all of the model");
        runs("0.3.358-alpha");
        assert!(!led(), "a release that would never see the picture");
        runs("0.3.359-alpha");
        let mut words = with_a_picture(&rows);
        words.request.messages[0].images.clear();
        assert!(!delegation_eligible(&words), "words alone go as a prompt");
        let request = with_a_picture(&rows).request;
        assert!(!request_may_be_led_by_its_head(&state, &request));

        // What is sent: each picture's rows and its turn, or nothing where they
        // are more than the message may hold.
        let sent = with_a_picture(&rows).pictures_for_the_head().await.unwrap();
        assert_eq!(sent.unwrap()[0].turn, 0);
        let large = std::sync::Arc::new(vec![1u8; 4_000_000]);
        let sent = with_a_picture(&large)
            .pictures_for_the_head()
            .await
            .unwrap();
        assert!(sent.is_none());
    }

    /// **A split none of which is ours is handed to its head, and nothing
    /// else is** (`remote_generate::delegation_eligible`, FUTURE_WORK #143).
    /// Each refusal below is the one condition it names: the positive case is
    /// asserted first, on the same state, so a refusal cannot be the fixture's.
    #[tokio::test]
    async fn a_split_none_of_which_is_ours_is_led_by_its_head_and_only_that() {
        use crate::inference::pipeline::remote_generate::delegation_eligible;
        use crate::inference::pipeline::tests::peer_advertising;
        use swarmllm_types::node::features::DELEGATED_SPLIT;
        let state = crate::inference::pipeline::tests::make_test_state();
        let (b, c, d) = (NodeId([0x0b; 32]), NodeId([0x0c; 32]), NodeId([0x0d; 32]));
        state
            .peer_registry
            .insert(b.clone(), peer_advertising(&b, DELEGATED_SPLIT));
        state
            .peer_registry
            .insert(c.clone(), peer_advertising(&c, 0));
        state
            .peer_registry
            .insert(d.clone(), peer_advertising(&d, 0));
        let local = state.identity.node_id().clone();
        // The warm-up asks the same before there is a request, and of the
        // model whole on one peer too (#782).
        let warmed_as_led = |segments: &[PipelineSegment]| {
            let model = &executor_for(state.clone(), segments.to_vec())
                .request
                .model_id;
            crate::inference::pipeline::remote_generate::a_question_would_be_led_there(
                &state,
                model,
                segments,
                crate::types::KeepAsked::Unasked,
            )
        };
        assert!(warmed_as_led(&[segment(b.clone(), (0, 32))]));
        assert!(!warmed_as_led(&[segment(local.clone(), (0, 32))]));
        assert!(!warmed_as_led(&[]));
        let delegated = |segments: Vec<PipelineSegment>| {
            let led = delegation_eligible(&executor_for(state.clone(), segments.clone()));
            if segments.len() > 1 {
                assert_eq!(warmed_as_led(&segments), led, "{segments:?}");
            }
            led
        };

        assert!(
            delegated(vec![
                segment(b.clone(), (0, 16)),
                segment(c.clone(), (16, 32))
            ]),
            "two peers hold it between them and this node none: the head leads"
        );
        assert!(
            delegated(vec![
                segment(b.clone(), (0, 10)),
                segment(c.clone(), (10, 20)),
                segment(d.clone(), (20, 32)),
            ]),
            "three peers too"
        );
        assert!(
            !delegated(vec![
                segment(c.clone(), (0, 16)),
                segment(b.clone(), (16, 32))
            ]),
            "a head that does not advertise DELEGATED_SPLIT is never asked to lead"
        );
        assert!(
            !delegated(vec![segment(b.clone(), (0, 32))]),
            "one segment is the whole-model hand-off's"
        );
        assert!(
            !delegated(vec![segment(b.clone(), (0, 16)), segment(local, (16, 32))]),
            "a plan this node takes part in is coordinated here"
        );

        let split = vec![segment(b.clone(), (0, 16)), segment(c.clone(), (16, 32))];
        let mut exec = executor_for(state.clone(), split.clone());
        exec.request.route_override =
            Some(crate::inference::route_override::RoutePlanOverride::lead_here());
        assert!(
            !delegation_eligible(&exec),
            "a request a peer delegated to us is never handed on"
        );
        let mut exec = executor_for(state.clone(), split.clone());
        exec.request.lora_adapter = Some("adapter".into());
        assert!(
            !delegation_eligible(&exec),
            "an adapter is this node's own, so the request stays here"
        );
        let mut exec = executor_for(state.clone(), split.clone());
        exec.request.continuation = Some(crate::types::ReplyContinuation {
            text: "The capital".into(),
            tokens: 2,
        });
        assert!(
            !delegation_eligible(&exec),
            "a continuation's reply so far is appended here; the delegate renders the messages \
             itself and would lose it (#236)"
        );

        state
            .credits
            .private_mode
            .store(true, std::sync::atomic::Ordering::Relaxed);
        assert!(
            !delegated(split),
            "private mode decides who may serve this node's request; a delegate would \
             choose among peers it never checked"
        );
    }

    /// **A head that declined to lead a model is not handed it again until the
    /// wait ends, and a split it leads forgets the decline** (`declined_leads`,
    /// 2026-10-29: the 70B's head declined every request, each paying the wait
    /// and then driving a plan chosen only for being led). The planner asks
    /// the same question (`a_head_that_declined_to_lead_is_not_priced_as_leading_the_model`).
    #[tokio::test]
    async fn a_head_that_declined_to_lead_is_not_handed_the_model_again() {
        use crate::inference::pipeline::remote_generate::delegation_eligible;
        use crate::inference::pipeline::tests::peer_advertising;
        use swarmllm_types::node::features::DELEGATED_SPLIT;
        let state = crate::inference::pipeline::tests::make_test_state();
        let (b, c) = (NodeId([0x0b; 32]), NodeId([0x0c; 32]));
        state
            .peer_registry
            .insert(b.clone(), peer_advertising(&b, DELEGATED_SPLIT));
        state
            .peer_registry
            .insert(c.clone(), peer_advertising(&c, DELEGATED_SPLIT));
        let split = || vec![segment(b.clone(), (0, 16)), segment(c.clone(), (16, 32))];
        let model = executor_for(state.clone(), split())
            .request
            .model_id
            .clone();
        assert!(
            delegation_eligible(&executor_for(state.clone(), split())),
            "fixture: the head leads"
        );

        // A route it refused was this request's: it is asked to lead the next.
        let route_refused = crate::error::SwarmError::Inference(format!(
            "{}: the route names a node this one cannot reach",
            crate::daemon::dispatch::remote_generate::DELEGATED_SPLIT_ROUTE_REFUSED
        ));
        assert_eq!(
            state.note_head_declined_to_lead(&b, &model, &route_refused),
            None
        );
        assert!(
            delegation_eligible(&executor_for(state.clone(), split())),
            "an error about the request passes the head over for nobody"
        );

        // The field case's refusal, as it arrives: its memory check said no.
        let declined = crate::error::SwarmError::ServiceUnavailable(
            "llama-3.3-70b-instruct-q4-k-m needs about 36798 MB of memory".into(),
        );
        assert!(state
            .note_head_declined_to_lead(&b, &model, &declined)
            .is_some());
        assert!(
            !delegation_eligible(&executor_for(state.clone(), split())),
            "a head that just declined is not asked again: this node drives the plan"
        );
        assert!(
            delegation_eligible(&executor_for(
                state.clone(),
                vec![segment(c.clone(), (0, 16)), segment(b.clone(), (16, 32))]
            )),
            "another head may still lead"
        );

        state.note_head_led(&b, &model);
        assert!(
            delegation_eligible(&executor_for(state.clone(), split())),
            "a split it leads forgets the decline"
        );
    }

    /// **A request a peer delegated to us runs as the swarm's work, never as
    /// the owner's** (`pipeline::worker_requester`). As the owner's, a peer
    /// could have this machine read its prompts on every core the owner is
    /// entitled to. A benchmark's `swarm_route` override is still the owner's.
    #[test]
    fn a_delegated_requests_local_work_is_the_swarms() {
        use crate::inference::pipeline::worker_requester;
        use crate::inference::process_pool::Requester;
        use crate::inference::route_override::{PretendLocalHolds, RoutePlanOverride};
        let mut request = InferenceRequest::local(
            ModelId("m".into()),
            vec![],
            SamplingParams::default(),
            true,
            None,
            None,
            None,
            None,
            crate::types::KeepAsked::Unasked,
            crate::types::RequestedBy::Owner,
        );
        assert!(worker_requester(&request) == Requester::Owner);
        request.route_override = Some(RoutePlanOverride {
            pretend_local_holds: Some(PretendLocalHolds::Nothing),
            ..Default::default()
        });
        assert!(worker_requester(&request) == Requester::Owner);
        request.route_override = Some(RoutePlanOverride::lead_here());
        assert!(worker_requester(&request).is_swarm());
    }
}
