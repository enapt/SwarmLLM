//! What THIS node knows of a peer's worker that the peer's capability cannot
//! say yet (FUTURE_WORK #484).
//!
//! A peer says an idle worker of one model would give its memory to another
//! model's work (`ResidentModelLayers::gives_way`) only once the worker has
//! been idle `GIVES_WAY_AFTER_IDLE_SECS` (30 s), at its next capability round
//! (every 30 s) — so for up to a minute after a reply, a plan for the NEXT model
//! priced that peer's room as held, while the peer's own admission reclaims
//! the worker 5 s after its last use. Measured: a 27B planned 19 s after a 35B's
//! reply on Australia's RTX 3060 got 42 of its 64 layers there (v0.3.300); a 70B
//! asked 17 s after a gpt-oss-20b reply there ran on THREE computers, one layer
//! through a Mac 317 ms away, where idle it ran on two (v0.3.332).
//!
//! The asker knows what the capability cannot: that IT sent that worker's
//! requests, when the last one ended, and whether one is in flight now. So the
//! planner reads a peer's capability through [`OwnUse`]: a worker this node is
//! using holds its room whatever the capability says (a stale `gives_way` from
//! before the use is struck); one this node stopped using past the peer's
//! reclaim floor, whose capability was built before 30 s of that idle could
//! have passed, gives way (`scheduler::capability_as_this_node_knows_it`
//! counts it from the model's header). The peer's own up-front check stays the
//! last word: it refuses out loud and the request re-plans. The peer side is
//! unchanged — its give-way ignores who used a worker last (security review,
//! 2026-11-12).
//!
//! Prior art: Kubernetes' scheduler cache overlays its OWN placements on the
//! API server's lagging view of a node (`AssumePod`), starts their expiry only
//! once the bind has finished (`FinishBinding`) and drops them after a TTL —
//! here a use's window opens when the use ENDS and lasts only until a capability
//! built after it could have arrived. Dahlin's "load interpretation" (UT
//! TR98-20, after Mitzenmacher's "How useful is old information?", 2000) reads
//! a load report by its age; here by its age against this node's own last use.
//! Neither credits room the other party never offered — and neither does this,
//! past the peer's floor.

use std::sync::Arc;
use std::time::{Duration, Instant};

use dashmap::DashMap;

use crate::types::{ModelId, NodeId};

/// The peer's floor before its admission reclaims an idle worker
/// (`process_pool::VRAM_MAKE_ROOM_MIN_IDLE_SECS_DEFAULT`), and a second for a
/// split's release to reach it: room inside it is the thrash protection's,
/// never credited.
const PEERS_RECLAIM_FLOOR: Duration =
    Duration::from_secs(crate::inference::process_pool::VRAM_MAKE_ROOM_MIN_IDLE_SECS_DEFAULT + 1);

/// How long a worker is idle before its node says it gives way
/// (`process_pool::GIVES_WAY_AFTER_IDLE_SECS`).
const PEERS_GIVE_WAY_AFTER: Duration =
    Duration::from_secs(crate::inference::process_pool::GIVES_WAY_AFTER_IDLE_SECS);

/// One capability round (the health monitor's 30 s tick).
const CAPABILITY_ROUND: Duration = Duration::from_secs(30);

/// A message's time between two computers, allowed at most: a capability
/// heard here this long after it was built was built this much earlier.
const TRANSIT_ALLOWANCE: Duration = Duration::from_secs(5);

/// Past this after its use, a capability built after the worker had been idle
/// 30 s could have arrived: what it says (or that nothing new came) stands.
const CREDIT_LASTS: Duration = Duration::from_secs(
    PEERS_GIVE_WAY_AFTER.as_secs() + CAPABILITY_ROUND.as_secs() + 2 * TRANSIT_ALLOWANCE.as_secs(),
);

/// How long a finished use, and a capability's arrival, are kept: anything
/// older reads as "long ago", which every rule here answers alike.
const KEPT_FOR: Duration = Duration::from_secs(10 * 60);

/// `SWARMLLM_OWN_USE_ROOM=0` plans on the peer's word alone, as before #484 —
/// for A/B inside one binary.
fn own_use_read() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("SWARMLLM_OWN_USE_ROOM").ok().as_deref(),
            Some("0")
        )
    })
}

/// This node's use of one peer's worker of one model.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Use {
    /// Attempts of this node's running on it now.
    in_flight: u32,
    /// When the last of them ended.
    ended_at: Option<Instant>,
}

/// What this node's own use says of a peer worker's room, beyond the peer's
/// capability.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OwnUse {
    /// Nothing this node knows changes the peer's word.
    PeerWord,
    /// In use by this node now, or inside the peer's reclaim floor after its
    /// use: no room, whatever the capability says.
    Held,
    /// Idle past the peer's floor since this node's own use, which the
    /// capability predates: room the peer's admission would reclaim.
    GivesWay,
}

/// The one rule (#484): `used` is this node's use of the worker, `heard_at`
/// when the peer's capability held now arrived (`None`: long ago).
pub(crate) fn own_use_says(used: Option<Use>, heard_at: Option<Instant>, now: Instant) -> OwnUse {
    let Some(used) = used else {
        return OwnUse::PeerWord;
    };
    if used.in_flight > 0 {
        return OwnUse::Held;
    }
    let Some(ended) = used.ended_at else {
        return OwnUse::PeerWord;
    };
    // Built no later than it arrived: heard before this, it was built while
    // the worker had been idle under 30 s since this node's use, so its
    // silence about the worker is that use's.
    let predates = heard_at
        .is_none_or(|heard| heard < ended + PEERS_GIVE_WAY_AFTER.saturating_sub(TRANSIT_ALLOWANCE));
    if !predates {
        return OwnUse::PeerWord;
    }
    let since = now.saturating_duration_since(ended);
    if since < PEERS_RECLAIM_FLOOR {
        OwnUse::Held
    } else if since < CREDIT_LASTS {
        OwnUse::GivesWay
    } else {
        OwnUse::PeerWord
    }
}

/// This node's uses of peers' workers, and when each peer's capability
/// arrived. Kept in `state.metrics.peer_worker_uses`.
#[derive(Default)]
pub struct PeerWorkerUses {
    uses: Arc<DashMap<(NodeId, ModelId), Use>>,
    capability_heard_at: DashMap<NodeId, Instant>,
}

/// Held while an attempt of this node's runs on peers' workers: each counts
/// as in use until it drops, and as used until then.
#[must_use = "a use ends when this drops"]
pub struct UsingPeerWorkers {
    uses: Arc<DashMap<(NodeId, ModelId), Use>>,
    keys: Vec<(NodeId, ModelId)>,
}

impl UsingPeerWorkers {
    /// The attempt ran on these too (a stand-in took a range over): their use
    /// ends with the rest.
    pub fn also_on(&mut self, model: &ModelId, peers: impl IntoIterator<Item = NodeId>) {
        for peer in peers {
            let key = (peer, model.clone());
            if self.keys.contains(&key) {
                continue;
            }
            self.uses.entry(key.clone()).or_default().in_flight += 1;
            self.keys.push(key);
        }
    }
}

impl Drop for UsingPeerWorkers {
    fn drop(&mut self) {
        let now = Instant::now();
        for key in self.keys.drain(..) {
            if let Some(mut used) = self.uses.get_mut(&key) {
                used.in_flight = used.in_flight.saturating_sub(1);
                used.ended_at = Some(now);
            }
        }
    }
}

impl PeerWorkerUses {
    fn forget_the_old(&self, now: Instant) {
        let kept = |at: &Instant| now.saturating_duration_since(*at) < KEPT_FOR;
        self.uses
            .retain(|_, used| used.in_flight > 0 || used.ended_at.as_ref().is_some_and(kept));
        self.capability_heard_at.retain(|_, at| kept(at));
    }

    /// Was a capability of `node`'s heard here that was BUILT after `at` —
    /// heard more than [`TRANSIT_ALLOWANCE`] after it? Read by
    /// `SharedState::peer_model_is_warm`: such a capability is the peer's
    /// word on what it holds since then.
    pub(super) fn capability_built_after(&self, node: &NodeId, at: Instant) -> bool {
        self.capability_heard_at
            .get(node)
            .is_some_and(|heard| heard.saturating_duration_since(at) > TRANSIT_ALLOWANCE)
    }

    #[cfg(test)]
    pub(crate) fn note_ended_at(&self, peer: &NodeId, model: &ModelId, at: Instant) {
        self.uses.insert(
            (peer.clone(), model.clone()),
            Use {
                in_flight: 0,
                ended_at: Some(at),
            },
        );
    }

    #[cfg(test)]
    pub(crate) fn note_heard_at(&self, peer: &NodeId, at: Instant) {
        self.capability_heard_at.insert(peer.clone(), at);
    }
}

impl super::SharedState {
    /// A capability of `node`'s was installed just now. Written ONLY by the
    /// dispatcher's capability arms; read by [`Self::own_use_of_peer_worker`].
    pub fn note_capability_installed(&self, node: &NodeId) {
        self.metrics
            .peer_worker_uses
            .capability_heard_at
            .insert(node.clone(), Instant::now());
    }

    /// How long ago `node`'s last capability arrived; `None` when none has in
    /// the last [`KEPT_FOR`]. Shown beside the planner's candidate line
    /// (FUTURE_WORK #577 part 1: a peer's room read 30 s before its refusal
    /// could not be told from a stale reading).
    pub fn capability_heard_ago(&self, node: &NodeId) -> Option<Duration> {
        self.metrics
            .peer_worker_uses
            .capability_heard_at
            .get(node)
            .map(|at| at.elapsed())
    }

    /// An attempt of this node's starts on `peers`' workers of `model` (this
    /// node left out). Taken ONLY by `PipelineExecutor::execute`, the one way
    /// an attempt reaches a peer.
    pub fn using_peer_workers(
        &self,
        model: &ModelId,
        peers: impl IntoIterator<Item = NodeId>,
    ) -> UsingPeerWorkers {
        let uses = &self.metrics.peer_worker_uses;
        uses.forget_the_old(Instant::now());
        let mut using = UsingPeerWorkers {
            uses: Arc::clone(&uses.uses),
            keys: Vec::new(),
        };
        let me = self.identity.node_id();
        using.also_on(model, peers.into_iter().filter(|p| p != me));
        using
    }

    /// What this node's own use says of `node`'s worker of `model`, past its
    /// capability (#484). The ONE reading, asked by
    /// `scheduler::capability_as_this_node_knows_it`.
    pub fn own_use_of_peer_worker(&self, node: &NodeId, model: &ModelId) -> OwnUse {
        if !own_use_read() {
            return OwnUse::PeerWord;
        }
        let uses = &self.metrics.peer_worker_uses;
        let used = uses.uses.get(&(node.clone(), model.clone())).map(|u| *u);
        let heard_at = uses.capability_heard_at.get(node).map(|at| *at);
        own_use_says(used, heard_at, Instant::now())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ended(at: Instant) -> Option<Use> {
        Some(Use {
            in_flight: 0,
            ended_at: Some(at),
        })
    }

    /// The rule, at each point after this node's last use of a peer's worker.
    #[test]
    fn a_peers_idle_worker_gives_way_once_its_floor_has_passed_until_its_word_could_say_so() {
        let t = Instant::now();
        let heard_before = Some(t);
        let at = |secs: u64| t + Duration::from_secs(secs);
        assert_eq!(own_use_says(None, heard_before, at(10)), OwnUse::PeerWord);
        // In use now: held, even past every window.
        let running = Some(Use {
            in_flight: 1,
            ended_at: Some(t),
        });
        assert_eq!(own_use_says(running, heard_before, at(10)), OwnUse::Held);
        assert_eq!(own_use_says(running, heard_before, at(600)), OwnUse::Held);
        // Inside the peer's floor: held — the thrash protection.
        assert_eq!(own_use_says(ended(t), heard_before, at(2)), OwnUse::Held);
        // Past it, with a capability older than the idle it would need: room.
        assert_eq!(
            own_use_says(ended(t), heard_before, at(7)),
            OwnUse::GivesWay
        );
        assert_eq!(own_use_says(ended(t), None, at(20)), OwnUse::GivesWay);
        // A capability built 30 s into the idle speaks for the worker itself.
        assert_eq!(
            own_use_says(ended(t), Some(at(26)), at(30)),
            OwnUse::PeerWord
        );
        // Heard 24 s after: built before 30 s of idle could have passed.
        assert_eq!(
            own_use_says(ended(t), Some(at(24)), at(30)),
            OwnUse::GivesWay
        );
        // Long enough after that a capability saying so could have come.
        assert_eq!(
            own_use_says(ended(t), heard_before, at(71)),
            OwnUse::PeerWord
        );
    }

    /// A use runs from the guard to its drop; a stand-in joins it.
    #[test]
    fn a_use_is_in_flight_until_its_attempt_ends() {
        let uses = PeerWorkerUses::default();
        let model = ModelId("m".into());
        let (a, b) = (NodeId([1; 32]), NodeId([2; 32]));
        let read = |peer: &NodeId| uses.uses.get(&(peer.clone(), model.clone())).map(|u| *u);
        {
            let mut using = UsingPeerWorkers {
                uses: Arc::clone(&uses.uses),
                keys: Vec::new(),
            };
            using.also_on(&model, [a.clone()]);
            using.also_on(&model, [a.clone(), b.clone()]);
            assert_eq!(read(&a).unwrap().in_flight, 1, "counted once per attempt");
            assert_eq!(read(&b).unwrap().in_flight, 1);
            assert_eq!(read(&a).unwrap().ended_at, None);
        }
        for peer in [&a, &b] {
            let used = read(peer).unwrap();
            assert_eq!(used.in_flight, 0);
            assert!(used.ended_at.is_some(), "ended when the attempt did");
        }
    }
}
