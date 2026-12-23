//! Who may have the swarm's computers run a request: a computer that SHARES —
//! holds at least [`PARTS_TO_USE_THE_SWARM`] model parts — and runs a release at
//! most one behind the newest this node knows of.
//!
//! The swarm runs on what its computers share. Until v0.3.271 a node served
//! any peer's request, so a computer that shared nothing — automatic sharing
//! switched off, or its storage cut to below one part — could use everyone
//! else's: one in Russia (`54c49961`, 2026-11-02 → 11-04) held no parts, ran
//! two releases behind with its updates off, and was twice chosen to carry a
//! model it never fetched (FUTURE_WORK #400). Nothing was checked: the
//! dispatcher's caps limit how MUCH a peer runs here, never WHO.
//!
//! **What is judged**, for a peer: what it says of itself — the parts it holds
//! (its capability's list, or the parts its announcements credited it here,
//! whichever is MORE) and the version its capability names — which every
//! release since the capability existed sends, so a node on an older release
//! is judged like a new one. For this node: the parts its last announcement
//! named (what peers credit it) and its own version. Both against the newest
//! release this node's update check found SIGNED. Never against a version a
//! PEER claims: one peer advertising 9.9.9 would otherwise make every node
//! refuse itself (the same rule as `update::PeerVersionWatch`).
//!
//! **What a third party cannot do** (security review, 2026-11-04): replay a
//! peer's old signed capability to get it refused. A capability naming an
//! older version than the one installed is not installed
//! ([`capability_may_replace`] — a node's version changes only across a
//! restart, which drops its registry entry) — nor one of the same version
//! built earlier (`NodeCapability::issued_at_ms`, #402); fewer parts in a
//! replayed one do not count while its announcements say more
//! (freshness-checked gossip). Nor
//! can a tag on the release page alone cut the swarm: an unsigned tag is not
//! "newest", and a new minor version counts as one release, not as infinitely
//! far ahead.
//!
//! **What it does NOT stop**: a modified build can claim parts and a version
//! it does not have, and a node key costs nothing to make — the limit of any
//! rule keyed on what a peer says about itself (`docs/CREDITS_DESIGN.md` § 6,
//! `docs/book/src/architecture/security.md` § "Misuse of the Network"). It
//! stops the released program, used as released, from taking without giving.
//!
//! **A computer too far behind loses contact, not only use** (the user's call,
//! 2026-11-04: "if they dont update they lose communication"). From v0.3.271 a
//! node disconnects a computer [`RELEASES_BEHIND_TO_LOSE_USE`] or more
//! releases behind the newest it knows, and refuses it for [`CUT_OFF_FOR`] —
//! gossip, parts and the DHT go with the connection
//! ([`SharedState::cut_off_for`], acted on only by the network loop). One
//! release behind keeps everything: that is where every node is for the
//! minutes an update takes to reach it, so the swarm never splits at a
//! release. A computer that falls behind still updates — updates come from
//! GitHub, never from peers — and is let back in on its first connection
//! after. Judged only on what the computer said ITSELF (its Identify, its own
//! capability sent direct, [`SharedState::note_peers_own_version`]): a
//! capability another node gossips or the DHT stores can be a recording.
//! Bitcoin Core drops a peer below its minimum protocol version at the
//! handshake (`MIN_PEER_PROTO_VERSION`, "using obsolete version; disconnecting")
//! and Ethereum's fork id (EIP-2124) rejects a stale peer there while letting
//! one that is merely behind sync; both decide before anything else is sent,
//! which is why a node's version rides in Identify from v0.3.271.
//!
//! **A computer this node has not heard from is not judged "allowed" unless
//! it is connected** ([`SharedState::swarm_use_of_peer`]'s `unheard`): a
//! relayed request's origin arrives with no capability on record, and a
//! computer cut off for its release loses its record with its connection —
//! read as "allowed", a computer cut off here, or one sharing nothing, had
//! its requests run here through any relay that had not judged it (#403). A
//! relayed body from a computer cut off right now is refused before dispatch
//! (`NetworkManager::handle_relayed_envelope` / `_tensor`): losing contact
//! means through a relay too.
//!
//! **What the parts gate does NOT withhold**: gossip, parts and updates. A
//! computer that shares too few parts still fetches parts (which is how it
//! starts to share) and hears the swarm. Its owner's models held whole still
//! run here, and its own pool's devices still serve it — and are never cut off
//! (`pool::scope`). No LAN exemption: `is_lan_peer` cannot tell the same Wi-Fi
//! from a VPN — the reason the metered hold kept none either
//! (`docs/invariants/network.md` § "A metered connection holds back what this
//! node uploads for others").
//!
//! Prior art: IPFS BitSwap stops sending to a peer whose debt ratio grows, and
//! Petals planned priority for computers that serve; both judge what the
//! serving side can see. Here the serving side sees only the capability, so the
//! rule is a threshold on it, not a ledger.

use crate::daemon::state::SharedState;
use crate::error::SwarmError;
use crate::types::NodeId;

/// The fewest parts a computer holds to have other computers run its requests.
/// Two, not one (the user's call, 2026-11-04): one tiny part kept by hand is a
/// token, two is a start that auto-manage grows.
pub const PARTS_TO_USE_THE_SWARM: usize = 2;

/// How many releases behind the newest a computer may run and still have other
/// computers run its requests — and still be connected to them: one behind is
/// the normal state for the minutes an update takes to reach it; two is a node
/// that is not updating. Counted in PUBLISHED releases ([`ReleasesKnown`]).
pub const RELEASES_BEHIND_TO_LOSE_USE: u64 = 2;

/// How long a computer cut off for running too old a release is refused
/// before it may connect again — and be judged again, on what it says then.
/// Short, because a computer that updated waits out the rest of it: an old one
/// costs a connection and an Identify every ten minutes, a node that just
/// updated at most ten minutes away from each computer that cut it.
pub const CUT_OFF_FOR: std::time::Duration = std::time::Duration::from_secs(10 * 60);

/// The prefix of this build's libp2p Identify agent version: `swarmllm/` and
/// the version (`agent_version`). Older releases send `rust-libp2p/…`, which
/// names no SwarmLLM version.
const AGENT_PREFIX: &str = "swarmllm/";

/// The longest version string taken from a peer — far past any real one
/// (`0.3.271-alpha` is 13), so a peer cannot park a long string in the map.
const MAX_VERSION_LEN: usize = 64;

/// What this node tells every computer it meets in Identify, so a computer
/// can be judged before anything else is sent to it.
pub fn agent_version() -> String {
    format!("{AGENT_PREFIX}{}", env!("CARGO_PKG_VERSION"))
}

/// The SwarmLLM version an Identify agent version names, if it names one.
pub fn version_in_agent(agent: &str) -> Option<&str> {
    peer_version_name(agent.strip_prefix(AGENT_PREFIX)?)
}

/// A version a peer stated, if it reads as a release name: at most
/// [`MAX_VERSION_LEN`] bytes of ASCII letters, digits, `.`, `-` and `+`,
/// leading with a `major.minor.patch` triple. The one check every path that
/// keeps or shows a peer's version passes it through — Identify's agent
/// ([`version_in_agent`]), a direct capability
/// ([`SharedState::note_peers_own_version`]) and a gossiped one
/// (`update::PeerVersionWatch::observe`, whose newest is shown in the panel and
/// `swarmllm status` as a release to install): a gossiped `0.3.N-` followed by
/// megabytes, or by words of a stranger's choosing, is never kept.
pub fn peer_version_name(version: &str) -> Option<&str> {
    (version.len() <= MAX_VERSION_LEN
        && version
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'+'))
        && version_triple(version).is_some())
    .then_some(version)
}

/// libp2p's own Identify agent, sent unless a build sets one
/// (`libp2p-identify` 0.47: `rust-libp2p/<its version>`) — what every
/// SwarmLLM release before v0.3.271 sent.
const LIBP2P_DEFAULT_AGENT_PREFIX: &str = "rust-libp2p/";

/// The newest release that sent libp2p's own agent: [`agent_version`] landed
/// (e641dd2a) while Cargo.toml read 0.3.270-alpha, and first shipped in
/// v0.3.271-alpha.
const NEWEST_RELEASE_WITHOUT_AN_AGENT_VERSION: &str = "0.3.270-alpha";

/// The newest release a SwarmLLM computer's Identify says it runs: the one
/// its agent names, or — for libp2p's own agent, which every release before
/// v0.3.271 sent — [`NEWEST_RELEASE_WITHOUT_AN_AGENT_VERSION`], the newest
/// such a computer can run. `None` for any other agent. Asked only of a
/// computer that speaks SwarmLLM (`peer_speaks_swarmllm`), on its own
/// authenticated connection, so the only computer an answer can cut off is
/// the one that sent it.
///
/// Without the second half an older release was judged only by the
/// capability it sends DIRECT as it connects, and that message went missing
/// twice: it arrived before Identify and was dropped (#415, 2026-11-06), and
/// it was never sent — an older release sends it only once its first health
/// round has run, so one that connected in its first seconds after a restart
/// sent none, its later ones went by gossip (never read for this,
/// [`SharedState::note_peers_own_version`]), and it stayed connected 12
/// releases behind (2026-11-10, gotcha #1079).
pub fn release_in_agent(agent: &str) -> Option<&str> {
    version_in_agent(agent).or_else(|| {
        agent
            .starts_with(LIBP2P_DEFAULT_AGENT_PREFIX)
            .then_some(NEWEST_RELEASE_WITHOUT_AN_AGENT_VERSION)
    })
}

/// May a computer have other computers run its requests?
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SwarmUse {
    Allowed,
    /// It holds fewer than [`PARTS_TO_USE_THE_SWARM`] parts.
    TooFewParts {
        held: usize,
    },
    /// It runs [`RELEASES_BEHIND_TO_LOSE_USE`] or more releases behind `newest`.
    TooFarBehind {
        running: String,
        newest: String,
    },
    /// It has not said what it shares — no capability on record — and is not
    /// connected here to say it: a computer reaching this node only through a
    /// relay (FUTURE_WORK #403). Never this node's own verdict.
    NotHeardFrom,
}

impl SwarmUse {
    pub fn is_allowed(&self) -> bool {
        matches!(self, Self::Allowed)
    }

    /// One word for the API and the dashboard.
    pub fn key(&self) -> &'static str {
        match self {
            Self::Allowed => "allowed",
            Self::TooFewParts { .. } => "too_few_parts",
            Self::TooFarBehind { .. } => "too_far_behind",
            Self::NotHeardFrom => "not_heard_from",
        }
    }

    /// What this node's owner is told when a request for `model_id` would
    /// need another computer, or `None` when it may use them.
    pub fn refusal(&self, model_id: String) -> Option<SwarmError> {
        match self {
            Self::Allowed => None,
            Self::TooFewParts { held } => Some(SwarmError::TooFewPartsToUseTheSwarm {
                model_id,
                parts_held: *held,
            }),
            Self::TooFarBehind { running, newest } => Some(SwarmError::TooFarBehindToUseTheSwarm {
                model_id,
                running: running.clone(),
                newest: newest.clone(),
            }),
            // Only ever a PEER's verdict: this node always knows what it
            // shares itself ([`SharedState::swarm_use_here`]).
            Self::NotHeardFrom => None,
        }
    }

    /// What a PEER is told when this node will not start its request.
    ///
    /// `ServiceUnavailable`'s shape, like the dispatcher's other refusals: the
    /// coordinator bars this node from the request and re-plans elsewhere,
    /// without a penalty and without retracting what this node holds — the
    /// right reading for a release that judges the peer differently from this
    /// node (it may know a newer release), and the only one an older
    /// coordinator has. The words reach its owner where nothing else serves.
    pub fn peer_refusal(&self) -> String {
        let why = match self {
            Self::Allowed => return String::new(),
            Self::TooFewParts { held } => format!(
                "this machine runs requests for computers that share at least \
                 {PARTS_TO_USE_THE_SWARM} model parts with the swarm, and yours shares {held} — \
                 turn on Auto-Download Models in Settings so it fetches some"
            ),
            Self::TooFarBehind { running, newest } => format!(
                "this machine runs requests for computers at most one release behind, and \
                 yours runs {running} while {newest} is out — update it"
            ),
            Self::NotHeardFrom => format!(
                "this machine runs requests for computers that share at least \
                 {PARTS_TO_USE_THE_SWARM} model parts, and has not yet heard what yours shares — \
                 it reached this machine only through another computer; try again in a few minutes"
            ),
        };
        SwarmError::ServiceUnavailable(why).to_string()
    }
}

/// The version triple of `0.3.270-alpha` (a leading `v` allowed), or `None`
/// for anything else.
fn version_triple(v: &str) -> Option<(u64, u64, u64)> {
    let core = v.trim().trim_start_matches('v').split(['-', '+']).next()?;
    let mut parts = core.split('.');
    let triple = (
        parts.next()?.parse().ok()?,
        parts.next()?.parse().ok()?,
        parts.next()?.parse().ok()?,
    );
    parts.next().is_none().then_some(triple)
}

/// How many releases `running` is behind `newest`: the patch numbers between
/// them within one minor version, 0 when level or ahead, `None` when either is
/// unreadable (then version decides nothing).
///
/// Counts patch NUMBERS, so a number never published (.263, .267) counts as a
/// release — at worst a node one published release behind across such a gap
/// is asked to update a few minutes early.
///
/// **Across a new minor (or major) version, the new series' first release is
/// ONE release** and each of its patches one more — the releases the older
/// series had after `running` are not known here, so this errs toward letting
/// a computer in. It was "infinitely far": every node on 0.3.x would have been
/// refused the moment 0.4.0 was tagged, for the minutes auto-update takes
/// (security review, 2026-11-04).
pub fn releases_behind(running: &str, newest: &str) -> Option<u64> {
    let (r, n) = (version_triple(running)?, version_triple(newest)?);
    Some(if r >= n {
        0
    } else if (r.0, r.1) == (n.0, n.1) {
        n.2 - r.2
    } else {
        n.2.saturating_add(1)
    })
}

/// What this node knows of the releases: the newest its update check found
/// SIGNED (or its own version), and the published releases the check's list
/// named.
#[derive(Clone, Debug, Default)]
pub struct ReleasesKnown {
    newest: String,
    listed: Vec<(u64, u64, u64)>,
}

impl ReleasesKnown {
    pub fn new(newest: &str, listed: &[String]) -> Self {
        Self {
            newest: newest.to_string(),
            listed: listed.iter().filter_map(|v| version_triple(v)).collect(),
        }
    }

    pub fn newest(&self) -> &str {
        &self.newest
    }

    /// How many releases `running` is behind the newest: the PUBLISHED
    /// releases after it, up to the newest — never more than
    /// [`releases_behind`]'s count of version numbers, which it can only
    /// lower (the list is unsigned: a release page that lists less lets more
    /// computers in, never fewer). `None` when either version is unreadable,
    /// and when this node has no list to count (no update check yet, checks
    /// off, GitHub unreachable, the state being written): the numbers alone
    /// count releases never published (.263, .267), so a computer one release
    /// behind across such a gap would have been cut (security review,
    /// 2026-11-04). A node that cannot count judges nobody behind.
    pub fn behind(&self, running: &str) -> Option<u64> {
        let by_number = releases_behind(running, &self.newest)?;
        if by_number == 0 {
            return Some(0);
        }
        if self.listed.is_empty() {
            return None;
        }
        let (r, n) = (version_triple(running)?, version_triple(&self.newest)?);
        let published = self.listed.iter().filter(|v| r < **v && **v <= n).count() as u64;
        Some(by_number.min(published))
    }
}

/// May `incoming` replace the capability `held` for the same peer? Not when it
/// names an OLDER version: a node's version changes only across a restart, and
/// a restart drops its registry entry (`network::manager::connections`), so
/// within one entry's life an older version is a recorded frame played back —
/// which, read by the swarm-use gate, would have every node refuse an honest
/// peer (security review, 2026-11-04). A NEWER version always may. The SAME
/// version over gossip may only when it was built LATER than the one held
/// (`NodeCapability::issued_at_ms`): a replayed frame of this release carried
/// old parts, residency and memory figures that misled routing until the
/// peer's next change or quiet repeat, up to 40 min (#402) — and an equal stamp
/// on gossip is the same frame again, which only a replay delivers (gossipsub
/// drops a repeat it has seen). Sent DIRECT, it is the peer's own word — no
/// third party can send it (the connection's peer is the sender, and the kind
/// is never relayed) — so it may whatever its stamp: a peer whose clock was
/// set back would otherwise be refused for as long as the step, and its
/// catch-up at the next connection puts it right (#402's review). A node
/// predating the stamp sends `0`, and two unstamped ones are taken as before.
/// Asked where a peer's capability is installed (the dispatcher).
pub(crate) fn capability_may_replace(
    held: Option<&crate::types::NodeCapability>,
    incoming: &crate::types::NodeCapability,
    transport: crate::types::MessageTransport,
) -> bool {
    let Some(held) = held else {
        return true;
    };
    if !version_may_replace(Some(held.version.as_str()), &incoming.version) {
        return false;
    }
    crate::update::is_newer_version(&held.version, &incoming.version)
        || transport == crate::types::MessageTransport::Direct
        || (incoming.issued_at_ms == 0 && held.issued_at_ms == 0)
        || incoming.issued_at_ms > held.issued_at_ms
}

/// The stamp a peer's capability is KEPT with: no later than this node's clock
/// plus the gossip gate's [`GOSSIP_AHEAD_SECS`](crate::network::manager::GOSSIP_AHEAD_SECS).
/// Kept as sent, a stamp from a clock an hour fast would refuse the same
/// peer's every capability for that hour once its clock was corrected; held to
/// 5 min ahead here, it refuses them for at most 5 min (#402).
pub(crate) fn issued_at_as_kept(issued_at_ms: u64, now_ms: u64) -> u64 {
    issued_at_ms.min(now_ms.saturating_add(crate::network::manager::GOSSIP_AHEAD_SECS * 1000))
}

/// [`capability_may_replace`] on the two versions.
fn version_may_replace(held: Option<&str>, incoming: &str) -> bool {
    held.is_none_or(|held| !crate::update::is_newer_version(incoming, held))
}

/// The most computers whose capability [`HeardBeforeKnown`] holds.
pub(crate) const MOST_HEARD_BEFORE_KNOWN: usize = 64;
/// How long a held capability stays usable: past the longest quiet repeat (40
/// min, `health::monitor::QuietRepeat`), by when a newer one has been gossiped.
pub(crate) const HEARD_BEFORE_KNOWN_FOR: std::time::Duration =
    std::time::Duration::from_secs(60 * 60);
/// The most one held capability may weigh (its JSON), and all of them: a frame
/// can be gossipsub's whole 4 MiB (`capability_fits` counts list entries, not
/// the names in them), so 64 minted keys held 256 MiB (security review
/// 2026-11-17). `before_identify`'s bounds for the same message.
pub(crate) const HEARD_BEFORE_KNOWN_ONE_BYTES: usize = 1 << 20;
pub(crate) const HEARD_BEFORE_KNOWN_ALL_BYTES: usize = 8 << 20;

/// Capabilities gossiped by computers this node had no entry for (#405).
///
/// A capability is installed only into a computer's registry entry, and a
/// computer this node is not connected to has none until its first relayed body
/// files it (`ensure_relayed_origin_known`, a BLANK entry) — so the capability
/// it had already gossiped was dropped, and its requests were refused as
/// [`SwarmUse::NotHeardFrom`] until its next quiet repeat, up to 40 min. The
/// dispatcher holds the newest per computer here and installs it when that
/// computer next sends from an entry with no capability — before that message
/// is judged. It is exactly what the repeat would install, only sooner: the
/// author's own signed gossip (the installer's sender check), newest frame
/// first by [`capability_may_replace`], so a recording cannot displace a newer
/// frame. Bounded by count and by bytes, aged out at every hold, oldest arrival
/// out first; a key flood only pushes held ones out — the wait before this.
/// Installed only for a computer NOT connected here (the dispatcher's
/// `install_capability_heard_before_known`): a connected one sends its own at
/// Identify, and a held recording installed first would have its own direct
/// frame refused as older (security review 2026-11-17). Prior art: #415's
/// `before_identify`, which holds a catch-up that lands before its Identify.
#[derive(Default)]
pub(crate) struct HeardBeforeKnown {
    by_node: std::collections::HashMap<NodeId, Held>,
    bytes: usize,
}

struct Held {
    cap: crate::types::NodeCapability,
    at: std::time::Instant,
    bytes: usize,
}

impl HeardBeforeKnown {
    pub(crate) fn holds(&self, node: &NodeId) -> bool {
        self.by_node.contains_key(node)
    }

    /// Hold `cap`, gossiped by a computer with no registry entry here.
    pub(crate) fn hold(&mut self, cap: crate::types::NodeCapability, now: std::time::Instant) {
        let bytes = serde_json::to_vec(&cap).map_or(usize::MAX, |b| b.len());
        if bytes > HEARD_BEFORE_KNOWN_ONE_BYTES {
            return;
        }
        let aged: Vec<NodeId> = self
            .by_node
            .iter()
            .filter(|(_, h)| now.saturating_duration_since(h.at) >= HEARD_BEFORE_KNOWN_FOR)
            .map(|(node, _)| node.clone())
            .collect();
        for node in aged {
            self.forget(&node);
        }
        if let Some(held) = self.by_node.get(&cap.node_id) {
            if !capability_may_replace(
                Some(&held.cap),
                &cap,
                crate::types::MessageTransport::Gossip,
            ) {
                return;
            }
            self.forget(&cap.node_id.clone());
        }
        while self.by_node.len() >= MOST_HEARD_BEFORE_KNOWN
            || self.bytes + bytes > HEARD_BEFORE_KNOWN_ALL_BYTES
        {
            let Some(oldest) = self
                .by_node
                .iter()
                .min_by_key(|(_, h)| h.at)
                .map(|(node, _)| node.clone())
            else {
                break;
            };
            self.forget(&oldest);
        }
        self.bytes += bytes;
        self.by_node.insert(
            cap.node_id.clone(),
            Held {
                cap,
                at: now,
                bytes,
            },
        );
    }

    /// Stop holding `node`'s capability.
    pub(crate) fn forget(&mut self, node: &NodeId) {
        if let Some(held) = self.by_node.remove(node) {
            self.bytes -= held.bytes;
        }
    }

    /// The capability held for `node`, if heard within [`HEARD_BEFORE_KNOWN_FOR`];
    /// it is no longer held either way.
    pub(crate) fn take(
        &mut self,
        node: &NodeId,
        now: std::time::Instant,
    ) -> Option<crate::types::NodeCapability> {
        let held = self.by_node.remove(node)?;
        self.bytes -= held.bytes;
        (now.saturating_duration_since(held.at) < HEARD_BEFORE_KNOWN_FOR).then_some(held.cap)
    }
}

/// The one rule, on plain facts.
pub fn verdict(parts_held: usize, running: &str, releases: &ReleasesKnown) -> SwarmUse {
    if let Some(behind) = too_far_behind(running, releases) {
        return behind;
    }
    if parts_held < PARTS_TO_USE_THE_SWARM {
        return SwarmUse::TooFewParts { held: parts_held };
    }
    SwarmUse::Allowed
}

/// The version half of [`verdict`] — the half that also costs a computer its
/// connections ([`SharedState::cut_off_for`]).
fn too_far_behind(running: &str, releases: &ReleasesKnown) -> Option<SwarmUse> {
    releases
        .behind(running)
        .is_some_and(|b| b >= RELEASES_BEHIND_TO_LOSE_USE)
        .then(|| SwarmUse::TooFarBehind {
            running: running.to_string(),
            newest: releases.newest().to_string(),
        })
}

impl SharedState {
    /// The newest release this node knows of — its own, or a newer one its
    /// update check found SIGNED (`UpdateInfo::signature_verified`); never a
    /// peer's claim, never a bare tag (module docs) — with the published
    /// releases the update check listed, which [`ReleasesKnown::behind`]
    /// counts. Never waits: the
    /// network loop asks it; a check writing the state right now reads as
    /// this node's own version and no list, which judges nobody behind.
    pub fn releases_known(&self) -> ReleasesKnown {
        let own = env!("CARGO_PKG_VERSION");
        let Ok(state) = self.events.update_state.try_read() else {
            return ReleasesKnown::new(own, &[]);
        };
        let newest = state
            .update_available
            .as_ref()
            .filter(|info| info.signature_verified)
            .map(|info| info.latest_version.as_str())
            .filter(|latest| crate::update::is_newer_version(own, latest))
            .unwrap_or(own);
        ReleasesKnown::new(newest, &state.releases_listed)
    }

    /// Note the version `node` stated ITSELF: its Identify agent version, or a
    /// capability it sent this node direct (dispatch's `NodeCapabilityUpdate`
    /// arm, only while connected). The newest it stated wins — its version
    /// changes only across a restart, which ends the connection, and the
    /// network manager forgets the note with its last connection
    /// ([`Self::forget_peers_own_version`]). Never a capability gossiped or
    /// stored in the DHT: another node can play an old one back.
    pub fn note_peers_own_version(&self, node: &NodeId, version: &str) {
        if peer_version_name(version).is_none() {
            return;
        }
        self.peers_own_versions
            .entry(node.clone())
            .and_modify(|held| {
                if crate::update::is_newer_version(held, version) {
                    *held = version.to_string();
                }
            })
            .or_insert_with(|| version.to_string());
    }

    /// A capability `node` sent (dispatch, after its sender check), naming `version`:
    /// its version is the node's own word only when it came DIRECT and the
    /// node is connected — a gossiped one may be another node playing an old
    /// one back, and its node stays judged on what it said itself. That
    /// capability is also when this node learns whether the peer takes
    /// manifest digests, so the health monitor is woken to catch a new
    /// connection up on manifests now (`ManifestSync::want_catch_up`).
    pub fn note_capability_heard(
        &self,
        node: &NodeId,
        version: &str,
        transport: crate::types::MessageTransport,
    ) {
        if transport == crate::types::MessageTransport::Direct
            && self.connected_node_ids.contains(node)
        {
            self.note_peers_own_version(node, version);
            self.models.manifest_sync.want_catch_up();
        }
    }

    /// The network manager, on `node`'s last connection closing.
    pub fn forget_peers_own_version(&self, node: &NodeId) {
        self.peers_own_versions.remove(node);
    }

    /// Must this node stop talking to `node`, which says it runs `running`?
    /// `Some(TooFarBehind)` when it is [`RELEASES_BEHIND_TO_LOSE_USE`] or more
    /// published releases behind the newest this node knows. Never a device of
    /// this node's pool — the owner admitted it — and not while the pool state
    /// cannot be read (judged again on the next tick: cutting is the harsh
    /// direction). Never a computer this node bootstraps from
    /// ([`Self::bootstraps_from`]): an anchor whose updater lagged would
    /// otherwise be dropped by every updated computer, and every fresh install
    /// joins through it. Acted on only by the network loop: at Identify, and
    /// every liveness tick over [`Self::peers_own_versions`].
    pub fn cut_off_for(&self, node: &NodeId, running: &str) -> Option<SwarmUse> {
        let releases = self.releases_known();
        let behind = too_far_behind(running, &releases)?;
        if self.bootstraps_from(node) {
            return None;
        }
        match crate::pool::scope::pool_membership(self, node) {
            Some(false) => Some(behind),
            Some(true) | None => None,
        }
    }

    /// Does `node` run `release` or a later one, by the version it last stated
    /// itself? `false` when it has stated none. For what an earlier release
    /// does WRONG with a message it reads: a feature bit says what a peer
    /// understands, and this question ends by itself, once every computer that
    /// ran the earlier release is too far behind to be connected.
    pub fn peer_runs_at_least(&self, node: &NodeId, release: &str) -> bool {
        self.peers_own_versions
            .get(node)
            .is_some_and(|running| releases_behind(running.value(), release) == Some(0))
    }

    /// Is `node` one this node bootstraps from — named by its `/p2p/` id in
    /// the live `network.bootstrap_peers`, which holds the built-in anchor
    /// unless the owner opted out? The id is the connection's authenticated
    /// key, so no other computer can claim it. Bitcoin Core's `noban`
    /// permission for a peer its operator configured, and geth's trusted
    /// nodes, are the precedent.
    pub fn bootstraps_from(&self, node: &NodeId) -> bool {
        self.cfg().network.bootstrap_peers.iter().any(|addr| {
            addr.parse::<libp2p::Multiaddr>()
                .ok()
                .and_then(|addr| crate::network::helpers::target_peer_from_address(&addr))
                .and_then(|peer| crate::network::transport::peer_id_to_node_id(&peer))
                .is_some_and(|id| &id == node)
        })
    }

    /// [`Self::cut_off_for`] on the version `node` last stated itself; `None`
    /// when it has stated none (an older release says it in the capability it
    /// sends as it connects).
    pub fn cut_off_verdict(&self, node: &NodeId) -> Option<SwarmUse> {
        let running = self.peers_own_versions.get(node)?.value().clone();
        self.cut_off_for(node, &running)
    }

    /// May THIS node have other computers run its requests? Read by
    /// `pool::scope::request_scope` (which computers a request may reach) and
    /// the scheduler's up-front refusal, and shown on the dashboard.
    pub fn swarm_use_here(&self) -> SwarmUse {
        verdict(
            self.parts_toward_using_the_swarm(),
            env!("CARGO_PKG_VERSION"),
            &self.releases_known(),
        )
    }

    /// The parts this node shares as its PEERS count them, for its own gate,
    /// its downloads and prune (#518): the larger of its last announcement
    /// and what the registry says it holds of the models it does not
    /// withhold ([`Self::parts_the_next_announcement_lists`]). A part counts
    /// the moment its check passes, because that is when its peers credit it:
    /// the download's `Complete` goes out on gossip and each peer records the
    /// holder on receipt (`dispatch`, `progress_claims_the_peer_holds_it`) —
    /// BitTorrent's HAVE (BEP 3). The gate read the announcement alone and so
    /// refused this node's chats for up to a health round after its second
    /// part landed, while its peers would already have run them (~30 s on
    /// the real swarm, 2026-11-29). Withheld copies count nothing, as in the
    /// announcement: counted, the dashboard said "allowed" while every peer
    /// refused (security review, 2026-11-04). Prune
    /// counts down from this as it gives parts back in a pass, since the
    /// announcement lags until the next health round; a second pass within that
    /// round can read the old announcement and give back one more, which the
    /// next download pass fetches again (review, 2026-11-29).
    pub fn parts_toward_using_the_swarm(&self) -> usize {
        // The announcement itself, never the registry's whole credit, which
        // counts withheld copies.
        let announced = self
            .models
            .own_shard_announce
            .load()
            .as_ref()
            .map_or(0, |announce| announce.shards.len());
        announced.max(self.parts_the_next_announcement_lists())
    }

    /// What the registry credits this node with, on its own word, outside the
    /// models it withholds as another upload — which its announcement leaves
    /// out, so peers credit them nothing (`note_canonical_holding`). Counted,
    /// a node holding one good part and one withheld copy fetched nothing and
    /// stayed refused until the copy was replaced (review, 2026-11-29).
    fn parts_the_next_announcement_lists(&self) -> usize {
        let me = self.identity.node_id();
        self.model_registry
            .shards_for_node(me)
            .into_iter()
            .filter(|part| {
                self.model_registry.holder_on_its_word(part, me)
                    && !self.model_registry.model_is_withheld(&part.model_id)
            })
            .count()
    }

    /// How many more parts this node must share before other computers run its
    /// requests — what the download pass fetches past the replica target, the
    /// ring and the use rule, and prune never gives back (#518). A part being
    /// written now counts as held, so a second pass does not fetch another in
    /// its place.
    pub fn parts_short_of_using_the_swarm(&self) -> usize {
        PARTS_TO_USE_THE_SWARM.saturating_sub(
            self.parts_toward_using_the_swarm()
                .saturating_add(self.models.shard_download_claims.len()),
        )
    }

    /// This node's verdict as the dashboard shows it, in BOTH stats payloads
    /// (`GET /api/admin/stats` and the WebSocket tick): why chats cannot use
    /// other computers, and what lifts it.
    pub fn swarm_use_json(&self) -> serde_json::Value {
        let held = self.parts_toward_using_the_swarm();
        let running = env!("CARGO_PKG_VERSION");
        let releases = self.releases_known();
        let verdict = verdict(held, running, &releases);
        // Only where the verdict does not already say so from a signed release.
        let unconfirmed_newest = match &verdict {
            SwarmUse::TooFarBehind { .. } => None,
            _ => self.release_peers_run_unconfirmed(),
        };
        serde_json::json!({
            "verdict": verdict.key(),
            "parts_held": held,
            "parts_needed": PARTS_TO_USE_THE_SWARM,
            "running": running,
            "newest": releases.newest(),
            "releases_behind": releases.behind(running),
            "unconfirmed_newest": unconfirmed_newest,
            "auto_manage": self.models.auto_manage_enabled.load(std::sync::atomic::Ordering::Relaxed),
        })
    }

    /// A release [`RELEASES_BEHIND_TO_LOSE_USE`] or more ahead of this one that
    /// several computers this node reached say they run, while this node's OWN
    /// update check cannot vouch either way — it never ran (`updates.mode =
    /// "off"`) or its last attempt failed. For DISPLAY only, beside the
    /// verdict: the peers' word is self-attested, so it never moves
    /// [`Self::releases_known`] or what this node may do.
    ///
    /// Without it a computer whose check does not run is cut off by every peer
    /// and never told: its panel read "Solo" for ten hours while each computer
    /// it reached disconnected it (`f56aa4ca`, 2026-12-07). A check that DID
    /// succeed is the better word and wins — so test nodes running a number
    /// nobody published cannot tell a healthy node it is out of date.
    ///
    /// Prior art: Bitcoin Core warns "unknown new rules activated" when the
    /// blocks its peers mine signal a deployment it does not know — a node
    /// learning from the network that it is outdated — and removed its looser
    /// "Unknown block versions being mined" warning (PR #15471) because
    /// miners' stray version bits raised false alarms; EIP-2124's fork id lets
    /// an Ethereum node tell "local needs update" from "remote is stale" at the
    /// handshake. Taken: the network's word, several peers, never one; the
    /// false-alarm lesson is why this node's own successful check overrides it.
    pub fn release_peers_run_unconfirmed(&self) -> Option<String> {
        let Ok(update) = self.events.update_state.try_read() else {
            return None;
        };
        if update.last_checked.is_some() && update.last_error.is_none() {
            return None;
        }
        drop(update);
        let newest = self.events.peer_versions.lock().newest_several_run()?;
        releases_behind(env!("CARGO_PKG_VERSION"), &newest)
            .is_some_and(|behind| behind >= RELEASES_BEHIND_TO_LOSE_USE)
            .then_some(newest)
    }

    /// May `peer` have THIS node run a request it starts? Asked by the
    /// dispatcher for every request that starts here (`admits_a_new_request`,
    /// a tensor-parallel layer's prompt pass) and shown in the peer list.
    ///
    /// A device of this node's pool always may — the owner admitted it. A
    /// peer with no capability on record is judged by [`Self::unheard`].
    pub fn swarm_use_of_peer(&self, peer: &NodeId) -> SwarmUse {
        match self.peer_registry.get(peer) {
            Some(entry) => self.swarm_use_of_entry(&entry),
            None => self.unheard(peer),
        }
    }

    /// A computer that has not said what it shares. CONNECTED, it may: a
    /// released node sends its capability as it connects, so the silence is
    /// the moments before that arrives — and a program that never sends it is
    /// the modified build the gate does not stop (module docs). NOT
    /// connected, it may not ([`SwarmUse::NotHeardFrom`]) until its capability
    /// arrives: such a computer reaches this node only through a relay, whose
    /// registry entry starts with none (`ensure_relayed_origin_known`), and a
    /// node this one cut off for its release loses its entry with the
    /// connection — so "unknown" was "allowed" for exactly the computers the
    /// gate refuses (FUTURE_WORK #403). The wait ends by itself: a gossiped
    /// capability is installed into the relayed origin's entry (dispatch's
    /// `NodeCapabilityUpdate` arm), at most `QuietRepeat`'s 40 min away. A
    /// coordinator's registry drops a computer with its connection
    /// (`handle_connection_closed`), so an honest one asks this node while
    /// not connected to it only across a dropped connection or a relay, and
    /// a refusal costs it a re-plan without a penalty. go-libp2p reasons the
    /// same way about a relayed connection: "limited", and no protocol runs
    /// over one it did not opt in to (`WithAllowLimitedConn`, go-libp2p-swarm
    /// #236); Saltzer and Schroeder's fail-safe default.
    ///
    /// A chained prompt pass naming such a coordinator is the one exception,
    /// decided where the pass is judged (`layer_forward::swarm_use_of_forward`):
    /// the hop that handed it on judged that coordinator by this same rule,
    /// where it advertises `features::JUDGES_THE_COORDINATOR`, so its word is
    /// taken — a holder reached only through a relay hears from no coordinator.
    ///
    /// THIS node may — `pool_membership` counts it its own pool's device: a
    /// split that starts and finishes here hands its last prompt pass back
    /// naming it as the coordinator (`layer_forward::judged_as`), and it is in
    /// no registry and connected to nobody as itself.
    fn unheard(&self, peer: &NodeId) -> SwarmUse {
        if crate::pool::scope::is_pool_member(self, peer) || self.connected_node_ids.contains(peer)
        {
            SwarmUse::Allowed
        } else {
            SwarmUse::NotHeardFrom
        }
    }

    /// Test fixture: this node announced [`PARTS_TO_USE_THE_SWARM`] parts, so
    /// it may use the swarm. The routing tests build a node holding nothing to
    /// plan its work onto peers; the gate has tests of its own.
    #[cfg(test)]
    pub(crate) fn shares_enough_to_use_the_swarm(&self) {
        self.announces_parts_for_the_swarm_use_gate(PARTS_TO_USE_THE_SWARM);
    }

    /// Test fixture: this node announced `parts` parts of a model nothing else
    /// in the test knows — what the peers credit it, and so what its own
    /// downloads and prune count toward the gate (#518).
    #[cfg(test)]
    pub(crate) fn announces_parts_for_the_swarm_use_gate(&self, parts: usize) {
        let model = crate::types::ModelId("shared-for-the-swarm-use-gate".into());
        let announce = crate::model::manifest::shard_announce(
            &self.model_registry,
            self.identity.node_id().clone(),
            (0..parts as u32)
                .map(|index| crate::types::ShardId {
                    model_id: model.clone(),
                    index,
                })
                .collect(),
            Vec::new(),
        );
        self.models
            .own_shard_announce
            .store(Some(std::sync::Arc::new(announce)));
    }

    /// [`Self::swarm_use_of_peer`] for a registry entry already in hand — the
    /// peer list builds its rows while iterating the registry, where a second
    /// lookup could wait on a writer behind the iterator's own lock.
    pub fn swarm_use_of_entry(&self, peer: &crate::types::PeerInfo) -> SwarmUse {
        if crate::pool::scope::is_pool_member(self, &peer.node_id) {
            return SwarmUse::Allowed;
        }
        match peer.capability.as_ref() {
            // Its parts as its parts lists recorded (#91 (2j)) — sent beside
            // its capability on every connection (#359), and the only figure
            // once a later release sends the capability's own list empty.
            Some(c) => verdict(
                self.model_registry.parts_credited_to(&peer.node_id),
                &c.version,
                &self.releases_known(),
            ),
            None => self.unheard(&peer.node_id),
        }
    }
}

/// Every release number of `newest`'s series up to it: the list an update
/// check keeps where no number was skipped.
#[cfg(test)]
pub(crate) fn every_release_of_the_series_up_to(newest: &str) -> Vec<String> {
    let (major, minor, patch) = version_triple(newest).expect("a version");
    (0..=patch)
        .map(|p| format!("{major}.{minor}.{p}-alpha"))
        .collect()
}

/// Has `state` know every release of this build's series up to this one, as
/// its update check would list them — without a list nobody is judged.
#[cfg(test)]
pub(crate) fn list_every_release_up_to_this_one(state: &SharedState) {
    state
        .events
        .update_state
        .try_write()
        .expect("nothing else holds a test's update state")
        .releases_listed = every_release_of_the_series_up_to(env!("CARGO_PKG_VERSION"));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a node knows whose update check listed every release number of
    /// the newest's series, up to it.
    fn known(newest: &str) -> ReleasesKnown {
        ReleasesKnown::new(newest, &every_release_of_the_series_up_to(newest))
    }

    /// This build's version with its patch number moved by `delta`.
    fn own_patch(delta: i64) -> String {
        let (major, minor, patch) = version_triple(env!("CARGO_PKG_VERSION")).unwrap();
        format!("{major}.{minor}.{}-alpha", patch as i64 + delta)
    }

    /// A node whose update check has listed nothing yet.
    fn unlisted_state() -> std::sync::Arc<SharedState> {
        let dir = tempfile::tempdir().unwrap().keep();
        let (state, _, _) = SharedState::new(
            crate::config::Config::default(),
            crate::identity::Identity::generate(),
            crate::storage::db::Database::open(&dir).unwrap(),
            std::sync::Arc::new(tokio::sync::Mutex::new(
                crate::inference::executor::ModelExecutor::new(),
            )),
            None,
        );
        state
    }

    /// A node whose update check listed every release up to this build's.
    fn state() -> std::sync::Arc<SharedState> {
        let state = unlisted_state();
        list_every_release_up_to_this_one(&state);
        state
    }

    async fn make_pool_member(state: &SharedState, member: &NodeId) {
        use crate::pool::types::{PoolMembership, PoolState};
        *state.credits.pool_state.write().await = Some(PoolState {
            pool_id: NodeId([0xC0; 32]),
            name: "home".into(),
            created_at: chrono::Utc::now(),
            owner_signature: vec![],
            members: vec![PoolMembership {
                node_id: member.clone(),
                credits_contributed: 0,
                joined_at: chrono::Utc::now(),
                acceptance_signature: vec![],
                invitation_id: uuid::Uuid::new_v4(),
                invitation_expires_at: chrono::Utc::now(),
                device_name: None,
                last_seen: None,
                online: false,
                device_stats: None,
            }],
            shard_pins: Default::default(),
            total_lifetime_credits: 0,
            member_credit_split_pct: 0,
            generation: 0,
        });
    }

    /// **Behind is counted in PUBLISHED releases** where the update check
    /// listed them: .263 and .267 were never published, so a computer on .266
    /// when .268 came out was ONE release behind, not two — and the list can
    /// only lower the count of numbers, never raise it.
    #[test]
    fn a_release_number_never_published_does_not_count_as_a_release() {
        let listed: Vec<String> = [
            "0.3.268-alpha",
            "0.3.266-alpha",
            "0.3.265-alpha",
            "0.3.264-alpha",
        ]
        .map(String::from)
        .to_vec();
        let known = ReleasesKnown::new("0.3.268-alpha", &listed);
        assert_eq!(
            known.behind("0.3.266-alpha"),
            Some(1),
            "only .268 came after"
        );
        assert_eq!(known.behind("0.3.265-alpha"), Some(2));
        assert_eq!(known.behind("0.3.268-alpha"), Some(0));
        // No list, nothing to count: the numbers alone would have called .266
        // two behind. Level is level either way.
        let unlisted = ReleasesKnown::new("0.3.268-alpha", &[]);
        assert_eq!(unlisted.behind("0.3.266-alpha"), None);
        assert_eq!(unlisted.behind("0.3.260-alpha"), None);
        assert_eq!(unlisted.behind("0.3.268-alpha"), Some(0));
        assert!(verdict(5, "0.3.260-alpha", &unlisted).is_allowed());
        // A list naming releases past the newest, or more than the numbers
        // allow, never raises the count.
        let padded: Vec<String> = ["0.3.270-alpha", "0.3.269-alpha", "0.3.268-alpha"]
            .map(String::from)
            .to_vec();
        assert_eq!(
            ReleasesKnown::new("0.3.269-alpha", &padded).behind("0.3.268-alpha"),
            Some(1)
        );
        assert!(verdict(5, "0.3.266-alpha", &known).is_allowed());
    }

    #[test]
    fn this_build_names_its_release_in_identify_and_older_ones_do_not() {
        assert_eq!(
            version_in_agent(&agent_version()),
            Some(env!("CARGO_PKG_VERSION"))
        );
        assert_eq!(
            version_in_agent("rust-libp2p/0.47.0"),
            None,
            "v0.3.270 and older"
        );
        assert_eq!(version_in_agent("swarmllm/not-a-version"), None);
        assert_eq!(
            version_in_agent(&format!("swarmllm/1.2.3-{}", "x".repeat(80))),
            None
        );
    }

    /// **An older release is judged at Identify too** (gotcha #1079): its
    /// libp2p agent names no release, so it runs v0.3.270 at most — two or
    /// more behind once v0.3.272 is out, cut before its first message. The
    /// 0.3.268 computer that connected in its first seconds after a restart
    /// sent no direct capability and stayed connected 7.5 h, 12 behind.
    #[test]
    fn an_older_release_is_judged_by_the_libp2p_agent_it_sends() {
        assert_eq!(
            release_in_agent(&agent_version()),
            Some(env!("CARGO_PKG_VERSION"))
        );
        assert_eq!(
            release_in_agent("rust-libp2p/0.47.0"),
            Some("0.3.270-alpha"),
            "what every release before v0.3.271 sends"
        );
        assert_eq!(release_in_agent("go-libp2p/0.33.0"), None);
        assert_eq!(release_in_agent(""), None);
        assert_eq!(release_in_agent("swarmllm/not-a-version"), None);
        // The newest it can be: never judged further behind than that.
        assert_eq!(known("0.3.271-alpha").behind("0.3.270-alpha"), Some(1));
        assert_eq!(known("0.3.280-alpha").behind("0.3.270-alpha"), Some(10));
        let peer = NodeId([0x44; 32]);
        let running = release_in_agent("rust-libp2p/0.47.0").unwrap();
        assert_eq!(
            state().cut_off_for(&peer, running).map(|v| v.key()),
            Some("too_far_behind"),
            "this build is v0.3.272 or newer"
        );
    }

    /// **Two releases behind costs a computer its connections; one behind
    /// keeps them** — and a device of this node's pool is never cut off.
    #[tokio::test]
    async fn a_computer_two_releases_behind_is_cut_off_and_a_pool_device_never_is() {
        let peer = NodeId([0x42; 32]);
        assert!(
            unlisted_state()
                .cut_off_for(&peer, &own_patch(-5))
                .is_none(),
            "a node that has not listed the releases judges nobody"
        );
        let state = state();
        assert!(
            state.cut_off_for(&peer, &own_patch(-1)).is_none(),
            "one behind"
        );
        assert!(state.cut_off_for(&peer, &own_patch(0)).is_none());
        assert_eq!(
            state.cut_off_for(&peer, &own_patch(-2)).map(|v| v.key()),
            Some("too_far_behind")
        );
        assert!(state.cut_off_for(&peer, "unreadable").is_none());
        make_pool_member(&state, &peer).await;
        assert!(
            state.cut_off_for(&peer, &own_patch(-5)).is_none(),
            "a pool device"
        );
        // While the pool state is being written, nobody is cut: that is the
        // harsh direction, judged again on the next tick.
        let stranger = NodeId([0x43; 32]);
        let writing = state.credits.pool_state.write().await;
        assert!(state.cut_off_for(&stranger, &own_patch(-5)).is_none());
        drop(writing);
        assert!(state.cut_off_for(&stranger, &own_patch(-5)).is_some());
    }

    /// **A computer this node bootstraps from is never cut off** — an anchor
    /// whose updater lagged two releases would be dropped by every updated
    /// computer, and fresh installs join through it. Named by its `/p2p/` id
    /// in the live bootstrap list; any other computer is judged as before.
    #[test]
    fn a_computer_this_node_bootstraps_from_is_never_cut_off() {
        let anchor_id = crate::identity::Identity::generate().node_id().clone();
        let anchor_peer = crate::network::transport::node_id_to_peer_id(&anchor_id).unwrap();
        let mut config = crate::config::Config::default();
        config.network.bootstrap_peers =
            vec![format!("/dns4/anchor.example/tcp/8810/p2p/{anchor_peer}")];
        let dir = tempfile::tempdir().unwrap().keep();
        let (state, _, _) = SharedState::new(
            config,
            crate::identity::Identity::generate(),
            crate::storage::db::Database::open(&dir).unwrap(),
            std::sync::Arc::new(tokio::sync::Mutex::new(
                crate::inference::executor::ModelExecutor::new(),
            )),
            None,
        );
        list_every_release_up_to_this_one(&state);
        assert!(state.bootstraps_from(&anchor_id));
        assert!(
            state.cut_off_for(&anchor_id, &own_patch(-5)).is_none(),
            "the anchor, five releases behind"
        );
        let stranger = NodeId([0x44; 32]);
        assert!(!state.bootstraps_from(&stranger));
        assert!(state.cut_off_for(&stranger, &own_patch(-5)).is_some());
    }

    /// **Only a computer's own word on its release decides** — a capability
    /// it sent DIRECT while connected, never one gossiped (a recording another
    /// node can play back); the newest it stated wins, and the note goes with
    /// its last connection.
    #[test]
    fn a_computer_is_judged_on_the_release_it_stated_itself() {
        use crate::types::MessageTransport::{Direct, Gossip};
        let state = state();
        let peer = NodeId([0x44; 32]);
        state.note_capability_heard(&peer, &own_patch(-3), Direct);
        assert!(
            state.cut_off_verdict(&peer).is_none(),
            "not connected: nothing noted"
        );
        state.connected_node_ids.insert(peer.clone());
        state.note_capability_heard(&peer, &own_patch(-3), Gossip);
        assert!(
            state.cut_off_verdict(&peer).is_none(),
            "gossiped: nothing noted"
        );
        state.note_capability_heard(&peer, &own_patch(-3), Direct);
        assert!(
            state.cut_off_verdict(&peer).is_some(),
            "its own word, three behind"
        );
        state.note_peers_own_version(&peer, &own_patch(0));
        assert!(
            state.cut_off_verdict(&peer).is_none(),
            "the newest it stated wins"
        );
        state.note_peers_own_version(&peer, &own_patch(-3));
        assert!(
            state.cut_off_verdict(&peer).is_none(),
            "an older one never replaces it"
        );
        state.forget_peers_own_version(&peer);
        assert!(state.peers_own_versions.is_empty());
    }

    #[tokio::test]
    async fn a_peer_runs_a_release_only_on_its_own_word() {
        let state = state();
        let peer = NodeId([9u8; 32]);
        assert!(!state.peer_runs_at_least(&peer, "0.3.359"), "it said none");
        for (running, at_least) in [
            ("0.3.358-alpha", false),
            ("0.3.359-alpha", true),
            ("0.4.0", true),
        ] {
            state
                .peers_own_versions
                .insert(peer.clone(), running.to_string());
            assert_eq!(state.peer_runs_at_least(&peer, "0.3.359"), at_least);
        }
    }

    #[test]
    fn releases_behind_counts_patch_numbers_within_a_minor_version() {
        assert_eq!(releases_behind("0.3.268-alpha", "0.3.270-alpha"), Some(2));
        assert_eq!(releases_behind("0.3.269-alpha", "0.3.270-alpha"), Some(1));
        assert_eq!(releases_behind("0.3.270-alpha", "0.3.270-alpha"), Some(0));
        assert_eq!(releases_behind("0.3.271-alpha", "0.3.270-alpha"), Some(0));
        assert_eq!(releases_behind("v0.3.268-alpha", "v0.3.270-alpha"), Some(2));
        // A new series: its first release is one, each patch one more.
        assert_eq!(releases_behind("0.3.270-alpha", "0.4.0-alpha"), Some(1));
        assert_eq!(releases_behind("0.3.270-alpha", "0.4.1-alpha"), Some(2));
        assert_eq!(releases_behind("0.3.270-alpha", "1.0.0"), Some(1));
        assert_eq!(releases_behind("", "0.3.270-alpha"), None);
        assert_eq!(releases_behind("custom", "0.3.270-alpha"), None);
    }

    #[test]
    fn a_computer_two_releases_behind_may_not_use_the_swarm_and_one_behind_may() {
        // The Russian node of 2026-11-04: v0.3.268 with v0.3.270 out.
        assert_eq!(
            verdict(40, "0.3.268-alpha", &known("0.3.270-alpha")),
            SwarmUse::TooFarBehind {
                running: "0.3.268-alpha".into(),
                newest: "0.3.270-alpha".into()
            }
        );
        assert!(verdict(40, "0.3.269-alpha", &known("0.3.270-alpha")).is_allowed());
    }

    #[test]
    fn a_part_counts_toward_the_gate_the_moment_it_lands_unless_withheld() {
        let state = state();
        state.announces_parts_for_the_swarm_use_gate(1);
        assert_eq!(state.swarm_use_here(), SwarmUse::TooFewParts { held: 1 });
        // Two parts land and pass their checks before the next announcement:
        // the peers credit them from the downloads' `Complete`, so does this
        // node's own gate (it waited out a health round, 2026-11-29).
        let landed = crate::types::ModelId("landed-before-the-announcement".into());
        let me = state.identity.node_id().clone();
        for index in 0..2 {
            state.model_registry.record_shard_holder(
                crate::types::ShardId {
                    model_id: landed.clone(),
                    index,
                },
                me.clone(),
            );
        }
        assert!(state.swarm_use_here().is_allowed());
        assert_eq!(state.swarm_use_json()["parts_held"], 2);
        // A copy withheld as another upload is in no announcement, and no
        // peer credits it.
        state.model_registry.set_model_withheld(&landed, true);
        assert_eq!(state.swarm_use_here(), SwarmUse::TooFewParts { held: 1 });
        assert_eq!(state.swarm_use_json()["parts_held"], 1);
    }

    #[test]
    fn a_computer_must_share_two_parts_to_use_the_swarm() {
        assert_eq!(
            verdict(0, "0.3.270-alpha", &known("0.3.270-alpha")),
            SwarmUse::TooFewParts { held: 0 }
        );
        assert_eq!(
            verdict(1, "0.3.270-alpha", &known("0.3.270-alpha")),
            SwarmUse::TooFewParts { held: 1 }
        );
        assert!(verdict(2, "0.3.270-alpha", &known("0.3.270-alpha")).is_allowed());
    }

    #[test]
    fn a_new_minor_version_does_not_cut_off_every_computer_on_the_last_one() {
        // A mistyped or premature 0.4.0 tag, or the honest first release of a
        // series: one release behind, not refused.
        assert!(verdict(5, "0.3.270-alpha", &known("0.4.0-alpha")).is_allowed());
        assert!(!verdict(5, "0.3.270-alpha", &known("0.4.1-alpha")).is_allowed());
    }

    #[test]
    fn a_capability_naming_an_older_version_never_replaces_a_newer_one() {
        let held = Some("0.3.271-alpha");
        // A frame recorded before the peer updated, played back.
        assert!(!version_may_replace(held, "0.3.270-alpha"));
        assert!(version_may_replace(held, "0.3.271-alpha"));
        assert!(version_may_replace(held, "0.3.272-alpha"));
        assert!(version_may_replace(None, "0.3.270-alpha"));
    }

    fn heard(node: u8, issued_at_ms: u64) -> crate::types::NodeCapability {
        serde_json::from_value(serde_json::json!({
            "node_id": vec![node; 32],
            "ram_total_mb": 0,
            "ram_available_mb": 0,
            "disk_available_mb": 0,
            "bandwidth_mbps": 0.0,
            "hosted_shards": [],
            "max_contribution": "Moderate",
            "uptime_seconds": 0,
            "version": "0.3.295-alpha",
            "issued_at_ms": issued_at_ms,
        }))
        .expect("a capability as a peer sends it")
    }

    /// #405: the newest frame per computer is held, a recording never displaces
    /// it, and a held one is handed out once, within the hour.
    #[test]
    fn a_capability_heard_before_its_computer_is_known_is_held_newest_first() {
        let now = std::time::Instant::now();
        let mut held = HeardBeforeKnown::default();
        held.hold(heard(1, 2_000), now);
        held.hold(heard(1, 1_000), now);
        let node = heard(1, 0).node_id;
        assert_eq!(held.take(&node, now).map(|c| c.issued_at_ms), Some(2_000));
        assert!(held.take(&node, now).is_none(), "handed out once");
        held.hold(heard(1, 3_000), now);
        assert!(
            held.take(&node, now + HEARD_BEFORE_KNOWN_FOR).is_none(),
            "an hour old"
        );
    }

    /// Bounded by count, the oldest arrival out.
    #[test]
    fn the_capabilities_held_are_bounded_oldest_out() {
        let start = std::time::Instant::now();
        let mut held = HeardBeforeKnown::default();
        for n in 0..=MOST_HEARD_BEFORE_KNOWN {
            held.hold(
                heard(n as u8, 1),
                start + std::time::Duration::from_millis(n as u64),
            );
        }
        assert_eq!(held.by_node.len(), MOST_HEARD_BEFORE_KNOWN);
        assert!(
            held.take(&heard(0, 0).node_id, start).is_none(),
            "the oldest went"
        );
        assert!(held.take(&heard(1, 0).node_id, start).is_some());
    }

    /// Bounded by bytes too, and aged out whenever one is held — a minted key
    /// never sends again, so waiting for its `take` kept it for good (security
    /// review 2026-11-17).
    #[test]
    fn the_capabilities_held_are_bounded_by_bytes_and_age() {
        let start = std::time::Instant::now();
        let mut held = HeardBeforeKnown::default();
        let mut big = heard(1, 1);
        big.region = Some("m".repeat(1_200_000));
        held.hold(big, start);
        assert!(held.by_node.is_empty(), "past the bound for one");
        held.hold(heard(2, 1), start);
        held.hold(heard(3, 1), start + HEARD_BEFORE_KNOWN_FOR);
        assert!(
            !held.holds(&heard(2, 0).node_id),
            "aged out by the next hold"
        );
        assert!(held.holds(&heard(3, 0).node_id));
        assert_eq!(held.bytes, serde_json::to_vec(&heard(3, 1)).unwrap().len());
    }

    /// #402: a capability of the version held arriving on gossip is installed
    /// only when it was built later than the held one — a replayed frame of
    /// this release is not — while one sent direct (the peer's own word) and a
    /// newer version always are, and two from a node predating the stamp (it
    /// sends none: `0`) are taken as before.
    #[test]
    fn a_capability_built_before_the_one_held_never_replaces_it() {
        let cap = |version: &str, issued_at_ms: Option<u64>| -> crate::types::NodeCapability {
            let mut sent = serde_json::json!({
                "node_id": vec![7u8; 32],
                "ram_total_mb": 0,
                "ram_available_mb": 0,
                "disk_available_mb": 0,
                "bandwidth_mbps": 0.0,
                "hosted_shards": [],
                "max_contribution": "Moderate",
                "uptime_seconds": 0,
                "version": version,
            });
            if let Some(at) = issued_at_ms {
                sent["issued_at_ms"] = at.into();
            }
            serde_json::from_value(sent).expect("a capability as a peer sends it")
        };
        use crate::types::MessageTransport::{Direct, Gossip};
        let held = cap("0.3.277-alpha", Some(2_000));
        let may = |incoming| capability_may_replace(Some(&held), &incoming, Gossip);
        assert!(!may(cap("0.3.277-alpha", Some(1_999))), "played back");
        assert!(
            !may(cap("0.3.277-alpha", Some(2_000))),
            "the same frame again on gossip is a replay"
        );
        assert!(may(cap("0.3.277-alpha", Some(2_001))), "built later");
        // The peer's own word, whatever its stamp — a clock set back (review).
        assert!(capability_may_replace(
            Some(&held),
            &cap("0.3.277-alpha", Some(1_000)),
            Direct
        ));
        assert!(
            !capability_may_replace(Some(&held), &cap("0.3.276-alpha", Some(9_999)), Direct),
            "an older version even direct"
        );
        assert!(
            may(cap("0.3.278-alpha", Some(5))),
            "a newer version, whatever its stamp"
        );
        assert!(
            !may(cap("0.3.276-alpha", Some(9_999))),
            "an older version, whatever its stamp"
        );
        assert!(
            !may(cap("0.3.277-alpha", None)),
            "this version always stamps"
        );
        let older_peer = cap("0.3.276-alpha", None);
        assert_eq!(older_peer.issued_at_ms, 0);
        assert!(
            capability_may_replace(Some(&older_peer), &cap("0.3.276-alpha", None), Gossip),
            "an older node's gossip is taken as before"
        );
        assert!(capability_may_replace(
            None,
            &cap("0.3.277-alpha", Some(1)),
            Gossip
        ));
    }

    /// #402: a stamp from a clock far ahead is kept at most the gossip gate's
    /// 5 min past ours, so once that clock is set right the peer's next
    /// capability is refused for at most 5 min, not for as long as it was fast.
    #[test]
    fn a_stamp_far_ahead_is_kept_at_most_five_minutes_past_our_clock() {
        let now = 1_800_000_000_000u64;
        assert_eq!(issued_at_as_kept(now - 60_000, now), now - 60_000);
        assert_eq!(issued_at_as_kept(now + 60_000, now), now + 60_000);
        assert_eq!(issued_at_as_kept(now + 3_600_000, now), now + 300_000);
        assert_eq!(issued_at_as_kept(u64::MAX, u64::MAX - 1), u64::MAX);
    }

    #[test]
    fn an_unreadable_version_is_judged_on_its_parts_alone() {
        assert!(verdict(5, "", &known("0.3.270-alpha")).is_allowed());
        assert!(!verdict(0, "", &known("0.3.270-alpha")).is_allowed());
    }

    #[test]
    fn a_peer_is_told_in_the_words_its_coordinator_reads_as_cannot_serve() {
        // `router::message_means_peer_cannot_serve` keys on this prefix: the
        // coordinator re-plans elsewhere, no penalty, no retraction.
        let prefix = SwarmError::ServiceUnavailable(String::new()).to_string();
        for refused in [
            SwarmUse::TooFewParts { held: 0 },
            SwarmUse::TooFarBehind {
                running: "0.3.268-alpha".into(),
                newest: "0.3.270-alpha".into(),
            },
            SwarmUse::NotHeardFrom,
        ] {
            assert!(refused.peer_refusal().starts_with(prefix.trim_end()));
            assert!(
                refused.peer_refusal().len() > prefix.len(),
                "{refused:?} says why"
            );
        }
    }

    /// The registry entry a relayed origin gets (`ensure_relayed_origin_known`):
    /// known by key, nothing said.
    fn entry_with_nothing_said(node: &NodeId) -> crate::types::PeerInfo {
        crate::types::PeerInfo {
            node_id: node.clone(),
            addresses: vec![],
            capability: None,
            last_seen: chrono::Utc::now(),
            latency_ms: None,
            trust_score: 0.5,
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

    /// **A computer that has said nothing of what it shares may use the swarm
    /// only while connected** (FUTURE_WORK #403). A relayed request's origin
    /// is registered with no capability, and a computer cut off here loses its
    /// entry with its connection — both read "allowed", so either had its
    /// requests run here through a relay that had not judged it.
    #[tokio::test]
    async fn a_computer_not_heard_from_may_use_the_swarm_only_while_connected() {
        let state = state();
        let relayed = NodeId([0x45; 32]);
        assert_eq!(
            state.swarm_use_of_peer(&relayed),
            SwarmUse::NotHeardFrom,
            "cut off here: its entry went with its connection"
        );
        state
            .peer_registry
            .insert(relayed.clone(), entry_with_nothing_said(&relayed));
        assert_eq!(
            state.swarm_use_of_peer(&relayed),
            SwarmUse::NotHeardFrom,
            "a relayed origin's entry"
        );
        assert_eq!(SwarmUse::NotHeardFrom.key(), "not_heard_from");
        assert!(
            SwarmUse::NotHeardFrom.refusal("m".into()).is_none(),
            "never this node's owner's"
        );
        // Connected, its capability is on its way (sent as it connects).
        state.connected_node_ids.insert(relayed.clone());
        assert!(state.swarm_use_of_peer(&relayed).is_allowed());
        // This node, named as the coordinator of its own split's last pass —
        // its own pool's device (`pool_membership`), never refused.
        assert!(
            state
                .swarm_use_of_peer(state.identity.node_id())
                .is_allowed(),
            "a split that starts and finishes here"
        );
        // A device of this node's pool may, connected or not, entry or not.
        let device = NodeId([0x46; 32]);
        make_pool_member(&state, &device).await;
        assert!(state.swarm_use_of_peer(&device).is_allowed());
        state
            .peer_registry
            .insert(device.clone(), entry_with_nothing_said(&device));
        assert!(state.swarm_use_of_peer(&device).is_allowed());
    }

    /// A computer whose own update check cannot vouch is told when the
    /// computers it reached run a release two or more ahead — on the word of
    /// two, never one, never a release only one ahead — and a check that DID
    /// succeed is the better word and silences it. `f56aa4ca` was cut off
    /// for ten hours while its panel read "Solo" (2026-12-07).
    #[test]
    fn a_computer_whose_check_cannot_vouch_hears_from_two_peers_that_it_is_behind() {
        let state = state();
        // Two strangers gossiping a release name with a megabyte after it, or
        // words after it, are never kept, let alone shown as one to install.
        let padded = format!("{}-{}", own_patch(3), "A".repeat(1 << 20));
        let worded = format!("{} visit example.com", own_patch(3));
        for (n, junk) in [(4, &padded), (5, &padded), (6, &worded), (7, &worded)] {
            state.events.note_peer_version(&NodeId([n; 32]), junk);
        }
        assert_eq!(
            state.release_peers_run_unconfirmed(),
            None,
            "a version no release could be named"
        );
        let ahead = own_patch(2);
        state.events.note_peer_version(&NodeId([1; 32]), &ahead);
        assert_eq!(
            state.release_peers_run_unconfirmed(),
            None,
            "one computer's word"
        );
        state
            .events
            .note_peer_version(&NodeId([2; 32]), &own_patch(1));
        assert_eq!(
            state.release_peers_run_unconfirmed(),
            None,
            "the second computer runs a release only one ahead"
        );
        state.events.note_peer_version(&NodeId([3; 32]), &ahead);
        assert_eq!(state.release_peers_run_unconfirmed(), Some(ahead.clone()));
        assert_eq!(state.swarm_use_json()["unconfirmed_newest"], ahead.as_str());
        // A check that failed still cannot vouch.
        {
            let mut update = state.events.update_state.try_write().unwrap();
            update.last_checked = Some(chrono::Utc::now().to_rfc3339());
            update.last_error = Some("GitHub API returned 503".into());
        }
        assert_eq!(state.release_peers_run_unconfirmed(), Some(ahead));
        // One that succeeded, and found nothing newer, wins over the peers.
        state.events.update_state.try_write().unwrap().last_error = None;
        assert_eq!(state.release_peers_run_unconfirmed(), None);
        assert!(state.swarm_use_json()["unconfirmed_newest"].is_null());
    }
}
