//! Shared reqwest client factory — and the one place offline mode's switch
//! reaches this node's own HTTP (#564).
//!
//! Centralizes the `Client::builder()...build().unwrap_or_else(Client::new)`
//! pattern so fallback behavior and default configuration stay consistent.
//!
//! **Every client this node builds resolves names through
//! [`OfflineGated`].** With "Local network only" on (`pool.offline_mode`),
//! libp2p's transport refuses an internet address before a byte is sent
//! (`network::transport::OfflineGate`, #468), but reqwest is not libp2p: the
//! update check, the GitHub star count, the country lookup, Hugging Face and
//! the cloud providers each reached the internet with the switch on, because
//! none of them asked it. The gate sits here, where every client is built,
//! rather than in each of them — the choke point, so a client added later is
//! gated without knowing it. Guards: `no_client_picks_its_own_resolver`,
//! `every_client_is_built_here`.
//!
//! A URL written with an address never reaches a resolver: a REDIRECT to one
//! is judged by the client's redirect policy, which is the gate's
//! ([`redirects_under_the_gate`]); one a caller writes is judged where it is
//! written (`api::openai::peer_forward::peer_http_url` takes a required
//! `Reach`; a cloud provider's own address — a custom `base_url` — is never
//! asked while the switch is on: `providers::cloud_refused_for`, the catalog
//! refresh and the health check each stand aside first).
//!
//! What it cannot see: an HTTP proxy configured on the machine is resolved in
//! the target's place; a keep-alive connection opened before the switch may
//! carry one more request within reqwest's idle window, and a transfer
//! already running when the switch is turned on runs to its end; and a name
//! with a local suffix (`.local`, `.internal`) is handed to the machine's own
//! resolver, which may ask a DNS server upstream — what comes back is still
//! held to this network's addresses.
//!
//! Prior art: go-libp2p's `ConnectionGater` (asked for every address before a
//! dial) is the transport half's; for HTTP, reqwest's own `dns_resolver` hook
//! (`ClientBuilder::dns_resolver`, reqwest 0.12) is the one place every
//! connection's address passes through.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

/// Whether offline mode is on now, as one reading.
type Switch = Arc<dyn Fn() -> bool + Send + Sync>;

/// Where offline mode is read from by code with no `SharedState` in hand:
/// registered once by the daemon ([`read_offline_mode_from`]), read at every
/// lookup. Unregistered (a unit test, the CLI) it reads as off.
static OFFLINE_SWITCH: std::sync::OnceLock<Box<dyn Fn() -> bool + Send + Sync>> =
    std::sync::OnceLock::new();

/// Tell this module where offline mode lives. The daemon calls it once, with
/// a reading of `SharedState::credits.offline_mode`; a second call is ignored
/// (one process, one switch).
pub fn read_offline_mode_from(switch: impl Fn() -> bool + Send + Sync + 'static) {
    let _ = OFFLINE_SWITCH.set(Box::new(switch));
}

/// Is "Local network only" on now? The answer for code that holds no
/// `SharedState` — the update loop, a URL-building helper.
pub fn offline_now() -> bool {
    OFFLINE_SWITCH.get().is_some_and(|switch| switch())
}

/// What a lookup offline mode stopped fails with — said as the switch, so a
/// log or an error shown to the owner names why, not "dns error".
#[derive(Debug, thiserror::Error)]
#[error(
    "local network only: {0} is on the internet, and this computer connects only to computers \
     on its own network"
)]
pub struct OfflineRefusal(pub String);

/// A name that resolves without asking the internet: `localhost` and the
/// suffixes reserved for a machine or its own network — `.localhost`
/// (RFC 6761, answered by the machine), `.local` (mDNS, RFC 6762, asked on the
/// link), `.home.arpa` (RFC 8375) and `.internal` (ICANN, 2024). Any other name
/// is refused BEFORE it is looked up, as the transport refuses one: the
/// lookup itself leaves the machine. An address written as a name is judged
/// as the address.
fn name_stays_on_this_network(host: &str) -> bool {
    let host = host.trim_end_matches('.').to_ascii_lowercase();
    if let Ok(ip) = host.trim_matches(['[', ']']).parse::<std::net::IpAddr>() {
        return !crate::pool::invite::ip_is_internet_reachable(ip);
    }
    host == "localhost"
        || [".localhost", ".local", ".home.arpa", ".internal"]
            .iter()
            .any(|suffix| host.ends_with(suffix))
}

/// Look a name up as reqwest's default resolver does (`getaddrinfo` on a
/// blocking thread, port 0 for reqwest to fill in). Shared by the system
/// resolver and the providers' private-address filter.
pub(crate) async fn look_up(host: String) -> std::io::Result<Vec<SocketAddr>> {
    tokio::task::spawn_blocking(move || {
        std::net::ToSocketAddrs::to_socket_addrs(&(host.as_str(), 0u16)).map(|it| it.collect())
    })
    .await
    .unwrap_or_else(|join_err| {
        Err(std::io::Error::other(format!(
            "DNS resolver task panicked: {join_err}"
        )))
    })
}

/// The machine's own resolver — what reqwest asks when a client names none.
pub(crate) struct SystemResolver;

impl reqwest::dns::Resolve for SystemResolver {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        let host = name.as_str().to_string();
        Box::pin(async move {
            let addrs = look_up(host).await.map_err(|e| Box::new(e) as BoxError)?;
            Ok(Box::new(addrs.into_iter()) as reqwest::dns::Addrs)
        })
    }
}

type BoxError = Box<dyn std::error::Error + Send + Sync>;

/// Offline mode's gate around a client's resolver (#564). Off, it is the
/// inner resolver and nothing else. On, a name outside this network is
/// refused unasked, and any internet address the inner resolver returns is
/// dropped — a refusal when none is left. The switch is read at every
/// lookup, so turning it on or off applies to the next connection.
pub(crate) struct OfflineGated<R> {
    inner: R,
    offline: Switch,
}

impl<R> OfflineGated<R> {
    fn new(inner: R, offline: Switch) -> Self {
        Self { inner, offline }
    }
}

impl<R: reqwest::dns::Resolve> reqwest::dns::Resolve for OfflineGated<R> {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        if !(self.offline)() {
            return self.inner.resolve(name);
        }
        let host = name.as_str().to_string();
        if !name_stays_on_this_network(&host) {
            tracing::debug!(%host, "local network only: a lookup of an internet name refused");
            return Box::pin(async move { Err(Box::new(OfflineRefusal(host)) as BoxError) });
        }
        let lookup = self.inner.resolve(name);
        Box::pin(async move {
            let kept: Vec<SocketAddr> = lookup
                .await?
                .filter(|addr| !crate::pool::invite::ip_is_internet_reachable(addr.ip()))
                .collect();
            if kept.is_empty() {
                return Err(Box::new(OfflineRefusal(host)) as BoxError);
            }
            Ok(Box::new(kept.into_iter()) as reqwest::dns::Addrs)
        })
    }
}

/// Build a reqwest client with caller-supplied configuration.
///
/// Applies the given closure to a fresh `ClientBuilder`, then falls back to
/// the default client if the builder fails (rare — usually a TLS backend
/// initialization error). Prefer this over direct `reqwest::Client::builder()`
/// so the fallback, the defaults and offline mode's gate stay uniform across
/// the codebase. A client that needs a resolver of its own passes it to
/// [`build_client_resolving_with`] — never `.dns_resolver` in the closure,
/// which the gate set after it would replace.
pub fn build_client<F>(configure: F) -> reqwest::Client
where
    F: FnOnce(reqwest::ClientBuilder) -> reqwest::ClientBuilder,
{
    build_client_resolving_with(SystemResolver, configure)
}

/// [`build_client`] with a resolver of the caller's own (the providers'
/// private-address filter), still behind offline mode's gate.
pub fn build_client_resolving_with<R, F>(resolver: R, configure: F) -> reqwest::Client
where
    R: reqwest::dns::Resolve + 'static,
    F: FnOnce(reqwest::ClientBuilder) -> reqwest::ClientBuilder,
{
    build_gated(resolver, Arc::new(offline_now), configure)
}

/// The one construction, with the switch as an argument so a test can hold it.
fn build_gated<R, F>(resolver: R, offline: Switch, configure: F) -> reqwest::Client
where
    R: reqwest::dns::Resolve + 'static,
    F: FnOnce(reqwest::ClientBuilder) -> reqwest::ClientBuilder,
{
    let gate = Arc::new(OfflineGated::new(resolver, offline.clone()));
    configure(reqwest::Client::builder())
        .dns_resolver(gate.clone())
        .redirect(redirects_under_the_gate(offline.clone()))
        .build()
        // The caller's configuration failed: the gate alone. `Client::new()`
        // is reached only where that fails too, and it panics there (no TLS
        // backend), so no client leaves here without the gate.
        .unwrap_or_else(|_| {
            reqwest::Client::builder()
                .dns_resolver(gate)
                .redirect(redirects_under_the_gate(offline))
                .build()
                .unwrap_or_else(|_| reqwest::Client::new())
        })
}

/// Redirects under the gate (#564). A `Location` written with an address
/// never meets a resolver — hyper connects to a literal directly — so a
/// computer this node may reach offline (a pool device on a VPN, a `.local`
/// box) could send a request on to the internet with a redirect. While the
/// switch is on, one to a host outside this network is refused here, by the
/// rule the resolver applies to names; otherwise reqwest's own default
/// (at most 10), which no client here changes (`every_client_is_built_here`).
fn redirects_under_the_gate(offline: Switch) -> reqwest::redirect::Policy {
    reqwest::redirect::Policy::custom(move |attempt| {
        if offline() {
            let host = attempt.url().host_str().unwrap_or_default().to_string();
            if !name_stays_on_this_network(&host) {
                tracing::debug!(%host, "local network only: a redirect to the internet refused");
                return attempt.error(OfflineRefusal(host));
            }
        }
        reqwest::redirect::Policy::default().redirect(attempt)
    })
}

/// What a request that failed met, down to its cause, on one line.
///
/// `reqwest` prints "error sending request for url (…)" and leaves the reason —
/// a name that was not found, a refused connection, a certificate — to
/// `source()`. Every log and message that printed the error alone said only
/// that: a tester's machine failed its update checks for ten minutes after each
/// start, and its log could not say at what (FUTURE_WORK #803). The address is
/// cut to its host: a download's redirect carries a signed query.
///
/// Prior art: anyhow's `{:#}` prints the same chain.
pub fn why_it_failed(e: &reqwest::Error) -> String {
    let mut said = e.to_string();
    if let Some(url) = e.url() {
        let host = url.host_str().unwrap_or("an address without a host");
        said = said.replace(&format!(" for url ({url})"), &format!(" ({host})"));
    }
    let mut cause = std::error::Error::source(e);
    while let Some(c) = cause {
        let c_said = c.to_string();
        // Some layers repeat the one below them word for word.
        if !said.ends_with(&c_said) {
            said.push_str(": ");
            said.push_str(&c_said);
        }
        cause = c.source();
    }
    said
}

/// Convenience: client with only a total-request timeout.
pub fn client_with_timeout(timeout: Duration) -> reqwest::Client {
    build_client(|b| b.timeout(timeout))
}

#[cfg(test)]
mod tests {
    use super::*;
    use reqwest::dns::Resolve;
    use std::str::FromStr;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    /// A resolver that answers from a fixed list and counts what it was asked.
    struct Fixed {
        addrs: Vec<SocketAddr>,
        asked: Arc<AtomicUsize>,
    }

    impl Resolve for Fixed {
        fn resolve(&self, _name: reqwest::dns::Name) -> reqwest::dns::Resolving {
            self.asked.fetch_add(1, Ordering::SeqCst);
            let addrs = self.addrs.clone();
            Box::pin(async move { Ok(Box::new(addrs.into_iter()) as reqwest::dns::Addrs) })
        }
    }

    fn gated(addrs: &[&str], on: &Arc<AtomicBool>) -> (OfflineGated<Fixed>, Arc<AtomicUsize>) {
        let asked = Arc::new(AtomicUsize::new(0));
        let switch = on.clone();
        let gate = OfflineGated::new(
            Fixed {
                addrs: addrs.iter().map(|a| a.parse().unwrap()).collect(),
                asked: asked.clone(),
            },
            Arc::new(move || switch.load(Ordering::SeqCst)),
        );
        (gate, asked)
    }

    async fn resolve(gate: &OfflineGated<Fixed>, host: &str) -> Result<Vec<SocketAddr>, String> {
        gate.resolve(reqwest::dns::Name::from_str(host).unwrap())
            .await
            .map(|a| a.collect())
            .map_err(|e| e.to_string())
    }

    /// `reqwest` prints none of this: "error sending request for url (…)" was
    /// all a tester's log could say of ten minutes of failures (#803).
    #[tokio::test]
    async fn a_failed_request_names_its_cause_and_not_its_signed_address() {
        struct NoSuchName;
        impl Resolve for NoSuchName {
            fn resolve(&self, _name: reqwest::dns::Name) -> reqwest::dns::Resolving {
                Box::pin(async { Err("the lookup got no answer".into()) })
            }
        }
        let client = build_gated(NoSuchName, Arc::new(|| false), |b| b);
        let e = client
            .get("https://files.example.com/part?signature=hush")
            .send()
            .await
            .unwrap_err();
        assert!(
            !e.to_string().contains("no answer"),
            "reqwest says it now: {e}"
        );
        let why = why_it_failed(&e);
        assert!(why.contains("the lookup got no answer"), "{why}");
        assert!(why.contains("(files.example.com)"), "{why}");
        assert!(!why.contains("hush"), "{why}");

        // A port nobody listens on: bound, then let go.
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .and_then(|l| l.local_addr())
            .unwrap()
            .port();
        let url = format!("http://127.0.0.1:{port}/");
        let e = client.get(url).send().await.unwrap_err();
        let why = why_it_failed(&e);
        assert!(why.contains("os error"), "{why}");
    }

    /// Offline, an internet name is refused BEFORE it is looked up: the
    /// lookup itself would leave the machine.
    #[tokio::test]
    async fn offline_an_internet_name_is_refused_before_it_is_looked_up() {
        let on = Arc::new(AtomicBool::new(true));
        let (gate, asked) = gated(&["140.82.112.5:0"], &on);
        let refused = resolve(&gate, "api.github.com").await.unwrap_err();
        assert!(refused.contains("local network only"), "{refused}");
        assert_eq!(asked.load(Ordering::SeqCst), 0, "the name was looked up");
    }

    /// Offline, a name of the machine or its network still resolves, and an
    /// internet address among its answers is dropped.
    #[tokio::test]
    async fn offline_a_local_name_resolves_to_its_local_addresses_only() {
        let on = Arc::new(AtomicBool::new(true));
        let (gate, _) = gated(&["192.168.1.5:0", "8.8.8.8:0"], &on);
        for host in [
            "nas.local",
            "printer.home.arpa",
            "box.internal",
            "localhost",
        ] {
            assert_eq!(
                resolve(&gate, host).await.unwrap(),
                vec!["192.168.1.5:0".parse::<SocketAddr>().unwrap()],
                "{host}"
            );
        }
        let (only_public, _) = gated(&["8.8.8.8:0"], &on);
        assert!(resolve(&only_public, "odd.local").await.is_err());
    }

    /// Off, the gate is the inner resolver: every name asked, every answer kept.
    #[tokio::test]
    async fn online_the_gate_changes_nothing() {
        let on = Arc::new(AtomicBool::new(false));
        let (gate, asked) = gated(&["140.82.112.5:0", "192.168.1.5:0"], &on);
        assert_eq!(resolve(&gate, "api.github.com").await.unwrap().len(), 2);
        assert_eq!(asked.load(Ordering::SeqCst), 1);
    }

    /// The switch is read at every lookup, not when the client was built.
    #[tokio::test]
    async fn the_switch_is_read_at_every_lookup() {
        let on = Arc::new(AtomicBool::new(false));
        let (gate, _) = gated(&["140.82.112.5:0"], &on);
        assert!(resolve(&gate, "api.github.com").await.is_ok());
        on.store(true, Ordering::SeqCst);
        assert!(resolve(&gate, "api.github.com").await.is_err());
        on.store(false, Ordering::SeqCst);
        assert!(resolve(&gate, "api.github.com").await.is_ok());
    }

    #[test]
    fn an_address_written_as_a_name_is_judged_as_the_address() {
        assert!(name_stays_on_this_network("192.168.1.5"));
        assert!(name_stays_on_this_network("100.101.102.103"));
        assert!(name_stays_on_this_network("[fd00::1]"));
        assert!(!name_stays_on_this_network("8.8.8.8"));
        assert!(!name_stays_on_this_network("huggingface.co"));
        assert!(!name_stays_on_this_network("local"));
        assert!(name_stays_on_this_network("LocalHost."));
    }

    /// A real client from the factory, offline: its request fails with the
    /// switch's own refusal, before anything is looked up or dialled.
    #[tokio::test]
    async fn a_client_from_the_factory_is_refused_offline() {
        let asked = Arc::new(AtomicUsize::new(0));
        let client = build_gated(
            Fixed {
                addrs: vec!["93.184.216.34:0".parse().unwrap()],
                asked: asked.clone(),
            },
            Arc::new(|| true),
            |b| b.timeout(Duration::from_secs(5)),
        );
        let err = client
            .get("http://example.com/")
            .send()
            .await
            .expect_err("an internet name was reached offline");
        let mut source: Option<&(dyn std::error::Error + 'static)> = Some(&err);
        let mut refused = false;
        while let Some(e) = source {
            refused |= e.downcast_ref::<OfflineRefusal>().is_some();
            source = e.source();
        }
        assert!(refused, "the request failed for another reason: {err:?}");
        assert_eq!(asked.load(Ordering::SeqCst), 0);
    }

    /// A redirect to an address skips every resolver, so the redirect policy
    /// is the gate's (#564): offline, a local server's redirect to the
    /// internet is refused in the switch's words, never dialled; one that
    /// stays on this network is followed.
    #[tokio::test]
    async fn offline_a_redirect_to_an_internet_address_is_refused() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    return;
                };
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 4096];
                    let n = socket.read(&mut buf).await.unwrap_or(0);
                    let asked = String::from_utf8_lossy(&buf[..n]).to_string();
                    let reply = if asked.starts_with("GET /out ") {
                        // TEST-NET-3: never routed, so a dial would time out.
                        "HTTP/1.1 302 Found\r\nLocation: http://203.0.113.9:9/\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_string()
                    } else if asked.starts_with("GET /home ") {
                        format!("HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:{port}/here\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                    } else {
                        "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok"
                            .to_string()
                    };
                    let _ = socket.write_all(reply.as_bytes()).await;
                });
            }
        });
        let client = build_gated(SystemResolver, Arc::new(|| true), |b| {
            b.connect_timeout(Duration::from_secs(2))
        });
        // THE CONTROL: a redirect that stays on this computer is followed.
        let home = client
            .get(format!("http://127.0.0.1:{port}/home"))
            .send()
            .await
            .expect("a local redirect is followed offline");
        assert_eq!(home.url().path(), "/here");

        let err = client
            .get(format!("http://127.0.0.1:{port}/out"))
            .send()
            .await
            .expect_err("a redirect to the internet was followed offline");
        let mut source: Option<&(dyn std::error::Error + 'static)> = Some(&err);
        let mut refused = false;
        while let Some(e) = source {
            refused |= e.downcast_ref::<OfflineRefusal>().is_some();
            source = e.source();
        }
        assert!(refused, "the redirect failed for another reason: {err:?}");
    }

    /// Production source: each file up to its first `#[cfg(test)] mod`. Cut
    /// at the first `#[cfg(test)]` of any kind, a test-only field (update.rs)
    /// hid most of a file from both guards (security review, 2026-12-07).
    fn production_sources() -> Vec<(std::path::PathBuf, String)> {
        let mut out = Vec::new();
        let mut stack = vec![std::path::PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/src"
        ))];
        while let Some(dir) = stack.pop() {
            for entry in std::fs::read_dir(&dir).unwrap().flatten() {
                let path = entry.path();
                if path.is_dir() {
                    stack.push(path);
                } else if path.extension().is_some_and(|e| e == "rs")
                    && !path.file_name().is_some_and(|n| n == "tests.rs")
                {
                    let text = std::fs::read_to_string(&path).unwrap();
                    let cut = text
                        .match_indices("#[cfg(test)]")
                        .find(|(at, tag)| text[at + tag.len()..].trim_start().starts_with("mod "))
                        .map_or(text.len(), |(at, _)| at);
                    out.push((path, text[..cut].to_string()));
                }
            }
        }
        out
    }

    /// A client choosing its own resolver inside `build_client`'s closure
    /// would have it replaced by the gate (and a filter like the providers'
    /// lost), and one built outside would skip the gate: a resolver of its
    /// own goes through `build_client_resolving_with`.
    #[test]
    fn no_client_picks_its_own_resolver() {
        for (path, text) in production_sources() {
            if path.ends_with("src/http.rs") {
                continue;
            }
            assert!(
                !text.contains(".dns_resolver("),
                "{} sets a resolver of its own: pass it to `http::build_client_resolving_with`",
                path.display()
            );
        }
    }

    /// Every client the daemon builds comes from this module, so offline
    /// mode's gate is on all of them. The CLI is another process, talking to
    /// this node or run by the person at the machine.
    #[test]
    fn every_client_is_built_here() {
        for (path, text) in production_sources() {
            let shown = path.display().to_string();
            if path.ends_with("src/http.rs") || shown.contains("/src/cli/") {
                continue;
            }
            let code = text
                .lines()
                .filter(|l| !l.trim_start().starts_with("//"))
                .collect::<Vec<_>>()
                .join("\n");
            for builder in ["Client::builder(", "reqwest::Client::new(", "reqwest::get("] {
                assert!(
                    !code.contains(builder),
                    "{shown} builds a client outside `crate::http` (`{builder}`), past offline mode's gate"
                );
            }
            // The redirect policy is the gate's too: one set in a client's
            // closure would replace it.
            assert!(
                !code.contains(".redirect(reqwest::redirect::Policy"),
                "{shown} sets a redirect policy of its own, which the gate's replaces"
            );
        }
    }
}
