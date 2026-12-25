// Copyright 2020 Parity Technologies (UK) Ltd.
//
// Permission is hereby granted, free of charge, to any person obtaining a
// copy of this software and associated documentation files (the "Software"),
// to deal in the Software without restriction, including without limitation
// the rights to use, copy, modify, merge, publish, distribute, sublicense,
// and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
// OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
// FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
// DEALINGS IN THE SOFTWARE.

mod connecting;
mod stream;

use std::{
    pin::Pin,
    task::{Context, Poll},
};

pub use connecting::Connecting;
use futures::{future::BoxFuture, FutureExt};
use libp2p_core::muxing::{StreamMuxer, StreamMuxerEvent};
pub use stream::Stream;

use crate::{ConnectionError, Error};

/// State for a single opened QUIC connection.
pub struct Connection {
    /// Underlying connection.
    connection: quinn::Connection,
    /// Future for accepting a new incoming bidirectional stream.
    incoming: Option<
        BoxFuture<'static, Result<(quinn::SendStream, quinn::RecvStream), quinn::ConnectionError>>,
    >,
    /// Future for opening a new outgoing bidirectional stream.
    outgoing: Option<
        BoxFuture<'static, Result<(quinn::SendStream, quinn::RecvStream), quinn::ConnectionError>>,
    >,
    /// Future to wait for the connection to be closed.
    closing: Option<BoxFuture<'static, quinn::ConnectionError>>,
}

impl Connection {
    /// Build a [`Connection`] from raw components.
    ///
    /// This function assumes that the [`quinn::Connection`] is completely fresh and none of
    /// its methods has ever been called. Failure to comply might lead to logic errors and panics.
    fn new(connection: quinn::Connection) -> Self {
        live()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(connection.stable_id(), connection.clone());
        Self {
            connection,
            incoming: None,
            outgoing: None,
            closing: None,
        }
    }
}

/// SwarmLLM patch (FUTURE_WORK #642): every connection this transport has open,
/// by quinn's `stable_id`, so the node can read each one's path figures — lost
/// packets, round trip, congestion window — without a handle of its own.
///
/// Added in [`Connection::new`], removed in its `Drop`, so the clone kept here
/// lives exactly as long as libp2p's muxer. quinn 0.11 has no weak handle, and
/// a clone held anywhere else would keep a connection libp2p let go of open.
fn live() -> &'static std::sync::Mutex<std::collections::HashMap<usize, quinn::Connection>> {
    static LIVE: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<usize, quinn::Connection>>,
    > = std::sync::OnceLock::new();
    LIVE.get_or_init(Default::default)
}

impl Drop for Connection {
    fn drop(&mut self) {
        live()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(&self.connection.stable_id());
    }
}

/// One open connection's path figures, as quinn counts them
/// (`quinn::ConnectionStats::path`): what was sent, what its loss detection
/// declared lost, how many times it cut its window, and its round trip now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PathSnapshot {
    /// quinn's id for the connection, unique while it is open.
    pub id: usize,
    /// The other end's address.
    pub remote: std::net::SocketAddr,
    /// Packets sent on the path.
    pub sent_packets: u64,
    /// Packets loss detection declared lost — each one a resend, and where it
    /// was a burst's last, a wait for the probe timeout.
    pub lost_packets: u64,
    /// Times the congestion controller cut its window for a loss.
    pub congestion_events: u64,
    /// The smoothed round trip now.
    pub rtt: std::time::Duration,
    /// The least round trip seen.
    pub least_rtt: std::time::Duration,
    /// The congestion window now, in bytes.
    pub cwnd: u64,
    /// Packets sent only to carry a second copy of a small message's data.
    pub copied_packets: u64,
    /// Packets in a thousand lost lately.
    pub lost_per_mille: u32,
}

/// The path figures of every connection open now (SwarmLLM patch, #642).
/// The stats are read outside the registry's lock: a connection's own state
/// lock is taken by `stats`, and the registry must not wait on it.
pub fn path_snapshots() -> Vec<PathSnapshot> {
    let open: Vec<quinn::Connection> = live()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .values()
        .cloned()
        .collect();
    open.iter()
        .map(|connection| {
            let path = connection.stats().path;
            PathSnapshot {
                id: connection.stable_id(),
                remote: connection.remote_address(),
                sent_packets: path.sent_packets,
                lost_packets: path.lost_packets,
                congestion_events: path.congestion_events,
                rtt: path.rtt,
                least_rtt: path.min_rtt,
                cwnd: path.cwnd,
                copied_packets: path.copied_packets,
                lost_per_mille: (path.lost_share * 1000.0).round() as u32,
            }
        })
        .collect()
}

impl StreamMuxer for Connection {
    type Substream = Stream;
    type Error = Error;

    fn poll_inbound(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Result<Self::Substream, Self::Error>> {
        let this = self.get_mut();

        let incoming = this.incoming.get_or_insert_with(|| {
            let connection = this.connection.clone();
            async move { connection.accept_bi().await }.boxed()
        });

        let (send, recv) = futures::ready!(incoming.poll_unpin(cx)).map_err(ConnectionError)?;
        this.incoming.take();
        let stream = Stream::new(send, recv);
        Poll::Ready(Ok(stream))
    }

    fn poll_outbound(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Result<Self::Substream, Self::Error>> {
        let this = self.get_mut();

        let outgoing = this.outgoing.get_or_insert_with(|| {
            let connection = this.connection.clone();
            async move { connection.open_bi().await }.boxed()
        });

        let (send, recv) = futures::ready!(outgoing.poll_unpin(cx)).map_err(ConnectionError)?;
        this.outgoing.take();
        let stream = Stream::new(send, recv);
        Poll::Ready(Ok(stream))
    }

    fn poll(
        self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
    ) -> Poll<Result<StreamMuxerEvent, Self::Error>> {
        // TODO: If connection migration is enabled (currently disabled) address
        // change on the connection needs to be handled.
        Poll::Pending
    }

    fn poll_close(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        let this = self.get_mut();

        let closing = this.closing.get_or_insert_with(|| {
            this.connection.close(From::from(0u32), &[]);
            let connection = this.connection.clone();
            async move { connection.closed().await }.boxed()
        });

        match futures::ready!(closing.poll_unpin(cx)) {
            // Expected error given that `connection.close` was called above.
            quinn::ConnectionError::LocallyClosed => {}
            error => return Poll::Ready(Err(Error::Connection(ConnectionError(error)))),
        };

        Poll::Ready(Ok(()))
    }
}

/// SwarmLLM patch: a connection runs the congestion controller its `Config`
/// names (`config::Congestion`) — asked of the live quinn connection.
#[cfg(all(test, feature = "tokio"))]
mod congestion_tests {
    use futures::{future, StreamExt};
    use libp2p_core::{
        transport::{DialOpts, ListenerId, PortUse, TransportEvent},
        Endpoint, Transport,
    };

    use crate::{Config, Congestion, GenTransport};

    async fn dialled_with(congestion: Congestion) -> super::Connection {
        let transport = || {
            let keypair = libp2p_identity::Keypair::generate_ed25519();
            GenTransport::<crate::tokio::Provider>::new(
                Config::new(&keypair).congestion(congestion),
            )
            .boxed()
        };
        let mut listener = transport();
        let mut dialer = transport();
        listener
            .listen_on(
                ListenerId::next(),
                "/ip4/127.0.0.1/udp/0/quic-v1".parse().unwrap(),
            )
            .unwrap();
        let addr = match listener.next().await {
            Some(TransportEvent::NewAddress { listen_addr, .. }) => listen_addr,
            e => panic!("{e:?}"),
        };
        let accepted = async {
            let (upgrade, _) = listener.select_next_some().await.into_incoming().unwrap();
            upgrade.await.unwrap()
        };
        let dial = dialer
            .dial(
                addr,
                DialOpts {
                    role: Endpoint::Dialer,
                    port_use: PortUse::Reuse,
                },
            )
            .unwrap();
        let dialled = async {
            match future::select(dial, dialer.next()).await {
                future::Either::Left((Ok((_, connection)), _)) => connection,
                future::Either::Left((Err(e), _)) => panic!("dial failed: {e}"),
                future::Either::Right(_) => panic!("the dialer's transport ended first"),
            }
        };
        let ((_, _accepted), connection) = future::join(accepted, dialled).await;
        connection
    }

    fn runs<T: 'static>(connection: &super::Connection) -> bool {
        connection
            .connection
            .congestion_state()
            .into_any()
            .is::<T>()
    }

    /// SwarmLLM patch (#642): an open connection's path figures can be read,
    /// and one libp2p dropped is forgotten — the registry keeps no connection
    /// open past its muxer. Matched by id AND address: a freed connection's
    /// id can be another's in a parallel test.
    #[tokio::test]
    async fn an_open_connection_is_read_and_a_dropped_one_forgotten() {
        let connection = dialled_with(Congestion::Bbr).await;
        let key = (
            connection.connection.stable_id(),
            connection.connection.remote_address(),
        );
        let listed = |key: (usize, std::net::SocketAddr)| {
            super::path_snapshots()
                .into_iter()
                .any(|p| (p.id, p.remote) == key)
        };
        assert!(listed(key), "an open connection is listed");
        drop(connection);
        assert!(!listed(key), "a dropped connection is forgotten");
    }

    #[tokio::test]
    async fn a_connection_runs_the_congestion_controller_its_config_names() {
        let bbr = dialled_with(Congestion::Bbr).await;
        assert!(runs::<quinn::congestion::Bbr>(&bbr), "Congestion::Bbr did not run BBR");
        let cubic = dialled_with(Congestion::Cubic).await;
        assert!(runs::<quinn::congestion::Cubic>(&cubic), "the default is not quinn's Cubic");
    }
}
