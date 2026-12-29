//! How a QUIC connection of ours sends, measured without the product (`docs/DIAGNOSTICS.md`
//! § "Is the transport pacing a split's bursts?"). Every message opens a NEW bidirectional
//! stream, as libp2p request-response opens one per request, and waits for a 64-byte answer.
//! `line.sh` puts a router with a short queue between the two ends; `sweep.sh` compares builds.
//!
//!   server                                               the far end; writes its certificate to $CERT
//!   pieces <bytes> <every ms> <secs> <small> <every ms>  messages at a pace, small ones beside them
//!   bulk <secs> <small> <every ms>                       one stream that never stops, small ones beside
//!   once <bytes> <n>                                     one message on each of n new connections
//!   warm <bytes> <every ms> <n> <long>                   n messages, then a long one, on one connection
//!
//! `AT` is the server's address. `CC=cubic` runs Cubic, anything else BBR as the product does.
//! `PROMPT=<bytes>` sends one message of that size before `pieces`, as a split's prompt pass is.
//! `EVERY=<secs>` prints what went through in each such stretch (`STEP` of `line.sh` changes the line meanwhile).
//! It runs the vendored quinn-proto; to measure another, change the `[patch]` in Cargo.toml.
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use quinn::{Connection, Endpoint, ServerConfig, TransportConfig};
use rustls::pki_types::{CertificateDer, PrivateKeyDer};

/// What the messages answered since the last line of the timeline took.
static ANSWERED: Mutex<Vec<f64>> = Mutex::new(Vec::new());

/// Sends one message and returns the milliseconds until its answer.
async fn message(conn: Connection, bytes: usize) -> f64 {
    let start = Instant::now();
    let (mut send, mut recv) = conn.open_bi().await.unwrap();
    send.write_all(&vec![1u8; bytes]).await.unwrap();
    send.finish().unwrap();
    recv.read_to_end(1024).await.unwrap();
    let ms = start.elapsed().as_secs_f64() * 1000.0;
    ANSWERED.lock().unwrap().push(ms);
    ms
}

/// Prints, every `secs`, what the connection sent, its window and what its messages took.
fn timeline(conn: Connection, secs: u64) {
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(Duration::from_secs(secs));
        tick.tick().await;
        let (mut at, mut sent) = (0, 0);
        loop {
            tick.tick().await;
            let stats = conn.stats();
            at += secs;
            println!(
                "  {at:>3} s: {:>5.1} Mbit/s sent | window {} kB | round trip {:.0} ms | {}",
                (stats.udp_tx.bytes - sent) as f64 * 8e-6 / secs as f64,
                stats.path.cwnd / 1000,
                stats.path.rtt.as_secs_f64() * 1000.0,
                spread(std::mem::take(&mut *ANSWERED.lock().unwrap())),
            );
            sent = stats.udp_tx.bytes;
        }
    });
}

/// The median and the 95th percentile.
fn spread(mut times: Vec<f64>) -> String {
    if times.is_empty() {
        return "none".into();
    }
    times.sort_by(f64::total_cmp);
    let at = |p: f64| times[((times.len() - 1) as f64 * p) as usize];
    format!(
        "p50 {:.0} p95 {:.0} ms (n {})",
        at(0.5),
        at(0.95),
        times.len()
    )
}

fn lost(conn: &Connection) -> f64 {
    let path = conn.stats().path;
    100.0 * path.lost_packets as f64 / path.sent_packets.max(1) as f64
}

async fn serve(at: SocketAddr, cert_file: &str, transport: Arc<TransportConfig>) {
    let cert = rcgen::generate_simple_self_signed(vec!["localhost".into()]).unwrap();
    let der = CertificateDer::from(cert.cert.der().to_vec());
    let key = PrivateKeyDer::try_from(cert.key_pair.serialize_der()).unwrap();
    let mut config = ServerConfig::with_single_cert(vec![der.clone()], key).unwrap();
    config.transport = transport;
    let server = Endpoint::server(config, at).unwrap();
    std::fs::write(cert_file, &der).unwrap();
    while let Some(incoming) = server.accept().await {
        tokio::spawn(async move {
            let Ok(conn) = incoming.await else { return };
            while let Ok((mut send, mut recv)) = conn.accept_bi().await {
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 65_536];
                    while let Ok(Some(_)) = recv.read(&mut buf).await {}
                    let _ = send.write_all(&[0u8; 64]).await;
                    let _ = send.finish();
                });
            }
        });
    }
}

/// Sends a small message every so often, whatever else the connection carries.
fn small_beside(conn: &Connection, bytes: usize, every: u64) -> Arc<Mutex<Vec<f64>>> {
    let times = Arc::new(Mutex::new(Vec::new()));
    if bytes > 0 {
        let (conn, times) = (conn.clone(), times.clone());
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(Duration::from_millis(every));
            loop {
                tick.tick().await;
                let (conn, times) = (conn.clone(), times.clone());
                tokio::spawn(async move {
                    let ms = message(conn, bytes).await;
                    times.lock().unwrap().push(ms);
                });
            }
        });
    }
    times
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let n = |i: usize| args[i].parse::<u64>().unwrap();
    let at: SocketAddr = std::env::var("AT").expect("AT").parse().unwrap();
    let cert_file = std::env::var("CERT").expect("CERT");
    rustls::crypto::ring::default_provider()
        .install_default()
        .unwrap();
    let mut transport = TransportConfig::default();
    // libp2p-quic's own windows
    transport.stream_receive_window(10_000_000u32.into());
    transport.receive_window(15_000_000u32.into());
    if std::env::var("CC").as_deref() != Ok("cubic") {
        transport.congestion_controller_factory(Arc::new(quinn::congestion::BbrConfig::default()));
    }
    let transport = Arc::new(transport);
    if args[0] == "server" {
        return serve(at, &cert_file, transport).await;
    }

    let mut roots = rustls::RootCertStore::empty();
    roots
        .add(CertificateDer::from(std::fs::read(&cert_file).unwrap()))
        .unwrap();
    let mut config = quinn::ClientConfig::with_root_certificates(Arc::new(roots)).unwrap();
    config.transport_config(transport);
    let mut client = Endpoint::client("0.0.0.0:0".parse().unwrap()).unwrap();
    client.set_default_client_config(config);
    let connect = || async { client.connect(at, "localhost").unwrap().await.unwrap() };
    let conn = connect().await;
    if let Ok(secs) = std::env::var("EVERY") {
        timeline(conn.clone(), secs.parse().unwrap());
    }

    let mut times = Vec::new();
    let mut small = Arc::default();
    let mut moved = 0;
    let mut start = Instant::now();
    match args[0].as_str() {
        "pieces" => {
            if let Ok(prompt) = std::env::var("PROMPT") {
                let ms = message(conn.clone(), prompt.parse().unwrap()).await;
                print!("prompt {ms:.0} ms | ");
            }
            start = Instant::now();
            small = small_beside(&conn, n(4) as usize, n(5));
            let mut tick = tokio::time::interval(Duration::from_millis(n(2)));
            while start.elapsed().as_secs() < n(3) {
                tick.tick().await;
                times.push(message(conn.clone(), n(1) as usize).await);
                moved += n(1);
            }
        }
        "bulk" => {
            small = small_beside(&conn, n(2) as usize, n(3));
            let (mut send, _recv) = conn.open_bi().await.unwrap();
            let chunk = vec![1u8; 65_536];
            while start.elapsed().as_secs() < n(1) {
                send.write_all(&chunk).await.unwrap();
                moved += chunk.len() as u64;
            }
        }
        "once" => {
            for _ in 0..n(2) {
                let conn = connect().await;
                times.push(message(conn.clone(), n(1) as usize).await);
                print!("lost {:.1}% | ", lost(&conn));
                conn.close(0u32.into(), b"");
                tokio::time::sleep(Duration::from_millis(400)).await;
            }
            println!("messages {}", spread(times));
            return;
        }
        "warm" => {
            let mut tick = tokio::time::interval(Duration::from_millis(n(2)));
            for _ in 0..n(3) {
                tick.tick().await;
                message(conn.clone(), n(1) as usize).await;
            }
            print!("window before {} kB | ", conn.stats().path.cwnd / 1000);
            times.push(message(conn.clone(), n(4) as usize).await);
        }
        other => panic!("what is {other}?"),
    }
    let mbit = moved as f64 * 8e-6 / start.elapsed().as_secs_f64();
    let small = small.lock().unwrap().clone();
    println!(
        "messages {} | small {} | {mbit:.1} Mbit/s | lost {:.1}% of {} | window {} kB",
        spread(times),
        spread(small),
        lost(&conn),
        conn.stats().path.sent_packets,
        conn.stats().path.cwnd / 1000,
    );
    // The small messages still on their way must not be cut off with the connection.
    std::process::exit(0);
}
