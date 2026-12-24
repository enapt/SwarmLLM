//! A picture read on the graphics card, by a program of its own that ends with it (FUTURE_WORK #742).
//!
//! Gemma 3's reader takes eight cores 14 s a picture and a laptop's RTX 3070 two, its start and its load included. The daemon never opens the card itself: a
//! driver's error there would end every request, and what a card program holds is given back for certain only when it
//! ends. So the daemon starts `swarmllm picture-reader`, hands it the picture, and takes the rows; nothing stays on the
//! card, and any failure is answered by reading the picture on the processor.
//!
//! ```text
//! in:  width u32 LE, height u32 LE, the pixels (RGB)
//! out: 'L' done u32 total u32               a layer read
//!      'R' rows u32 width u32 bytes u32 …   the rows (`vision::rows_for_the_wire`), and the end
//!      'E' bytes u32 …                      why not, and the end
//! ```
//!
//! Prior art: llama.cpp's `mtmd` keeps the encoder on the card beside the model for as long as the server lives.

use std::io::{Read, Write};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use super::vision;
use crate::error::SwarmError;
use crate::types::ImageData;

/// Ten times what the largest reader takes on a small card, its start and its load included. Past it the picture is
/// read on the processor.
const MOST_A_CARD_READ_TAKES: Duration = Duration::from_secs(45);

/// What an answer may come to: the rows of one picture, or a sentence.
const MOST_ANSWER_BYTES: usize = 32 * 1024 * 1024;

fn failed(what: &str, e: impl std::fmt::Display) -> SwarmError {
    SwarmError::Inference(format!("reading a picture on the card: {what}: {e}"))
}

enum Said {
    Layer(u32, u32),
    Rows(u32, u32, Vec<u8>),
    CouldNot(String),
}

/// The next thing the reader says.
fn next_said(from: &mut impl Read) -> std::io::Result<Said> {
    let mut kind = [0u8; 1];
    from.read_exact(&mut kind)?;
    let mut word = || -> std::io::Result<u32> {
        let mut bytes = [0u8; 4];
        from.read_exact(&mut bytes)?;
        Ok(u32::from_le_bytes(bytes))
    };
    let (said, bytes) = match kind[0] {
        b'L' => return Ok(Said::Layer(word()?, word()?)),
        b'R' => (Some((word()?, word()?)), word()?),
        b'E' => (None, word()?),
        other => {
            let what = format!("unknown answer {other}");
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, what));
        }
    };
    if bytes as usize > MOST_ANSWER_BYTES {
        let what = format!("an answer of {bytes} bytes");
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, what));
    }
    let mut body = Vec::new();
    from.take(bytes as u64).read_to_end(&mut body)?;
    if body.len() != bytes as usize {
        return Err(std::io::ErrorKind::UnexpectedEof.into());
    }
    Ok(match said {
        Some((rows, width)) => Said::Rows(rows, width, body),
        None => Said::CouldNot(String::from_utf8_lossy(&body).into_owned()),
    })
}

/// What the reader says up to its last word, `moved` told of each layer. One that says nothing until `until` is
/// given up; its thread ends with it.
fn rows_said(
    mut from: impl Read + Send + 'static,
    moved: vision::LayersRead<'_>,
    until: Instant,
) -> Result<(u32, u32, Vec<u8>), SwarmError> {
    let (tell, said) = mpsc::channel();
    std::thread::spawn(move || loop {
        let next = next_said(&mut from);
        let last = !matches!(next, Ok(Said::Layer(..)));
        if tell.send(next).is_err() || last {
            return;
        }
    });
    loop {
        match said.recv_timeout(until.saturating_duration_since(Instant::now())) {
            // Not wanted any more: the program ends with this answer ([`Ends`]).
            Ok(Ok(Said::Layer(done, total))) if !moved(done, total) => {
                return Err(SwarmError::Inference(vision::NOT_WANTED.into()))
            }
            Ok(Ok(Said::Layer(..))) => {}
            Ok(Ok(Said::Rows(rows, width, zstd))) => return Ok((rows, width, zstd)),
            Ok(Ok(Said::CouldNot(why))) => return Err(failed("it could not", why)),
            Ok(Err(e)) => return Err(failed("it ended", e)),
            Err(e) => return Err(failed("no answer", e)),
        }
    }
}

/// Ended and waited for on every way out: what it held on the card is given back before the next model is placed there.
struct Ends(Child);

impl Drop for Ends {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// One picture's rows, read on the card with the reader in `file`. Takes seconds, and is called on a thread of the
/// runtime's that may block (`spawn_blocking`, `block_in_place`).
pub(crate) fn read(
    file: &Path,
    picture: &ImageData,
    moved: vision::LayersRead<'_>,
) -> Result<(u32, u32, Vec<u8>), SwarmError> {
    let until = Instant::now() + MOST_A_CARD_READ_TAKES;
    let program = crate::current_exe_path().map_err(|e| failed("no program", e))?;
    // A model worker's way: a driver that ends the program says why there.
    let logged = crate::logging::pipes_worker_output();
    let mut reader = Command::new(program)
        .arg("picture-reader")
        .arg("--reader")
        .arg(file)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(if logged {
            Stdio::piped()
        } else {
            Stdio::inherit()
        })
        .spawn()
        .map(Ends)
        .map_err(|e| failed("it did not start", e))?;
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawHandle;
        let (process, pid) = (reader.0.as_raw_handle(), reader.0.id());
        super::process_pool::end_with_this_daemon(Some(process), Some(pid));
    }
    let errors = reader.0.stderr.take();
    if let Some(Ok(errors)) = errors.map(tokio::process::ChildStderr::from_std) {
        crate::logging::forward_worker_output(errors);
    }
    let (Some(mut to), Some(from)) = (reader.0.stdin.take(), reader.0.stdout.take()) else {
        return Err(failed("it did not start", "no way to talk to it"));
    };
    let mut sent = Vec::with_capacity(8 + picture.rgb_bytes.len());
    sent.extend_from_slice(&picture.width.to_le_bytes());
    sent.extend_from_slice(&picture.height.to_le_bytes());
    sent.extend_from_slice(&picture.rgb_bytes);
    // Beside the wait, which ends with a reader that takes nothing too; what kept it from the picture is heard there.
    std::thread::spawn(move || to.write_all(&sent));
    rows_said(from, moved, until)
}

/// `swarmllm picture-reader`: the other end of [`read`].
pub fn run_the_reader(file: &Path) -> std::io::Result<()> {
    let mut out = std::io::stdout().lock();
    match read_what_comes_in(file, &mut out) {
        Ok((rows, width, zstd)) => {
            out.write_all(b"R")?;
            for word in [rows, width, zstd.len() as u32] {
                out.write_all(&word.to_le_bytes())?;
            }
            out.write_all(&zstd)?;
        }
        Err(e) => {
            let why = e.to_string();
            out.write_all(b"E")?;
            out.write_all(&(why.len() as u32).to_le_bytes())?;
            out.write_all(why.as_bytes())?;
        }
    }
    out.flush()
}

fn read_what_comes_in(
    file: &Path,
    out: &mut impl Write,
) -> Result<(u32, u32, Vec<u8>), SwarmError> {
    let mut from = std::io::stdin().lock();
    let mut word = || -> Result<u32, SwarmError> {
        let mut bytes = [0u8; 4];
        from.read_exact(&mut bytes)
            .map_err(|e| failed("no picture came", e))?;
        Ok(u32::from_le_bytes(bytes))
    };
    let (width, height) = (word()?, word()?);
    let pixels = u64::from(width) * u64::from(height);
    if pixels > vision::MAX_IMAGE_PIXELS {
        return Err(failed(
            "the picture is too large",
            format!("{pixels} pixels"),
        ));
    }
    let mut rgb_bytes = vec![0; pixels as usize * 3];
    from.read_exact(&mut rgb_bytes)
        .map_err(|e| failed("half a picture came", e))?;
    let card = candle_core::Device::cuda_if_available(0).map_err(|e| failed("no card", e))?;
    if card.is_cpu() {
        return Err(failed("no card", "this build uses none"));
    }
    let reader = vision::load_from_mmproj_gguf(file, &card)?;
    let picture = ImageData {
        rgb_bytes,
        width,
        height,
        rows: None,
    };
    let out = std::cell::RefCell::new(out);
    let rows = reader.encode_images(&[picture], &|done, total| {
        // Whoever reads this may have given up: the end of the read finds out.
        let mut out = out.borrow_mut();
        let _ = out
            .write_all(b"L")
            .and_then(|()| out.write_all(&done.to_le_bytes()))
            .and_then(|()| out.write_all(&total.to_le_bytes()))
            .and_then(|()| out.flush());
        true
    })?;
    let finite = rows
        .flatten_all()
        .and_then(|rows| rows.to_vec1::<f32>())
        .is_ok_and(|rows| rows.iter().all(|v| v.is_finite()));
    if !finite {
        // f16 ends at 65,504: the processor's f32 has the room this picture needs.
        return Err(failed("its rows", "not all of them are numbers"));
    }
    vision::rows_for_the_wire(&rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    fn said(kind: u8, words: &[u32], body: &[u8]) -> Vec<u8> {
        let words = words.iter().flat_map(|w| w.to_le_bytes());
        std::iter::once(kind)
            .chain(words)
            .chain(body.iter().copied())
            .collect()
    }

    /// The rows come back whole with every layer told; a reader that says why
    /// not, ends in the middle, says something else, or says nothing at all is
    /// an error, which the processor then answers.
    #[test]
    fn a_card_reader_is_heard_to_its_last_word_and_no_further() {
        let layers = [said(b'L', &[1, 27], b""), said(b'L', &[2, 27], b"")].concat();
        let told = RefCell::new(Vec::new());
        let hear = |bytes: Vec<u8>| {
            let until = Instant::now() + Duration::from_secs(20);
            rows_said(
                std::io::Cursor::new(bytes),
                &|done, total| {
                    told.borrow_mut().push((done, total));
                    done < 9
                },
                until,
            )
        };
        let whole = [layers.clone(), said(b'R', &[256, 2560, 3], b"abc")].concat();
        assert_eq!(hear(whole).unwrap(), (256, 2560, b"abc".to_vec()));
        assert_eq!(*told.borrow(), [(1, 27), (2, 27)]);

        let why = hear(said(b'E', &[9], b"no memory")).unwrap_err();
        assert!(why.to_string().contains("no memory"), "{why}");
        assert!(hear(layers).is_err(), "ended after two layers");
        let unwanted = [
            said(b'L', &[9, 27], b""),
            said(b'R', &[256, 2560, 3], b"abc"),
        ]
        .concat();
        let ended = hear(unwanted).unwrap_err().to_string();
        assert!(ended.contains(vision::NOT_WANTED), "{ended}");
        assert!(hear(said(b'R', &[256, 2560, 9], b"abc")).is_err());
        assert!(hear(said(b'R', &[256, 2560, u32::MAX], b"abc")).is_err());
        assert!(hear(b"Loading the reader".to_vec()).is_err());

        let (silent, _open) = std::io::pipe().unwrap();
        let until = Instant::now() + Duration::from_millis(50);
        assert!(rows_said(silent, &|_, _| true, until).is_err());
    }
}
