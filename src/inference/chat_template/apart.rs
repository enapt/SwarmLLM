//! Chat templates rendered in a program of their own.
//!
//! A chat template is a program from a downloaded file. Its loops, its output and its length are
//! bounded (`super::render_here`); how deep its values and its source nest is not, and a stack that
//! runs out ends the process, past anything Rust can catch. So the node does not render: it asks a
//! small child of its own binary (`swarmllm template-renderer`), which may end without the node
//! noticing more than a template that failed.
//!
//! What it may hold and how long it may take are bounded there too: a text doubled in a loop fills a
//! computer's memory within the instructions a render is given.
//!
//! Parsing is as dangerous as rendering, so a template never reaches the engine in the node at all:
//! [`super::apply_chat_template`] is the one door, and the probes go through it too.
//!
//! **Prior art:** minijinja bounds its virtual machine at 500 levels and part of its parser at 150,
//! and says itself that untrusted templates need more; jinja2's documentation asks for limits from
//! outside the process; a browser draws a page in a process it can lose. llama.cpp bounds its own
//! parser at 128. The picture reader (`inference::vision_card`) is the same arrangement here.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{mpsc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::types::{ChatMessage, TemplateVars};

/// How long one render may take. Its instructions are bounded, and a long conversation takes
/// milliseconds; this is for the one that found another way to be slow.
const MOST_A_RENDER_TAKES: Duration = Duration::from_secs(20);

/// The most one question or answer may hold, several times a conversation that fits any window.
const MOST_BYTES: usize = 32 << 20;

/// The most memory a child may hold: it has the longest question four or five times over.
const MOST_HELD: u64 = 512 << 20;

/// How often a child at work looks at what it holds.
const LOOKS_EVERY: Duration = Duration::from_millis(20);

/// How many children are kept between renders. In a build for a card each holds 104 MB of its own,
/// and renders that overlap are rare: one takes up to 3 ms, a start 65.
const KEPT: usize = 1;

/// How many children may be at work, and how many of them on one template: what a bad one can hold
/// of this computer's memory, and how long it can keep another model's render waiting.
const AT_WORK: usize = 8;
const AT_WORK_ON_ONE: usize = 2;

/// How many renders may wait for a place, each on a thread of its own: the runtime has 512 beside
/// its workers, and stands still when they are gone. One more is not answered.
const WAITING: usize = 256;

/// A template that ended two children is refused until this long after the last, and a chat with its
/// model gets a built-in one. One may have been ended by something else, a computer out of memory;
/// so may two, hence not for good. A render that went well takes none of it back: a template
/// chooses when it does.
const LEFT_ALONE: Duration = Duration::from_secs(600);

/// One render's words, as they cross to the child.
#[derive(Clone, Copy, Serialize)]
pub(super) struct Asked<'a> {
    pub template: &'a str,
    pub messages: &'a [ChatMessage],
    pub bos_token: &'a str,
    pub eos_token: &'a str,
    pub add_generation_prompt: bool,
    pub tools: Option<&'a [serde_json::Value]>,
    pub vars: Option<&'a TemplateVars>,
}

/// The same, as the child reads them.
#[derive(Deserialize)]
struct Question {
    template: String,
    messages: Vec<ChatMessage>,
    bos_token: String,
    eos_token: String,
    add_generation_prompt: bool,
    tools: Option<Vec<serde_json::Value>>,
    vars: Option<TemplateVars>,
}

/// The prompt, or why there is none, as a child says it.
type Answer = Result<String, String>;

/// Why there is no prompt.
#[derive(Debug)]
pub(super) enum NoPrompt {
    /// The template's own answer: it does not read, or it refuses these messages.
    Declined(String),
    /// Nobody rendered it. Says nothing about the template that may be remembered as its answer.
    Unanswered(String),
}

impl std::fmt::Display for NoPrompt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (Self::Declined(why) | Self::Unanswered(why)) = self;
        f.write_str(why)
    }
}

fn write_framed(to: &mut impl Write, bytes: &[u8]) -> std::io::Result<()> {
    let length = u32::try_from(bytes.len()).ok();
    let length = length.filter(|&l| l as usize <= MOST_BYTES);
    let length = length.ok_or_else(|| std::io::Error::other("too long to hand over"))?;
    to.write_all(&length.to_le_bytes())?;
    to.write_all(bytes)?;
    to.flush()
}

/// The next frame, or `None` where the other side is done.
fn read_framed(from: &mut impl Read) -> std::io::Result<Option<Vec<u8>>> {
    let mut length = [0u8; 4];
    match from.read_exact(&mut length) {
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        other => other?,
    }
    let length = u32::from_le_bytes(length) as usize;
    if length > MOST_BYTES {
        return Err(std::io::Error::other("a frame longer than any"));
    }
    // Grown by what comes, never by what was announced.
    let mut bytes = Vec::new();
    from.take(length as u64).read_to_end(&mut bytes)?;
    if bytes.len() < length {
        return Err(std::io::ErrorKind::UnexpectedEof.into());
    }
    Ok(Some(bytes))
}

/// `swarmllm template-renderer`: renders what it is asked until nobody asks any more, which is also
/// how it ends with the node.
pub fn run_the_renderer() -> std::io::Result<()> {
    // Ending is what this program is for: no dump of it is wanted.
    #[cfg(unix)]
    {
        let none = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: `none` is a valid limit, and lowering one's own needs no right.
        unsafe { libc::setrlimit(libc::RLIMIT_CORE, &none) };
        // That limit is not asked where dumps are handed to a program (systemd's, WSL's), and one
        // took two seconds of the question's time.
        // SAFETY: sets one flag of this process.
        #[cfg(target_os = "linux")]
        unsafe {
            libc::prctl(libc::PR_SET_DUMPABLE, 0, 0, 0, 0)
        };
    }
    // Nor a window about it.
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Diagnostics::Debug::{
            SetErrorMode, SEM_FAILCRITICALERRORS, SEM_NOGPFAULTERRORBOX,
        };
        // SAFETY: sets two flags of this process, which starts no other.
        unsafe { SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX) };
    }
    let (tell, at_work) = mpsc::channel();
    // The first thread's stack is 1 MB on Windows.
    let renders = std::thread::Builder::new().stack_size(16 << 20);
    let renders = renders.spawn(move || -> std::io::Result<()> {
        let (mut from, mut to) = (std::io::stdin().lock(), std::io::stdout().lock());
        while let Some(asked) = read_framed(&mut from)? {
            let _ = tell.send(true);
            let answer: Answer = match serde_json::from_slice::<Question>(&asked) {
                Ok(asked) => super::render_here(&Asked {
                    template: &asked.template,
                    messages: &asked.messages,
                    bos_token: &asked.bos_token,
                    eos_token: &asked.eos_token,
                    add_generation_prompt: asked.add_generation_prompt,
                    tools: asked.tools.as_deref(),
                    vars: asked.vars.as_ref(),
                }),
                Err(e) => Err(format!("the question could not be read: {e}")),
            };
            let answer = serde_json::to_vec(&answer)?;
            let _ = tell.send(false);
            write_framed(&mut to, &answer)?;
        }
        Ok(())
    })?;
    // Returning ends the program, whatever the other thread is doing.
    until_one_takes_too_much(&at_work)?;
    renders
        .join()
        .unwrap_or_else(|_| Err(std::io::Error::other("the render panicked")))
}

/// Watches the renders until there are none to come, or one made this program hold more than
/// [`MOST_HELD`] or takes longer than anybody waits: a node that was killed asks no more, and ends
/// no child either. Between two renders it sleeps.
fn until_one_takes_too_much(at_work: &mpsc::Receiver<bool>) -> std::io::Result<()> {
    use sysinfo::{ProcessRefreshKind, ProcessesToUpdate};
    let me = sysinfo::Pid::from_u32(std::process::id());
    let mut system = sysinfo::System::new();
    let mut held = || {
        let memory = ProcessRefreshKind::nothing().with_memory();
        system.refresh_processes_specifics(ProcessesToUpdate::Some(&[me]), true, memory);
        let read = system.process(me).map_or(0, |p| p.memory());
        crate::api::process_memory::resident_bytes(me.as_u32(), read)
    };
    while let Ok(mut working) = at_work.recv() {
        let began = Instant::now();
        while working {
            match at_work.recv_timeout(LOOKS_EVERY) {
                Ok(still) => working = still,
                Err(mpsc::RecvTimeoutError::Timeout) if held() > MOST_HELD => {
                    return Err(std::io::Error::other("a render took too much memory"))
                }
                Err(mpsc::RecvTimeoutError::Timeout) if began.elapsed() > MOST_A_RENDER_TAKES => {
                    return Err(std::io::Error::other("a render took too long"))
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => return Ok(()),
            }
        }
    }
    Ok(())
}

/// One child and the two ends of its pipes.
struct Renderer {
    child: Child,
    to: ChildStdin,
    answers: mpsc::Receiver<Vec<u8>>,
}

impl Drop for Renderer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Renderer {
    fn start(program: &std::path::Path) -> std::io::Result<Self> {
        let mut command = Command::new(program);
        command.arg("template-renderer");
        command.stdin(Stdio::piped()).stdout(Stdio::piped());
        // What it says when its stack runs out is said here in the node's own words. It keeps the
        // node's environment: a card's build needs LD_LIBRARY_PATH to start, and no template reads it.
        let mut child = command.stderr(Stdio::null()).spawn()?;
        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            let (process, pid) = (child.as_raw_handle(), child.id());
            crate::inference::process_pool::end_with_this_daemon(Some(process), Some(pid));
        }
        let (to, from) = (child.stdin.take(), child.stdout.take());
        let (Some(to), Some(mut from)) = (to, from) else {
            return Err(std::io::Error::other("no way to talk to it"));
        };
        // A pipe is read without a deadline, so a thread reads it and the wait is for that.
        let (said, answers) = mpsc::channel();
        std::thread::spawn(move || {
            while let Ok(Some(answer)) = read_framed(&mut from) {
                if said.send(answer).is_err() {
                    break;
                }
            }
        });
        Ok(Self { child, to, answers })
    }

    /// `None` where the child ended, or did not answer in time: it is not asked again.
    fn answer(&mut self, asked: &[u8]) -> Option<Answer> {
        write_framed(&mut self.to, asked).ok()?;
        let answer = self.answers.recv_timeout(MOST_A_RENDER_TAKES).ok()?;
        serde_json::from_slice(&answer).ok()
    }
}

/// The children of one node, and the templates that ended some.
struct Apart {
    /// `None` where this program does not know its own file: nothing is rendered then, here least.
    program: Option<std::path::PathBuf>,
    now: Mutex<Now>,
    /// Rung when a render is over.
    over: Condvar,
}

/// What an [`Apart`] is doing.
#[derive(Default)]
struct Now {
    idle: Vec<Renderer>,
    at_work: HashMap<blake3::Hash, usize>,
    waiting: usize,
    ended: HashMap<blake3::Hash, Ended>,
}

/// What ended children of a template within [`LEFT_ALONE`] of one another: the bytes of the two
/// smallest questions, and when the last was.
///
/// It is refused for questions at least as long as the second, not for all: a caller's long question
/// may be what ended them, and the others keep the model's own template. A length clears nobody by
/// itself: a template that is long makes every question long.
#[derive(Clone, Copy)]
struct Ended {
    smallest: usize,
    second: Option<usize>,
    last: Instant,
}

impl Ended {
    fn is_recent(self, now: Instant) -> bool {
        now.saturating_duration_since(self.last) < LEFT_ALONE
    }
}

impl Now {
    /// Whether `which` is left alone for a question of so many `bytes`.
    fn refuses(&self, which: &blake3::Hash, bytes: usize, now: Instant) -> bool {
        let ended = self.ended.get(which).filter(|e| e.is_recent(now));
        ended.is_some_and(|e| e.second.is_some_and(|second| bytes >= second))
    }

    fn has_room_for(&self, which: &blake3::Hash) -> bool {
        self.at_work.values().sum::<usize>() < AT_WORK
            && self.at_work.get(which).copied().unwrap_or(0) < AT_WORK_ON_ONE
    }

    /// `which` ended a child over a question of so many `bytes`; from how many on it is refused now.
    fn blame(&mut self, which: blake3::Hash, bytes: usize, now: Instant) -> Option<usize> {
        self.ended.retain(|_, ended| ended.is_recent(now));
        let before = self.ended.get(&which);
        let (smallest, second) = match before.map(|e| (e.smallest, e.second)) {
            None => (bytes, None),
            Some((smallest, _)) if bytes < smallest => (bytes, Some(smallest)),
            Some((smallest, second)) => (smallest, Some(second.map_or(bytes, |s| s.min(bytes)))),
        };
        let ended = Ended {
            smallest,
            second,
            last: now,
        };
        self.ended.insert(which, ended);
        second
    }
}

/// One render's place among those at work, given back however it ends.
struct Place<'a> {
    apart: &'a Apart,
    which: blake3::Hash,
}

impl Drop for Place<'_> {
    fn drop(&mut self) {
        let mut now = self.apart.now();
        if let Some(at_work) = now.at_work.get_mut(&self.which) {
            *at_work -= 1;
            if *at_work == 0 {
                now.at_work.remove(&self.which);
            }
        }
        drop(now);
        self.apart.over.notify_all();
    }
}

static APART: OnceLock<Apart> = OnceLock::new();

/// From here on this process renders no template itself. Called where the program runs as a node,
/// before the first question; the first child is started at once, so that no question waits for it.
pub fn render_apart() {
    let program = crate::current_exe_path();
    if let Err(e) = &program {
        tracing::warn!(error = %e, "No chat template can be rendered: this program's file is not known");
    }
    render_in_children_of(program.ok());
}

/// [`render_apart`] with the program named: a test's own is not the node's.
pub fn render_apart_in(program: std::path::PathBuf) {
    render_in_children_of(Some(program));
}

fn render_in_children_of(program: Option<std::path::PathBuf>) {
    let apart = APART.get_or_init(|| Apart {
        program,
        now: Mutex::default(),
        over: Condvar::new(),
    });
    match apart.start() {
        Ok(first) => apart.now().idle.push(first),
        Err(e) => {
            tracing::warn!(error = %e, "The program that renders chat templates did not start")
        }
    }
}

/// Ends the children that wait, before this process becomes another program: they would stay its dead
/// ones. The next render starts one.
#[cfg(unix)]
pub(crate) fn let_go() {
    if let Some(apart) = APART.get() {
        let idle = std::mem::take(&mut apart.now().idle);
        drop(idle);
    }
}

/// Renders `asked` in a child, where this process has them; `None` where it renders itself.
pub(super) fn rendered(asked: &Asked<'_>) -> Option<Result<String, NoPrompt>> {
    let apart = APART.get()?;
    // The wait is for a pipe: another thread of the runtime's takes what else there is to do.
    let may_wait = tokio::runtime::Handle::try_current()
        .is_ok_and(|h| h.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread);
    Some(if may_wait {
        tokio::task::block_in_place(|| apart.render(asked))
    } else {
        apart.render(asked)
    })
}

impl Apart {
    /// What a thread that panicked left behind is whole: each change is one step.
    fn now(&self) -> MutexGuard<'_, Now> {
        self.now.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn start(&self) -> std::io::Result<Renderer> {
        let program = self.program.as_deref();
        Renderer::start(program.ok_or_else(|| std::io::Error::other("its file is not known"))?)
    }

    /// Waits until fewer are at work than may be, as long as a render may take and not longer, or
    /// says why there is no place: the wait holds a thread of the runtime's.
    fn place(&self, which: blake3::Hash, bytes: usize) -> Result<Place<'_>, &'static str> {
        let until = Instant::now() + MOST_A_RENDER_TAKES;
        let (mut now, mut waits) = (self.now(), false);
        let found = loop {
            let at = Instant::now();
            if now.refuses(&which, bytes, at) {
                break Err("it ended the program that renders it, more than once");
            }
            if now.has_room_for(&which) {
                *now.at_work.entry(which).or_default() += 1;
                break Ok(Place { apart: self, which });
            }
            if at >= until {
                break Err("others took too long");
            }
            if !waits {
                if now.waiting >= WAITING {
                    break Err("too many others wait");
                }
                (waits, now.waiting) = (true, now.waiting + 1);
            }
            let rung = self.over.wait_timeout(now, until - at);
            (now, _) = rung.unwrap_or_else(PoisonError::into_inner);
        };
        now.waiting -= usize::from(waits);
        // Before a place is given back: that asks for the same lock.
        drop(now);
        found
    }

    fn render(&self, asked: &Asked<'_>) -> Result<String, NoPrompt> {
        let unanswered = |why: String| Err(NoPrompt::Unanswered(why));
        let question = match serde_json::to_vec(asked) {
            Ok(question) if question.len() <= MOST_BYTES => question,
            Ok(question) => {
                return unanswered(format!("its question has {} bytes", question.len()))
            }
            Err(e) => return unanswered(e.to_string()),
        };
        let which = blake3::hash(asked.template.as_bytes());
        let _place = match self.place(which, question.len()) {
            Ok(place) => place,
            Err(why) => return unanswered(why.into()),
        };
        // One that ended while it waited is no template's doing.
        let idle = std::iter::from_fn(|| self.now().idle.pop()).find_map(still_there);
        let mut renderer = match idle.map_or_else(|| self.start(), Ok) {
            Ok(renderer) => renderer,
            Err(e) => {
                tracing::warn!(error = %e, "The program that renders chat templates did not start");
                return unanswered(format!("no renderer: {e}"));
            }
        };
        let Some(answer) = renderer.answer(&question) else {
            // Before the place is given back: who waits for it sees this.
            let refused_from = self.now().blame(which, question.len(), Instant::now());
            tracing::warn!(
                template = %which.to_hex(),
                question_bytes = question.len(),
                ?refused_from,
                "A model's chat template ended the program that renders it, or took too long: \
                 the model is asked in a built-in format"
            );
            return unanswered("it ended the program that renders it, or took too long".into());
        };
        let mut now = self.now();
        if now.idle.len() < KEPT {
            now.idle.push(renderer);
        }
        drop(now);
        answer.map_err(NoPrompt::Declined)
    }
}

fn still_there(mut renderer: Renderer) -> Option<Renderer> {
    matches!(renderer.child.try_wait(), Ok(None)).then_some(renderer)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_template_that_ended_two_children_is_refused_for_a_while() {
        let (mut now, start) = (Now::default(), Instant::now());
        let (bad, good) = (blake3::hash(b"bad"), blake3::hash(b"good"));
        assert_eq!(now.blame(bad, 900, start), None);
        assert!(!now.refuses(&bad, 900, start));
        let second = start + LEFT_ALONE / 2;
        assert_eq!(now.blame(bad, 900, second), Some(900));
        assert!(now.refuses(&bad, 900, second + LEFT_ALONE / 2));
        assert!(!now.refuses(&good, 900, second));
        // Then it has two more: what it did that long ago is forgotten.
        let later = second + LEFT_ALONE;
        assert!(!now.refuses(&bad, 900, later));
        assert_eq!(now.blame(bad, 900, later), None);
        assert!(!now.refuses(&bad, 900, later));
    }

    /// Two long questions of one caller's leave every shorter one its template; one that ends
    /// children whatever it is asked is soon refused for all, however long it is itself.
    #[test]
    fn a_template_is_refused_for_questions_as_long_as_those_that_ended_it() {
        let (mut now, at) = (Now::default(), Instant::now());
        let which = blake3::hash(b"template");
        now.blame(which, 30 << 20, at);
        assert_eq!(now.blame(which, 31 << 20, at), Some(31 << 20));
        assert!(now.refuses(&which, 32 << 20, at));
        assert!(!now.refuses(&which, 300 << 10, at));
        assert_eq!(now.blame(which, 300 << 10, at), Some(30 << 20));
        assert_eq!(now.blame(which, 400 << 10, at), Some(400 << 10));
        assert!(!now.refuses(&which, 350 << 10, at));
        assert_eq!(now.blame(which, 350 << 10, at), Some(350 << 10));
    }

    /// A render that finds no place is told so: by the clock, and at once where too many wait.
    #[test]
    fn a_render_waits_for_a_place_for_so_long_and_with_so_many() {
        let apart = Apart {
            program: None,
            now: Mutex::default(),
            over: Condvar::new(),
        };
        let which = blake3::hash(b"template");
        let first = apart.place(which, 1).unwrap();
        let second = apart.place(which, 1).unwrap();
        apart.now().waiting = WAITING;
        let began = Instant::now();
        assert!(apart.place(which, 1).is_err());
        assert!(began.elapsed() < MOST_A_RENDER_TAKES / 2, "it waited");
        // Another template has its own places, and waits for nobody.
        drop(apart.place(blake3::hash(b"other"), 1).unwrap());
        apart.now().waiting = 0;
        std::thread::scope(|threads| {
            let waits = threads.spawn(|| apart.place(which, 1).map(drop));
            while apart.now().waiting == 0 {
                std::thread::yield_now();
            }
            drop(first);
            assert!(waits.join().unwrap().is_ok());
        });
        drop(second);
        assert_eq!(apart.now().waiting, 0);
        assert!(apart.now().at_work.is_empty());
    }

    #[test]
    fn a_template_holds_few_children_and_leaves_room_for_others() {
        let mut now = Now::default();
        let templates: Vec<_> = (0u8..9).map(|i| blake3::hash(&[i])).collect();
        now.at_work.insert(templates[0], AT_WORK_ON_ONE);
        assert!(!now.has_room_for(&templates[0]));
        assert!(now.has_room_for(&templates[1]));
        for other in &templates[1..=AT_WORK - AT_WORK_ON_ONE] {
            now.at_work.insert(*other, 1);
        }
        assert!(!now.has_room_for(&templates[8]), "eight are at work");
    }

    #[test]
    fn a_frame_is_read_whole_or_not_at_all() {
        let mut pipe = Vec::new();
        write_framed(&mut pipe, b"one").unwrap();
        write_framed(&mut pipe, b"").unwrap();
        let mut from = pipe.as_slice();
        assert_eq!(
            read_framed(&mut from).unwrap().as_deref(),
            Some(&b"one"[..])
        );
        assert_eq!(read_framed(&mut from).unwrap().as_deref(), Some(&b""[..]));
        assert!(read_framed(&mut from).unwrap().is_none());
        assert!(read_framed(&mut &pipe[..5]).is_err());
        assert!(read_framed(&mut &u32::MAX.to_le_bytes()[..]).is_err());
    }
}
