//! A few threads that stay awake between jobs of tens of microseconds: the
//! processor's answers for an expert bank (`bank_answers`).
//!
//! One missing expert is 1.6 MB to multiply by, ~50 µs for four threads at this
//! laptop's memory speed, in two rounds with a barrier between; rayon's workers
//! go to sleep between two such rounds and take as long to wake as the round
//! takes. These watch a counter instead while replies are written, and sleep
//! when they are not.
//!
//! Prior art: ggml's thread pool polls between the operations of a graph for the
//! same reason (`ggml_graph_compute_poll_for_work`, `--poll`), then sleeps.

use candle_core::Result;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::sync::Arc;

/// The job under way, as the helpers see it: `task(i)` for every `i` below
/// `tasks`.
#[derive(Clone, Copy)]
struct Job {
    task: *const (dyn Fn(usize) + Sync),
    tasks: usize,
}

struct Shared {
    /// The number of the open job; 0 while none is.
    open: AtomicUsize,
    job: std::cell::UnsafeCell<Option<Job>>,
    /// The next task nobody has taken.
    next: AtomicUsize,
    /// Tasks finished.
    done: AtomicUsize,
    /// A task of the open job panicked: it counts as finished, its job fails.
    panicked: AtomicBool,
    /// Helpers that may be looking at `job`.
    inside: AtomicUsize,
    /// The first so many helpers watch for jobs; the others sleep and take none.
    awake: AtomicUsize,
    stop: AtomicBool,
}

// SAFETY: `job` is written only while `open` is 0 and `inside` is 0 (`run`), and
// read only by helpers counted in `inside` that then saw `open` unchanged; the
// closure it points to is `Sync` and outlives the job (`run` returns once every
// helper has left it).
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

impl Shared {
    /// Takes tasks of `job` until none is left.
    fn work(&self, job: Job) {
        loop {
            let i = self.next.fetch_add(1, SeqCst);
            if i >= job.tasks {
                return;
            }
            // SAFETY: see `Shared`.
            let ran = catch_unwind(AssertUnwindSafe(|| unsafe { (*job.task)(i) }));
            if ran.is_err() {
                self.panicked.store(true, SeqCst);
            }
            self.done.fetch_add(1, SeqCst);
        }
    }

    fn help(&self, me: usize) {
        let mut last = 0;
        while !self.stop.load(SeqCst) {
            if me >= self.awake.load(SeqCst) {
                std::thread::park_timeout(std::time::Duration::from_millis(100));
                continue;
            }
            let open = self.open.load(SeqCst);
            if open == 0 || open == last {
                std::hint::spin_loop();
                continue;
            }
            self.inside.fetch_add(1, SeqCst);
            // Still open now that `run` would wait for this helper: `job` stays.
            if self.open.load(SeqCst) == open {
                last = open;
                // SAFETY: as above.
                if let Some(job) = unsafe { *self.job.get() } {
                    self.work(job);
                }
            }
            self.inside.fetch_sub(1, SeqCst);
        }
    }
}

/// The helpers, and the caller's side of their jobs.
pub(super) struct Team {
    shared: Arc<Shared>,
    helpers: Vec<std::thread::JoinHandle<()>>,
    jobs: usize,
}

impl std::fmt::Debug for Team {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Team({} helpers)", self.helpers.len())
    }
}

impl Team {
    /// `helpers` threads beside the caller's own, asleep until [`Self::wake`].
    pub(super) fn new(helpers: usize) -> std::io::Result<Self> {
        let shared = Arc::new(Shared {
            open: AtomicUsize::new(0),
            job: std::cell::UnsafeCell::new(None),
            next: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
            inside: AtomicUsize::new(0),
            awake: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
        });
        let mut team = Self {
            shared,
            helpers: Vec::new(),
            jobs: 0,
        };
        for i in 0..helpers {
            let shared = team.shared.clone();
            team.helpers.push(
                std::thread::Builder::new()
                    .name(format!("bank-help-{i}"))
                    .spawn(move || shared.help(i))?,
            );
        }
        Ok(team)
    }

    /// The first `helpers` of them watch for jobs from now on, the others sleep.
    pub(super) fn wake(&self, helpers: usize) {
        let before = self.shared.awake.swap(helpers, SeqCst);
        let woken = self.helpers.iter().take(helpers).skip(before);
        woken.for_each(|h| h.thread().unpark());
    }

    /// `task(i)` once for every `i` below `tasks`, on this thread and whichever
    /// helpers are awake; returns when all have run, with an error where one
    /// panicked. A helper asleep, or taken by the system before it began, is not
    /// waited for.
    pub(super) fn run(&mut self, tasks: usize, task: &(dyn Fn(usize) + Sync)) -> Result<()> {
        let s = &self.shared;
        // SAFETY: only the lifetime is erased: the helpers have left the job when
        // this returns.
        let task: *const (dyn Fn(usize) + Sync) = unsafe {
            std::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), *const (dyn Fn(usize) + Sync)>(
                task,
            )
        };
        let job = Job { task, tasks };
        // SAFETY: no job is open and no helper is inside (the end of the last
        // `run`; `&mut self` allows one at a time).
        unsafe { *s.job.get() = Some(job) };
        s.next.store(0, SeqCst);
        s.done.store(0, SeqCst);
        s.panicked.store(false, SeqCst);
        self.jobs += 1;
        s.open.store(self.jobs, SeqCst);
        s.work(job);
        while s.done.load(SeqCst) < tasks {
            std::hint::spin_loop();
        }
        s.open.store(0, SeqCst);
        while s.inside.load(SeqCst) != 0 {
            std::hint::spin_loop();
        }
        if s.panicked.load(SeqCst) {
            candle_core::bail!("a task of the processor's answer panicked")
        }
        Ok(())
    }
}

impl Drop for Team {
    fn drop(&mut self) {
        self.shared.stop.store(true, SeqCst);
        for h in self.helpers.drain(..) {
            h.thread().unpark();
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A task that panics, on a helper or on the caller's own thread, fails its
    /// job and nothing after it: nobody waits for it for ever.
    #[test]
    fn a_task_that_panics_fails_its_job_alone() {
        let mut team = Team::new(2).unwrap();
        team.wake(2);
        for bad in 0..20 {
            assert!(team.run(20, &|i| assert_ne!(i, bad)).is_err());
            team.run(20, &|_| ()).unwrap();
        }
    }

    /// A swarm's request is answered by no more threads than its share, whatever
    /// the owner's before it woke: a helper past the number joins no job but the
    /// one it may have been on its way to.
    #[test]
    fn a_helper_past_the_number_awake_joins_no_further_job() {
        let mut team = Team::new(3).unwrap();
        for awake in [3, 1, 0, 3, 1] {
            team.wake(awake);
            let joined = std::sync::Mutex::new(std::collections::HashSet::new());
            for job in 0..300 {
                team.run(64, &|_| {
                    let name = std::thread::current().name().unwrap_or("").to_string();
                    if let Some(i) = name.strip_prefix("bank-help-") {
                        let i = i.parse::<usize>().unwrap();
                        joined.lock().unwrap().insert((i, job));
                    }
                    std::hint::black_box((0..200).sum::<u64>());
                })
                .unwrap();
            }
            let joined = joined.into_inner().unwrap();
            for helper in awake..3 {
                let jobs = joined.iter().filter(|(i, _)| *i == helper).count();
                assert!(
                    jobs <= 1,
                    "helper {helper} joined {jobs} jobs of {awake} awake"
                );
            }
        }
    }

    /// Every task runs exactly once a job, whoever is awake, over many jobs of
    /// many sizes — more helpers than some have tasks, and none awake at all.
    #[test]
    fn every_task_runs_once_however_many_help() {
        for helpers in [0, 1, 3, 9] {
            let mut team = Team::new(helpers).unwrap();
            for job in 0..4000usize {
                if job % 500 == 0 {
                    team.wake([helpers, 0, helpers / 2, 1][job / 500 % 4]);
                }
                let tasks = [1, 0, 7, 64, 2][job % 5];
                let ran: Vec<AtomicUsize> = (0..tasks).map(|_| AtomicUsize::new(0)).collect();
                team.run(tasks, &|i| {
                    ran[i].fetch_add(1, SeqCst);
                })
                .unwrap();
                assert!(ran.iter().all(|n| n.load(SeqCst) == 1), "job {job}");
            }
        }
    }
}
