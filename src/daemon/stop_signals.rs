//! Who may ask this program to stop, on each system, and how long they wait for it.
//!
//! Closing its window is how SwarmLLM is stopped on Windows, and shutting the computer
//! down is how most of its runs end there. Neither was heard: the program was gone in a
//! quarter of a second, said goodbye to nobody, and its next start told the swarm that
//! the last run had been "killed" (#815, measured 2026-12-29).
//!
//! Prior art: Microsoft's "Registering a control handler function". A closed window
//! is an event of the console, which ends the program 5 s later. The end of the session
//! is one too, but NOT for a program that has loaded `user32.dll` (this one has, through
//! `shell32`): that is told through a window, so it keeps one that is never shown, at the
//! top level, because a message-only window gets no broadcast.

use std::time::Duration;

/// A stop that was asked for.
pub(super) struct Stop {
    /// Who asked, for the log.
    pub(super) by: &'static str,
    /// How long the parts of the node are given to end by themselves.
    pub(super) drain_for: Duration,
}

impl Stop {
    /// By a person or a service manager, who wait.
    pub(super) fn asked_by(by: &'static str) -> Self {
        Self {
            by,
            drain_for: Duration::from_secs(10),
        }
    }

    /// By Windows, which ends the program itself [`ENDED_BY_WINDOWS_AFTER`]: what is
    /// saved after the drain has to fit as well.
    #[cfg(windows)]
    fn in_a_hurry(by: &'static str) -> Self {
        Self {
            by,
            drain_for: Duration::from_secs(3),
        }
    }
}

/// `SPI_GETHUNGAPPTIMEOUT`, and what a program with no window to show gets at the end of
/// a session.
#[cfg(windows)]
const ENDED_BY_WINDOWS_AFTER: Duration = Duration::from_secs(5);

/// The next event of a stream, or never where the system gave none.
macro_rules! next_of {
    ($stream:expr) => {
        async {
            if let Some(stream) = $stream.as_mut() {
                if stream.recv().await.is_some() {
                    return;
                }
            }
            std::future::pending::<()>().await
        }
    };
}

#[cfg(unix)]
pub(super) struct StopSignals {
    interrupt: Option<tokio::signal::unix::Signal>,
    terminate: Option<tokio::signal::unix::Signal>,
}

#[cfg(unix)]
impl StopSignals {
    pub(super) fn listen() -> Self {
        use tokio::signal::unix::{signal, SignalKind};
        Self {
            interrupt: signal(SignalKind::interrupt()).ok(),
            terminate: signal(SignalKind::terminate()).ok(),
        }
    }

    /// Ends when somebody asks. May be dropped and asked again: nothing is lost.
    pub(super) async fn asked(&mut self) -> Stop {
        tokio::select! {
            () = next_of!(self.interrupt) => Stop::asked_by("Ctrl+C"),
            () = next_of!(self.terminate) => Stop::asked_by("SIGTERM"),
        }
    }
}

#[cfg(windows)]
pub(super) struct StopSignals {
    interrupt: Option<tokio::signal::windows::CtrlC>,
    pause: Option<tokio::signal::windows::CtrlBreak>,
    window_closed: Option<tokio::signal::windows::CtrlClose>,
    session_ends: tokio::sync::watch::Receiver<bool>,
}

#[cfg(windows)]
impl StopSignals {
    pub(super) fn listen() -> Self {
        use tokio::signal::windows::{ctrl_break, ctrl_c, ctrl_close};
        Self {
            interrupt: ctrl_c().ok(),
            pause: ctrl_break().ok(),
            window_closed: ctrl_close().ok(),
            session_ends: session::listen(),
        }
    }

    /// Ends when somebody asks. May be dropped and asked again: nothing is lost.
    pub(super) async fn asked(&mut self) -> Stop {
        let session_ends = &mut self.session_ends;
        tokio::select! {
            () = next_of!(self.interrupt) => Stop::asked_by("Ctrl+C"),
            () = next_of!(self.pause) => Stop::asked_by("Ctrl+Break"),
            () = next_of!(self.window_closed) => Stop::in_a_hurry("its window was closed"),
            Ok(_) = session_ends.wait_for(|ends| *ends) => {
                Stop::in_a_hurry("Windows ends the session")
            }
        }
    }
}

/// The window that is told when the owner signs out or shuts the computer down.
#[cfg(windows)]
mod session {
    use std::sync::OnceLock;

    use tokio::sync::watch;
    use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, WPARAM};
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::UI::WindowsAndMessaging as ui;

    pub(super) const CLASS: &str = "SwarmLLMSessionEnd";

    static ENDS: OnceLock<watch::Sender<bool>> = OnceLock::new();

    pub(super) fn listen() -> watch::Receiver<bool> {
        let ends = ENDS.get_or_init(|| {
            // A window belongs to the thread that made it, which has to read its messages.
            let thread = std::thread::Builder::new().name("session-end".into());
            if let Err(e) = thread.spawn(keep_a_window) {
                tracing::debug!(error = %e, "No thread to hear the end of the session with");
            }
            watch::Sender::new(false)
        });
        ends.subscribe()
    }

    fn keep_a_window() {
        let class: Vec<u16> = CLASS.encode_utf16().chain(Some(0)).collect();
        // SAFETY: `class` ends in a zero and outlives the window, which lives as long as
        // this function; the procedure has the signature the class asks for; `message` is
        // written by the call before it is read.
        unsafe {
            let program = GetModuleHandleW(std::ptr::null());
            let window_class = ui::WNDCLASSW {
                lpfnWndProc: Some(on_message),
                hInstance: program,
                lpszClassName: class.as_ptr(),
                ..Default::default()
            };
            let none = std::ptr::null_mut();
            // No `WS_VISIBLE`, and it is never shown.
            if ui::RegisterClassW(&window_class) == 0
                || ui::CreateWindowExW(
                    0,
                    class.as_ptr(),
                    class.as_ptr(),
                    0,
                    0,
                    0,
                    0,
                    0,
                    none,
                    none,
                    program,
                    std::ptr::null(),
                )
                .is_null()
            {
                let e = std::io::Error::last_os_error();
                tracing::debug!(error = %e, "No window to hear the end of the session with");
                return;
            }
            let mut message = ui::MSG::default();
            while ui::GetMessageW(&mut message, none, 0, 0) > 0 {
                ui::DispatchMessageW(&message);
            }
        }
    }

    unsafe extern "system" fn on_message(
        window: HWND,
        message: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        match message {
            // "May the session end?" It may: whoever owns the computer says so.
            ui::WM_QUERYENDSESSION => 1,
            // Asked, and then it did not end after all: another program objected.
            ui::WM_ENDSESSION if wparam == 0 => 0,
            ui::WM_ENDSESSION => {
                if let Some(ends) = ENDS.get() {
                    ends.send_replace(true);
                }
                // The session may be over as soon as this returns. The program ends by
                // itself before, once the node is put away.
                std::thread::sleep(super::ENDED_BY_WINDOWS_AFTER);
                0
            }
            // SAFETY: the arguments are the ones this procedure was called with.
            _ => unsafe { ui::DefWindowProcW(window, message, wparam, lparam) },
        }
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use windows_sys::Win32::UI::WindowsAndMessaging as ui;

    /// The window is there, lets the session end, and takes no "it does not end after
    /// all" for an end. That a real end stops the node is not sent here, where every
    /// daemon of this test process would hear it.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_end_of_a_session_reaches_a_window_nobody_sees() {
        let signals = StopSignals::listen();
        let class: Vec<u16> = session::CLASS.encode_utf16().chain(Some(0)).collect();
        let mut window = std::ptr::null_mut();
        for _ in 0..200 {
            // SAFETY: the name ends in a zero and outlives the call.
            window = unsafe { ui::FindWindowW(class.as_ptr(), std::ptr::null()) };
            if !window.is_null() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        assert!(!window.is_null(), "no window");
        // SAFETY: a window of this process, and messages that carry no pointer.
        unsafe {
            assert_eq!(ui::IsWindowVisible(window), 0);
            assert_eq!(ui::SendMessageW(window, ui::WM_QUERYENDSESSION, 0, 0), 1);
            assert_eq!(ui::SendMessageW(window, ui::WM_ENDSESSION, 0, 0), 0);
        }
        assert!(!*signals.session_ends.borrow());
    }

    #[test]
    fn a_hurried_stop_leaves_time_to_save_before_windows_ends_it() {
        let stop = Stop::in_a_hurry("");
        assert!(stop.drain_for + Duration::from_secs(2) <= ENDED_BY_WINDOWS_AFTER);
    }
}
