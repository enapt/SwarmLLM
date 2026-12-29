//! "Start with this computer": the entry by which the owner's own system starts
//! this program when they sign in (FUTURE_WORK #797).
//!
//! Without it a computer leaves the swarm at every restart until somebody opens
//! the program again: on Windows and a Mac nothing else starts it, on Linux only
//! a package's service does. The owner turns it on in Settings; nothing here
//! writes an entry unasked, and one they removed is never made again.
//!
//! One entry for this user, written by the program itself: a LaunchAgent on a Mac,
//! the `Run` key of the registry on Windows, an autostart file on a Linux desktop.
//! It starts the program the way it was started when the switch was turned on (its
//! arguments, its folder), plus [`FLAG`], by which that start opens no browser tab.
//!
//! **Turning it on starts nothing, and turning it off ends nothing.** On a Mac,
//! `launchctl bootstrap` would start a second node beside this one and `bootout`
//! would end the one being asked; the file alone is read at the next sign-in.
//! `RunAtLoad` without `KeepAlive`, which would undo a stop.
//!
//! Prior art (2026-12-29): the `auto-launch` crate and Tauri's plugin over it,
//! Ollama, Syncthing. Taken: the three places above, `$APPIMAGE` for an AppImage
//! (`InstallTarget`), and that Windows' Task Manager switches an entry off
//! elsewhere than in the entry (`StartupApproved`). Their traps: a path with a
//! space left unquoted; an entry the owner deleted made again (Ollama guards
//! against it); a spawned `schtasks` or PowerShell, which virus scanners report.
//! Not taken as a dependency: it has no working folder, no arguments on a Mac's
//! read-back, and its systemd entry still leaves the path unquoted.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::error::SwarmError;

/// The argument that says the owner's system started this run. It takes the folder
/// to run in where that is not the program's own: Windows starts what the `Run` key
/// names in a folder of its own choosing.
pub const FLAG: &str = "--at-login";

/// What the entry is called where its owner sees it: Task Manager's list, the
/// autostart folder.
#[cfg(any(windows, test))]
const NAME: &str = "SwarmLLM";
/// Its name on a Mac, where one is a domain we have.
#[cfg(any(target_os = "macos", test))]
const LABEL: &str = "io.github.enapt.swarmllm";
/// The longest command the registry's `Run` key starts (Microsoft, "Run and
/// RunOnce Registry Keys"). A longer one is written and never started.
#[cfg(any(windows, test))]
const LONGEST_RUN_COMMAND: usize = 260;

static STARTED_AT_LOGIN: OnceLock<()> = OnceLock::new();

/// The owner's system started this run ([`FLAG`]), to run in `folder`, or in the
/// program's own where that is empty. Called before anything reads a relative path.
pub fn begins_in(folder: &Path) {
    let _ = STARTED_AT_LOGIN.set(());
    let folder = match folder.as_os_str().is_empty() {
        true => InstalledProgram::here().map(|p| p.folder()).ok(),
        false => Some(folder.to_path_buf()),
    };
    if let Some(folder) = folder {
        if let Err(e) = std::env::set_current_dir(&folder) {
            eprintln!("Could not run in {}: {e}", folder.display());
        }
    }
    #[cfg(windows)]
    windows_run_key::put_the_window_in_the_task_bar();
}

/// Did the owner's system start this run, with nobody waiting for a page to open?
pub fn started_at_login() -> bool {
    STARTED_AT_LOGIN.get().is_some()
}

/// The program file an entry names: the one the updater replaces.
struct InstalledProgram(PathBuf);

impl InstalledProgram {
    fn here() -> std::io::Result<Self> {
        crate::update::InstallTarget::of_this_process().map(|target| Self(target.file))
    }

    fn folder(&self) -> PathBuf {
        self.0.parent().map(Path::to_path_buf).unwrap_or_default()
    }
}

/// A program to start, its arguments, and the folder it runs in.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Entry {
    program: PathBuf,
    args: Vec<String>,
    folder: PathBuf,
}

impl Entry {
    /// This run, as it would be started again.
    fn of_this_run() -> Result<Self, SwarmError> {
        let args: Option<Vec<String>> = std::env::args_os()
            .skip(1)
            .map(|a| a.into_string().ok())
            .collect();
        let entry = Self {
            program: InstalledProgram::here()?.0,
            args: args_of_the_next_start(
                args.ok_or_else(not_plain_text)?,
                std::env::var("SWARMLLM_NODE_DATA_DIR").ok(),
            ),
            folder: std::env::current_dir()?,
        };
        entry
            .is_plain_text()
            .then_some(entry)
            .ok_or_else(not_plain_text)
    }

    /// Can a line of text say it? A name that is not text would be written as another
    /// one, and a line break in one would end the entry's line.
    fn is_plain_text(&self) -> bool {
        self.program.to_str().is_some()
            && self.folder.to_str().is_some()
            && !self.command().iter().any(|w| w.contains(char::is_control))
    }

    /// The words of the command, the program first.
    fn command(&self) -> Vec<String> {
        let flag = match self.program.parent() == Some(self.folder.as_path()) {
            true => FLAG.to_string(),
            false => format!("{FLAG}={}", self.folder.display()),
        };
        let mut words = vec![self.program.display().to_string(), flag];
        words.extend(self.args.iter().cloned());
        words
    }

    /// This entry, for `program` in place of its own. One that ran in its program's
    /// folder still does.
    fn naming(&self, program: PathBuf) -> Self {
        let folder = match self.program.parent() == Some(self.folder.as_path()) {
            true => program.parent().map(Path::to_path_buf).unwrap_or_default(),
            false => self.folder.clone(),
        };
        Self {
            program,
            args: self.args.clone(),
            folder,
        }
    }
}

fn not_plain_text() -> SwarmError {
    SwarmError::Validation(
        "The folder SwarmLLM is in, or an option it was started with, has characters that a \
         system's list of programs to start cannot hold. Move it to a folder with a plain name, \
         start it there and turn this on again"
            .into(),
    )
}

/// The arguments of the next start: this run's, without what said how it began. A
/// data folder named only in this shell's environment goes with them: at a sign-in
/// that variable is not there, and the node would begin again as another one.
fn args_of_the_next_start(args: Vec<String>, data_dir_in_env: Option<String>) -> Vec<String> {
    let mut args: Vec<String> = args
        .into_iter()
        .filter(|a| a != FLAG && !a.starts_with(&format!("{FLAG}=")))
        .collect();
    // `-d x`, `-dx` and `-vd x` as well as the long form.
    let names_one = |a: &String| {
        a.starts_with("--data-dir")
            || (a.starts_with('-') && !a.starts_with("--") && a[1..].contains('d'))
    };
    if let Some(dir) = data_dir_in_env.filter(|dir| !dir.is_empty()) {
        if !args.iter().any(names_one) {
            args.insert(0, format!("--data-dir={dir}"));
        }
    }
    args
}

/// Will this computer start SwarmLLM when its owner signs in? `None` where there is
/// nothing to switch: a package's service or a container starts it, or nobody signs
/// in to a desktop here. An entry that is there can always be turned off.
pub fn is_on(anchor: bool) -> Option<bool> {
    let on = place()?.starts_us();
    (on || is_offered(anchor)).then_some(on)
}

fn is_offered(anchor: bool) -> bool {
    if anchor || super::network::running_in_container() {
        return false;
    }
    if !cfg!(target_os = "linux") {
        return true;
    }
    let a_desktop = ["XDG_CURRENT_DESKTOP", "WAYLAND_DISPLAY", "DISPLAY"]
        .iter()
        .any(|v| std::env::var_os(v).is_some_and(|v| !v.is_empty()));
    a_desktop && !super::network::is_wsl2() && !crate::update::looks_like_packaged_install()
}

/// Turn it on or off, on the owner's word.
pub fn set(on: bool, anchor: bool) -> Result<(), SwarmError> {
    let (true, Some(place)) = (is_a_change(is_on(anchor), on)?, place()) else {
        return Ok(());
    };
    if on {
        place.write(&Entry::of_this_run()?)?;
    } else {
        place.remove()?;
    }
    tracing::info!(on, "Starting with this computer was switched in Settings");
    Ok(())
}

/// Is `asked` anything but what is so ([`is_on`])? Said again by a caller that sends
/// every setting it knows (the page sends only what changed), it touches nothing: an
/// entry that Task Manager switched off is not deleted, nor one that works written
/// again for however this run began.
fn is_a_change(is_on: Option<bool>, asked: bool) -> Result<bool, SwarmError> {
    match (is_on, asked) {
        (Some(on), asked) => Ok(on != asked),
        (None, false) => Ok(false),
        (None, true) => Err(SwarmError::Validation(
            "SwarmLLM cannot be set to start at sign-in here: a service or a container starts \
             it, or nobody signs in to a desktop on this computer"
                .into(),
        )),
    }
}

/// The owner moved the program: an entry that names a file which is gone is made to
/// name this one. Only one we wrote for a node started like this one, and never one
/// that is not there: they switched it off.
pub fn follow_a_moved_program() {
    let (Some(place), Ok(here)) = (place(), Entry::of_this_run()) else {
        return;
    };
    match place.follow(&here) {
        Ok(false) => {}
        Ok(true) => tracing::info!(
            program = %here.program.display(),
            "SwarmLLM was moved: this computer starts it from its new place at the next sign-in"
        ),
        Err(e) => {
            tracing::warn!(error = %e, "Could not name the moved program for the next sign-in")
        }
    }
}

// ---- Where each system keeps it ----

/// A Mac's or a Linux desktop's entry: a file of this user's.
#[cfg(any(unix, test))]
struct EntryFile {
    path: PathBuf,
    render: fn(&Entry) -> String,
    program_in: fn(&str) -> Option<PathBuf>,
    switched_off: fn(&str) -> bool,
}

#[cfg(target_os = "macos")]
fn place() -> Option<EntryFile> {
    dirs::home_dir().map(|home| launch_agent(&home))
}

#[cfg(all(unix, not(target_os = "macos")))]
fn place() -> Option<EntryFile> {
    dirs::config_dir().map(|dir| autostart_file(&dir))
}

#[cfg(windows)]
fn place() -> Option<windows_run_key::RunKey> {
    Some(windows_run_key::RunKey(NAME))
}

#[cfg(any(target_os = "macos", test))]
fn launch_agent(home: &Path) -> EntryFile {
    EntryFile {
        path: home.join(format!("Library/LaunchAgents/{LABEL}.plist")),
        render: launch_agent_text,
        program_in: |text| {
            let args = text.split("<key>ProgramArguments</key>").nth(1)?;
            let first = args.split("<string>").nth(1)?.split("</string>").next()?;
            Some(from_xml(first).into())
        },
        switched_off: |_| false,
    }
}

#[cfg(any(all(unix, not(target_os = "macos")), test))]
fn autostart_file(config_dir: &Path) -> EntryFile {
    EntryFile {
        path: config_dir.join("autostart/swarmllm.desktop"),
        render: autostart_text,
        program_in: |text| {
            let exec = text.lines().find_map(|l| l.strip_prefix("Exec="))?;
            first_word_of_exec(exec).map(PathBuf::from)
        },
        // How a desktop's own settings switch an entry off without deleting it.
        switched_off: |text| {
            let says = |line: &str| text.lines().any(|l| l.trim().eq_ignore_ascii_case(line));
            says("Hidden=true") || says("X-GNOME-Autostart-enabled=false")
        },
    }
}

#[cfg(any(unix, test))]
impl EntryFile {
    fn text(&self) -> Option<String> {
        std::fs::read_to_string(&self.path).ok()
    }

    fn starts_us(&self) -> bool {
        self.text().is_some_and(|text| !(self.switched_off)(&text))
    }

    /// Beside it and renamed, so that a sign-in never reads half of one.
    fn write(&self, entry: &Entry) -> Result<(), SwarmError> {
        if let Some(folder) = self.path.parent() {
            std::fs::create_dir_all(folder)?;
        }
        let half = self.path.with_extension("tmp");
        std::fs::write(&half, (self.render)(entry))?;
        std::fs::rename(&half, &self.path).inspect_err(|_| {
            let _ = std::fs::remove_file(&half);
        })?;
        Ok(())
    }

    fn remove(&self) -> Result<(), SwarmError> {
        match std::fs::remove_file(&self.path) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.into()),
            _ => Ok(()),
        }
    }

    fn follow(&self, here: &Entry) -> Result<bool, SwarmError> {
        let Some(text) = self.text() else {
            return Ok(false);
        };
        let moved = is_ours_and_moved(&text, here, self.program_in, |e| (self.render)(e));
        if moved {
            self.write(here)?;
        }
        Ok(moved)
    }
}

/// Is `text` what we would write for a node like `here`, but for a program that is no
/// longer there? One changed by hand is not ours to change.
fn is_ours_and_moved(
    text: &str,
    here: &Entry,
    program_in: impl Fn(&str) -> Option<PathBuf>,
    render: impl Fn(&Entry) -> String,
) -> bool {
    let Some(named) = program_in(text) else {
        return false;
    };
    named != here.program && !named.exists() && render(&here.naming(named)) == text
}

#[cfg(any(target_os = "macos", test))]
fn launch_agent_text(entry: &Entry) -> String {
    let words: String = entry
        .command()
        .iter()
        .map(|w| format!("    <string>{}</string>\n", to_xml(w)))
        .collect();
    // `ProcessType`: without it launchd holds the program back as background work. No
    // `WorkingDirectory`: launchd starts nothing where that folder is gone, and
    // [`FLAG`] carries it.
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \
         \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n\
         <plist version=\"1.0\">\n<dict>\n\
         \x20 <key>Label</key>\n  <string>{LABEL}</string>\n\
         \x20 <key>ProgramArguments</key>\n  <array>\n{words}  </array>\n\
         \x20 <key>RunAtLoad</key>\n  <true/>\n\
         \x20 <key>ProcessType</key>\n  <string>Interactive</string>\n\
         </dict>\n</plist>\n"
    )
}

#[cfg(any(target_os = "macos", test))]
fn to_xml(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

#[cfg(any(target_os = "macos", test))]
fn from_xml(text: &str) -> String {
    text.replace("&gt;", ">")
        .replace("&lt;", "<")
        .replace("&amp;", "&")
}

#[cfg(any(all(unix, not(target_os = "macos")), test))]
fn autostart_text(entry: &Entry) -> String {
    let command: Vec<String> = entry.command().iter().map(|w| to_exec_word(w)).collect();
    format!(
        "[Desktop Entry]\nType=Application\nName=SwarmLLM\n\
         Comment=Switched on in SwarmLLM's settings\nExec={}\nTerminal=false\n",
        command.join(" ")
    )
}

/// A word of a desktop entry's `Exec`: quoted, with the four characters a quoted word
/// reserves escaped, `%` doubled, and every backslash doubled once more, because the
/// value is itself a string with escapes (Desktop Entry Specification, "The Exec key").
#[cfg(any(all(unix, not(target_os = "macos")), test))]
fn to_exec_word(word: &str) -> String {
    let mut quoted = String::from("\"");
    for c in word.chars() {
        match c {
            '\\' => quoted.push_str("\\\\\\\\"),
            '"' | '`' | '$' => {
                quoted.push_str("\\\\");
                quoted.push(c);
            }
            '%' => quoted.push_str("%%"),
            c => quoted.push(c),
        }
    }
    quoted.push('"');
    quoted
}

/// The first word of an `Exec` written by [`to_exec_word`].
#[cfg(any(all(unix, not(target_os = "macos")), test))]
fn first_word_of_exec(exec: &str) -> Option<String> {
    let mut chars = exec.strip_prefix('"')?.chars().peekable();
    let mut word = String::new();
    while let Some(c) = chars.next() {
        match c {
            '"' => return Some(word),
            '%' => {
                chars.next_if_eq(&'%')?;
                word.push('%');
            }
            '\\' => {
                chars.next_if_eq(&'\\')?;
                match chars.next()? {
                    '\\' => {
                        chars.next_if_eq(&'\\')?;
                        word.push('\\');
                    }
                    c => word.push(c),
                }
            }
            c => word.push(c),
        }
    }
    None
}

/// The command as one line, each word quoted the way Windows programs take a line
/// apart (`CommandLineToArgvW`): backslashes count only before a quote.
#[cfg(any(windows, test))]
fn run_command(entry: &Entry) -> String {
    let word = |word: &String| {
        let mut quoted = String::from("\"");
        let mut slashes = 0;
        for c in word.chars() {
            match c {
                '\\' => slashes += 1,
                '"' => quoted.push_str(&"\\".repeat(slashes * 2 + 1)),
                _ => quoted.push_str(&"\\".repeat(slashes)),
            }
            if c != '\\' {
                slashes = 0;
                quoted.push(c);
            }
        }
        quoted.push_str(&"\\".repeat(slashes * 2));
        quoted.push('"');
        quoted
    };
    let words: Vec<String> = entry.command().iter().map(word).collect();
    words.join(" ")
}

/// The program a [`run_command`] names: a path holds no quote on Windows.
#[cfg(any(windows, test))]
fn program_of_a_run_command(command: &str) -> Option<PathBuf> {
    let (program, _) = command.strip_prefix('"')?.split_once('"')?;
    Some(program.into())
}

#[cfg(any(windows, test))]
fn fits_the_run_key(command: &str) -> Result<(), SwarmError> {
    if command.encode_utf16().count() <= LONGEST_RUN_COMMAND {
        return Ok(());
    }
    Err(SwarmError::Validation(format!(
        "Windows starts a program at sign-in only where its path and options are at most \
         {LONGEST_RUN_COMMAND} characters long. Move the SwarmLLM folder to a shorter path, for \
         example C:\\SwarmLLM, start it there and turn this on again"
    )))
}

/// Has Task Manager ("Startup apps") switched the entry off? It writes what it was
/// told beside the entry, never into it: twelve bytes, the first of them odd where it
/// is off. Nothing written means nobody touched it.
#[cfg(any(windows, test))]
fn task_manager_says_off(approved: Option<&[u8]>) -> bool {
    approved
        .and_then(|bytes| bytes.first())
        .is_some_and(|b| b & 1 == 1)
}

#[cfg(windows)]
mod windows_run_key {
    use super::*;
    use windows_sys::Win32::Foundation::{ERROR_FILE_NOT_FOUND, ERROR_SUCCESS};
    use windows_sys::Win32::System::Registry as reg;

    const RUN: &str = r"Software\Microsoft\Windows\CurrentVersion\Run";
    const APPROVED: &str =
        r"Software\Microsoft\Windows\CurrentVersion\Explorer\StartupApproved\Run";

    /// This user's value of that name under the `Run` key.
    pub(super) struct RunKey(pub(super) &'static str);

    fn wide(text: &str) -> Vec<u16> {
        text.encode_utf16().chain(Some(0)).collect()
    }

    fn answer(code: u32) -> std::io::Result<()> {
        match code {
            ERROR_SUCCESS => Ok(()),
            code => Err(std::io::Error::from_raw_os_error(code as i32)),
        }
    }

    impl RunKey {
        fn read(&self, key: &str, kind: u32) -> Option<Vec<u8>> {
            let (key, name) = (wide(key), wide(self.0));
            let mut bytes = vec![0u8; 4096];
            let mut len = bytes.len() as u32;
            // SAFETY: both names end in a zero, `len` says how large `bytes` is, and the
            // call writes no more than that and says how much.
            let code = unsafe {
                reg::RegGetValueW(
                    reg::HKEY_CURRENT_USER,
                    key.as_ptr(),
                    name.as_ptr(),
                    kind,
                    std::ptr::null_mut(),
                    bytes.as_mut_ptr().cast(),
                    &mut len,
                )
            };
            answer(code).ok()?;
            bytes.truncate(len as usize);
            Some(bytes)
        }

        fn command(&self) -> Option<String> {
            let bytes = self.read(RUN, reg::RRF_RT_REG_SZ)?;
            let wide: Vec<u16> = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| u16::from_le_bytes(*b))
                .take_while(|c| *c != 0)
                .collect();
            String::from_utf16(&wide).ok()
        }

        fn delete(&self, key: &str) -> Result<(), SwarmError> {
            let (key, name) = (wide(key), wide(self.0));
            // SAFETY: both names end in a zero and outlive the call.
            let code = unsafe {
                reg::RegDeleteKeyValueW(reg::HKEY_CURRENT_USER, key.as_ptr(), name.as_ptr())
            };
            match code {
                ERROR_FILE_NOT_FOUND => Ok(()),
                code => Ok(answer(code)?),
            }
        }

        pub(super) fn starts_us(&self) -> bool {
            self.command().is_some()
                && !task_manager_says_off(self.read(APPROVED, reg::RRF_RT_REG_BINARY).as_deref())
        }

        fn write_command(&self, entry: &Entry) -> Result<(), SwarmError> {
            let command = run_command(entry);
            fits_the_run_key(&command)?;
            let (key, name, value) = (wide(RUN), wide(self.0), wide(&command));
            // SAFETY: the names end in a zero, and the length is that of `value`, its
            // closing zero included.
            let code = unsafe {
                reg::RegSetKeyValueW(
                    reg::HKEY_CURRENT_USER,
                    key.as_ptr(),
                    name.as_ptr(),
                    reg::REG_SZ,
                    value.as_ptr().cast(),
                    (value.len() * 2) as u32,
                )
            };
            Ok(answer(code)?)
        }

        /// The owner asks for it here, whatever Task Manager was told before.
        pub(super) fn write(&self, entry: &Entry) -> Result<(), SwarmError> {
            self.write_command(entry)?;
            self.delete(APPROVED)
        }

        pub(super) fn remove(&self) -> Result<(), SwarmError> {
            self.delete(RUN)?;
            self.delete(APPROVED)
        }

        /// What Task Manager was told stays: a program that moved is no answer to it.
        pub(super) fn follow(&self, here: &Entry) -> Result<bool, SwarmError> {
            let Some(command) = self.command() else {
                return Ok(false);
            };
            let moved = is_ours_and_moved(&command, here, program_of_a_run_command, run_command);
            if moved {
                self.write_command(here)?;
            }
            Ok(moved)
        }
    }

    /// The program's window opens with it. At a sign-in nobody asked to see it, so it
    /// goes to the task bar, where it still says that SwarmLLM runs and can be closed:
    /// never hidden (the security page's promise).
    pub(super) fn put_the_window_in_the_task_bar() {
        use windows_sys::Win32::System::Console::GetConsoleWindow;
        use windows_sys::Win32::UI::WindowsAndMessaging::{ShowWindow, SW_SHOWMINNOACTIVE};
        // SAFETY: no arguments, and a window handle that is checked before it is used.
        unsafe {
            let window = GetConsoleWindow();
            if !window.is_null() {
                ShowWindow(window, SW_SHOWMINNOACTIVE);
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Against this user's real registry, under a name of its own.
        #[test]
        fn the_run_key_is_written_read_followed_and_cleared() {
            let key = RunKey("SwarmLLM unit test");
            let here = Entry {
                program: std::env::current_exe().unwrap(),
                args: vec!["run".into()],
                folder: std::env::temp_dir(),
            };
            key.remove().unwrap();
            assert!(!key.starts_us());
            assert!(!key.follow(&here).unwrap(), "an entry that is not there");
            assert!(!key.starts_us());
            key.write(&here.naming(r"C:\gone\swarmllm.exe".into()))
                .unwrap();
            assert!(key.starts_us());
            assert!(key.follow(&here).unwrap());
            assert_eq!(key.command(), Some(run_command(&here)));
            key.remove().unwrap();
            assert_eq!(key.command(), None);
            key.remove().unwrap();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(program: &str, folder: &str, args: &[&str]) -> Entry {
        Entry {
            program: program.into(),
            args: args.iter().map(|a| a.to_string()).collect(),
            folder: folder.into(),
        }
    }

    /// A shell's own reading of an `Exec` value, after the string escapes of the file.
    fn exec_words(exec: &str) -> Vec<String> {
        let unescaped = exec.replace("\\\\", "\\").replace("%%", "%");
        let (mut words, mut word, mut inside) = (Vec::new(), String::new(), false);
        let mut chars = unescaped.chars();
        while let Some(c) = chars.next() {
            match c {
                '"' if inside => {
                    words.push(std::mem::take(&mut word));
                    inside = false;
                }
                '"' => inside = true,
                '\\' if inside => word.extend(chars.next()),
                c if inside => word.push(c),
                _ => {}
            }
        }
        words
    }

    /// `CommandLineToArgvW`'s reading of a line.
    fn line_words(line: &str) -> Vec<String> {
        let (mut words, mut word, mut inside, mut slashes) =
            (Vec::new(), String::new(), false, 0usize);
        for c in line.chars().chain(Some(' ')) {
            if c == '\\' {
                slashes += 1;
                continue;
            }
            if c == '"' {
                word.push_str(&"\\".repeat(slashes / 2));
                match slashes % 2 {
                    1 => word.push('"'),
                    _ => inside = !inside,
                }
            } else {
                word.push_str(&"\\".repeat(slashes));
                match c {
                    ' ' if !inside => words.push(std::mem::take(&mut word)),
                    c => word.push(c),
                }
            }
            slashes = 0;
        }
        words
    }

    const AWKWARD: [&str; 5] = [
        "run",
        "--data-dir=/home/a b/50% \"new\" $HOME `x`",
        r"C:\Users\A B\",
        r#"a\"b\\"#,
        "<&>",
    ];

    /// A path with a space, a quote, a `%` or a backslash is started as it is: the trap
    /// of every project looked at.
    #[test]
    fn a_command_is_read_back_word_for_word() {
        let entry = entry("/opt/my apps/swarm & co/swarmllm", "/srv/a b", &AWKWARD);
        let words = entry.command();
        assert_eq!(words[1], "--at-login=/srv/a b");

        let desktop = autostart_text(&entry);
        let exec = desktop
            .lines()
            .find_map(|l| l.strip_prefix("Exec="))
            .unwrap();
        assert_eq!(exec_words(exec), words);
        assert_eq!(line_words(&run_command(&entry)), words);
        let agent = launch_agent_text(&entry);
        let told: Vec<String> = agent
            .split("<array>")
            .nth(1)
            .and_then(|a| a.split("</array>").next())
            .unwrap()
            .lines()
            .filter_map(|l| l.trim().strip_prefix("<string>")?.strip_suffix("</string>"))
            .map(from_xml)
            .collect();
        assert_eq!(told, words);
        assert!(!agent.contains("KeepAlive"), "it would undo a stop");
    }

    /// In the program's own folder, where a double-click starts it, the folder goes
    /// unsaid: Windows takes 260 characters in all.
    #[test]
    fn the_folder_is_named_only_where_it_is_not_the_programs() {
        let at_home = entry("/opt/s/swarmllm", "/opt/s", &[]);
        assert_eq!(at_home.command(), ["/opt/s/swarmllm", FLAG]);
        assert!(fits_the_run_key(&"x".repeat(LONGEST_RUN_COMMAND)).is_ok());
        let refused = fits_the_run_key(&"x".repeat(LONGEST_RUN_COMMAND + 1));
        assert!(matches!(refused, Err(SwarmError::Validation(_))));
    }

    #[test]
    fn the_next_start_is_this_one_again() {
        let next = |args: &[&str], env: Option<&str>| {
            let args = args.iter().map(|a| a.to_string()).collect();
            args_of_the_next_start(args, env.map(String::from))
        };
        assert_eq!(next(&["--at-login", "run", "-v"], None), ["run", "-v"]);
        assert_eq!(next(&["--at-login=/x", "run"], None), ["run"]);
        // The folder a shell's variable named is not known at a sign-in.
        assert_eq!(next(&["run"], Some("/d")), ["--data-dir=/d", "run"]);
        for given in [
            &["run", "-d", "/e"][..],
            &["run", "-vd", "/e"],
            &["--data-dir=/e"],
        ] {
            assert_eq!(next(given, Some("/d")), given, "named already");
        }
    }

    /// Asked for what is so, the switch touches nothing.
    #[test]
    fn only_a_change_of_the_switch_touches_the_entry() {
        assert!(is_a_change(Some(false), true).unwrap());
        assert!(is_a_change(Some(true), false).unwrap());
        // Off in Task Manager and "off" said again: the entry stays.
        assert!(!is_a_change(Some(false), false).unwrap());
        assert!(!is_a_change(Some(true), true).unwrap());
        assert!(!is_a_change(None, false).unwrap());
        assert!(matches!(
            is_a_change(None, true),
            Err(SwarmError::Validation(_))
        ));
    }

    #[test]
    fn what_a_line_cannot_say_is_refused() {
        assert!(entry("/opt/my apps/swarmllm", "/srv/ä b", &AWKWARD).is_plain_text());
        assert!(!entry("/opt/a\nb/swarmllm", "/srv", &[]).is_plain_text());
        assert!(!entry("/opt/swarmllm", "/srv", &["--model=a\rb"]).is_plain_text());
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStringExt;
            let mut odd = entry("/opt/swarmllm", "/srv", &[]);
            odd.program = std::ffi::OsString::from_vec(b"/opt/\xff/swarmllm".to_vec()).into();
            assert!(!odd.is_plain_text());
        }
    }

    /// The owner's word is the only thing that makes an entry; a moved program is
    /// followed, and nothing else is changed.
    #[test]
    fn an_entry_follows_a_program_that_moved_and_is_never_made_unasked() {
        let dir = tempfile::tempdir().unwrap();
        let new = dir.path().join("new place/swarmllm");
        std::fs::create_dir_all(new.parent().unwrap()).unwrap();
        std::fs::write(&new, "").unwrap();
        let folder = new.parent().unwrap().display().to_string();
        let here = entry(&new.display().to_string(), &folder, &["run"]);
        let old = here.naming(dir.path().join("old & gone/swarmllm"));

        for place in [launch_agent(dir.path()), autostart_file(dir.path())] {
            assert!(!place.follow(&here).unwrap(), "none there");
            assert!(!place.path.exists());

            place.write(&old).unwrap();
            assert!(place.starts_us());
            assert!(place.follow(&here).unwrap());
            assert_eq!(place.text(), Some((place.render)(&here)));
            assert!(!place.follow(&here).unwrap(), "it names this one now");

            // A second copy that is still there keeps its entry.
            let other = dir.path().join("other");
            std::fs::write(&other, "").unwrap();
            place.write(&here.naming(other)).unwrap();
            assert!(!place.follow(&here).unwrap());
            // So does a node started another way, and an entry changed by hand.
            place
                .write(&Entry {
                    args: vec![],
                    ..old.clone()
                })
                .unwrap();
            assert!(!place.follow(&here).unwrap());
            std::fs::write(&place.path, (place.render)(&old) + "\n").unwrap();
            assert!(!place.follow(&here).unwrap());

            place.remove().unwrap();
            assert!(!place.starts_us());
            place.remove().unwrap();
        }
    }

    /// The registry's line is followed by the same rule.
    #[test]
    fn a_run_command_names_its_program() {
        let gone = entry(r"C:\gone away\swarmllm.exe", r"C:\data", &["run"]);
        let here = gone.naming(r"C:\here\swarmllm.exe".into());
        let follows =
            |text: &str| is_ours_and_moved(text, &here, program_of_a_run_command, run_command);
        let line = run_command(&gone);
        assert_eq!(
            program_of_a_run_command(&line),
            Some(gone.program.clone()),
            "{line}"
        );
        assert!(follows(&line));
        assert!(!follows(&run_command(&here)));
        assert!(!follows(r"C:\gone\swarmllm.exe run"), "written by hand");
    }

    /// "The file is there" is not "it will start": each system has its own switch.
    #[test]
    fn one_switched_off_in_the_systems_own_settings_is_off() {
        let dir = tempfile::tempdir().unwrap();
        let place = autostart_file(dir.path());
        let here = entry("/opt/swarmllm", "/opt", &[]);
        for line in ["Hidden=true", "X-GNOME-Autostart-enabled=false"] {
            place.write(&here).unwrap();
            assert!(place.starts_us());
            std::fs::write(&place.path, autostart_text(&here) + line + "\n").unwrap();
            assert!(!place.starts_us(), "{line}");
        }
        assert!(!task_manager_says_off(None));
        assert!(!task_manager_says_off(Some(&[2, 0, 0, 0])));
        assert!(!task_manager_says_off(Some(&[6, 0, 0, 0])));
        assert!(task_manager_says_off(Some(&[3, 0, 0, 0, 9, 9])));
        assert_eq!(NAME, "SwarmLLM");
    }

    /// The system's own reader takes the file.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_mac_reads_the_launch_agent() {
        let dir = tempfile::tempdir().unwrap();
        let place = launch_agent(dir.path());
        place
            .write(&entry("/opt/my apps & co/swarmllm", "/srv/a b", &AWKWARD))
            .unwrap();
        let lint = std::process::Command::new("plutil")
            .arg("-lint")
            .arg(&place.path)
            .output()
            .unwrap();
        assert!(lint.status.success(), "{lint:?}");
    }
}
