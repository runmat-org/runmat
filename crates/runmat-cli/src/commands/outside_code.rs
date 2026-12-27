//! Whether design values computed by a command may run outside code: Python, Java, compiled MEX
//! files, outside libraries and other programs.
//!
//! They may not, unless the person says so for one project and this one command: with
//! `--allow-programs <project folder>`, or by answering the question a terminal shows.
//! Nothing is kept, and nothing else allows it: no file, no environment variable and no choice
//! made in the desktop app. Without a terminal the command refuses and prints the option.

use anyhow::{bail, Context, Result};
use runmat_design_tools::inspect::m_values::{
    with_outside_code_host, with_outside_code_host_in, OutsideCode, OutsideCodeHost,
    OutsideCodeKind, OutsideCodeUse,
};
use runmat_runtime::interrupt::is_cancelled;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::mpsc;
use std::time::{Duration, Instant};

/* Every text about this is here, in the app's words (outside-code.ts there). */
pub const OPTION_NAME: &str = "allow-programs";
pub const OPTION: &str = "--allow-programs";
pub const HELP: &str =
    "Let designs in this project folder run Python, Java, MEX files and external \
    programs, for this command only. Programs like this can do anything you can on this computer";

/// A line that arrives sooner was typed before the question could be read.
const ANSWER_DELAY: Duration = Duration::from_millis(500);

/// Runs `f`, whose design values may run outside code in the project folder `allowed` names.
pub fn with_permission<R>(allowed: Option<&Path>, f: impl FnOnce() -> R) -> Result<R> {
    Ok(with_outside_code_host(command_line(allowed)?, f))
}

/// [`with_permission`] for a command that waits, such as a study's run: its load signals and its
/// parts' values may run outside code in the project folder `allowed` names.
pub async fn with_permission_in<R>(
    allowed: Option<&Path>,
    command: impl std::future::Future<Output = Result<R>>,
) -> Result<R> {
    with_outside_code_host_in(command_line(allowed)?, command).await
}

fn command_line(allowed: Option<&Path>) -> Result<Rc<dyn OutsideCodeHost>> {
    let allowed = allowed
        .map(|folder| {
            let folder = std::fs::canonicalize(folder)
                .with_context(|| format!("{OPTION}: {}", folder.display()))?;
            if !folder.is_dir() {
                bail!("{OPTION} takes a project's folder: {}", folder.display());
            }
            Ok(folder)
        })
        .transpose()?;
    let host = CommandLine {
        allowed,
        answers: RefCell::default(),
    };
    Ok(Rc::new(host))
}

/// Takes `--allow-programs <folder>` out of arguments another parser reads.
pub fn take_option(args: &mut Vec<String>) -> Result<Option<PathBuf>> {
    let mut folder = None;
    while let Some(at) = args
        .iter()
        .position(|arg| arg == OPTION || arg.starts_with(&format!("{OPTION}=")))
    {
        if folder.is_some() {
            bail!("{OPTION} names one project");
        }
        let option = args.remove(at);
        folder = Some(PathBuf::from(match option.split_once('=') {
            Some((_, value)) => value.to_owned(),
            None if at < args.len() => args.remove(at),
            None => bail!("{OPTION} needs the project's folder"),
        }));
    }
    Ok(folder)
}

struct CommandLine {
    allowed: Option<PathBuf>,
    /// The projects already asked about, or refused for want of a terminal.
    answers: RefCell<BTreeMap<PathBuf, bool>>,
}

impl OutsideCodeHost for CommandLine {
    fn decision(&self, project: &Path) -> OutsideCode {
        let allowed = self.allowed.as_deref() == Some(project)
            || self.answers.borrow().get(project) == Some(&true);
        if allowed {
            OutsideCode::Allowed
        } else {
            OutsideCode::Ask
        }
    }

    fn refused(&self, project: &Path, used: &OutsideCodeUse) -> OutsideCode {
        if !self.answers.borrow().contains_key(project) {
            let allow = if std::io::stdin().is_terminal() && std::io::stderr().is_terminal() {
                ask(project, used)
            } else {
                explain(project, used);
                false
            };
            self.answers
                .borrow_mut()
                .insert(project.to_path_buf(), allow);
        }
        self.decision(project)
    }
}

fn used_name(kind: OutsideCodeKind) -> &'static str {
    match kind {
        OutsideCodeKind::Python => "Python",
        OutsideCodeKind::Java => "Java",
        OutsideCodeKind::Mex => "a compiled MEX file",
        OutsideCodeKind::NativeLibrary => "a native library",
        OutsideCodeKind::Program => "an external program",
    }
}

/// The programs the question is about, in the app's words.
fn programs(kind: OutsideCodeKind) -> &'static str {
    match kind {
        OutsideCodeKind::Python => "Python and external programs",
        OutsideCodeKind::Java => "Java and external programs",
        OutsideCodeKind::Mex => "MEX files and external programs",
        OutsideCodeKind::NativeLibrary => "native libraries and external programs",
        OutsideCodeKind::Program => "external programs",
    }
}

/// `text` without the characters that would change what a terminal shows.
fn plain(text: &str) -> String {
    text.chars()
        .filter(|c| {
            !c.is_control()
                && !matches!(c, '\u{200b}'..='\u{200f}' | '\u{2028}'..='\u{202e}' | '\u{2060}'..='\u{206f}' | '\u{feff}')
        })
        .collect()
}

fn place(used: &OutsideCodeUse) -> Option<String> {
    let file = plain(used.file.as_deref()?);
    Some(match used.line {
        Some(line) => format!("{file}, line {line}"),
        None => file,
    })
}

/// The question in a terminal. Only a typed `y` or `yes` allows; Enter, an ended input and Ctrl-C
/// don't.
fn ask(project: &Path, used: &OutsideCodeUse) -> bool {
    let name = project.file_name().unwrap_or(project.as_os_str());
    // Not locked while it waits: what ends the command says so on this screen first.
    let mut screen = std::io::stderr();
    let _ = writeln!(
        screen,
        "\nAllow \"{}\" to run {}?\n\
         This project uses {} to work out some of its values. Programs like this can do anything \
         you can on this computer, including reading saved passwords and deleting files. Allow it only if \
         you trust everyone who can edit this project.",
        plain(&name.to_string_lossy()),
        programs(used.kind),
        used_name(used.kind),
    );
    if let Some(place) = place(used) {
        let _ = writeln!(screen, "Asked by {place}");
    }
    loop {
        let _ = write!(screen, "Allow for this command only? [y/N] ");
        let _ = screen.flush();
        let shown = Instant::now();
        let Some(answer) = typed_line(is_cancelled) else {
            let _ = writeln!(screen);
            return false;
        };
        if shown.elapsed() < ANSWER_DELAY {
            continue;
        }
        let answer = answer.trim();
        return answer.eq_ignore_ascii_case("y") || answer.eq_ignore_ascii_case("yes");
    }
}

/// The next line typed, or `None` when the input ends or the command is `cancelled` first. The
/// thread that reads then stays behind: the command ends with it.
fn typed_line(cancelled: impl Fn() -> bool) -> Option<String> {
    let (typed, line) = mpsc::channel();
    std::thread::spawn(move || {
        let mut text = String::new();
        let read = std::io::stdin().read_line(&mut text);
        let _ = typed.send(read.is_ok_and(|bytes| bytes > 0).then_some(text));
    });
    loop {
        let answer = line.recv_timeout(Duration::from_millis(50));
        if cancelled() {
            return None;
        }
        match answer {
            Ok(text) => return text,
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => return None,
        }
    }
}

/// Without a terminal: what was refused, and the option that allows it.
fn explain(project: &Path, used: &OutsideCodeUse) {
    let at = place(used)
        .map(|place| format!("{place}: "))
        .unwrap_or_default();
    eprintln!(
        "{at}this project uses {} to work out some of its values, which isn't allowed yet. \
         Programs like this can do anything you can on this computer, including reading saved passwords \
         and deleting files. If you trust everyone who can edit this project, allow it for one \
         command with:\n  {OPTION} {}",
        used_name(used.kind),
        shell_word(&project.to_string_lossy()),
    );
}

/// `path` as one word of a command line, safe to copy.
fn shell_word(path: &str) -> String {
    if path != plain(path) {
        return "<the project's folder>".into();
    }
    if path
        .chars()
        .all(|c| c.is_alphanumeric() || "/._-+:".contains(c))
    {
        path.into()
    } else if cfg!(windows) {
        format!("\"{path}\"")
    } else {
        format!("'{}'", path.replace('\'', r"'\''"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|arg| arg.to_string()).collect()
    }

    #[test]
    fn the_option_comes_out_of_a_design_command() {
        let mut design = args(&["export", "a.part", OPTION, "/p", "--format", "step"]);
        assert_eq!(take_option(&mut design).unwrap(), Some("/p".into()));
        assert_eq!(design, args(&["export", "a.part", "--format", "step"]));
        let mut design = args(&["export", "a.part", "--allow-programs=/p q"]);
        assert_eq!(take_option(&mut design).unwrap(), Some("/p q".into()));
        assert_eq!(take_option(&mut design).unwrap(), None);
        assert!(take_option(&mut args(&["export", OPTION])).is_err());
        assert!(take_option(&mut args(&[OPTION, "/p", OPTION, "/q"])).is_err());
    }

    #[test]
    fn the_option_has_one_name() {
        assert_eq!(OPTION, format!("--{OPTION_NAME}"));
    }

    #[test]
    fn the_option_allows_the_project_it_names_and_no_other() {
        let host = CommandLine {
            allowed: Some("/p".into()),
            answers: RefCell::default(),
        };
        assert!(host.decision(Path::new("/p")) == OutsideCode::Allowed);
        for other in ["/q", "/p/lib", "/", "/P"] {
            assert!(
                host.decision(Path::new(other)) == OutsideCode::Ask,
                "{other}"
            );
        }
    }

    #[test]
    fn the_printed_folder_is_one_word_to_copy() {
        assert_eq!(shell_word("/work/camera-drone"), "/work/camera-drone");
        if cfg!(unix) {
            assert_eq!(shell_word("/work/ada's drone"), r"'/work/ada'\''s drone'");
        }
        assert_eq!(plain("lift\nprofile"), "liftprofile");
    }
}
