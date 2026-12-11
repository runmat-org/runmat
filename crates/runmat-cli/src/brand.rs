//! The name the command line answers to.
//!
//! One binary installs under three names: `runmat`, `buildcad` and `runfea`. The installers and
//! install scripts put all three on the PATH (symlinks on macOS and Linux, hard links or `.cmd`
//! shims on Windows). The command reads the file name it was started under (`argv[0]` without
//! `.exe`) and uses that name in usage lines, `--help`, `--version` and the commands it suggests
//! in errors. Every name runs the same command set; `buildcad --help` lists the CAD commands
//! first and `runfea --help` lists the FEA commands first. Any other name answers as `runmat`.

use clap::Command;
use std::ffi::OsStr;
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CliBrand {
    RunMat,
    BuildCad,
    RunFea,
}

/// Subcommands `buildcad --help` lists first, in this order.
const BUILDCAD_FIRST: &[&str] = &["design", "check", "fmt"];
/// Subcommands `runfea --help` lists first, in this order.
const RUNFEA_FIRST: &[&str] = &["run", "check", "plan", "mesh", "snapshot", "reassess"];

static CURRENT: OnceLock<CliBrand> = OnceLock::new();

impl CliBrand {
    pub const ALL: [CliBrand; 3] = [CliBrand::RunMat, CliBrand::BuildCad, CliBrand::RunFea];

    /// The brand for the file name the process was started under. The match ignores case and a
    /// trailing `.exe`; any other name is `runmat`.
    pub fn from_argv0(argv0: Option<&OsStr>) -> Self {
        let Some(path) = argv0.and_then(OsStr::to_str) else {
            return CliBrand::RunMat;
        };
        // Both separators: Windows passes backslashes, and argv[0] can be any string.
        let name = path.rsplit(['/', '\\']).next().unwrap_or(path);
        let lower = name.to_ascii_lowercase();
        let stem = lower.strip_suffix(".exe").unwrap_or(&lower);
        CliBrand::ALL
            .into_iter()
            .find(|brand| brand.command() == stem)
            .unwrap_or(CliBrand::RunMat)
    }

    /// The command name typed at the prompt.
    pub fn command(self) -> &'static str {
        match self {
            CliBrand::RunMat => "runmat",
            CliBrand::BuildCad => "buildcad",
            CliBrand::RunFea => "runfea",
        }
    }

    /// The product name as written in prose and in `--version`.
    pub fn product(self) -> &'static str {
        match self {
            CliBrand::RunMat => "RunMat",
            CliBrand::BuildCad => "BuildCAD",
            CliBrand::RunFea => "RunFEA",
        }
    }

    fn listed_first(self) -> &'static [&'static str] {
        match self {
            CliBrand::RunMat => &[],
            CliBrand::BuildCad => BUILDCAD_FIRST,
            CliBrand::RunFea => RUNFEA_FIRST,
        }
    }

    /// `--version` text after the product name. Brands other than RunMat name the engine on the
    /// line below, so `buildcad --version` prints `BuildCAD 0.7.5` and then `RunMat engine 0.7.5`.
    pub fn version_text(self) -> &'static str {
        const VERSION: &str = env!("CARGO_PKG_VERSION");
        const WITH_ENGINE: &str = concat!(
            env!("CARGO_PKG_VERSION"),
            "\nRunMat engine ",
            env!("CARGO_PKG_VERSION")
        );
        match self {
            CliBrand::RunMat => VERSION,
            _ => WITH_ENGINE,
        }
    }

    /// The root command as this brand presents it. `runmat` keeps the command exactly as
    /// declared. The other names rename the binary in usage and help text, print the brand in
    /// `--version`, and list their own subcommands first.
    pub fn present(self, command: Command) -> Command {
        let command = command.bin_name(self.command());
        if self == CliBrand::RunMat {
            return command;
        }
        let names = CliBrand::ALL.map(CliBrand::command).join("`, `");
        let note = format!(
            "`{names}` are the same command; examples written with `runmat` work under any of them."
        );
        let after_help = match command.get_after_help() {
            Some(text) => format!("{}\n{note}\n", self.rename(&text.to_string()).trim_end()),
            None => note,
        };
        let command = self
            .rename_texts(command)
            .after_help(after_help)
            .display_name(self.product())
            .version(self.version_text());
        self.order_subcommands(command)
    }

    fn order_subcommands(self, command: Command) -> Command {
        let first = self.listed_first();
        let offset = first.len();
        command.mut_subcommands(|sub| {
            let order = match first.iter().position(|name| *name == sub.get_name()) {
                Some(position) => position,
                None => offset + sub.get_display_order(),
            };
            sub.display_order(order)
        })
    }

    /// Rewrites `runmat` command spellings in the help texts of `command`, its arguments and
    /// every subcommand below it.
    fn rename_texts(self, mut command: Command) -> Command {
        if let Some(text) = command.get_about().map(ToString::to_string) {
            command = command.about(self.rename(&text));
        }
        if let Some(text) = command.get_long_about().map(ToString::to_string) {
            command = command.long_about(self.rename(&text));
        }
        if let Some(text) = command.get_after_long_help().map(ToString::to_string) {
            command = command.after_long_help(self.rename(&text));
        }
        if let Some(text) = command.get_before_help().map(ToString::to_string) {
            command = command.before_help(self.rename(&text));
        }
        command = command.mut_args(|arg| {
            let mut arg = arg;
            if let Some(text) = arg.get_help().map(ToString::to_string) {
                arg = arg.help(self.rename(&text));
            }
            if let Some(text) = arg.get_long_help().map(ToString::to_string) {
                arg = arg.long_help(self.rename(&text));
            }
            arg
        });
        command.mut_subcommands(|sub| {
            let sub = match sub.get_after_help().map(ToString::to_string) {
                Some(text) => sub.after_help(self.rename(&text)),
                None => sub,
            };
            self.rename_texts(sub)
        })
    }

    /// Replaces the command word `runmat` with this brand's command. A word counts as the
    /// command when it stands alone: `runmat check`, `` `runmat` `` and a line-ending `runmat`
    /// change; `runmat.toml`, `runmat-org`, `RUNMAT_CONFIG` and `RunMat` stay.
    pub fn rename(self, text: &str) -> String {
        rename_command_word(text, self.command())
    }
}

fn rename_command_word(text: &str, command: &str) -> String {
    const WORD: &str = "runmat";
    if command == WORD {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    let mut previous: Option<char> = None;
    while let Some(index) = rest.find(WORD) {
        let before = rest[..index].chars().next_back().or(previous);
        let after = rest[index + WORD.len()..].chars().next();
        let starts_word =
            before.is_none_or(|c| c.is_whitespace() || matches!(c, '`' | '\'' | '"' | '('));
        let ends_word =
            after.is_none_or(|c| c.is_whitespace() || matches!(c, '`' | '\'' | '"' | ')' | ','));
        out.push_str(&rest[..index]);
        out.push_str(if starts_word && ends_word {
            command
        } else {
            WORD
        });
        previous = Some('t');
        rest = &rest[index + WORD.len()..];
    }
    out.push_str(rest);
    out
}

/// Records the brand for this process. Later calls keep the first value.
pub fn install(brand: CliBrand) {
    let _ = CURRENT.set(brand);
}

/// The brand this process answers as (`runmat` until [`install`] runs).
pub fn current() -> CliBrand {
    CURRENT.get().copied().unwrap_or(CliBrand::RunMat)
}

/// The command name this process answers to, for suggested commands in messages.
pub fn command() -> &'static str {
    current().command()
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    fn brand(name: &str) -> CliBrand {
        CliBrand::from_argv0(Some(OsStr::new(name)))
    }

    #[test]
    fn reads_the_brand_from_the_started_name() {
        assert_eq!(brand("buildcad"), CliBrand::BuildCad);
        assert_eq!(brand("/usr/local/bin/runfea"), CliBrand::RunFea);
        assert_eq!(brand("C:\\RunMat\\bin\\BuildCAD.exe"), CliBrand::BuildCad);
        assert_eq!(brand("RUNFEA.EXE"), CliBrand::RunFea);
        assert_eq!(brand("runmat"), CliBrand::RunMat);
        assert_eq!(brand("runmat-0.7.5"), CliBrand::RunMat);
        assert_eq!(brand("cargo-test-binary"), CliBrand::RunMat);
        assert_eq!(CliBrand::from_argv0(None), CliBrand::RunMat);
    }

    #[test]
    fn renames_only_the_command_word() {
        let renamed = CliBrand::BuildCad.rename(
            "runmat check part.part; `runmat`; see runmat.toml, runmat-org, RUNMAT_CONFIG and RunMat\n  runmat",
        );
        assert_eq!(
            renamed,
            "buildcad check part.part; `buildcad`; see runmat.toml, runmat-org, RUNMAT_CONFIG and RunMat\n  buildcad"
        );
        assert_eq!(CliBrand::RunMat.rename("runmat check"), "runmat check");
        assert_eq!(
            CliBrand::RunFea.rename("xrunmat runmatx (runmat)"),
            "xrunmat runmatx (runfea)"
        );
    }

    fn rendered(brand: CliBrand, args: &[&str]) -> String {
        let command = brand.present(crate::Cli::command());
        let mut argv = vec![brand.command()];
        argv.extend_from_slice(args);
        match command.try_get_matches_from(argv) {
            Ok(_) => panic!("expected help or version output"),
            Err(error) => error.render().to_string(),
        }
    }

    fn position(text: &str, line_start: &str) -> usize {
        text.lines()
            .position(|line| line.trim_start().starts_with(line_start))
            .unwrap_or_else(|| panic!("no help line starting with {line_start:?} in:\n{text}"))
    }

    #[test]
    fn buildcad_help_uses_its_name_and_lists_cad_commands_first() {
        let help = rendered(CliBrand::BuildCad, &["--help"]);
        assert!(help.contains("Usage: buildcad"), "{help}");
        assert!(!help.contains("Usage: runmat"), "{help}");
        assert!(help.contains("buildcad script.m"), "{help}");
        assert!(help.contains("RUNMAT_CONFIG"), "{help}");
        assert!(help.contains("are the same command"), "{help}");
        assert!(
            position(&help, "design ") < position(&help, "repl "),
            "{help}"
        );
        assert!(
            position(&help, "check ") < position(&help, "run "),
            "{help}"
        );
    }

    #[test]
    fn runfea_help_lists_fea_commands_first() {
        let help = rendered(CliBrand::RunFea, &["--help"]);
        assert!(help.contains("Usage: runfea"), "{help}");
        assert!(position(&help, "run ") < position(&help, "repl "), "{help}");
        assert!(
            position(&help, "plan ") < position(&help, "design "),
            "{help}"
        );
    }

    #[test]
    fn subcommand_usage_follows_the_name() {
        let help = rendered(CliBrand::BuildCad, &["check", "--help"]);
        assert!(help.contains("Usage: buildcad check"), "{help}");
    }

    #[test]
    fn version_names_the_brand_and_the_engine() {
        let version = env!("CARGO_PKG_VERSION");
        assert_eq!(
            rendered(CliBrand::BuildCad, &["--version"]),
            format!("BuildCAD {version}\nRunMat engine {version}\n")
        );
        assert_eq!(
            rendered(CliBrand::RunFea, &["--version"]),
            format!("RunFEA {version}\nRunMat engine {version}\n")
        );
        assert_eq!(
            rendered(CliBrand::RunMat, &["--version"]),
            format!("runmat {version}\n")
        );
    }

    #[test]
    fn runmat_help_is_unchanged() {
        let plain = {
            let mut command = crate::Cli::command().bin_name("runmat");
            command.render_long_help().to_string()
        };
        let presented = CliBrand::RunMat
            .present(crate::Cli::command())
            .render_long_help()
            .to_string();
        assert_eq!(plain, presented);
    }
}
