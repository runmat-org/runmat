//! The command as its help introduces it. One executable answers to two names: `runmat`, and
//! `compilecad` where the design app installs it. Both take the same commands; each introduces
//! what its reader installed it for.

use super::Cli;
use clap::CommandFactory;
use std::ffi::OsStr;
use std::path::Path;

const DESIGN_NAME: &str = "compilecad";

const DESIGN_ABOUT: &str = "Check, simulate and export mechanical and board designs";

const DESIGN_LONG_ABOUT: &str = "
CompileCAD checks, simulates and exports mechanical and board designs from the command line.

It reads the design files the CompileCAD app edits: parts, assemblies, drawings, circuits and
board layouts, with their simulation studies and MATLAB scripts.

Examples:
  compilecad check bracket.part                    # Rebuild a part and list its problems
  compilecad check enclosure.assembly --interference
                                                   # Also find parts that overlap
  compilecad check controller.circuit              # Run a circuit's electrical and layout checks
  compilecad design export bracket.part --format step --out exports
                                                   # Write a STEP file
  compilecad design export bracket.drawing --format pdf
                                                   # Write a drawing's sheets as PDF
  compilecad run bracket.fea                       # Run a simulation study
  compilecad fmt .                                 # Format every design file in a folder
";

/// The command-line parser, introduced under the name `program` was started by.
pub fn command_for(program: Option<&OsStr>) -> clap::Command {
    let command = Cli::command();
    let started_as = program.and_then(|p| Path::new(p).file_stem());
    if !started_as.is_some_and(|name| name.eq_ignore_ascii_case(DESIGN_NAME)) {
        return command;
    }
    let after_help = command
        .get_after_help()
        .map(|text| {
            text.to_string().replace(
                "https://github.com/runmat-org/runmat",
                "https://compilecad.com",
            )
        })
        .unwrap_or_default();
    command
        .name(DESIGN_NAME)
        .about(DESIGN_ABOUT)
        .long_about(DESIGN_LONG_ABOUT)
        .after_help(after_help)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn long_help(program: &str) -> String {
        let mut command = command_for(Some(OsStr::new(program)));
        command.render_long_help().to_string()
    }

    #[test]
    fn compilecad_introduces_design_work() {
        for program in ["compilecad", "/opt/tools/compilecad", "CompileCAD.exe"] {
            let help = long_help(program);
            assert!(help.contains("CompileCAD checks, simulates"), "{help}");
            assert!(help.contains("https://compilecad.com"), "{help}");
            assert!(!help.contains("MATLAB/Octave"), "{help}");
        }
    }

    #[test]
    fn runmat_keeps_its_own_introduction() {
        for program in ["runmat", "/opt/tools/runmat", "runmat.exe"] {
            let help = long_help(program);
            assert!(help.contains("runtime for MATLAB/Octave"), "{help}");
            assert!(!help.contains("CompileCAD"), "{help}");
        }
    }
}
