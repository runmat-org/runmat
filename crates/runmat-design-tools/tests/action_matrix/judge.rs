//! Runs one cell through `commands::run` (the dispatcher the Desktop host, the agent's tools
//! and the CLI share) and judges the answer: a refusal, a missing handler, or an edit that is
//! rebuilt on the kernel and checked.

use crate::cells::{Cause, Cell, Outcome};
use crate::corpus;
use runmat_design_tools::commands::{self, RunRequest};
use runmat_design_tools::Files;
use std::collections::BTreeMap;

/// What the volume of the part must do when a command adds its feature.
#[derive(Clone, Copy, PartialEq)]
enum Expect {
    Decrease,
    Change,
}

/// Commands whose effect on the volume is known whatever they're run on. Fillets and chamfers
/// add material on concave edges and take it away on convex ones, so they only have to change
/// it.
const VOLUME: &[(&str, Expect)] = &[
    ("part.hole", Expect::Decrease),
    ("part.shell", Expect::Decrease),
    ("part.fillet", Expect::Change),
    ("part.chamfer", Expect::Change),
    ("part.draft", Expect::Change),
];

/// The design as checked in, compiled once per worker.
#[derive(Default)]
pub struct Base {
    errors: Vec<String>,
    volume: Option<f64>,
}

#[derive(Default)]
pub struct Judge {
    projects: BTreeMap<String, Files>,
    bases: BTreeMap<String, Base>,
}

fn is_kernel(text: &str) -> bool {
    let t = text.to_ascii_lowercase();
    [
        "kernel",
        "occt",
        "brep",
        "standard_",
        "boolean operation",
        "not done",
    ]
    .iter()
    .any(|k| t.contains(k))
}

/// The volume of every solid body of the part, over all its outputs (a multi-body part such as
/// a cold plate with its cells keeps the edited body in any output, not only the first).
fn volume(path: &str, text: &str) -> Option<f64> {
    runmat_cad_wasm::mass::solid_volume(path, text).ok()
}

impl Judge {
    fn files(&mut self, cell: &Cell) -> &Files {
        self.projects
            .entry(cell.project.clone())
            .or_insert_with(|| {
                let project = corpus::projects()
                    .into_iter()
                    .find(|p| p.key == cell.project)
                    .expect("the cell's project is in the corpus");
                corpus::files(&project)
            })
    }

    fn base(&mut self, cell: &Cell, text: &str) -> &Base {
        let files = self.files(cell).clone();
        let checks_volume = VOLUME.iter().any(|(c, _)| *c == cell.command);
        let base = self.bases.entry(cell.file.clone()).or_insert_with(|| {
            let mut base = Base::default();
            if cell.file.ends_with(".assembly") {
                base.errors =
                    match runmat_cad_wasm::runtime::assembly_index(&cell.file, text, &files) {
                        Ok((_, d)) => corpus::errors(&serde_json::to_value(&d).unwrap_or_default()),
                        Err(d) => corpus::errors(&serde_json::to_value(&d).unwrap_or_default()),
                    };
            } else {
                base.errors = match runmat_cad_wasm::runtime::compile_part(&cell.file, text) {
                    Ok(p) => {
                        corpus::errors(&serde_json::to_value(&p.diagnostics).unwrap_or_default())
                    }
                    Err(d) => corpus::errors(&serde_json::to_value(&d).unwrap_or_default()),
                };
            }
            base
        });
        if checks_volume && base.volume.is_none() {
            base.volume = volume(&cell.file, text);
        }
        base
    }

    /// Runs `cell`. A panic escapes to the caller, which records it.
    pub fn run(&mut self, cell: &Cell) -> Outcome {
        if let Some(reason) = &cell.missing {
            return Outcome::new(Cause::MissingHandler, reason.clone());
        }
        let files = self.files(cell).clone();
        let text = files[&cell.file].clone();
        let request: RunRequest = serde_json::from_value(serde_json::json!({
            "command": cell.command,
            "values": cell.values,
            "selection": cell.selection,
        }))
        .expect("a cell is a run request");
        commands::take_unhandled();
        let answer = commands::run(&cell.file, &text, &files, &request);
        if commands::take_unhandled() {
            return Outcome::new(
                Cause::MissingHandler,
                answer["message"].as_str().unwrap_or("no handler"),
            );
        }
        if answer["ok"] != true {
            let message = answer["message"].as_str().unwrap_or("refused").to_owned();
            if message.ends_with("isn't available for this file yet") {
                return Outcome::new(Cause::MissingHandler, message);
            }
            let cause = if is_kernel(&message) {
                Cause::KernelError
            } else {
                Cause::Refused
            };
            return Outcome::new(cause, message);
        }
        if answer["kind"] != "edit" {
            return Outcome::new(Cause::Pass, "");
        }
        let Some(edited) = answer["files"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|f| f["path"] == cell.file.as_str())
            .and_then(|f| f["text"].as_str())
            .map(str::to_owned)
        else {
            // The edit wrote another file (a new study, a split part) or nothing at all.
            return Outcome::new(Cause::Pass, "");
        };
        if edited == text {
            return Outcome::new(Cause::Pass, "");
        }
        self.check_edit(cell, &text, &edited, &files)
    }

    /// Rebuilds the edited design and compares it with the design as checked in.
    fn check_edit(&mut self, cell: &Cell, text: &str, edited: &str, files: &Files) -> Outcome {
        let base_errors = self.base(cell, text).errors.clone();
        let (errors, parsed) = if cell.file.ends_with(".assembly") {
            let mut files = files.clone();
            files.insert(cell.file.clone(), edited.to_owned());
            match runmat_cad_wasm::runtime::assembly_index(&cell.file, edited, &files) {
                Ok((_, d)) => (
                    corpus::errors(&serde_json::to_value(&d).unwrap_or_default()),
                    true,
                ),
                Err(d) => (
                    corpus::errors(&serde_json::to_value(&d).unwrap_or_default()),
                    false,
                ),
            }
        } else {
            match runmat_cad_wasm::runtime::compile_part(&cell.file, edited) {
                Ok(p) => (
                    corpus::errors(&serde_json::to_value(&p.diagnostics).unwrap_or_default()),
                    true,
                ),
                Err(d) => (
                    corpus::errors(&serde_json::to_value(&d).unwrap_or_default()),
                    false,
                ),
            }
        };
        let mut fresh = errors.clone();
        for e in &base_errors {
            if let Some(i) = fresh.iter().position(|x| x == e) {
                fresh.remove(i);
            }
        }
        if !parsed {
            return Outcome::new(
                Cause::InvalidResult,
                format!(
                    "the edited file doesn't compile: {}",
                    fresh.first().or(errors.first()).map_or("", String::as_str)
                ),
            );
        }
        if let Some(first) = fresh.first() {
            // An invalid or disconnected body is a wrong result, whichever operation made it.
            let cause = if first.starts_with("cad.regen.invalid")
                || first.starts_with("cad.body.disconnected")
            {
                Cause::InvalidResult
            } else if is_kernel(first) {
                Cause::KernelError
            } else {
                Cause::FeatureError
            };
            return Outcome::new(cause, first.clone());
        }
        let Some(expect) = VOLUME
            .iter()
            .find(|(c, _)| *c == cell.command)
            .map(|(_, e)| *e)
        else {
            return Outcome::new(Cause::Pass, "");
        };
        let before = self.base(cell, text).volume;
        let after = volume(&cell.file, edited);
        match (before, after) {
            (Some(b), Some(a)) if b > 0.0 => {
                let change = (a - b) / b;
                if !a.is_finite() || a <= 0.0 {
                    Outcome::new(
                        Cause::InvalidResult,
                        format!("no solid volume is left ({a:e} m³, was {b:e} m³)"),
                    )
                } else if change.abs() < 1e-9 {
                    Outcome::new(
                        Cause::InvalidResult,
                        format!("the volume didn't change ({b:e} m³): the feature had no effect"),
                    )
                } else if expect == Expect::Decrease && change > 0.0 {
                    Outcome::new(
                        Cause::InvalidResult,
                        format!("the volume grew from {b:e} to {a:e} m³; it should shrink"),
                    )
                } else {
                    Outcome::new(Cause::Pass, "")
                }
            }
            (Some(b), None) if b > 0.0 => Outcome::new(
                Cause::InvalidResult,
                "the edited part's volume can't be integrated",
            ),
            _ => Outcome::new(Cause::Pass, ""),
        }
    }
}
