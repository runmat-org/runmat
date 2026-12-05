//! The committed baseline (`baseline.json`) and its summary (`SUMMARY.md`): counts per
//! command × entity kind × cause, an example of each failure, and every cell's outcome.
//!
//! Outcomes are kept compactly: one string per design × command × entity kind, one letter per
//! entity in the design's entity order (`.` pass, `-` not offered, `r` refused, `k` kernel error, `f` feature
//! error, `i` invalid result, `m` missing handler, `P` panic, `T` timeout, `C` crash, `?` not
//! run). The ratchet: a cell that fails where the baseline has it passing is a regression; a
//! cell the baseline has failing that now passes makes the baseline stale. Both fail the test
//! until the baseline is blessed
//! (`RUNMAT_ACTION_MATRIX_BLESS=1`). A full run also fails when any command × kind passes fewer
//! cells than the baseline says.

use crate::cells::{Cause, Cell, Outcome};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt::Write;

pub const BASELINE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/action_matrix/baseline.json"
);
pub const SUMMARY: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/action_matrix/SUMMARY.md"
);

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Group {
    pub command: String,
    pub kind: String,
    pub cells: u64,
    pub pass: u64,
    /// Failing cells by cause.
    #[serde(default)]
    pub causes: BTreeMap<String, u64>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Baseline {
    pub format: String,
    /// The OCCT version of the blessing run (`OCC_VERSION_COMPLETE`). Outcomes are kept by
    /// entity position, and the entity order follows the kernel's face order, which changes
    /// between OCCT versions: [`compare`] holds only a run on this version to the outcomes.
    #[serde(default)]
    pub occt: String,
    pub designs: u64,
    pub commands: u64,
    pub entities: u64,
    /// Faces, edges and vertices the display draws with no reference text.
    pub unnamed_entities: u64,
    /// Every cell of the matrix (`RUNMAT_ACTION_MATRIX=all`); `cells` are the full run's.
    #[serde(default)]
    pub matrix_cells: u64,
    pub cells: u64,
    pub pass: u64,
    pub causes: BTreeMap<String, u64>,
    pub groups: Vec<Group>,
    /// One example per `command|kind|cause`: `reason — cell`.
    pub examples: BTreeMap<String, String>,
    /// Every cell's outcome: `<design>|<command>|<kind>` → one letter per entity.
    pub outcomes: BTreeMap<String, String>,
}

/// A cell's outcome string key.
pub fn outcome_key(cell: &Cell) -> String {
    format!("{}|{}|{}", cell.file, group_command(cell), cell.kind)
}

fn set_letter(outcomes: &mut BTreeMap<String, String>, cell: &Cell, cause: Cause) {
    let mut letters: Vec<char> = outcomes
        .get(&outcome_key(cell))
        .map(|s| s.chars().collect())
        .unwrap_or_default();
    if letters.len() <= cell.pos {
        letters.resize(cell.pos + 1, '?');
    }
    letters[cell.pos] = cause.letter();
    outcomes.insert(outcome_key(cell), letters.into_iter().collect());
}

pub fn load() -> Baseline {
    std::fs::read_to_string(BASELINE)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default()
}

impl Baseline {
    /// The baseline's outcome of `cell`: `None` when the baseline doesn't have the cell.
    pub fn outcome(&self, cell: &Cell) -> Option<Cause> {
        self.outcomes
            .get(&outcome_key(cell))?
            .chars()
            .nth(cell.pos)
            .and_then(Cause::of_letter)
    }

    /// The baseline of a full run.
    pub fn of_run(run: &[(Cell, Outcome)], designs: u64, entities: u64, unnamed: u64) -> Baseline {
        let mut b = Baseline {
            format: "runmat-action-matrix 1".into(),
            occt: runmat_geometry_io::OcctKernel::occt_version(),
            designs,
            entities,
            unnamed_entities: unnamed,
            ..Baseline::default()
        };
        let mut groups: BTreeMap<(String, String), Group> = BTreeMap::new();
        for (cell, outcome) in run {
            let command = group_command(cell);
            let g = groups
                .entry((command.clone(), cell.kind.clone()))
                .or_insert_with(|| Group {
                    command,
                    kind: cell.kind.clone(),
                    ..Group::default()
                });
            g.cells += 1;
            b.cells += 1;
            set_letter(&mut b.outcomes, cell, outcome.cause);
            if outcome.cause == Cause::Pass {
                g.pass += 1;
                b.pass += 1;
                continue;
            }
            let cause = outcome.cause.as_str().to_owned();
            *g.causes.entry(cause.clone()).or_default() += 1;
            *b.causes.entry(cause.clone()).or_default() += 1;
            b.examples
                .entry(format!("{}|{}|{cause}", g.command, g.kind))
                .or_insert_with(|| format!("{} — {}", outcome.reason, cell.id));
        }
        let mut commands: Vec<&str> = run.iter().map(|(c, _)| c.command.as_str()).collect();
        commands.sort();
        commands.dedup();
        b.commands = commands.len() as u64;
        b.groups = groups.into_values().collect();
        b
    }

    /// The baseline with a sampled run's flips applied: each cell's letter and the counts follow
    /// the run.
    pub fn with_flips(&self, run: &[(Cell, Outcome)]) -> Baseline {
        let mut b = self.clone();
        for (cell, outcome) in run {
            let Some(before) = self.outcome(cell) else {
                // A cell the baseline doesn't have: only a full bless can count it.
                continue;
            };
            let after = outcome.cause;
            if before == after {
                continue;
            }
            set_letter(&mut b.outcomes, cell, after);
            let command = group_command(cell);
            let Some(g) = b
                .groups
                .iter_mut()
                .find(|g| g.command == command && g.kind == cell.kind)
            else {
                continue;
            };
            for (cause, delta) in [(before, -1i64), (after, 1)] {
                if cause == Cause::Pass {
                    g.pass = (g.pass as i64 + delta) as u64;
                    b.pass = (b.pass as i64 + delta) as u64;
                } else {
                    let k = cause.as_str().to_owned();
                    let n = g.causes.entry(k.clone()).or_default();
                    *n = (*n as i64 + delta).max(0) as u64;
                    let n = b.causes.entry(k).or_default();
                    *n = (*n as i64 + delta).max(0) as u64;
                }
            }
            g.causes.retain(|_, n| *n > 0);
            if after != Cause::Pass {
                b.examples
                    .entry(format!("{command}|{}|{}", cell.kind, after.as_str()))
                    .or_insert_with(|| format!("{} — {}", outcome.reason, cell.id));
            }
        }
        b.causes.retain(|_, n| *n > 0);
        b
    }

    pub fn write(&self) {
        let mut text = serde_json::to_string_pretty(self).unwrap();
        text.push('\n');
        std::fs::write(BASELINE, text).expect("write the baseline");
        std::fs::write(SUMMARY, self.summary()).expect("write the summary");
    }

    /// The markdown summary: totals, pass rate per entity kind and per command family, the
    /// largest failure groups with an example each, and every command × kind.
    pub fn summary(&self) -> String {
        let pct = |p: u64, n: u64| {
            if n == 0 {
                "–".to_owned()
            } else {
                format!("{:.1}%", 100.0 * p as f64 / n as f64)
            }
        };
        let mut s = String::new();
        let _ = writeln!(s, "# Action matrix summary\n");
        let _ = writeln!(
            s,
            "Generated by `tests/action_matrix` (see README.md). Do not edit by hand: bless the baseline instead.\n"
        );
        let _ = writeln!(
            s,
            "{} designs, {} entities ({} drawn without a canonical name), {} commands, on OCCT {}. The matrix has {} cells; \
             the full run takes up to 12 entities per design × command × kind: {} cells. {} pass ({}).\n",
            self.designs,
            self.entities,
            self.unnamed_entities,
            self.commands,
            self.occt,
            self.matrix_cells,
            self.cells,
            self.pass,
            pct(self.pass, self.cells)
        );
        let not_offered = self.causes.get("not_offered").copied().unwrap_or(0);
        let _ = writeln!(
            s,
            "{not_offered} cells are not offered: no field of the form takes the pick, so the editor refuses it \
             up front, which is correct. Of the {} offered cells, {} pass.\n",
            self.cells - not_offered,
            pct(self.pass, self.cells - not_offered)
        );
        let _ = writeln!(s, "## Failures by cause\n\n| Cause | Cells |\n|---|---:|");
        let mut causes: Vec<_> = self.causes.iter().collect();
        causes.sort_by(|a, b| b.1.cmp(a.1));
        // A pick the form doesn't offer is a correct refusal, not a failure.
        for (c, n) in causes.into_iter().filter(|(c, _)| *c != "not_offered") {
            let _ = writeln!(s, "| {c} | {n} |");
        }
        for (title, key) in [
            (
                "entity kind",
                Box::new(|g: &Group| g.kind.clone()) as Box<dyn Fn(&Group) -> String>,
            ),
            (
                "command family",
                Box::new(|g: &Group| g.command.split('.').next().unwrap_or("").to_owned()),
            ),
        ] {
            let mut rows: BTreeMap<String, (u64, u64)> = BTreeMap::new();
            for g in &self.groups {
                let r = rows.entry(key(g)).or_default();
                r.0 += g.cells;
                r.1 += g.pass;
            }
            let _ = writeln!(
                s,
                "\n## Pass rate by {title}\n\n| {title} | Cells | Pass | Rate |\n|---|---:|---:|---:|"
            );
            for (k, (n, p)) in rows {
                let _ = writeln!(s, "| {k} | {n} | {p} | {} |", pct(p, n));
            }
        }
        let mut failures: Vec<(u64, String, String, String)> = Vec::new();
        for g in &self.groups {
            for (cause, n) in g.causes.iter().filter(|(c, _)| *c != "not_offered") {
                failures.push((*n, g.command.clone(), g.kind.clone(), cause.clone()));
            }
        }
        failures.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let _ = writeln!(
            s,
            "\n## Largest failure groups\n\n| Command | Kind | Cause | Cells | Example |\n|---|---|---|---:|---|"
        );
        for (n, command, kind, cause) in failures.iter().take(40) {
            let example = self
                .examples
                .get(&format!("{command}|{kind}|{cause}"))
                .map(|e| e.replace('|', "\\|").replace('\n', " "))
                .unwrap_or_default();
            let _ = writeln!(s, "| {command} | {kind} | {cause} | {n} | {example} |");
        }
        let _ = writeln!(
            s,
            "\n## Every command × kind\n\n| Command | Kind | Cells | Pass | Rate | Failures |\n|---|---|---:|---:|---:|---|"
        );
        for g in &self.groups {
            let causes: Vec<String> = g.causes.iter().map(|(c, n)| format!("{c} {n}")).collect();
            let _ = writeln!(
                s,
                "| {} | {} | {} | {} | {} | {} |",
                g.command,
                g.kind,
                g.cells,
                g.pass,
                pct(g.pass, g.cells),
                causes.join(", ")
            );
        }
        s
    }
}

/// A cell's command with its variant: `part.fillet[type=face]`.
pub fn group_command(cell: &Cell) -> String {
    if cell.variant.is_empty() {
        cell.command.clone()
    } else {
        format!("{}[{}]", cell.command, cell.variant)
    }
}

/// What the ratchet found.
#[derive(Default)]
pub struct Verdict {
    pub regressions: Vec<String>,
    /// Cells the baseline doesn't have (the catalog or the designs changed).
    pub unknown: Vec<String>,
    /// Cells that ran past the time limit outside a full run (reported, not failed).
    pub slow: Vec<String>,
    pub fixed: Vec<String>,
    pub fewer_passes: Vec<String>,
    /// The baseline's OCCT version when this run's kernel is another version: the outcomes
    /// were not compared.
    pub other_occt: Option<String>,
    /// On another OCCT version, the cells that panicked or crashed.
    pub crashes: Vec<String>,
}

/// Compares a run with the baseline. `full`: the run is the whole matrix. `occt`: the run's
/// OCCT version.
///
/// A run on another OCCT version than the baseline's is not compared cell by cell. Another
/// version can order a body's faces differently, so the same position names another entity,
/// and edge and vertex names, which follow face order, differ. Such a run fails only on cells
/// that panic or crash, which are bugs on any kernel.
pub fn compare(baseline: &Baseline, run: &[(Cell, Outcome)], full: bool, occt: &str) -> Verdict {
    let mut v = Verdict::default();
    let other_occt = !baseline.occt.is_empty() && baseline.occt != occt;
    if other_occt {
        v.other_occt = Some(baseline.occt.clone());
    }
    for (cell, outcome) in run {
        let line = || {
            format!(
                "{}\t{}\t{}",
                outcome.cause.as_str(),
                cell.id,
                outcome.reason
            )
        };
        if other_occt {
            match outcome.cause {
                Cause::Panic | Cause::Crash => v.crashes.push(line()),
                Cause::Timeout => v.slow.push(line()),
                _ => {}
            }
            continue;
        }
        match (baseline.outcome(cell), outcome.cause) {
            (None, _) => v.unknown.push(line()),
            // The baseline comes from a release build; a debug build under load can run a
            // slow cell past the limit. Only the full run fails on a new timeout.
            (Some(before), Cause::Timeout) if !full && before != Cause::Timeout => {
                v.slow.push(line())
            }
            (Some(Cause::Pass), Cause::Pass) => {}
            (Some(Cause::Pass), _) => v.regressions.push(line()),
            // A timeout depends on the machine's load: one that passes isn't a stale baseline.
            (Some(Cause::Timeout), Cause::Pass) => {}
            (Some(_), Cause::Pass) => v.fixed.push(cell.id.clone()),
            // A cell that failed before and now panics, hangs or crashes got worse.
            (Some(before), cause) if cause.is_bug() && !before.is_bug() => {
                v.regressions.push(line())
            }
            (Some(_), _) => {}
        }
    }
    if full && !other_occt {
        let now = Baseline::of_run(run, 0, 0, 0);
        for g in &baseline.groups {
            let pass = now
                .groups
                .iter()
                .find(|n| n.command == g.command && n.kind == g.kind)
                .map_or(0, |n| n.pass);
            if pass < g.pass {
                v.fewer_passes.push(format!(
                    "{} on {}: {pass} cells pass, the baseline says {}",
                    g.command, g.kind, g.pass
                ));
            }
        }
    }
    v
}
