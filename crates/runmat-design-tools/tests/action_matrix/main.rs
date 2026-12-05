//! The engine action matrix: every catalog command on every face, edge, vertex, body, sketch,
//! sketch entity, component and mate of the example designs, run headless through
//! `commands::run` on OCCT, each cell recorded as a pass or a failure by cause, and ratcheted
//! against `baseline.json`. How to run, bless and read it: `README.md` beside this file.
//!
//! Environment:
//! - `RUNMAT_ACTION_MATRIX=full` (nightly, the baseline's cells) runs up to
//!   `RUNMAT_ACTION_MATRIX_CAP` entities (default 12) per design × command × kind; `all` runs
//!   every cell (shard it); the default `ci` runs `RUNMAT_ACTION_MATRIX_SAMPLE` (default 3) of
//!   the full run's cells per command × kind. Every pick is by a stable hash.
//! - `RUNMAT_ACTION_MATRIX_HEAVY=1` adds the whole-drone assemblies ([`corpus::HEAVY`]).
//! - `RUNMAT_ACTION_MATRIX_SHARD=i/n` runs shard `i` of `n` of the chosen cells.
//! - `RUNMAT_ACTION_MATRIX_JOBS` worker processes (default: the CPU count, at most 16).
//! - `RUNMAT_ACTION_MATRIX_TIMEOUT` seconds per cell (default 120).
//! - `RUNMAT_ACTION_MATRIX_BLESS=1` writes the baseline and summary from this run.
//! - `RUNMAT_ACTION_MATRIX_ONLY=<substring>[;<substring>…]` runs only cells whose id contains
//!   one of them (no ratchet;
//!   with BLESS, it records those cells' flips).
//!
//! The outcomes are compared only on the baseline's OCCT version (`occt` in `baseline.json`);
//! on another version only panics and crashes fail. README.md says why.

mod cells;
mod corpus;
mod judge;
mod ledger;
mod pool;

use cells::{Cause, Cell, Outcome};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

/// FNV-1a: a stable hash, so the sample and the shards are the same on every machine.
fn stable_hash(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ b as u64).wrapping_mul(0x0100_0000_01b3)
    })
}

/// The worker side: plans a design or runs a cell.
fn handle(judge: &mut judge::Judge, mode: &str, item: &Value) -> Value {
    runmat_design_tools::kernel::install();
    match mode {
        "plan" => {
            let project: corpus::Project = serde_json::from_value(item["project"].clone()).unwrap();
            let file = item["file"].as_str().unwrap();
            let files = corpus::files(&project);
            serde_json::to_value(corpus::plan(&project, &files, file)).unwrap()
        }
        _ => {
            let cell: Cell = serde_json::from_value(item.clone()).unwrap();
            let started = Instant::now();
            let mut outcome = judge.run(&cell);
            outcome.ms = started.elapsed().as_millis() as u64;
            serde_json::to_value(outcome).unwrap()
        }
    }
}

/// Runs a job file when this process is a worker; otherwise passes at once.
#[test]
fn action_matrix_worker() {
    if std::env::var(pool::WORKER_JOB).is_err() {
        return;
    }
    // Rebuilds recurse deeply on OCCT; give the cells a large stack.
    std::thread::Builder::new()
        .stack_size(512 << 20)
        .spawn(|| {
            let mut judge = judge::Judge::default();
            pool::worker(|mode, item| handle(&mut judge, mode, item));
        })
        .unwrap()
        .join()
        .unwrap();
}

fn outcome_of(result: &Value) -> Outcome {
    if let Some(p) = result["panic"].as_str() {
        return Outcome::new(Cause::Panic, p);
    }
    serde_json::from_value(result.clone())
        .unwrap_or_else(|e| Outcome::new(Cause::Crash, format!("unreadable result {result}: {e}")))
}

#[test]
fn action_matrix() {
    if std::env::var(pool::WORKER_JOB).is_ok() {
        return;
    }
    let mode = env("RUNMAT_ACTION_MATRIX").unwrap_or_else(|| "ci".to_owned());
    assert!(
        ["ci", "full", "all"].contains(&mode.as_str()),
        "RUNMAT_ACTION_MATRIX is ci, full or all"
    );
    let full = mode == "full";
    let only = env("RUNMAT_ACTION_MATRIX_ONLY");
    let bless = env("RUNMAT_ACTION_MATRIX_BLESS").is_some();
    let jobs = env("RUNMAT_ACTION_MATRIX_JOBS")
        .and_then(|j| j.parse().ok())
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map_or(4, |n| n.get())
                .min(16)
        });
    let timeout = Duration::from_secs(
        env("RUNMAT_ACTION_MATRIX_TIMEOUT")
            .and_then(|t| t.parse().ok())
            .unwrap_or(120),
    );
    let work = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("action-matrix");
    let _ = std::fs::remove_dir_all(&work);
    let started = Instant::now();

    // Plan: each design compiled on OCCT and its entities listed, one design per worker.
    let heavy = env("RUNMAT_ACTION_MATRIX_HEAVY").is_some();
    let mut items = Vec::new();
    for project in corpus::projects() {
        for file in corpus::designs(&corpus::files(&project)) {
            if !heavy && corpus::HEAVY.contains(&file.as_str()) {
                continue;
            }
            items.push((items.len(), json!({ "project": project, "file": file })));
        }
    }
    let designs = items.clone();
    let planned = pool::run(
        &work,
        "plan",
        items,
        1,
        jobs,
        timeout.max(Duration::from_secs(900)),
        |lost| match lost {
            pool::Lost::Timeout(t) => json!({ "lost": format!("planning ran past {t:?}") }),
            pool::Lost::Crash(m) => json!({ "lost": m }),
        },
    );
    let mut plans = Vec::new();
    let mut unplanned = Vec::new();
    for (i, design) in &designs {
        let result = &planned[i];
        match serde_json::from_value::<corpus::Plan>(result.clone()) {
            Ok(p) => plans.push(p),
            Err(_) => unplanned.push(format!(
                "{}: {}",
                design["file"].as_str().unwrap_or(""),
                result
            )),
        }
    }
    let entities: u64 = plans.iter().map(|p| p.entities.len() as u64).sum();
    let unnamed: u64 = plans.iter().map(|p| p.unnamed as u64).sum();
    eprintln!(
        "action matrix: planned {} designs ({} entities, {} unnamed) in {:.0?}",
        plans.len(),
        entities,
        unnamed,
        started.elapsed()
    );
    for p in &plans {
        if !p.base_errors.is_empty() {
            eprintln!(
                "action matrix: {} has {} errors as checked in (first: {})",
                p.file,
                p.base_errors.len(),
                p.base_errors[0]
            );
        }
    }
    assert!(
        unplanned.is_empty(),
        "designs that couldn't be planned (a panic, a hang or a crash while compiling):\n{}",
        unplanned.join("\n")
    );

    // Choose the cells. `all`: every cell. `full`: up to RUNMAT_ACTION_MATRIX_CAP entities per
    // design × command × kind. `ci`: a few of the `full` cells per command × kind. Each pick is
    // by a stable hash, so the CI cells are always among the full run's.
    let all = cells::cells(&plans);
    let total = all.len();
    let sample = |cells: Vec<Cell>, per: usize, key: &dyn Fn(&Cell) -> String| -> Vec<Cell> {
        let mut groups: BTreeMap<String, Vec<Cell>> = BTreeMap::new();
        for c in cells {
            groups.entry(key(&c)).or_default().push(c);
        }
        groups
            .into_values()
            .flat_map(|mut g| {
                g.sort_by_key(|c| stable_hash(&c.id));
                g.truncate(per);
                g
            })
            .collect()
    };
    // A narrowed run in `full` mode keeps to the full run's cells, so its bless lines up.
    let mut chosen: Vec<Cell> = if mode == "all" || (only.is_some() && !full) {
        all
    } else {
        let cap = env("RUNMAT_ACTION_MATRIX_CAP")
            .and_then(|s| s.parse().ok())
            .unwrap_or(12);
        let capped = sample(all, cap, &|c| ledger::outcome_key(c));
        if full {
            capped
        } else {
            let per = env("RUNMAT_ACTION_MATRIX_SAMPLE")
                .and_then(|s| s.parse().ok())
                .unwrap_or(3);
            sample(capped, per, &|c| {
                format!("{}|{}|{}", c.command, c.variant, c.kind)
            })
        }
    };
    if let Some(only) = &only {
        // Several substrings separated by `;` keep the cells that contain any of them.
        chosen.retain(|c| only.split(';').any(|o| !o.is_empty() && c.id.contains(o)));
    }
    if let Some((i, n)) = env("RUNMAT_ACTION_MATRIX_SHARD").and_then(|s| {
        let (i, n) = s.split_once('/')?;
        Some((i.parse::<u64>().ok()?, n.parse::<u64>().ok()?))
    }) {
        chosen.retain(|c| stable_hash(&c.id) % n == i);
    }
    // Keep each design's cells together, so a worker compiles the design once per batch.
    chosen.sort_by(|a, b| (&a.file, &a.command, &a.id).cmp(&(&b.file, &b.command, &b.id)));
    eprintln!(
        "action matrix: {} of {total} cells ({}), {jobs} workers",
        chosen.len(),
        mode
    );

    // Run: missing handlers and picks the form doesn't offer are known without a worker.
    let mut run: Vec<(Cell, Outcome)> = Vec::with_capacity(chosen.len());
    let mut items = Vec::new();
    for c in &chosen {
        if c.missing.is_none() && c.not_offered.is_none() {
            items.push((items.len(), serde_json::to_value(c).unwrap()));
        }
    }
    // Long batches keep a design's compile warm; short ones spread a small sample's slow
    // designs over every worker.
    let batch = if mode == "ci" { 4 } else { 48 };
    let ran = pool::run(
        &work,
        "run",
        items,
        batch,
        jobs,
        timeout,
        |lost| match lost {
            pool::Lost::Timeout(t) => {
                json!({ "cause": "timeout", "reason": format!("ran past {t:?}") })
            }
            pool::Lost::Crash(m) => json!({ "cause": "crash", "reason": m }),
        },
    );
    let mut next = 0usize;
    for c in chosen {
        let outcome = if let Some(reason) = &c.missing {
            Outcome::new(Cause::MissingHandler, reason.clone())
        } else if let Some(reason) = &c.not_offered {
            Outcome::new(Cause::NotOffered, reason.clone())
        } else {
            let o = outcome_of(&ran[&next]);
            next += 1;
            o
        };
        run.push((c, outcome));
    }
    let elapsed = started.elapsed();
    let pass = run.iter().filter(|(_, o)| o.cause == Cause::Pass).count();
    eprintln!(
        "action matrix: {pass}/{} cells pass, {:.0?} in all",
        run.len(),
        elapsed
    );

    // Every outcome, for triage: target/tmp/action-matrix/results.jsonl.
    let mut lines = String::new();
    for (c, o) in &run {
        lines.push_str(
            &json!({ "id": c.id, "command": c.command, "variant": c.variant, "kind": c.kind,
                     "cause": o.cause.as_str(), "reason": o.reason, "ms": o.ms })
            .to_string(),
        );
        lines.push('\n');
    }
    std::fs::write(work.join("results.jsonl"), lines).unwrap();
    eprintln!(
        "action matrix: results in {}",
        work.join("results.jsonl").display()
    );

    let baseline = ledger::load();
    let occt = runmat_geometry_io::OcctKernel::occt_version();
    if only.is_some() {
        // A narrowed run checks nothing; blessed, it records the flips of the cells it ran.
        if bless {
            assert_eq!(
                baseline.occt, occt,
                "bless the flips on the baseline's OCCT version, or run a full bless"
            );
            baseline.with_flips(&run).write();
            eprintln!("action matrix: blessed the flips of {} cells", run.len());
        }
        return;
    }
    assert!(
        !(bless && mode == "all"),
        "bless from a full run: the baseline holds the full run's cells"
    );
    if bless {
        let blessed = if full {
            ledger::Baseline {
                matrix_cells: total as u64,
                ..ledger::Baseline::of_run(&run, plans.len() as u64, entities, unnamed)
            }
        } else {
            assert_eq!(
                baseline.occt, occt,
                "bless the flips on the baseline's OCCT version, or run a full bless"
            );
            baseline.with_flips(&run)
        };
        blessed.write();
        eprintln!("action matrix: blessed {}", ledger::BASELINE);
        return;
    }
    let verdict = ledger::compare(&baseline, &run, full, &occt);
    for line in &verdict.slow {
        eprintln!("action matrix: ran past the time limit here (the full run decides): {line}");
    }
    if let Some(blessed) = &verdict.other_occt {
        eprintln!(
            "action matrix: the baseline is from OCCT {blessed} and this build runs OCCT {occt}: \
             outcomes were not compared, only panics and crashes fail (README.md, \
             \"The baseline's OCCT version\")"
        );
    }
    let mut problems = Vec::new();
    if !verdict.crashes.is_empty() {
        problems.push(format!(
            "{} cells panic or crash on OCCT {occt} (cause, cell, reason):\n{}",
            verdict.crashes.len(),
            verdict
                .crashes
                .iter()
                .take(60)
                .cloned()
                .collect::<Vec<_>>()
                .join("\n")
        ));
    }
    if !verdict.regressions.is_empty() {
        problems.push(format!(
            "{} cells fail that the baseline lists as passing (cause, cell, reason):\n{}",
            verdict.regressions.len(),
            verdict
                .regressions
                .iter()
                .take(60)
                .cloned()
                .collect::<Vec<_>>()
                .join("\n")
        ));
    }
    // Every cell runs only in `all` mode; the baseline holds the full run's cells.
    if !verdict.unknown.is_empty() && mode != "all" {
        problems.push(format!(
            "{} cells aren't in the baseline (the catalog or the example designs changed): run \
             the full matrix with RUNMAT_ACTION_MATRIX_BLESS=1 and review the diff:\n{}",
            verdict.unknown.len(),
            verdict
                .unknown
                .iter()
                .take(30)
                .cloned()
                .collect::<Vec<_>>()
                .join("\n")
        ));
    }
    if !verdict.fewer_passes.is_empty() {
        problems.push(format!(
            "fewer passing cells than the baseline:\n{}",
            verdict.fewer_passes.join("\n")
        ));
    }
    if !verdict.fixed.is_empty() {
        problems.push(format!(
            "{} cells the baseline lists as failing now pass: bless the baseline \
             (RUNMAT_ACTION_MATRIX_BLESS=1) so they stay passing:\n{}",
            verdict.fixed.len(),
            verdict
                .fixed
                .iter()
                .take(60)
                .cloned()
                .collect::<Vec<_>>()
                .join("\n")
        ));
    }
    assert!(problems.is_empty(), "{}", problems.join("\n\n"));
}
