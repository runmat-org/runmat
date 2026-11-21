//! Runs items in worker processes, so a hang or an abort costs one cell, not the matrix.
//!
//! Each worker is this test binary run as the `action_matrix_worker` test, handed a batch of
//! items in a job file. It writes `{"start": n}` before an item and `{"done": n, "result": …}`
//! after it, one JSON line each, flushed. The parent watches the lines: an item that runs past
//! the time limit is a timeout (the worker is killed), an item the worker died in is a crash,
//! and the rest of the batch runs in a fresh worker. A panic is caught inside the worker.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, VecDeque};
use std::io::Write;
use std::panic::AssertUnwindSafe;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// The env var that makes the `action_matrix_worker` test run a job file.
pub const WORKER_JOB: &str = "RUNMAT_ACTION_MATRIX_WORKER";
const WORKER_OUT: &str = "RUNMAT_ACTION_MATRIX_WORKER_OUT";

#[derive(Serialize, Deserialize)]
struct Job {
    mode: String,
    items: Vec<(usize, Value)>,
}

/// What became of an item the worker couldn't answer for.
pub enum Lost {
    Timeout(Duration),
    Crash(String),
}

/// Runs `items` (index, payload) in `mode` on up to `jobs` workers, `batch` items per worker,
/// each item allowed `timeout`. `lost` turns a timeout or crash into the item's result.
pub fn run(
    dir: &Path,
    mode: &str,
    items: Vec<(usize, Value)>,
    batch: usize,
    jobs: usize,
    timeout: Duration,
    lost: impl Fn(Lost) -> Value + Sync,
) -> BTreeMap<usize, Value> {
    std::fs::create_dir_all(dir).expect("the matrix's work folder");
    let queue: VecDeque<Vec<(usize, Value)>> =
        items.chunks(batch.max(1)).map(<[_]>::to_vec).collect();
    let total = items.len();
    let queue = Arc::new(Mutex::new(queue));
    let results = Arc::new(Mutex::new(BTreeMap::new()));
    let started = Instant::now();
    std::thread::scope(|scope| {
        for worker in 0..jobs.max(1) {
            let queue = Arc::clone(&queue);
            let results = Arc::clone(&results);
            let lost = &lost;
            scope.spawn(move || {
                let mut spawn = 0usize;
                loop {
                    let Some(batch) = queue.lock().unwrap().pop_front() else {
                        break;
                    };
                    let mut pending = batch;
                    while !pending.is_empty() {
                        spawn += 1;
                        let stem = dir.join(format!("{mode}-w{worker}-{spawn}"));
                        let answered = run_child(&stem, mode, &pending, timeout, lost);
                        pending.retain(|(i, _)| !answered.contains_key(i));
                        let mut r = results.lock().unwrap();
                        r.extend(answered);
                        let n = r.len();
                        if n % 500 < 64 || pending.is_empty() && n == total {
                            eprintln!(
                                "action matrix: {mode} {n}/{total} after {:.0?}",
                                started.elapsed()
                            );
                        }
                    }
                }
            });
        }
    });
    Arc::try_unwrap(results)
        .expect("workers are done")
        .into_inner()
        .unwrap()
}

fn spawn(stem: &Path, mode: &str, items: &[(usize, Value)]) -> (Child, PathBuf) {
    let job = stem.with_extension("job.json");
    let out = stem.with_extension("out.jsonl");
    let log = stem.with_extension("log");
    std::fs::write(
        &job,
        serde_json::to_vec(&Job {
            mode: mode.to_owned(),
            items: items.to_vec(),
        })
        .unwrap(),
    )
    .expect("a job file");
    let _ = std::fs::remove_file(&out);
    let child = Command::new(std::env::current_exe().expect("the test binary"))
        .args([
            "action_matrix_worker",
            "--exact",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(WORKER_JOB, &job)
        .env(WORKER_OUT, &out)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(std::fs::File::create(&log).map_or(Stdio::null(), Stdio::from))
        .spawn()
        .expect("a worker process");
    (child, out)
}

/// One worker's run of `items`: every item it answered, timed out in or died in.
fn run_child(
    stem: &Path,
    mode: &str,
    items: &[(usize, Value)],
    timeout: Duration,
    lost: &(impl Fn(Lost) -> Value + Sync),
) -> BTreeMap<usize, Value> {
    let (mut child, out) = spawn(stem, mode, items);
    let mut answered = BTreeMap::new();
    let mut current: Option<(usize, Instant)> = None;
    let mut read = 0usize;
    loop {
        let exited = child.try_wait().ok().flatten();
        let text = std::fs::read_to_string(&out).unwrap_or_default();
        // Only whole lines: the worker may be writing the next one.
        let whole = text.rfind('\n').map_or(0, |i| i + 1);
        for line in text[read.min(whole)..whole].lines() {
            let Ok(v) = serde_json::from_str::<Value>(line) else {
                continue;
            };
            if let Some(n) = v["start"].as_u64() {
                current = Some((n as usize, Instant::now()));
            } else if let Some(n) = v["done"].as_u64() {
                answered.insert(n as usize, v["result"].clone());
                current = None;
            }
        }
        read = whole;
        if let Some(status) = exited {
            if let Some((n, _)) = current {
                answered.insert(
                    n,
                    lost(Lost::Crash(format!("the worker exited ({status})"))),
                );
            } else if answered.len() < items.len() && answered.is_empty() {
                // The worker died before its first item: charge that item, so the batch moves on.
                let n = items[0].0;
                answered.insert(
                    n,
                    lost(Lost::Crash(format!(
                        "the worker exited before starting ({status})"
                    ))),
                );
            }
            return answered;
        }
        if let Some((n, at)) = current {
            if at.elapsed() > timeout {
                let _ = child.kill();
                let _ = child.wait();
                answered.insert(n, lost(Lost::Timeout(timeout)));
                return answered;
            }
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

static LAST_PANIC: Mutex<String> = Mutex::new(String::new());

/// The worker: runs its job file's items with `handle`, writing a line before and after each.
/// Returns `false` when this process isn't a worker.
pub fn worker(mut handle: impl FnMut(&str, &Value) -> Value) -> bool {
    let (Ok(job), Ok(out)) = (std::env::var(WORKER_JOB), std::env::var(WORKER_OUT)) else {
        return false;
    };
    let job: Job =
        serde_json::from_slice(&std::fs::read(&job).expect("the job file")).expect("a job");
    let mut out = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(out)
        .expect("the worker's out file");
    std::panic::set_hook(Box::new(|info| {
        *LAST_PANIC.lock().unwrap_or_else(|e| e.into_inner()) = info.to_string();
    }));
    for (n, item) in &job.items {
        writeln!(out, "{}", json!({ "start": n })).unwrap();
        out.flush().unwrap();
        let result = std::panic::catch_unwind(AssertUnwindSafe(|| handle(&job.mode, item)))
            .unwrap_or_else(|_| {
                let message = LAST_PANIC.lock().unwrap_or_else(|e| e.into_inner()).clone();
                json!({ "panic": message })
            });
        writeln!(out, "{}", json!({ "done": n, "result": result })).unwrap();
        out.flush().unwrap();
    }
    true
}
