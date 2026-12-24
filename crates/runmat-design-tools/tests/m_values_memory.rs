//! A container put in itself line after line doubles with each line. A design value that does so
//! ends, at its time limit if need be, without taking the machine's memory.
#![cfg(all(feature = "m-values", target_os = "linux"))]

use runmat_cad::value::m_functions::MRunner;
use runmat_design_tools::inspect::m_values::SessionRunner;
use std::time::Duration;

/// Names the body that a copy of this test program runs.
const CASE: &str = "RUNMAT_TEST_VALUE_MEMORY_CASE";
const MOST_MIB: u64 = 2048;

fn bodies(lines: usize) -> [String; 4] {
    [
        format!("c = {{1}};\n{}v = 1;", "c = {c, c};\n".repeat(lines)),
        format!("s.a = 1;\n{}v = 1;", "s = struct('a', s);\n".repeat(lines)),
        format!(
            "s.a = 1;\n{}v = 1;",
            "t = s; s.a = t; s.b = t;\n".repeat(lines)
        ),
        format!("c = {{1}};\nfor i = 1:{lines}\nc = {{c, c}};\nend\nv = 1;"),
    ]
}

fn call(body: &str, limit: u64) -> Result<Vec<f64>, String> {
    // The source is given here, so the file need not exist.
    let folder = std::env::temp_dir().join("runmat-value-memory");
    std::fs::create_dir_all(&folder).unwrap();
    let path = folder.join("value.m").display().to_string();
    let text = format!("function v = value()\n{body}\nend\n");
    SessionRunner::default()
        .with_time_limit(Duration::from_secs(limit))
        .call(&[(path, text)], "value", &[])
}

/// The most memory this process has held, in MiB.
fn peak() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let line = status.lines().find(|line| line.starts_with("VmHWM"));
    let kilobytes = line.and_then(|line| line.split_whitespace().nth(1));
    kilobytes.unwrap().parse::<u64>().unwrap() >> 10
}

#[test]
fn a_few_levels_give_their_value() {
    for body in bodies(4) {
        assert_eq!(call(&body, 60), Ok(vec![1.0]), "{body}");
    }
}

/// Each body runs in a process of its own: one that is stuck holds up every later value.
#[test]
fn a_container_that_holds_itself_keeps_its_memory() {
    if let Ok(case) = std::env::var(CASE) {
        let body = &bodies(60)[case.parse::<usize>().unwrap()];
        let answer = call(body, 15);
        let ended = match &answer {
            Ok(values) => values == &[1.0],
            Err(error) => {
                error.contains("value.m:")
                    && (error.contains("time limit") || error.contains("couldn't be stopped"))
            }
        };
        println!("CASE ended {ended} peak {} {answer:?}", peak());
        return;
    }
    for case in 0..bodies(0).len() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "a_container_that_holds_itself_keeps_its_memory",
                "--nocapture",
            ])
            .env(CASE, case.to_string())
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&output.stdout).into_owned();
        let line = text.lines().find_map(|line| line.split_once("CASE ended "));
        let (_, line) = line.unwrap_or_else(|| panic!("case {case}: {output:?}"));
        eprintln!("case {case}: {line}");
        let mut words = line.split_whitespace();
        assert_eq!(words.next(), Some("true"), "case {case}: {line}");
        let peak: u64 = words.nth(1).unwrap().parse().unwrap();
        assert!(peak < MOST_MIB, "case {case}: {line}");
    }
}

/// Runs `text` in an ordinary session, as a script the person runs beside the stuck value.
fn person_runs(text: &str) -> Option<f64> {
    let (finished, result) = std::sync::mpsc::channel();
    let text = text.to_owned();
    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(move || {
            let mut session = runmat_core::RunMatSession::with_options(false, false).unwrap();
            let request = runmat_core::abi::ExecutionRequest::for_source(
                runmat_core::abi::SourceInput::Text {
                    name: "<person>".into(),
                    text,
                },
                session.compat_mode(),
                runmat_core::abi::HostExecutionPolicy::default(),
                session.workspace_handle(),
            );
            let response = futures::executor::block_on(session.execute_request(request));
            let rooted = response.result.map_err(|error| error.to_string()).unwrap();
            let number = match rooted.value().flow.durable_workspace_value() {
                Some(runmat_value::Value::Num(value)) => Some(*value),
                _ => None,
            };
            let _ = finished.send(number);
        })
        .unwrap();
    result.recv_timeout(Duration::from_secs(60)).ok().flatten()
}

/// A value that can't be stopped holds up design values and nothing else: the person's scripts
/// run, files are saved and opened, and the program closes.
#[test]
fn a_stuck_value_holds_up_design_values_only() {
    if std::env::var_os(CASE).is_some() {
        let body = &bodies(60)[0];
        // Each step takes twice as long as the one before. A limit that falls near the end of a
        // step stops the value in time, so try another.
        let first = [10, 14, 18, 22, 26]
            .into_iter()
            .map(|limit| call(body, limit).unwrap_err())
            .find(|error| error.contains("couldn't be stopped"))
            .expect("a value that can't be stopped");
        let line = first.split("value.m:").nth(1).unwrap();
        let line: usize = line.split(':').next().unwrap().parse().unwrap();
        // The function line, then `c = {1};`, then the sixty that double it.
        assert!((4..=63).contains(&line), "{first}");
        assert_eq!(call("v = 1;", 5), Err(first), "a later design value");

        let file = std::env::temp_dir().join(format!("runmat-stuck-{}.csv", std::process::id()));
        let text = format!(
            "x = magic(4); writematrix(x, '{0}'); y = readmatrix('{0}'); sum(y(:))",
            file.display()
        );
        assert_eq!(person_runs(&text), Some(136.0));
        std::fs::remove_file(file).unwrap();
        println!("CASE person ran");
        return;
    }
    let start = std::time::Instant::now();
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["a_stuck_value_holds_up_design_values_only", "--nocapture"])
        .env(CASE, "0")
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&output.stdout).into_owned();
    assert!(output.status.success(), "{output:?}");
    assert!(text.contains("CASE person ran"), "{output:?}");
    // The program closed although the value was still running.
    assert!(
        start.elapsed() < Duration::from_secs(180),
        "{:?}",
        start.elapsed()
    );
}
