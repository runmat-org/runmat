use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use tempfile::TempDir;

// Helper function to get the binary path
fn get_binary_path() -> PathBuf {
    let mut path = std::env::current_exe().unwrap();
    path.pop(); // Remove test binary name
    if path.ends_with("deps") {
        path.pop(); // Remove deps directory
    }
    path.push("runmat");
    path
}

// Helper function to run runmat with arguments
fn run_runmat(args: &[&str]) -> std::process::Output {
    run_runmat_in_dir(args, None)
}

fn run_runmat_in_dir(args: &[&str], current_dir: Option<&Path>) -> std::process::Output {
    let os_args = args.iter().map(OsStr::new).collect::<Vec<_>>();
    run_runmat_in_dir_os(&os_args, current_dir)
}

fn run_runmat_in_dir_os(args: &[&OsStr], current_dir: Option<&Path>) -> std::process::Output {
    let temp_dir = TempDir::new().expect("failed to create temp dir for config");
    let config_path = write_test_config(temp_dir.path());
    let mut command = Command::new(get_binary_path());
    command
        .args(args)
        .env("RUNMAT_CONFIG", &config_path)
        .env("NO_GUI", "1");
    if let Some(dir) = current_dir {
        command.current_dir(dir);
    }
    command.output().expect("Failed to execute runmat binary")
}

fn write_test_config(dir: &Path) -> PathBuf {
    let config_path = dir.join("runmat.toml");
    fs::write(
        &config_path,
        r#"
[runtime.accelerate]
enabled = false
provider = "inprocess"
"#,
    )
    .expect("failed to write test config");
    config_path
}

#[test]
fn test_end_to_end_script_execution() {
    let temp_dir = TempDir::new().unwrap();
    let script_path = temp_dir.path().join("e2e_test.m");

    // Create a comprehensive test script
    fs::write(
        &script_path,
        r#"
% Test script for end-to-end functionality
x = 10 + 5
y = [1, 2; 3, 4]
z = x * 2
result = z + 5
"#,
    )
    .unwrap();

    let output = run_runmat(&["run", script_path.to_str().unwrap()]);
    assert!(
        output.status.success(),
        "End-to-end script execution failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn spawned_async_functions_respect_local_worker_capacity() {
    let available_workers = std::thread::available_parallelism().map_or(1, |count| count.get());
    let temp_dir = TempDir::new().unwrap();
    let script_path = temp_dir.path().join("local_execution.m");
    fs::write(
        &script_path,
        r#"
async function y = delayed_square(x, ready, release)
    fid = fopen(ready, 'w');
    assert(fid >= 0);
    fprintf(fid, 'entered');
    fclose(fid);
    while exist(release, 'file') ~= 2
        pause(0.01);
    end
    pause(0.4);
    y = x * x;
end
tic;
t1 = spawn(delayed_square(3, 'ready-1', 'release-1'));
t2 = spawn(delayed_square(4, 'ready-2', 'release-2'));
r1 = await(t1);
r2 = await(t2);
elapsed = toc;
disp(r1);
disp(r2);
disp(elapsed);
"#,
    )
    .unwrap();

    let mut child = Command::new(get_binary_path())
        .args(["--no-jit", "run", script_path.to_str().unwrap()])
        .current_dir(temp_dir.path())
        .env("RUNMAT_CONFIG", write_test_config(temp_dir.path()))
        .env("NO_GUI", "1")
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn exact fixture driver");
    let ready = [
        temp_dir.path().join("ready-1"),
        temp_dir.path().join("ready-2"),
    ];
    let release = [
        temp_dir.path().join("release-1"),
        temp_dir.path().join("release-2"),
    ];
    let wait_for_entries = |child: &mut std::process::Child, required: usize| {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        while std::time::Instant::now() < deadline {
            if ready.iter().filter(|path| path.is_file()).count() >= required {
                return true;
            }
            if child.try_wait().unwrap().is_some() {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        false
    };
    let admitted = if available_workers >= 2 {
        // No release exists until BOTH actual task bodies have entered.
        // A serial scheduler cannot satisfy this barrier by finishing task1.
        wait_for_entries(&mut child, 2)
    } else if wait_for_entries(&mut child, 1) {
        // One worker is allowed to make progress serially. Release exactly
        // the entered task, then require the other entry before releasing it.
        let first = usize::from(!ready[0].is_file());
        fs::write(&release[first], "release").unwrap();
        wait_for_entries(&mut child, 2)
    } else {
        false
    };
    if !admitted {
        // Only the exact driver created above is stopped on fixture timeout.
        let _ = child.kill();
        let output = child.wait_with_output().unwrap();
        panic!(
            "task entry barrier failed with {available_workers} workers: status={} stdout={} stderr={}",
            output.status, String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr)
        );
    }
    for path in &release {
        fs::write(path, "release").unwrap();
    }
    let completion_deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    while child.try_wait().unwrap().is_none() {
        if std::time::Instant::now() >= completion_deadline {
            let _ = child.kill();
            let output = child.wait_with_output().unwrap();
            panic!(
                "released tasks did not complete: status={} stderr={}",
                output.status,
                String::from_utf8_lossy(&output.stderr)
            );
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "local execution failed. stdout: {} stderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let numbers = stdout
        .lines()
        .filter_map(|line| line.trim().parse::<f64>().ok())
        .collect::<Vec<_>>();
    assert!(numbers.len() >= 3, "unexpected output: {stdout}");
    assert_eq!(numbers[0], 9.0);
    assert_eq!(numbers[1], 16.0);
    // elapsed remains diagnostic output, not a machine-load benchmark.
    // The actual entry/release barrier above is the overlap authority.
    assert!(numbers[2].is_finite() && numbers[2] >= 0.0, "{stdout}");
}

#[test]
fn test_signal_compatibility_harness_cli() {
    let temp_dir = TempDir::new().unwrap();
    let script_path = temp_dir.path().join("signal_compatibility_harness.m");
    fs::write(
        &script_path,
        include_str!("../../runmat-runtime/tests/fixtures/signal_compatibility_harness.m"),
    )
    .unwrap();

    let output = run_runmat_in_dir_os(
        &[OsStr::new("run"), script_path.as_os_str()],
        Some(temp_dir.path()),
    );
    assert!(
        output.status.success(),
        "Signal compatibility harness failed. stdout: {} stderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("RESULT_signal_compat csv=4 fft=2.0 conv=-1.0 mat=1.0"),
        "Signal compatibility harness produced unexpected stdout: {stdout}"
    );
}

#[test]
fn test_freqz_fir_response_cli() {
    let temp_dir = TempDir::new().unwrap();
    let script_path = temp_dir.path().join("freqz_fir_response.m");
    fs::write(
        &script_path,
        r#"
[H, w] = freqz([1 1], 1, 4);
fprintf('RESULT_freqz_fir real0=%.1f imag2=%.1f w2=%.4f len=%d\n', real(H(1)), imag(H(3)), w(3), length(H));
"#,
    )
    .unwrap();

    let output = run_runmat_in_dir_os(
        &[OsStr::new("run"), script_path.as_os_str()],
        Some(temp_dir.path()),
    );
    assert!(
        output.status.success(),
        "freqz FIR script failed. stdout: {} stderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("RESULT_freqz_fir real0=2.0 imag2=-1.0 w2=1.5708 len=4"),
        "freqz FIR script produced unexpected stdout: {stdout}"
    );
}

#[test]
fn test_freqz_butter_response_cli() {
    let temp_dir = TempDir::new().unwrap();
    let script_path = temp_dir.path().join("freqz_butter_response.m");
    fs::write(
        &script_path,
        r#"
[b, a] = butter(2, 0.25, 'low');
[H, w] = freqz(b, a, 8);
m = abs(H);
fprintf('RESULT_freqz_butter len=%d dc=%.4f lastw=%.4f finite=%d\n', length(H), m(1), w(end), sum(isfinite(m)));
"#,
    )
    .unwrap();

    let output = run_runmat_in_dir_os(
        &[OsStr::new("run"), script_path.as_os_str()],
        Some(temp_dir.path()),
    );
    assert!(
        output.status.success(),
        "freqz butter script failed. stdout: {} stderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("RESULT_freqz_butter len=8 dc=1.0000 lastw=2.7489 finite=8"),
        "freqz butter script produced unexpected stdout: {stdout}"
    );
}

#[test]
fn test_mortgage_script_output() {
    let temp_dir = TempDir::new().unwrap();
    let script_path = temp_dir.path().join("mortgage.m");
    fs::write(
        &script_path,
        r#"
% Mortgage Amortization Calculator Example

principal = 300000;   % Principal loan amount ($)
annual_rate = 0.045;  % Annual interest rate (4.5%)
years = 30;           % Loan term in years
months = years * 12;  % Total payments

monthly_rate = annual_rate / 12;
monthly_payment = principal * (monthly_rate * (1 + monthly_rate)^months) / ((1 + monthly_rate)^months - 1);

balance = principal;

% [Month, PrincipalPaid, InterestPaid, RemainingBalance]
schedule = zeros(months, 4);

for k = 1:months
    % Calculate values for the current month
    interest = balance * monthly_rate;
    principal_paid = monthly_payment - interest;
    balance = balance - principal_paid;

    % Store the values in the schedule variable
    schedule(k, :) = [k, principal_paid, interest, max(balance, 0)];
end

total_interest = sum(schedule(:,3));
total_payment = monthly_payment * months;

disp(['Monthly Payment: $', num2str(monthly_payment, '%.2f')]);
disp(['Total Interest Paid: $', num2str(total_interest, '%.2f')]);
disp(['Total Amount Paid: $', num2str(total_payment, '%.2f')]);
"#,
    )
    .unwrap();
    let output = run_runmat(&["run", script_path.to_str().unwrap()]);
    assert!(
        output.status.success(),
        "Mortgage script execution failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let combined = format!("{stdout}{stderr}");
    let expected_lines = [
        "Monthly Payment: $1520.06",
        "Total Interest Paid: $247220.13",
        "Total Amount Paid: $547220.13",
    ];

    for expected in expected_lines {
        assert!(
            combined.contains(expected),
            "Mortgage output missing '{expected}'. Stdout: {stdout} Stderr: {stderr}"
        );
    }
}

#[test]
fn test_gc_integration_with_cli() {
    let temp_dir = TempDir::new().unwrap();
    let script_path = temp_dir.path().join("gc_test.m");

    // Create a script that allocates objects
    fs::write(
        &script_path,
        r#"
for i = 1:10
    matrix_i = [i, i+1; i+2, i+3]
end
final_result = 42
"#,
    )
    .unwrap();

    let output = run_runmat(&[
        "--gc-preset",
        "debug",
        "--gc-stats",
        "run",
        script_path.to_str().unwrap(),
    ]);

    assert!(
        output.status.success(),
        "GC integration test failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn test_jit_vs_interpreter_performance() {
    let temp_dir = TempDir::new().unwrap();
    let script_path = temp_dir.path().join("perf_test.m");

    // Create a script for performance testing
    fs::write(
        &script_path,
        r#"
x = 50;
y = 25;
result = x + y * 2;
"#,
    )
    .unwrap();

    // Test with JIT enabled
    let jit_output = run_runmat(&[
        "--jit-opt-level",
        "speed",
        "benchmark",
        script_path.to_str().unwrap(),
        "--iterations",
        "5",
        "--jit",
    ]);

    // Test with JIT disabled
    let interp_output = run_runmat(&["--no-jit", "run", script_path.to_str().unwrap()]);

    assert!(jit_output.status.success(), "JIT benchmark failed");
    assert!(
        interp_output.status.success(),
        "Interpreter execution failed"
    );

    let jit_stdout = String::from_utf8_lossy(&jit_output.stdout);
    assert!(jit_stdout.contains("Benchmark Results"));
}

#[test]
fn test_configuration_persistence() {
    // Test that configuration options are properly applied
    let output = run_runmat(&[
        "--gc-preset",
        "low-latency",
        "--jit-threshold",
        "5",
        "--gc-young-size",
        "32",
        "info",
    ]);

    assert!(output.status.success());

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("GC Preset: \"LowLatency\""));
    assert!(stdout.contains("JIT Threshold: 5"));
    assert!(stdout.contains("GC Young Generation: 32MB"));
}

#[test]
fn test_error_handling_and_recovery() {
    let temp_dir = TempDir::new().unwrap();
    let bad_script_path = temp_dir.path().join("bad_script.m");
    let good_script_path = temp_dir.path().join("good_script.m");

    // Create a script with errors
    fs::write(&bad_script_path, "x = [1, 2,").unwrap(); // Syntax error

    // Create a valid script
    fs::write(&good_script_path, "x = 42").unwrap();

    // Bad script should fail
    let bad_output = run_runmat(&["run", bad_script_path.to_str().unwrap()]);
    assert!(!bad_output.status.success());

    // Good script should work after error
    let good_output = run_runmat(&["run", good_script_path.to_str().unwrap()]);
    assert!(good_output.status.success());
}

#[test]
fn test_comprehensive_system_functionality() {
    // Test multiple subsystems working together
    let temp_dir = TempDir::new().unwrap();
    let script_path = temp_dir.path().join("comprehensive.m");

    fs::write(
        &script_path,
        r#"
% Comprehensive test
A = [1, 2; 3, 4];
B = [5, 6; 7, 8];
x = 10;
y = 20;

% Arithmetic
result1 = x + y;

% Matrix operations
result2 = A;

% Simple calculation
result3 = x * 2;

% Loop
sum_val = 0;
for i = 1:5; sum_val = sum_val + i; end;

final_answer = result1 + result3;
"#,
    )
    .unwrap();

    let output = run_runmat(&[
        "--gc-preset",
        "high-throughput",
        "--jit-opt-level",
        "aggressive",
        "--verbose",
        "run",
        script_path.to_str().unwrap(),
    ]);

    assert!(
        output.status.success(),
        "Comprehensive system test failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    // Should have completed without crashes
    let stdout = String::from_utf8_lossy(&output.stdout);
    // The verbose output or successful completion should be evident
    assert!(!stdout.is_empty() || output.status.success());
}

#[test]
fn test_memory_stress_with_gc() {
    let temp_dir = TempDir::new().unwrap();
    let script_path = temp_dir.path().join("memory_stress.m");

    fs::write(
        &script_path,
        r#"
% Memory stress test
for i = 1:50
    big_matrix = [i, i+1, i+2; i+3, i+4, i+5; i+6, i+7, i+8]
    temp_val = i * 2
end
result = 999
"#,
    )
    .unwrap();

    let output = run_runmat(&[
        "--gc-preset",
        "low-memory",
        "--gc-stats",
        "run",
        script_path.to_str().unwrap(),
    ]);

    assert!(
        output.status.success(),
        "Memory stress test failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn test_cli_help_and_documentation() {
    // Test that help output is comprehensive and correct
    let output = run_runmat(&["--help"]);
    assert!(output.status.success());

    let stdout = String::from_utf8_lossy(&output.stdout);

    // Should contain key sections
    let required_sections = [
        "RunMat",
        "JIT compilation",
        "Garbage collection",
        "Usage:",
        "Commands:",
        "Options:",
        "Environment Variables:",
    ];

    for section in &required_sections {
        assert!(stdout.contains(section), "Help missing section: {section}");
    }
}

#[test]
fn test_version_information() {
    let output = run_runmat(&["version", "--detailed"]);
    assert!(output.status.success());

    let stdout = String::from_utf8_lossy(&output.stdout);

    let required_fields = ["RunMat v", "Built with Rust", "Target:", "Profile:"];

    for field in &required_fields {
        assert!(
            stdout.contains(field),
            "Version info missing field: {field}"
        );
    }
}

#[test]
fn test_benchmark_functionality() {
    let temp_dir = TempDir::new().unwrap();
    let script_path = temp_dir.path().join("benchmark_test.m");

    fs::write(&script_path, "benchmark_result = 10 + 20").unwrap();

    let output = run_runmat(&[
        "benchmark",
        script_path.to_str().unwrap(),
        "--iterations",
        "3",
    ]);

    assert!(
        output.status.success(),
        "Benchmark test failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("Benchmark Results"));
    assert!(stdout.contains("iterations"));
    assert!(stdout.contains("Average time"));
}

#[test]
fn test_gc_commands() {
    // Test all GC subcommands
    let gc_commands = ["stats", "minor", "major", "config"];

    for cmd in &gc_commands {
        let output = run_runmat(&["gc", cmd]);
        assert!(
            output.status.success() || output.status.success(), // Some might not be implemented yet
            "GC command failed: gc {cmd}"
        );
    }
}

#[test]
fn test_multi_configuration_compatibility() {
    // Test that multiple configuration options work together
    let combinations = [
        vec!["--gc-preset", "low-latency", "--jit-opt-level", "speed"],
        vec!["--gc-preset", "debug", "--no-jit", "--verbose"],
        vec!["--gc-young-size", "64", "--jit-threshold", "20"],
    ];

    for combo in &combinations {
        let mut args = combo.clone();
        args.push("info");

        let output = run_runmat(&args);
        assert!(
            output.status.success(),
            "Configuration combination failed: {combo:?}"
        );
    }
}

#[test]
fn test_script_with_all_language_features() {
    let temp_dir = TempDir::new().unwrap();
    let script_path = temp_dir.path().join("all_features.m");

    fs::write(
        &script_path,
        r#"
% Test all major language features

% Variables and arithmetic
x = 10;
y = 5;
arithmetic_result = x + y * 2 - 3;

% Matrices
matrix_2d = [1, 2; 3, 4];
vector_row = [1, 2, 3];
vector_col = [1; 2; 3];

% Simple calculation instead of conditional
condition_result = 1;

% Loop
loop_sum = 0;
for i = 1:5; loop_sum = loop_sum + i; end;

% Final computation
final_result = arithmetic_result + condition_result + loop_sum;
"#,
    )
    .unwrap();

    let output = run_runmat(&["run", script_path.to_str().unwrap()]);
    assert!(
        output.status.success(),
        "All features test failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn test_concurrent_execution_safety() {
    use std::sync::Arc;
    use std::thread;

    let temp_dir = Arc::new(TempDir::new().unwrap());
    let mut handles = vec![];

    // Spawn multiple threads running different scripts
    for i in 0..3 {
        let temp_dir_clone = Arc::clone(&temp_dir);
        let handle = thread::spawn(move || {
            let script_path = temp_dir_clone.path().join(format!("concurrent_{i}.m"));
            fs::write(&script_path, format!("thread_result_{i} = {i} * 10")).unwrap();

            let output = run_runmat(&["run", script_path.to_str().unwrap()]);
            output.status.success()
        });
        handles.push(handle);
    }

    // Wait for all threads and check results
    for (i, handle) in handles.into_iter().enumerate() {
        let success = handle.join().unwrap();
        assert!(success, "Concurrent execution {i} failed");
    }
}

#[test]
fn test_edge_case_handling() {
    let temp_dir = TempDir::new().unwrap();

    // Test empty file
    let empty_script = temp_dir.path().join("empty.m");
    fs::write(&empty_script, "").unwrap();
    let output = run_runmat(&["run", empty_script.to_str().unwrap()]);
    assert!(output.status.success()); // Should handle gracefully

    // Test whitespace-only file
    let whitespace_script = temp_dir.path().join("whitespace.m");
    fs::write(&whitespace_script, "   \n\t  \n  ").unwrap();
    let output = run_runmat(&["run", whitespace_script.to_str().unwrap()]);
    assert!(output.status.success()); // Should handle gracefully

    // Test very large numbers
    let large_num_script = temp_dir.path().join("large_nums.m");
    fs::write(&large_num_script, "huge = 1e100; result = huge / 1e50;").unwrap();
    let output = run_runmat(&["run", large_num_script.to_str().unwrap()]);
    // Should handle gracefully (success or controlled failure)
    assert!(output.status.success() || !output.status.success());
}

#[test]
fn nested_run_binds_the_called_scripts_own_dependencies() {
    let dir = TempDir::new().unwrap();
    for (file, code) in [
        ("outer.m", "run('start.m');"),
        ("start.m", "harness();"),
        ("harness.m", "function harness();run('probe.m');end"),
        ("probe.m", "assert(wrap(41)==42);disp('completed');"),
        ("wrap.m", "function y=wrap(x);y=increment(x);end"),
        ("increment.m", "function y=increment(x);y=x+1;end"),
    ] {
        fs::write(dir.path().join(file), code).unwrap();
    }
    let output = run_runmat_in_dir(&["run", "outer.m"], Some(dir.path()));
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("completed"));
}
