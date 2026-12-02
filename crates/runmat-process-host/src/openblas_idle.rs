//! Bound the OpenBLAS idle spin for a process that links OpenBLAS.
//!
//! The pthread build of OpenBLAS starts one server thread per core when the
//! library loads. Each thread busy-waits in `sched_yield` for
//! `2^OPENBLAS_THREAD_TIMEOUT` cycles (default 2^28, about 0.1 s) at start
//! and after every threaded BLAS call before it sleeps. On a 32-core machine
//! an empty script burns about 3.5 CPU-seconds that way. The library reads
//! the timeout only while it loads, before `main`, so the process sets it and
//! replaces itself once. Children inherit the setting.
//!
//! Only Linux needs this. macOS links Accelerate, and the Windows build of
//! OpenBLAS uses its Win32 thread server, which sleeps on a condition variable
//! and does not read the timeout.

const TIMEOUT_VARIABLE: &str = "OPENBLAS_THREAD_TIMEOUT";
/// 2^20 cycles, under a millisecond: a BLAS call that follows within that
/// window still finds its threads awake.
const TIMEOUT_EXPONENT: &str = "20";

/// Call first in `main`. When `OPENBLAS_THREAD_TIMEOUT` is unset, re-executes
/// the current program with the same arguments and the variable set; an
/// explicit setting is kept. When `exec` fails, the process continues with
/// the library's default timeout.
pub fn bound_idle_spin() {
    if std::env::var_os(TIMEOUT_VARIABLE).is_some() {
        return;
    }
    let Ok(executable) = std::env::current_exe() else {
        return;
    };
    let mut arguments = std::env::args_os();
    let program = arguments.next();
    let mut command = std::process::Command::new(executable);
    command
        .args(arguments)
        .env(TIMEOUT_VARIABLE, TIMEOUT_EXPONENT);
    if let Some(program) = program {
        std::os::unix::process::CommandExt::arg0(&mut command, program);
    }
    let _ = std::os::unix::process::CommandExt::exec(&mut command);
}
