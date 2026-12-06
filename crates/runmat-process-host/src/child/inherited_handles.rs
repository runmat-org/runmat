//! Keeps a detached Windows child from holding handles it was not given.
//!
//! `std::process::Command` creates every Windows child with `bInheritHandles`
//! set. The child then receives every inheritable handle in this process, not
//! only the stdio it was given. This process's standard handles are
//! inheritable, and so is every handle it inherited from its own parent, such
//! as the write end of a caller's output pipe. A detached child keeps such a
//! handle open for its whole life. The local execution supervisor outlives
//! every CLI session, so a caller that reads `runmat` output to the end of the
//! stream would wait until the supervisor exits, which is never. Examples are
//! `Command::output()` in a test, a CI script that reads `cargo test` output,
//! and `runmat run job.m | more`. Linux and macOS are unaffected: there the
//! child's stdio replaces descriptors 0 to 2, and every other descriptor is
//! close-on-exec.
//!
//! While a detached child is created, every inheritable handle in this
//! process is marked non-inheritable, and the flags are restored when the
//! guard drops. std creates the child's own stdio handles inside the spawn
//! call, after this guard, so the child still receives exactly those.
//! Windows has no documented call that lists a process's handles, so the guard
//! probes handle values in order, the way the handle table allocates them.

use std::sync::{Mutex, MutexGuard, PoisonError};

use windows_sys::Win32::Foundation::{
    GetHandleInformation, SetHandleInformation, HANDLE, HANDLE_FLAG_INHERIT,
};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessHandleCount};

/// Handle values are multiples of four.
const HANDLE_STRIDE: usize = 4;
/// The probe ends at the process's handle count, or after this many
/// consecutive values with no open handle. The handle table hands out the
/// lowest free values first, so a run this long lies past every open handle.
const MAX_EMPTY_RUN: usize = 16 * 1024;

/// One detached spawn at a time, so a restore never re-exposes a handle that
/// another detached spawn has withheld.
static DETACHED_SPAWN: Mutex<()> = Mutex::new(());

pub(super) struct WithheldHandles {
    restore: Vec<HANDLE>,
    _exclusive: MutexGuard<'static, ()>,
}

impl WithheldHandles {
    pub(super) fn new() -> Self {
        let exclusive = DETACHED_SPAWN
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let mut open = 0u32;
        // SAFETY: the current-process pseudo handle is always valid and `open`
        // is a valid output location.
        if unsafe { GetProcessHandleCount(GetCurrentProcess(), &mut open) } == 0 {
            open = u32::MAX;
        }
        let mut restore = Vec::new();
        let mut seen = 0u32;
        let mut empty_run = 0usize;
        let mut value = HANDLE_STRIDE;
        while seen < open && empty_run < MAX_EMPTY_RUN {
            let handle = value as HANDLE;
            let mut flags = 0u32;
            // SAFETY: GetHandleInformation and SetHandleInformation accept any
            // handle value, report a value with no open handle by returning 0,
            // and change only the inherit flag of an open handle.
            let open_handle = unsafe { GetHandleInformation(handle, &mut flags) } != 0;
            if open_handle {
                seen += 1;
                empty_run = 0;
                if flags & HANDLE_FLAG_INHERIT != 0
                    && unsafe { SetHandleInformation(handle, HANDLE_FLAG_INHERIT, 0) } != 0
                {
                    restore.push(handle);
                }
            } else {
                empty_run += 1;
            }
            value += HANDLE_STRIDE;
        }
        Self {
            restore,
            _exclusive: exclusive,
        }
    }
}

impl Drop for WithheldHandles {
    fn drop(&mut self) {
        for &handle in &self.restore {
            // SAFETY: restores the inherit flag that `new` cleared. The guard
            // lives only for the spawn call. If another thread closed one of
            // these handles in that window, the call fails, or it marks the
            // handle that reused the value inheritable.
            unsafe {
                SetHandleInformation(handle, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Read as _;
    use std::os::windows::io::AsRawHandle as _;
    use std::time::Duration;

    use windows_sys::Win32::Foundation::{SetHandleInformation, HANDLE_FLAG_INHERIT};

    use crate::command::{ChildLifetime, HostCommand, StdioPolicy};

    /// A caller reading this process's output pipe must see end of stream once
    /// this process lets go of it, while a detached child it started runs on.
    #[tokio::test]
    async fn a_detached_child_does_not_hold_an_inheritable_pipe_open() {
        let (mut reader, writer) = std::io::pipe().expect("pipe");
        // An inherited stream, such as a caller's output pipe, is inheritable.
        // SAFETY: `writer` owns this handle for the duration of the call.
        let marked = unsafe {
            SetHandleInformation(
                writer.as_raw_handle(),
                HANDLE_FLAG_INHERIT,
                HANDLE_FLAG_INHERIT,
            )
        };
        assert_ne!(marked, 0, "mark the pipe inheritable");

        let shell =
            std::env::var("ComSpec").unwrap_or_else(|_| "C:\\Windows\\System32\\cmd.exe".into());
        let mut command = HostCommand::new(shell);
        command.arguments = vec!["/c".into(), "ping -n 60 127.0.0.1 >NUL".into()];
        command.lifetime = ChildLifetime::Detached;
        command.stdio = StdioPolicy::Null;
        let child = command.spawn().await.expect("spawn detached child");
        let process_id = child.id().expect("detached child id");
        drop(writer);

        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut rest = Vec::new();
            let _ = sender.send(reader.read_to_end(&mut rest).map(|_| rest.len()));
        });
        let closed = receiver.recv_timeout(Duration::from_secs(20));
        let _ = crate::terminate_process_tree(process_id).await;
        assert!(
            matches!(closed, Ok(Ok(0))),
            "the detached child kept the pipe open: {closed:?}"
        );
    }
}
