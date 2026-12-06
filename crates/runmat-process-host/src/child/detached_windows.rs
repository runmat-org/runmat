//! Creates a detached Windows child that receives only its own stdio handles.
//!
//! `std::process::Command` creates every Windows child with `bInheritHandles`
//! set, so the child receives every inheritable handle in this process. That
//! includes the standard handles this process inherited, such as the write end
//! of a caller's output pipe. A detached child keeps those handles open for its
//! whole life. The local execution supervisor outlives every CLI session, so a
//! caller reading `runmat` output to the end of the stream (`Command::output()`
//! in a test, a CI script reading `cargo test`, `runmat run job.m | more`)
//! would wait until the supervisor exits, which is never.
//!
//! This module calls `CreateProcessW` with a `PROC_THREAD_ATTRIBUTE_HANDLE_LIST`
//! that names exactly the child's stdin, stdout and stderr. Those three handles
//! are created here for the child and are the only handles it inherits. No
//! handle flag of this process changes. Linux and macOS need no equivalent:
//! there the child's stdio replaces descriptors 0 to 2, and every other
//! descriptor is close-on-exec.

use std::ffi::OsStr;
use std::fs::File;
use std::io::Read as _;
use std::os::windows::ffi::OsStrExt as _;
use std::os::windows::io::{AsRawHandle as _, FromRawHandle as _, OwnedHandle};

use windows_sys::Win32::Foundation::{
    SetHandleInformation, HANDLE, HANDLE_FLAG_INHERIT, WAIT_OBJECT_0,
};
use windows_sys::Win32::System::Threading::{
    CreateProcessW, DeleteProcThreadAttributeList, GetExitCodeProcess,
    InitializeProcThreadAttributeList, UpdateProcThreadAttribute, WaitForSingleObject,
    CREATE_UNICODE_ENVIRONMENT, EXTENDED_STARTUPINFO_PRESENT, INFINITE,
    LPPROC_THREAD_ATTRIBUTE_LIST, PROCESS_INFORMATION, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
    STARTF_USESTDHANDLES, STARTUPINFOEXW,
};

use super::CapturedProcessOutput;
use crate::command::{HostCommand, StdioPolicy};
use crate::{ProcessHostError, ProcessHostResult};

/// A detached child created by [`spawn`]. Dropping it closes this process's
/// handle; the child keeps running.
pub(super) struct DetachedProcess {
    process: OwnedHandle,
    id: u32,
}

impl DetachedProcess {
    pub(super) fn id(&self) -> u32 {
        self.id
    }

    /// The exit code once the child has exited.
    pub(super) fn try_wait(&self) -> std::io::Result<Option<u32>> {
        // SAFETY: `self.process` is an open process handle owned by this value.
        if unsafe { WaitForSingleObject(self.process.as_raw_handle() as HANDLE, 0) }
            != WAIT_OBJECT_0
        {
            return Ok(None);
        }
        exit_code(&self.process).map(Some)
    }

    pub(super) async fn wait(&self) -> std::io::Result<u32> {
        let process = self.process.try_clone()?;
        tokio::task::spawn_blocking(move || {
            // SAFETY: `process` is an open process handle owned by this closure.
            unsafe { WaitForSingleObject(process.as_raw_handle() as HANDLE, INFINITE) };
            exit_code(&process)
        })
        .await
        .map_err(std::io::Error::other)?
    }
}

fn exit_code(process: &OwnedHandle) -> std::io::Result<u32> {
    let mut code = 0u32;
    // SAFETY: `process` is an open process handle; `code` is a valid output.
    if unsafe { GetExitCodeProcess(process.as_raw_handle() as HANDLE, &mut code) } == 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(code)
}

/// Creates `spec` as a detached child with `creation_flags` (the same flags
/// the owned path sets). With [`StdioPolicy::StartupDiagnostics`], the
/// child's stderr is drained into `stderr` until the child closes it.
pub(super) fn spawn(
    spec: &HostCommand,
    creation_flags: u32,
    stderr: &CapturedProcessOutput,
) -> ProcessHostResult<DetachedProcess> {
    let null = || -> std::io::Result<OwnedHandle> {
        Ok(File::options().read(true).write(true).open("NUL")?.into())
    };
    let mut diagnostics = None;
    let stdio: [OwnedHandle; 3] = match &spec.stdio {
        StdioPolicy::Null => [null()?, null()?, null()?],
        StdioPolicy::StartupDiagnostics => {
            let (reader, writer) = std::io::pipe()?;
            diagnostics = Some(reader);
            [null()?, null()?, writer.into()]
        }
        StdioPolicy::Files { stdout, stderr } => [
            null()?,
            super::spawn::append_file(stdout)?.into(),
            super::spawn::append_file(stderr)?.into(),
        ],
        _ => {
            return Err(ProcessHostError::Configuration(
                "detached children require null, file-backed or startup diagnostic stdio".into(),
            ))
        }
    };
    let raw: [HANDLE; 3] = stdio
        .each_ref()
        .map(|handle| handle.as_raw_handle() as HANDLE);
    for &handle in &raw {
        // A handle list may name only inheritable handles. These three were
        // created above for this child and are closed when `stdio` drops.
        // SAFETY: `handle` is open and owned by `stdio`.
        if unsafe { SetHandleInformation(handle, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT) } == 0 {
            return Err(std::io::Error::last_os_error().into());
        }
    }

    let mut attributes = AttributeList::with_handle_list(&raw)?;
    let mut startup: STARTUPINFOEXW = unsafe { std::mem::zeroed() };
    startup.StartupInfo.cb = std::mem::size_of::<STARTUPINFOEXW>() as u32;
    startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    startup.StartupInfo.hStdInput = raw[0];
    startup.StartupInfo.hStdOutput = raw[1];
    startup.StartupInfo.hStdError = raw[2];
    startup.lpAttributeList = attributes.list();

    let application = spec
        .executable
        .is_absolute()
        .then(|| wide(spec.executable.as_os_str()));
    let mut command_line = command_line(spec)?;
    let environment = environment_block(spec)?;
    let directory = spec
        .working_directory
        .as_ref()
        .map(|directory| wide(directory.as_os_str()));
    let mut information: PROCESS_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: every pointer refers to a NUL-terminated buffer or structure that
    // lives until the call returns; the attribute list names three open,
    // inheritable handles owned by `stdio`.
    let created = unsafe {
        CreateProcessW(
            application
                .as_ref()
                .map_or(std::ptr::null(), |name| name.as_ptr()),
            command_line.as_mut_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            1,
            creation_flags | CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT,
            environment.as_ptr().cast(),
            directory
                .as_ref()
                .map_or(std::ptr::null(), |path| path.as_ptr()),
            &startup.StartupInfo,
            &mut information,
        )
    };
    if created == 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    // SAFETY: CreateProcessW returned these two handles to this process.
    let (process, _thread) = unsafe {
        (
            OwnedHandle::from_raw_handle(information.hProcess as _),
            OwnedHandle::from_raw_handle(information.hThread as _),
        )
    };
    // This process's copies of the child's stdio close here. The child holds
    // the only remaining write end of the diagnostics pipe.
    drop(stdio);
    if let Some(reader) = diagnostics {
        drain_on_thread(reader, stderr)?;
    }
    Ok(DetachedProcess {
        process,
        id: information.dwProcessId,
    })
}

/// The startup diagnostics pipe is an anonymous pipe, which has no
/// asynchronous read on Windows; a thread drains it.
fn drain_on_thread(
    mut reader: std::io::PipeReader,
    stderr: &CapturedProcessOutput,
) -> ProcessHostResult<()> {
    let mut writer = stderr.begin_capture()?;
    std::thread::Builder::new()
        .name("detached-stderr".into())
        .spawn(move || {
            let mut chunk = [0_u8; 8192];
            let completion = loop {
                match reader.read(&mut chunk) {
                    Ok(0) => break Ok(()),
                    Err(error) => break Err(error.kind()),
                    Ok(read) => {
                        if writer.observe(&chunk[..read]).is_err() {
                            break Err(std::io::ErrorKind::InvalidData);
                        }
                    }
                }
            };
            writer.finish(completion);
        })?;
    Ok(())
}

/// A one-attribute `PROC_THREAD_ATTRIBUTE_LIST` holding a handle list. The
/// handle array must outlive the list, which the caller's borrow ensures.
struct AttributeList<'a> {
    buffer: Vec<usize>,
    _handles: std::marker::PhantomData<&'a [HANDLE]>,
}

impl<'a> AttributeList<'a> {
    fn with_handle_list(handles: &'a [HANDLE]) -> std::io::Result<Self> {
        let mut size = 0usize;
        // SAFETY: a null list with a size output asks for the required size;
        // the call fails with ERROR_INSUFFICIENT_BUFFER by design.
        unsafe { InitializeProcThreadAttributeList(std::ptr::null_mut(), 1, 0, &mut size) };
        let mut list = Self {
            buffer: vec![0usize; size.div_ceil(std::mem::size_of::<usize>())],
            _handles: std::marker::PhantomData,
        };
        // SAFETY: `buffer` holds at least `size` bytes, aligned for the list.
        if unsafe { InitializeProcThreadAttributeList(list.list(), 1, 0, &mut size) } == 0 {
            // Nothing was initialized, so Drop must not delete it.
            std::mem::take(&mut list.buffer);
            return Err(std::io::Error::last_os_error());
        }
        // SAFETY: `handles` outlives the list (lifetime `'a`), and the size is
        // the byte length of that array.
        let updated = unsafe {
            UpdateProcThreadAttribute(
                list.list(),
                0,
                PROC_THREAD_ATTRIBUTE_HANDLE_LIST as usize,
                handles.as_ptr().cast(),
                std::mem::size_of_val(handles),
                std::ptr::null_mut(),
                std::ptr::null(),
            )
        };
        if updated == 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(list)
    }

    fn list(&mut self) -> LPPROC_THREAD_ATTRIBUTE_LIST {
        self.buffer.as_mut_ptr().cast()
    }
}

impl Drop for AttributeList<'_> {
    fn drop(&mut self) {
        if !self.buffer.is_empty() {
            // SAFETY: the list was initialized by `with_handle_list`.
            unsafe { DeleteProcThreadAttributeList(self.list()) };
        }
    }
}

fn wide(value: &OsStr) -> Vec<u16> {
    value.encode_wide().chain(Some(0)).collect()
}

/// The executable and arguments, quoted the way the Microsoft C runtime and
/// `CommandLineToArgvW` parse them back.
fn command_line(spec: &HostCommand) -> ProcessHostResult<Vec<u16>> {
    let mut line = Vec::new();
    append_argument(&mut line, spec.executable.as_os_str())?;
    for argument in &spec.arguments {
        line.push(u16::from(b' '));
        append_argument(&mut line, OsStr::new(argument))?;
    }
    line.push(0);
    Ok(line)
}

fn append_argument(line: &mut Vec<u16>, argument: &OsStr) -> ProcessHostResult<()> {
    let units: Vec<u16> = argument.encode_wide().collect();
    if units.contains(&0) {
        return Err(ProcessHostError::Configuration(
            "child arguments must not contain NUL".into(),
        ));
    }
    let (backslash, quote) = (u16::from(b'\\'), u16::from(b'"'));
    let quoted = units.is_empty()
        || units
            .iter()
            .any(|&unit| unit == u16::from(b' ') || unit == u16::from(b'\t') || unit == quote);
    if quoted {
        line.push(quote);
    }
    let mut backslashes = 0;
    for &unit in &units {
        if unit == backslash {
            backslashes += 1;
        } else {
            if unit == quote {
                line.extend(std::iter::repeat_n(backslash, backslashes + 1));
            }
            backslashes = 0;
        }
        line.push(unit);
    }
    if quoted {
        line.extend(std::iter::repeat_n(backslash, backslashes));
        line.push(quote);
    }
    Ok(())
}

/// A sorted `NAME=value` block, each entry NUL-terminated, ending with an
/// extra NUL, as `CREATE_UNICODE_ENVIRONMENT` requires.
fn environment_block(spec: &HostCommand) -> ProcessHostResult<Vec<u16>> {
    let mut entries =
        crate::environment::resolved_environment(&spec.environment_policy, &spec.environment);
    entries.sort_by_key(|(name, _)| name.to_string_lossy().to_uppercase());
    let mut block = Vec::new();
    for (name, value) in entries {
        let start = block.len();
        block.extend(name.encode_wide());
        block.push(u16::from(b'='));
        block.extend(value.encode_wide());
        if block[start..].contains(&0) {
            return Err(ProcessHostError::Configuration(
                "child environment entries must not contain NUL".into(),
            ));
        }
        block.push(0);
    }
    if block.is_empty() {
        block.push(0);
    }
    block.push(0);
    Ok(block)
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
                writer.as_raw_handle() as _,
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
        let mut child = command.spawn().await.expect("spawn detached child");
        let process_id = child.id().expect("detached child id");
        drop(writer);

        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut rest = Vec::new();
            let _ = sender.send(reader.read_to_end(&mut rest).map(|_| rest.len()));
        });
        let closed = receiver.recv_timeout(Duration::from_secs(20));
        let running = child.try_wait().expect("observe detached child");
        let _ = crate::terminate_process_tree(process_id).await;
        assert!(running.is_none(), "the detached child must still run");
        assert!(
            matches!(closed, Ok(Ok(0))),
            "the detached child kept the pipe open: {closed:?}"
        );
    }

    /// Arguments and environment reach the child exactly; stderr startup
    /// diagnostics are captured until the child closes them.
    #[tokio::test]
    async fn a_detached_child_receives_its_arguments_environment_and_stderr() {
        let shell =
            std::env::var("ComSpec").unwrap_or_else(|_| "C:\\Windows\\System32\\cmd.exe".into());
        let mut command = HostCommand::new(shell);
        command.arguments = vec!["/c".into(), "echo %RUNMAT_DETACHED_PROBE% 1>&2".into()];
        command.environment_policy = crate::environment::EnvironmentPolicy::Inherit;
        command
            .environment
            .insert("RUNMAT_DETACHED_PROBE".into(), "a b \"c\"".into());
        command.lifetime = ChildLifetime::Detached;
        command.stdio = StdioPolicy::StartupDiagnostics;
        let mut child = command.spawn().await.expect("spawn detached child");
        let stderr = child.captured_stderr();
        stderr.wait_closed().await;
        let exit = child.wait().await.expect("detached child exit");
        assert!(exit.success, "{exit:?}");
        assert_eq!(stderr.text().trim(), "a b \"c\"");
    }
}
