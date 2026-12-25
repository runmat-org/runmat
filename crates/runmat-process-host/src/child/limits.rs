use tokio::process::Command;

use crate::{ProcessHostError, ProcessHostResult};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ResourceLimits {
    pub memory_bytes: Option<u64>,
    /// Processor time of one process, added up over all cores it uses.
    pub cpu_seconds: Option<u64>,
    /// Elapsed time after which the system ends the started process, also when the process that
    /// started it is gone. Unix only: on Windows an owned tree ends with its owner. Processes
    /// that the started process starts itself do not inherit this limit and are not ended.
    pub elapsed_seconds: Option<u64>,
    /// On Windows the processes of the owned tree. On Linux all threads of the user, whatever
    /// started them: the machine-wide number that the child may not exceed. Unused on macOS.
    pub process_count: Option<u64>,
}

impl ResourceLimits {
    pub fn validate(self) -> ProcessHostResult<Self> {
        if self.memory_bytes == Some(0)
            || self.cpu_seconds == Some(0)
            || self.elapsed_seconds == Some(0)
            || self.process_count == Some(0)
        {
            return Err(ProcessHostError::Configuration(
                "child resource limits must be greater than zero".into(),
            ));
        }
        Ok(self)
    }
}

/// End this process now, without the exit handlers of its libraries.
///
/// A process that ran out of memory or threads while it started cannot rely on them: OpenBLAS
/// then waits without end for threads that never ran.
pub fn end_process_at_once(code: i32) -> ! {
    use std::io::Write as _;
    // Nobody is left to tell if the last output cannot be written.
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    #[cfg(unix)]
    // SAFETY: _exit takes no pointer and does not return.
    unsafe {
        libc::_exit(code)
    }
    #[cfg(not(unix))]
    std::process::exit(code)
}

/// The processors of this machine, including those this process may not use itself.
pub fn machine_processor_count() -> u64 {
    let usable = std::thread::available_parallelism().map_or(1, |count| count.get() as u64);
    #[cfg(unix)]
    // SAFETY: sysconf takes no pointer and only reads a system value.
    let machine = u64::try_from(unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) }).unwrap_or(1);
    #[cfg(windows)]
    // SAFETY: the call takes no pointer. It counts every processor group; the standard
    // library counts only the group of this process.
    let machine = u64::from(unsafe {
        windows_sys::Win32::System::Threading::GetActiveProcessorCount(
            windows_sys::Win32::System::Threading::ALL_PROCESSOR_GROUPS,
        )
    });
    #[cfg(not(any(unix, windows)))]
    let machine = 1;
    usable.max(machine)
}

/// Observe the current process limit used by the owned native child
/// launcher. A missing or unsupported limit is distinct from a finite one.
pub fn current_process_memory_limit() -> ProcessHostResult<Option<u64>> {
    // `rlim_t` is not u64 on every Linux target, and later cfg blocks follow
    // this one, so the cast and the early return stay.
    #[cfg(target_os = "linux")]
    #[allow(clippy::needless_return, clippy::unnecessary_cast)]
    {
        let mut limit = std::mem::MaybeUninit::<libc::rlimit>::uninit();
        // getrlimit initializes the whole structure on success.
        if unsafe { libc::getrlimit(libc::RLIMIT_AS, limit.as_mut_ptr()) } != 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        let limit = unsafe { limit.assume_init() }.rlim_cur;
        // The cast is the identity on 64-bit Linux; rlim_t is narrower on
        // some 32-bit targets. The return precedes the other cfg blocks.
        #[allow(clippy::needless_return, clippy::unnecessary_cast)]
        return Ok((limit != libc::RLIM_INFINITY).then_some(limit as u64));
    }
    #[cfg(windows)]
    {
        use std::ptr::null_mut;
        use windows_sys::Win32::System::JobObjects::{
            IsProcessInJob, JobObjectExtendedLimitInformation, QueryInformationJobObject,
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_LIMIT_PROCESS_MEMORY,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

        let mut in_job = 0;
        // A null job means membership in any job. This inspects this process
        // only and never acquires a handle belonging to another user.
        if unsafe { IsProcessInJob(GetCurrentProcess(), null_mut(), &mut in_job) } == 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        if in_job == 0 {
            return Ok(None);
        }
        let mut info = std::mem::MaybeUninit::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>::uninit();
        // With no explicit job handle this queries our immediate job only.
        if unsafe {
            QueryInformationJobObject(
                null_mut(),
                JobObjectExtendedLimitInformation,
                info.as_mut_ptr().cast(),
                std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                null_mut(),
            )
        } == 0
        {
            return Err(std::io::Error::last_os_error().into());
        }
        let info = unsafe { info.assume_init() };
        Ok(
            (info.BasicLimitInformation.LimitFlags & JOB_OBJECT_LIMIT_PROCESS_MEMORY != 0)
                .then_some(info.ProcessMemoryLimit as u64),
        )
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    Ok(None)
}

#[cfg(unix)]
pub(super) fn configure(command: &mut Command, limits: ResourceLimits) {
    unsafe {
        command.pre_exec(move || {
            #[cfg(any(target_os = "linux", target_os = "android"))]
            set(limits.memory_bytes, libc::RLIMIT_AS)?;
            set(limits.cpu_seconds, libc::RLIMIT_CPU)?;
            if let Some(seconds) = limits.elapsed_seconds {
                // A pending alarm survives exec. macOS accepts at most 100,000,000 s.
                libc::alarm(seconds.min(100_000_000) as libc::c_uint);
            }
            #[cfg(any(target_os = "linux", target_os = "android"))]
            set(limits.process_count, libc::RLIMIT_NPROC)?;
            Ok(())
        });
    }
}

#[cfg(unix)]
#[cfg(any(target_os = "linux", target_os = "android"))]
type RlimitResource = libc::__rlimit_resource_t;

#[cfg(unix)]
#[cfg(not(any(target_os = "linux", target_os = "android")))]
type RlimitResource = libc::c_int;

#[cfg(unix)]
fn set(value: Option<u64>, resource: RlimitResource) -> std::io::Result<()> {
    let Some(value) = value else {
        return Ok(());
    };
    let mut limit: libc::rlimit = unsafe { std::mem::zeroed() };
    if unsafe { libc::getrlimit(resource, &mut limit) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    limit.rlim_cur = (value as libc::rlim_t).min(limit.rlim_max);
    if unsafe { libc::setrlimit(resource, &limit) } == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(not(unix))]
pub(super) fn configure(_: &mut Command, _: ResourceLimits) {}
