//! Open a canonical address using the interactive user's Windows association.

use runmat_execution::CancellationToken;
use runmat_runtime::{
    context::{
        ExternalWebLaunch, ExternalWebTarget, RuntimeExternalWebService, RuntimeServiceFuture,
    },
    execution::ExecutionServiceError,
    RuntimeError,
};
use std::{mem::size_of, ptr};
use windows_sys::Win32::{
    Foundation::{GetLastError, SetLastError, ERROR_NO_ASSOCIATION, ERROR_SUCCESS},
    System::{
        Com::{CoInitializeEx, CoUninitialize, COINIT_APARTMENTTHREADED, COINIT_DISABLE_OLE1DDE},
        StationsAndDesktops::{
            GetProcessWindowStation, GetUserObjectInformationW, UOI_FLAGS, USEROBJECTFLAGS,
        },
    },
    UI::{
        Shell::{
            ShellExecuteExW, SEE_MASK_FLAG_NO_UI, SEE_MASK_NOASYNC, SE_ERR_NOASSOC,
            SHELLEXECUTEINFOW,
        },
        WindowsAndMessaging::{SW_SHOWNORMAL, WSF_VISIBLE},
    },
};

pub(super) struct Launcher;

impl RuntimeExternalWebService for Launcher {
    fn launch_external_web(
        &self,
        target: ExternalWebTarget,
        cancellation: CancellationToken,
    ) -> RuntimeServiceFuture<Result<ExternalWebLaunch, RuntimeError>> {
        Box::pin(async move { launch(&target, &cancellation) })
    }
}

pub(super) fn has_visible_window_station() -> bool {
    // Each interactive RDP session has its own visible station. Check the
    // calling process's station, not the physical console session ID.
    // SAFETY: this borrowed process handle must not be closed.
    let station = unsafe { GetProcessWindowStation() };
    if station.is_null() {
        return false;
    }
    let mut flags = USEROBJECTFLAGS::default();
    // SAFETY: UOI_FLAGS writes a USEROBJECTFLAGS of the given size.
    let queried = unsafe {
        GetUserObjectInformationW(
            station,
            UOI_FLAGS,
            ptr::from_mut(&mut flags).cast(),
            size_of::<USEROBJECTFLAGS>() as u32,
            ptr::null_mut(),
        )
    } != 0;
    station_is_visible(queried, flags.dwFlags)
}

fn station_is_visible(queried: bool, flags: u32) -> bool {
    queried && flags & WSF_VISIBLE as u32 != 0
}

struct ShellApartment;

impl ShellApartment {
    fn enter() -> Option<Self> {
        // SAFETY: this synchronous scope initializes COM on the current
        // thread and balances each successful initialization, including S_FALSE.
        let status = unsafe {
            CoInitializeEx(
                ptr::null(),
                (COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE) as u32,
            )
        };
        if status < 0 {
            None
        } else {
            Some(Self)
        }
    }
}

impl Drop for ShellApartment {
    fn drop(&mut self) {
        // SAFETY: the guard never leaves the synchronous initializing thread.
        unsafe { CoUninitialize() };
    }
}

fn launch(
    target: &ExternalWebTarget,
    cancellation: &CancellationToken,
) -> Result<ExternalWebLaunch, RuntimeError> {
    check_cancellation(cancellation)?;
    let Some(_apartment) = ShellApartment::enter() else {
        return Ok(ExternalWebLaunch::LaunchFailed);
    };
    let url = wide_url(target);
    const OPEN: &[u16] = &[b'o' as u16, b'p' as u16, b'e' as u16, b'n' as u16, 0];
    let mut execute = SHELLEXECUTEINFOW {
        cbSize: size_of::<SHELLEXECUTEINFOW>() as u32,
        fMask: SEE_MASK_FLAG_NO_UI | SEE_MASK_NOASYNC,
        lpVerb: OPEN.as_ptr(),
        lpFile: url.as_ptr(),
        nShow: SW_SHOWNORMAL,
        ..Default::default()
    };
    // A URL is passed as the Shell item, with no command line parameters.
    // The explicit open verb and NO_UI avoid requesting the app picker.
    // No separate association lookup can become stale before submission.
    // SAFETY: clear the current thread's error for the legacy-error fallback.
    unsafe { SetLastError(ERROR_SUCCESS) };
    issue_launch(cancellation, || {
        // SAFETY: the struct and its two UTF-16 strings live across the call.
        // No process handle was requested. hInstApp is only a legacy status.
        let accepted = unsafe { ShellExecuteExW(&mut execute) } != 0;
        let error = if accepted {
            ERROR_SUCCESS
        } else {
            // SAFETY: read the calling thread's error immediately after failure.
            unsafe { GetLastError() }
        };
        (accepted, error, execute.hInstApp as isize)
    })
}

fn wide_url(target: &ExternalWebTarget) -> Vec<u16> {
    // ExternalWebTarget rejects control characters and unsupported schemes;
    // its canonical URL therefore contains no interior NUL.
    target
        .as_str()
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect()
}

fn check_cancellation(cancellation: &CancellationToken) -> Result<(), RuntimeError> {
    if cancellation.is_cancelled() {
        return Err(ExecutionServiceError::Cancelled.into_runtime_error());
    }
    Ok(())
}

fn issue_launch(
    cancellation: &CancellationToken,
    open: impl FnOnce() -> (bool, u32, isize),
) -> Result<ExternalWebLaunch, RuntimeError> {
    // COM setup may overlap cancellation. Check the original token at the
    // Shell call itself, after all setup and immediately before submission.
    check_cancellation(cancellation)?;
    let (accepted, error, legacy_status) = open();
    Ok(classify_launch(accepted, error, legacy_status))
}

fn classify_launch(accepted: bool, error: u32, legacy_status: isize) -> ExternalWebLaunch {
    if accepted {
        ExternalWebLaunch::Opened
    } else if error == ERROR_NO_ASSOCIATION
        || (error == ERROR_SUCCESS && legacy_status == SE_ERR_NOASSOC as isize)
    {
        ExternalWebLaunch::NoBrowser
    } else {
        ExternalWebLaunch::LaunchFailed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::{
        Foundation::{
            ERROR_ACCESS_DENIED, ERROR_CANCELLED, ERROR_FILE_NOT_FOUND, ERROR_PATH_NOT_FOUND,
        },
        UI::Shell::{SE_ERR_ASSOCINCOMPLETE, SE_ERR_DDEFAIL},
    };

    #[test]
    fn shell_status_reports_the_exact_association_or_launch_result() {
        assert_eq!(
            classify_launch(true, ERROR_NO_ASSOCIATION, 0),
            ExternalWebLaunch::Opened
        );
        assert_eq!(
            classify_launch(false, ERROR_NO_ASSOCIATION, 0),
            ExternalWebLaunch::NoBrowser
        );
        assert_eq!(
            classify_launch(false, ERROR_SUCCESS, SE_ERR_NOASSOC as isize),
            ExternalWebLaunch::NoBrowser
        );
        for code in [
            ERROR_ACCESS_DENIED,
            ERROR_CANCELLED,
            ERROR_FILE_NOT_FOUND,
            ERROR_PATH_NOT_FOUND,
        ] {
            assert_eq!(
                classify_launch(false, code, SE_ERR_NOASSOC as isize),
                ExternalWebLaunch::LaunchFailed
            );
        }
        for legacy in [0, SE_ERR_ASSOCINCOMPLETE, SE_ERR_DDEFAIL] {
            assert_eq!(
                classify_launch(false, ERROR_SUCCESS, legacy as isize),
                ExternalWebLaunch::LaunchFailed
            );
        }
    }

    #[test]
    fn windows_browser_submission_keeps_the_canonical_url_and_original_cancellation() {
        let source = runmat_execution::cancellation::CancellationSource::new();
        let original = source.token();
        for address in [
            "https://example.test/über?x=1&y=2#sample",
            "mailto:engineer@example.test?subject=Tea%20%26%20tests",
        ] {
            let target = ExternalWebTarget::parse(address).unwrap();
            let encoded = wide_url(&target);
            let (nul, url) = encoded.split_last().unwrap();
            assert_eq!(*nul, 0);
            assert!(!url.contains(&0));
            assert_eq!(String::from_utf16(url).unwrap(), target.as_str());
        }
        assert_eq!(
            issue_launch(&original, || (true, ERROR_SUCCESS, 33)).unwrap(),
            ExternalWebLaunch::Opened
        );
        source.cancel(runmat_execution::CancellationReason::User);
        let error =
            issue_launch(&original, || panic!("cancelled launch reached the Shell")).unwrap_err();
        assert!(runmat_runtime::runtime_error::error_has_control_cancellation_origin(&error));
    }

    #[test]
    fn window_station_query_fails_closed() {
        assert!(station_is_visible(true, WSF_VISIBLE as u32));
        assert!(!station_is_visible(false, WSF_VISIBLE as u32));
        assert!(!station_is_visible(true, 0));
    }
}
