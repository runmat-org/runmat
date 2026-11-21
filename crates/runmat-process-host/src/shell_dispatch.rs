//! Open a canonical address using the interactive user's Windows association.

use crate::LaunchOutcome;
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
            ShellExecuteExW, SEE_MASK_FLAG_NO_UI, SE_ERR_NOASSOC, SHELLEXECUTEINFOW,
            SHELLEXECUTEINFOW_0,
        },
        WindowsAndMessaging::{SW_SHOWNORMAL, WSF_VISIBLE},
    },
};

/// Whether this process belongs to an interactive Window Station.
pub fn has_visible_window_station() -> bool {
    // Each interactive RDP session has its own visible station. Check the
    // calling process's station, not the physical console session ID.
    // SAFETY: this borrowed process handle must not be closed.
    let station = unsafe { GetProcessWindowStation() };
    if station.is_null() {
        return false;
    }
    let mut flags = USEROBJECTFLAGS {
        fInherit: 0,
        fReserved: 0,
        dwFlags: 0,
    };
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

/// Submit an admitted typed URL without a command shell or an Open With prompt.
pub fn open<E>(
    target: &url::Url,
    mut authorize: impl FnMut() -> Result<(), E>,
) -> Result<LaunchOutcome, E> {
    authorize()?;
    match target.scheme() {
        "http" | "https" if target.has_host() => {}
        "mailto" if target.cannot_be_a_base() => {}
        _ => return Ok(LaunchOutcome::Rejected),
    }
    let Some(_apartment) = ShellApartment::enter() else {
        return Ok(LaunchOutcome::Rejected);
    };
    let url = wide_url(target);
    const OPEN: &[u16] = &[b'o' as u16, b'p' as u16, b'e' as u16, b'n' as u16, 0];
    let mut execute = SHELLEXECUTEINFOW {
        cbSize: size_of::<SHELLEXECUTEINFOW>() as u32,
        fMask: SEE_MASK_FLAG_NO_UI,
        lpVerb: OPEN.as_ptr(),
        lpFile: url.as_ptr(),
        nShow: SW_SHOWNORMAL,
        hwnd: ptr::null_mut(),
        lpParameters: ptr::null(),
        lpDirectory: ptr::null(),
        hInstApp: ptr::null_mut(),
        lpIDList: ptr::null_mut(),
        lpClass: ptr::null(),
        hkeyClass: ptr::null_mut(),
        dwHotKey: 0,
        Anonymous: SHELLEXECUTEINFOW_0 {
            hIcon: ptr::null_mut(),
        },
        hProcess: ptr::null_mut(),
    };
    // A URL is passed as the Shell item, with no command line parameters.
    // Request open, not the Open With picker; suppress Shell error dialogs.
    // No separate association lookup can become stale before submission.
    issue_launch(
        || {
            let visible = has_visible_window_station();
            authorize()?;
            Ok(visible)
        },
        || {
            // SAFETY: reset the calling thread's status after all guard work so
            // that the legacy-error fallback reflects just this Shell request.
            unsafe { SetLastError(ERROR_SUCCESS) };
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
        },
    )
}

fn wide_url(target: &url::Url) -> Vec<u16> {
    // A canonical url::Url contains no interior NUL.
    target
        .as_str()
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect()
}

fn issue_launch<E>(
    authorize: impl FnOnce() -> Result<bool, E>,
    open: impl FnOnce() -> (bool, u32, isize),
) -> Result<LaunchOutcome, E> {
    // COM setup can overlap cancellation. Recheck after setup and immediately
    // before calling Shell. An invisible station is not an association error.
    if !authorize()? {
        return Ok(LaunchOutcome::Rejected);
    }
    let (accepted, error, legacy_status) = open();
    Ok(classify_launch(accepted, error, legacy_status))
}

fn classify_launch(accepted: bool, error: u32, legacy_status: isize) -> LaunchOutcome {
    if accepted {
        LaunchOutcome::Submitted
    } else if error == ERROR_NO_ASSOCIATION
        || (error == ERROR_SUCCESS && legacy_status == SE_ERR_NOASSOC as isize)
    {
        LaunchOutcome::NoHandler
    } else {
        LaunchOutcome::Rejected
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
            LaunchOutcome::Submitted
        );
        assert_eq!(
            classify_launch(false, ERROR_NO_ASSOCIATION, 0),
            LaunchOutcome::NoHandler
        );
        assert_eq!(
            classify_launch(false, ERROR_SUCCESS, SE_ERR_NOASSOC as isize),
            LaunchOutcome::NoHandler
        );
        for code in [
            ERROR_ACCESS_DENIED,
            ERROR_CANCELLED,
            ERROR_FILE_NOT_FOUND,
            ERROR_PATH_NOT_FOUND,
        ] {
            assert_eq!(
                classify_launch(false, code, SE_ERR_NOASSOC as isize),
                LaunchOutcome::Rejected
            );
        }
        for legacy in [0, SE_ERR_ASSOCINCOMPLETE, SE_ERR_DDEFAIL] {
            assert_eq!(
                classify_launch(false, ERROR_SUCCESS, legacy as isize),
                LaunchOutcome::Rejected
            );
        }
    }

    #[test]
    fn windows_browser_submission_keeps_the_canonical_url_and_original_authority() {
        for address in [
            "https://example.test/über?x=1&y=2#sample",
            "mailto:engineer@example.test?subject=Tea%20%26%20tests",
        ] {
            let target = url::Url::parse(address).unwrap();
            let encoded = wide_url(&target);
            let (nul, url) = encoded.split_last().unwrap();
            assert_eq!(*nul, 0);
            assert!(!url.contains(&0));
            assert_eq!(String::from_utf16(url).unwrap(), target.as_str());
        }
        let file = url::Url::parse("file:///C:/never-open.html").unwrap();
        assert_eq!(open(&file, || Ok::<_, ()>(())), Ok(LaunchOutcome::Rejected));
        assert_eq!(
            issue_launch(|| Ok::<_, ()>(true), || (true, ERROR_SUCCESS, 33)),
            Ok(LaunchOutcome::Submitted)
        );
        assert_eq!(
            issue_launch(
                || Err("original invocation revoked"),
                || panic!("revoked launch reached the Shell"),
            ),
            Err("original invocation revoked")
        );
        assert_eq!(
            issue_launch(
                || Ok::<_, ()>(false),
                || panic!("invisible station reached Shell")
            ),
            Ok(LaunchOutcome::Rejected)
        );
    }

    #[test]
    fn window_station_query_fails_closed() {
        assert!(station_is_visible(true, WSF_VISIBLE as u32));
        assert!(!station_is_visible(false, WSF_VISIBLE as u32));
        assert!(!station_is_visible(true, 0));
    }
}
