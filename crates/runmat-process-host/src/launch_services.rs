//! Native URL handoff to a selected macOS LaunchServices association.
//! The caller owns consent, session identity, cancellation, and any file grant.

use core_foundation::{
    array::{CFArray, CFArrayRef},
    base::TCFType,
    error::{kCFErrorDomainOSStatus, CFError, CFErrorRef},
    string::{kCFStringEncodingUTF8, CFString},
    url::{CFURLCreateWithBytes, CFURLRef, CFURL},
};
use std::{ffi::c_void, ptr};

#[derive(Clone, Copy)]
pub enum Association {
    ForItem,
    DefaultBrowserForFile,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LaunchOutcome {
    Submitted,
    NoHandler,
    Rejected,
}

// Launch Services just consults the registered HTTPS handler for this
// lookup. It never opens this URL or accesses the network.
const DEFAULT_BROWSER_LOOKUP_URL: &str = "https://example.invalid/";
const APPLICATION_NOT_FOUND: i32 = -10814;
const ROLES_ALL: u32 = u32::MAX;
// kLSLaunchDefaults (LSOpen.h) already specifies an asynchronous open.
const LAUNCH_DEFAULTS: u32 = 0x00000001;

#[repr(C)]
struct LaunchUrlSpec {
    app_url: CFURLRef,
    item_urls: CFArrayRef,
    pass_thru_params: *const c_void,
    launch_flags: u32,
    async_ref_con: *mut c_void,
}

#[link(name = "CoreServices", kind = "framework")]
extern "C" {
    fn LSCopyDefaultApplicationURLForURL(
        url: CFURLRef,
        roles: u32,
        error: *mut CFErrorRef,
    ) -> CFURLRef;
    fn LSOpenFromURLSpec(spec: *const LaunchUrlSpec, launched: *mut CFURLRef) -> i32;
}

/// Ask LaunchServices to submit one typed URL to its exact association.
/// The caller's guard runs before lookup and again immediately before submit.
/// A file must already have the caller's exact native grant.
pub fn open<E>(
    item: &url::Url,
    association: Association,
    mut authorize: impl FnMut() -> Result<(), E>,
) -> Result<LaunchOutcome, E> {
    authorize()?;
    let browser_lookup = match (association, item.scheme()) {
        (Association::ForItem, "http" | "https") if item.has_host() => None,
        (Association::ForItem, "mailto") if item.cannot_be_a_base() => None,
        (Association::DefaultBrowserForFile, "file") => Some(DEFAULT_BROWSER_LOOKUP_URL),
        _ => return Ok(LaunchOutcome::Rejected),
    };
    let Some(url) = url_ref(item.as_str()) else {
        return Ok(LaunchOutcome::Rejected);
    };
    let lookup = match browser_lookup {
        None => None,
        Some(address) => match url_ref(address) {
            Some(browser_url) => Some(browser_url),
            None => return Ok(LaunchOutcome::Rejected),
        },
    };
    let mut raw_error: CFErrorRef = ptr::null_mut();
    // SAFETY: the lookup URL lives through the call. Requested external
    // schemes (including mailto) use their own registered handler.
    let raw_app = unsafe {
        LSCopyDefaultApplicationURLForURL(
            lookup.as_ref().unwrap_or(&url).as_concrete_TypeRef(),
            ROLES_ALL,
            &mut raw_error,
        )
    };
    let error =
        (!raw_error.is_null()).then(|| unsafe { CFError::wrap_under_create_rule(raw_error) });
    if raw_app.is_null() {
        return Ok(lookup_failure(error.as_ref()));
    }
    let app = unsafe { CFURL::wrap_under_create_rule(raw_app) };
    let urls = CFArray::<CFURL>::from_CFTypes(&[url]);
    let spec = LaunchUrlSpec {
        app_url: app.as_concrete_TypeRef(),
        item_urls: urls.as_concrete_TypeRef(),
        pass_thru_params: ptr::null(),
        launch_flags: LAUNCH_DEFAULTS,
        async_ref_con: ptr::null_mut(),
    };
    issue_launch(authorize, || {
        // SAFETY: spec's retained app and array outlive this call. The
        // optional returned URL is not requested. Success means the OS
        // accepted the open, not that a page finished loading.
        unsafe { LSOpenFromURLSpec(&spec, ptr::null_mut()) }
    })
}

fn url_ref(address: &str) -> Option<CFURL> {
    let bytes = address.as_bytes();
    let length = isize::try_from(bytes.len()).ok()?;
    // SAFETY: CoreFoundation copies the live bytes. A non-null result is
    // one owned Create reference.
    let raw_url = unsafe {
        CFURLCreateWithBytes(
            ptr::null(),
            bytes.as_ptr(),
            length,
            kCFStringEncodingUTF8,
            ptr::null(),
        )
    };
    (!raw_url.is_null()).then(|| unsafe { CFURL::wrap_under_create_rule(raw_url) })
}

fn issue_launch<E>(
    mut authorize: impl FnMut() -> Result<(), E>,
    open: impl FnOnce() -> i32,
) -> Result<LaunchOutcome, E> {
    // Lookup can overlap cancellation or revocation. Revalidate at submission.
    authorize()?;
    Ok(launch_status(open()))
}

fn lookup_failure(error: Option<&CFError>) -> LaunchOutcome {
    let missing = error.is_some_and(|error| {
        // SAFETY: this is CoreFoundation's process-lifetime domain constant.
        let os_status_domain = unsafe { CFString::wrap_under_get_rule(kCFErrorDomainOSStatus) };
        error.domain() == os_status_domain && error.code() == APPLICATION_NOT_FOUND as isize
    });
    if missing {
        LaunchOutcome::NoHandler
    } else {
        LaunchOutcome::Rejected
    }
}

fn launch_status(code: i32) -> LaunchOutcome {
    if code == 0 {
        LaunchOutcome::Submitted
    } else {
        // Lookup succeeded. Even if the chosen app disappears before its
        // launch, the failure is from issuing the launch to that app.
        LaunchOutcome::Rejected
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core_foundation::error::CFErrorCreate;

    fn error(domain: &CFString, code: i32) -> CFError {
        // SAFETY: supply a valid domain and own the returned CFError.
        unsafe {
            let error = CFErrorCreate(
                ptr::null(),
                domain.as_concrete_TypeRef(),
                code as isize,
                ptr::null(),
            );
            assert!(!error.is_null());
            CFError::wrap_under_create_rule(error)
        }
    }

    #[test]
    fn launch_services_status_distinguishes_missing_and_failed_without_launching() {
        let os_status = unsafe { CFString::wrap_under_get_rule(kCFErrorDomainOSStatus) };
        assert_eq!(
            lookup_failure(Some(&error(&os_status, APPLICATION_NOT_FOUND))),
            LaunchOutcome::NoHandler
        );
        assert_eq!(
            lookup_failure(Some(&error(&CFString::new("Other"), APPLICATION_NOT_FOUND))),
            LaunchOutcome::Rejected
        );
        assert_eq!(
            lookup_failure(Some(&error(&os_status, -10822))),
            LaunchOutcome::Rejected
        );
        assert_eq!(lookup_failure(None), LaunchOutcome::Rejected);
        assert_eq!(launch_status(0), LaunchOutcome::Submitted);
        for code in [APPLICATION_NOT_FOUND, -43, -10826, -10810, 1] {
            assert_eq!(launch_status(code), LaunchOutcome::Rejected);
        }
        assert_eq!(
            issue_launch(|| Ok::<_, ()>(()), || 0),
            Ok(LaunchOutcome::Submitted)
        );
        // A revocation observed after the default-app lookup prevents submission.
        assert_eq!(
            issue_launch(
                || Err("authority revoked"),
                || panic!("revoked launch reached the OS"),
            ),
            Err("authority revoked")
        );
    }
}
