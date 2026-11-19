//! Local interactive CLI selection. Shared session factories and workers never
//! install this port, and unsupported platforms keep the capability absent.
use runmat_core::RunMatSession;
use runmat_runtime::context::RuntimeExternalWebService;
use std::rc::Rc;

pub(crate) fn install_interactive_external_web(session: &mut RunMatSession, stdin_is_tty: bool) {
    if let Some(launcher) = selected_launcher(stdin_is_tty) {
        session.install_external_web_service(launcher);
    }
}

fn selected_launcher(stdin_is_tty: bool) -> Option<Rc<dyn RuntimeExternalWebService>> {
    if !stdin_is_tty {
        return None;
    }
    #[cfg(target_os = "macos")]
    {
        Some(Rc::new(macos::Launcher))
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

#[cfg(target_os = "macos")]
mod macos {
    use core_foundation::{
        array::{CFArray, CFArrayRef},
        base::TCFType,
        error::{kCFErrorDomainOSStatus, CFError, CFErrorRef},
        string::{kCFStringEncodingUTF8, CFString},
        url::{CFURLCreateWithBytes, CFURLRef, CFURL},
    };
    use runmat_runtime::{
        context::{
            ExternalWebLaunch, ExternalWebTarget, RuntimeExternalWebService, RuntimeServiceFuture,
        },
        RuntimeError,
    };
    use std::{ffi::c_void, ptr};

    pub(super) struct Launcher;

    impl RuntimeExternalWebService for Launcher {
        fn launch_external_web(
            &self,
            target: ExternalWebTarget,
        ) -> RuntimeServiceFuture<Result<ExternalWebLaunch, RuntimeError>> {
            // Runtime's cancellable first poll owns this effect. No process,
            // terminal browser, shell or detached task is created by this port.
            Box::pin(async move { Ok(launch(&target)) })
        }
    }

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

    fn launch(target: &ExternalWebTarget) -> ExternalWebLaunch {
        let bytes = target.as_str().as_bytes();
        let Ok(length) = isize::try_from(bytes.len()) else {
            return ExternalWebLaunch::LaunchFailed;
        };
        // SAFETY: bytes remain live for the call; CoreFoundation copies them.
        // Every non-null Create/Copy result below receives one owning wrapper.
        let raw_url = unsafe {
            CFURLCreateWithBytes(
                ptr::null(),
                bytes.as_ptr(),
                length,
                kCFStringEncodingUTF8,
                ptr::null(),
            )
        };
        if raw_url.is_null() {
            return ExternalWebLaunch::LaunchFailed;
        }
        let url = unsafe { CFURL::wrap_under_create_rule(raw_url) };
        let mut raw_error: CFErrorRef = ptr::null_mut();
        // Look up the exact URL scheme, including mailto. A missing handler is
        // never replaced by Safari or a default HTTP handler.
        let raw_app = unsafe {
            LSCopyDefaultApplicationURLForURL(url.as_concrete_TypeRef(), ROLES_ALL, &mut raw_error)
        };
        let error =
            (!raw_error.is_null()).then(|| unsafe { CFError::wrap_under_create_rule(raw_error) });
        if raw_app.is_null() {
            return lookup_failure(error.as_ref());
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
        // SAFETY: spec's retained app and array outlive this synchronous call.
        // The optional returned URL is not requested. Success means the OS
        // accepted an asynchronous launch, not that a page finished loading.
        launch_status(unsafe { LSOpenFromURLSpec(&spec, ptr::null_mut()) })
    }

    fn lookup_failure(error: Option<&CFError>) -> ExternalWebLaunch {
        let missing = error.is_some_and(|error| {
            // SAFETY: this is CoreFoundation's process-lifetime domain constant.
            let os_status_domain = unsafe { CFString::wrap_under_get_rule(kCFErrorDomainOSStatus) };
            error.domain() == os_status_domain && error.code() == APPLICATION_NOT_FOUND as isize
        });
        if missing {
            ExternalWebLaunch::NoBrowser
        } else {
            ExternalWebLaunch::LaunchFailed
        }
    }

    fn launch_status(code: i32) -> ExternalWebLaunch {
        if code == 0 {
            ExternalWebLaunch::Opened
        } else {
            // Lookup succeeded. Even if the chosen app disappears before its
            // launch, the failure is from issuing the launch to that app.
            ExternalWebLaunch::LaunchFailed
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
                ExternalWebLaunch::NoBrowser
            );
            assert_eq!(
                lookup_failure(Some(&error(&CFString::new("Other"), APPLICATION_NOT_FOUND))),
                ExternalWebLaunch::LaunchFailed
            );
            assert_eq!(
                lookup_failure(Some(&error(&os_status, -10822))),
                ExternalWebLaunch::LaunchFailed
            );
            assert_eq!(lookup_failure(None), ExternalWebLaunch::LaunchFailed);
            assert_eq!(launch_status(0), ExternalWebLaunch::Opened);
            for code in [APPLICATION_NOT_FOUND, -43, -10826, -10810, 1] {
                assert_eq!(launch_status(code), ExternalWebLaunch::LaunchFailed);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn external_web_selection_requires_interactive_stdin_and_supported_platform() {
        assert!(selected_launcher(false).is_none());
        assert_eq!(selected_launcher(true).is_some(), cfg!(target_os = "macos"));
    }
}
