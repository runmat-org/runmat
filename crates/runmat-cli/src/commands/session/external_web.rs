//! Local interactive CLI selection. Shared session factories and workers never
//! install this port, and unsupported platforms keep the capability absent.
use crate::app::host_environment::InteractiveHostEnvironment;
use runmat_core::RunMatSession;
use runmat_runtime::context::RuntimeExternalWebService;
use std::rc::Rc;

#[cfg(target_os = "linux")]
mod linux;
#[cfg(windows)]
mod windows;

pub(crate) fn install_interactive_external_web(session: &mut RunMatSession, stdin_is_tty: bool) {
    let environment = InteractiveHostEnvironment::current();
    if let Some(launcher) = selected_launcher(stdin_is_tty, &environment, desktop_launcher) {
        session.install_external_web_service(launcher);
    }
}

fn selected_launcher(
    stdin_is_tty: bool,
    environment: &InteractiveHostEnvironment,
    desktop_launcher: impl FnOnce() -> Option<Rc<dyn RuntimeExternalWebService>>,
) -> Option<Rc<dyn RuntimeExternalWebService>> {
    // `--plot-headless` and the plotting configuration choose a plot backend
    // only. Process restrictions and remote-session hints govern this port.
    if !stdin_is_tty || !environment.allows_external_web() {
        return None;
    }
    desktop_launcher()
}

fn desktop_launcher() -> Option<Rc<dyn RuntimeExternalWebService>> {
    #[cfg(target_os = "macos")]
    {
        Some(Rc::new(macos::Launcher))
    }
    #[cfg(windows)]
    {
        windows::has_visible_window_station()
            .then(|| Rc::new(windows::Launcher) as Rc<dyn RuntimeExternalWebService>)
    }
    #[cfg(target_os = "linux")]
    {
        linux::Launcher::for_local_desktop()
            .map(|launcher| Rc::new(launcher) as Rc<dyn RuntimeExternalWebService>)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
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
    use runmat_execution::CancellationToken;
    use runmat_runtime::{
        context::{
            ExternalWebFile, ExternalWebLaunch, ExternalWebTarget, RuntimeExternalWebService,
            RuntimeServiceFuture,
        },
        execution::ExecutionServiceError,
        RuntimeError,
    };
    use std::{ffi::c_void, ptr, rc::Rc};

    pub(super) struct Launcher;

    impl RuntimeExternalWebService for Launcher {
        fn launch_external_web(
            &self,
            target: ExternalWebTarget,
            cancellation: CancellationToken,
        ) -> RuntimeServiceFuture<Result<ExternalWebLaunch, RuntimeError>> {
            // The invocation owns this effect. No shell, foreground browser
            // process or detached runtime task is created here.
            Box::pin(async move { launch(target.as_str(), None, &cancellation, || Ok(())) })
        }

        fn supports_external_web_file(&self) -> bool {
            true
        }

        fn launch_external_web_file(
            &self,
            file: Rc<ExternalWebFile>,
            cancellation: CancellationToken,
        ) -> RuntimeServiceFuture<Result<ExternalWebLaunch, RuntimeError>> {
            Box::pin(async move {
                file.check_current()?;
                // Look up the HTTPS handler, then give that exact application
                // the authorized local item. Never dispatch a file association.
                launch(
                    file.url().as_str(),
                    Some(DEFAULT_BROWSER_LOOKUP_URL),
                    &cancellation,
                    || file.check_current(),
                )
            })
        }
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

    fn launch(
        item: &str,
        browser_lookup: Option<&str>,
        cancellation: &CancellationToken,
        authorize: impl FnOnce() -> Result<(), RuntimeError>,
    ) -> Result<ExternalWebLaunch, RuntimeError> {
        check_cancellation(cancellation)?;
        let Some(url) = url_ref(item) else {
            return Ok(ExternalWebLaunch::LaunchFailed);
        };
        let lookup = match browser_lookup {
            None => None,
            Some(address) => match url_ref(address) {
                Some(browser_url) => Some(browser_url),
                None => return Ok(ExternalWebLaunch::LaunchFailed),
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
        issue_launch(cancellation, authorize, || {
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

    fn issue_launch(
        cancellation: &CancellationToken,
        authorize: impl FnOnce() -> Result<(), RuntimeError>,
        open: impl FnOnce() -> i32,
    ) -> Result<ExternalWebLaunch, RuntimeError> {
        // The synchronous lookup could overlap cancellation on another
        // thread. Use the invocation's original token at the OS effect itself.
        check_cancellation(cancellation)?;
        authorize()?;
        check_cancellation(cancellation)?;
        Ok(launch_status(open()))
    }

    fn check_cancellation(cancellation: &CancellationToken) -> Result<(), RuntimeError> {
        if cancellation.is_cancelled() {
            Err(ExecutionServiceError::Cancelled.into_runtime_error())
        } else {
            Ok(())
        }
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
            let source = runmat_execution::cancellation::CancellationSource::new();
            let original = source.token();
            assert_eq!(
                issue_launch(&original, || Ok(()), || 0).unwrap(),
                ExternalWebLaunch::Opened
            );
            // Model an invocation cancelled while the default-app lookup was
            // in progress. The boundary never calls the OS launch closure.
            source.cancel(runmat_execution::CancellationReason::User);
            let error = issue_launch(
                &original,
                || Ok(()),
                || panic!("cancelled launch reached the OS"),
            )
            .unwrap_err();
            assert!(runmat_runtime::runtime_error::error_has_control_cancellation_origin(&error));

            let current = runmat_execution::cancellation::CancellationSource::new().token();
            let error = issue_launch(
                &current,
                || {
                    Err(runmat_runtime::build_runtime_error("file grant revoked")
                        .with_identifier("RunMat:web:ExternalFileUnavailable")
                        .build())
                },
                || panic!("revoked file grant reached the OS"),
            )
            .unwrap_err();
            assert_eq!(
                error.identifier(),
                Some("RunMat:web:ExternalFileUnavailable")
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_execution::CancellationToken;
    use runmat_runtime::{
        context::{ExternalWebLaunch, ExternalWebTarget, RuntimeServiceFuture},
        RuntimeError,
    };

    struct DesktopLauncher;
    impl RuntimeExternalWebService for DesktopLauncher {
        fn launch_external_web(
            &self,
            _: ExternalWebTarget,
            _: CancellationToken,
        ) -> RuntimeServiceFuture<Result<ExternalWebLaunch, RuntimeError>> {
            panic!("selection must not launch a browser")
        }
    }

    fn selected_desktop() -> Option<Rc<dyn RuntimeExternalWebService>> {
        Some(Rc::new(DesktopLauncher))
    }

    #[test]
    fn external_web_selection_requires_interactive_stdin_and_supported_platform() {
        let ordinary = InteractiveHostEnvironment::from_presence(|_| false);
        let deny_probe = || -> Option<Rc<dyn RuntimeExternalWebService>> {
            panic!("a restricted invocation must not probe its desktop")
        };
        assert!(selected_launcher(false, &ordinary, deny_probe).is_none());
        assert!(selected_launcher(true, &ordinary, || None).is_none());
        assert!(selected_launcher(true, &ordinary, selected_desktop).is_some());
        for marker in [
            "HEADLESS",
            "NO_GUI",
            "CI",
            "GITHUB_ACTIONS",
            "SSH_CLIENT",
            "SSH_CONNECTION",
            "SSH_TTY",
        ] {
            let restricted = InteractiveHostEnvironment::from_presence(|name| name == marker);
            assert!(
                selected_launcher(true, &restricted, deny_probe).is_none(),
                "{marker}"
            );
        }
        let forwarded =
            InteractiveHostEnvironment::from_presence(|name| matches!(name, "SSH_TTY" | "DISPLAY"));
        assert!(selected_launcher(true, &forwarded, deny_probe).is_none());

        // An RDP desktop has its own interactive window station. Session
        // metadata alone grants nothing and must not exclude its terminal.
        let rdp = InteractiveHostEnvironment::from_presence(|name| {
            matches!(name, "SESSIONNAME" | "CLIENTNAME")
        });
        assert!(selected_launcher(true, &rdp, || None).is_none());
        assert!(selected_launcher(true, &rdp, selected_desktop).is_some());
    }
}
