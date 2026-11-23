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
    use runmat_execution::CancellationToken;
    use runmat_process_host::{
        launch_services::{self, Association},
        LaunchOutcome,
    };
    use runmat_runtime::{
        context::{
            ExternalWebFile, ExternalWebLaunch, ExternalWebTarget, RuntimeExternalWebService,
            RuntimeServiceFuture,
        },
        execution::ExecutionServiceError,
        RuntimeError,
    };
    use std::rc::Rc;

    pub(super) struct Launcher;

    impl RuntimeExternalWebService for Launcher {
        fn launch_external_web(
            &self,
            target: ExternalWebTarget,
            cancellation: CancellationToken,
        ) -> RuntimeServiceFuture<Result<ExternalWebLaunch, RuntimeError>> {
            Box::pin(async move {
                launch_services::open(target.url(), Association::ForItem, || {
                    check_cancellation(&cancellation)
                })
                .map(project)
            })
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
                launch_services::open(file.url(), Association::DefaultBrowserForFile, || {
                    check_cancellation(&cancellation)?;
                    file.check_current()?;
                    check_cancellation(&cancellation)
                })
                .map(project)
            })
        }
    }

    fn project(outcome: LaunchOutcome) -> ExternalWebLaunch {
        match outcome {
            LaunchOutcome::Submitted => ExternalWebLaunch::Opened,
            LaunchOutcome::NoHandler => ExternalWebLaunch::NoBrowser,
            LaunchOutcome::Rejected => ExternalWebLaunch::LaunchFailed,
        }
    }

    #[allow(clippy::result_large_err)]
    fn check_cancellation(cancellation: &CancellationToken) -> Result<(), RuntimeError> {
        if cancellation.is_cancelled() {
            Err(ExecutionServiceError::Cancelled.into_runtime_error())
        } else {
            Ok(())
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
