//! A native embedding host (Desktop) selects the browser's app host with
//! `surface-host`. These tests need no GPU: the opener records each fresh
//! app Figure request and declines it, the way a host does when its Figure
//! pane cannot mount a surface.

use super::RunMatSession;
use runmat_runtime::context::{
    RuntimeServiceFuture, WebAppSurfaceMode, WebAppSurfaceOpener, WebMountedAppSurface,
};
use std::cell::Cell;
use std::rc::Rc;

fn declining_opener(requests: Rc<Cell<u32>>) -> WebAppSurfaceOpener {
    Rc::new(
        move || -> RuntimeServiceFuture<Result<WebMountedAppSurface, runmat_runtime::RuntimeError>> {
            requests.set(requests.get() + 1);
            Box::pin(async {
                Err(runmat_runtime::build_runtime_error("the test host declines the mount")
                    .with_identifier("RunMat:graphics:AppSurfaceMount")
                    .build())
            })
        },
    )
}

/// The script's failure, whether the run reports it as a language error in
/// the result or fails the request itself.
fn error_identifier(session: &mut RunMatSession, source: &str) -> Option<String> {
    match crate::execute_text_request_for_testing(session, source) {
        Ok(result) => result.error.as_ref().map(|error| format!("{error:?}")),
        Err(error) => Some(format!("{error:?}")),
    }
}

#[test]
fn uifigure_apps_need_an_installed_app_host() {
    let mut session = RunMatSession::with_options(false, false).expect("session");
    let failure = error_identifier(
        &mut session,
        "fig = uifigure('Name', 'App'); g = uigridlayout(fig, [1 1]);",
    )
    .expect("a session without an app host cannot build an app");
    assert!(failure.contains("AppHostUnavailable"), "{failure}");
}

#[test]
fn an_installed_native_app_host_is_asked_to_mount_the_first_uifigure() {
    let mut session = RunMatSession::with_options(false, false).expect("session");
    let requests = Rc::new(Cell::new(0));
    session
        .install_lazy_web_app_surface_opener(
            declining_opener(requests.clone()),
            WebAppSurfaceMode::Multiple,
            false,
            &runmat_config::runtime::GuiConfig::default(),
        )
        .expect("a native session installs the app host");
    let failure = error_identifier(
        &mut session,
        "fig = uifigure('Name', 'App'); g = uigridlayout(fig, [1 1]); \
         b = uibutton(g, 'ButtonPushedFcn', @(s, e) disp('pressed'));",
    )
    .expect("the declined mount stops the script");
    assert!(!failure.contains("AppHostUnavailable"), "{failure}");
    assert!(failure.contains("AppSurfaceMount"), "{failure}");
    assert_eq!(
        requests.get(),
        1,
        "the host is asked once for the new app Figure"
    );
}

/// A command that left an indeterminate callback invocation (a crashed or
/// abandoned callback drive) poisons only that command. The next command
/// starts on a session that admits callback registrations again, so its
/// `uicontrol` and callback assignments do not fail with
/// `RunMat:graphics:CallbackIndeterminate`.
#[test]
fn a_new_command_starts_on_a_clean_callback_session() {
    let mut session = RunMatSession::with_options(false, false).expect("session");
    session
        .install_lazy_web_app_surface_opener(
            declining_opener(Rc::new(Cell::new(0))),
            WebAppSurfaceMode::Multiple,
            false,
            &runmat_config::runtime::GuiConfig::default(),
        )
        .expect("a native session installs the app host");
    let queue = session
        .graphics_callback_queue()
        .expect("the app host installs a callback queue")
        .clone();
    queue
        .abandon_started_callback_for_testing(session.runtime_context().clone())
        .expect("an abandoned callback");
    let poisoned = queue
        .registration_admission_for_testing()
        .expect_err("the abandoned invocation fences registrations");
    assert_eq!(
        poisoned.identifier(),
        Some("RunMat:graphics:CallbackIndeterminate")
    );
    assert_eq!(error_identifier(&mut session, "x = 1;"), None);
    queue
        .registration_admission_for_testing()
        .expect("the next command admits callback registrations");
    assert!(!queue.is_closed());
}
