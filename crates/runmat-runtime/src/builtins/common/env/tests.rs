use super::*;
use crate::{context::RuntimeContext, execution::RuntimeExecutionService};
use std::rc::Rc;

#[test]
fn remote_location_credentials_follow_the_session_environment() {
    use runmat_filesystem::remote_location::credentials::setting;
    let context = RuntimeContext::with_frozen_environment(
        Rc::new(RuntimeExecutionService::new()),
        std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        vec![("MW_WASB_SAS_TOKEN".into(), "sv=session".into())],
    )
    .unwrap();
    let _scope = crate::context::RuntimeContextGuard::enter(context);
    assert_eq!(setting("MW_WASB_SAS_TOKEN").as_deref(), Some("sv=session"));
    // setenv in a program reaches the next remote file call.
    try_set_var("AWS_ACCESS_KEY_ID", "set-in-program").unwrap();
    assert_eq!(
        setting("AWS_ACCESS_KEY_ID").as_deref(),
        Some("set-in-program")
    );
    // A variable the session lacks is unset, whatever the process holds.
    try_remove_var("AWS_ACCESS_KEY_ID").unwrap();
    assert_eq!(setting("AWS_ACCESS_KEY_ID"), None);
    assert_eq!(setting("PATH"), None);
}

#[test]
fn deterministic_temp_directory_uses_only_the_selected_snapshot() {
    let explicit = RuntimeContext::with_frozen_environment(
        Rc::new(RuntimeExecutionService::new()),
        std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        vec![("TMPDIR".into(), "/declared-temp".into())],
    )
    .unwrap();
    assert_eq!(
        selected_temp_dir(&explicit, Path::new("/fallback")),
        PathBuf::from("/declared-temp")
    );
    let empty = RuntimeContext::with_frozen_environment(
        Rc::new(RuntimeExecutionService::new()),
        std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        Vec::new(),
    )
    .unwrap();
    assert_eq!(
        selected_temp_dir(&empty, Path::new("/fallback")),
        PathBuf::from("/fallback")
    );
    let skips_empty = RuntimeContext::with_frozen_environment(
        Rc::new(RuntimeExecutionService::new()),
        std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        vec![
            ("TEMP".into(), "/second".into()),
            ("TMPDIR".into(), String::new()),
        ],
    )
    .unwrap();
    assert_eq!(
        selected_temp_dir(&skips_empty, Path::new("/fallback")),
        PathBuf::from("/second")
    );
}
