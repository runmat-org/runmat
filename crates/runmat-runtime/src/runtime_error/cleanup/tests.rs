use super::*;
#[cfg(target_arch = "wasm32")]
use std::rc::Rc as Owner;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Arc as Owner;

#[derive(Debug)]
struct OwnedFailure(Owner<()>);
impl fmt::Display for OwnedFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "retained source ({})",
            Owner::strong_count(&self.0)
        )
    }
}
impl Error for OwnedFailure {}

#[test]
fn simultaneous_failures_preserve_primary_contract_and_both_owners() {
    let first = Owner::new(());
    let second = Owner::new(());
    let first_weak = Owner::downgrade(&first);
    let second_weak = Owner::downgrade(&second);
    let primary = crate::build_runtime_error("primary")
        .with_identifier("RunMat:Primary")
        .with_source(OwnedFailure(first))
        .build();
    let cleanup = crate::build_runtime_error("cleanup")
        .with_source(OwnedFailure(second))
        .build();
    let error = complete_with_cleanup::<()>(Err(primary), Err(cleanup)).unwrap_err();
    assert_eq!(error.message(), "primary");
    assert_eq!(error.identifier(), Some("RunMat:Primary"));
    assert!(first_weak.upgrade().is_some());
    assert!(second_weak.upgrade().is_some());
    drop(error);
    assert!(first_weak.upgrade().is_none());
    assert!(second_weak.upgrade().is_none());
}

#[test]
fn failed_cleanup_drops_successful_owned_result_and_keeps_failure() {
    let value = Owner::new(());
    let value_weak = Owner::downgrade(&value);
    let failure = Owner::new(());
    let failure_weak = Owner::downgrade(&failure);
    let cleanup = crate::build_runtime_error("cleanup")
        .with_source(OwnedFailure(failure))
        .build();
    let error = complete_with_cleanup(Ok(value), Err(cleanup)).unwrap_err();
    assert!(value_weak.upgrade().is_none());
    assert!(failure_weak.upgrade().is_some());
    drop(error);
    assert!(failure_weak.upgrade().is_none());
}
