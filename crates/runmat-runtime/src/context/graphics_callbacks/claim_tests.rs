use super::*;

#[test]
fn replacement_and_begin_have_one_atomic_winner() {
    let claim = Arc::new(CallbackClaim::default());
    let active = claim.begin().expect("began");
    assert_eq!(claim.retire(), GraphicsCallbackDisposition::Indeterminate);
    assert!(claim.begin().is_none());
    drop(active);
    assert_eq!(claim.retire(), GraphicsCallbackDisposition::Indeterminate);

    let claim = Arc::new(CallbackClaim::default());
    assert_eq!(claim.retire(), GraphicsCallbackDisposition::NotPublished);
    assert!(claim.begin().is_none());

    let claim = Arc::new(CallbackClaim::default());
    let mut active = claim.begin().expect("began");
    active.terminal();
    drop(active);
    assert_eq!(claim.retire(), GraphicsCallbackDisposition::Published);

    let exhausted = Arc::new(CallbackClaim(AtomicUsize::new(ACTIVE_MASK)));
    assert!(
        exhausted.begin().is_none(),
        "capacity must not set a state bit"
    );
}

#[test]
fn host_ticket_retirement_before_invocation_does_not_publish_claim() {
    let claim = Arc::new(CallbackClaim::default());
    let mut active = claim.begin().expect("claim acquired");
    active.abort_before_invocation();
    drop(active);
    assert_eq!(claim.retire(), GraphicsCallbackDisposition::NotPublished);
}

#[test]
fn selected_close_and_ordinary_revoke_have_one_atomic_winner() {
    let claim = Arc::new(CallbackClaim::default());
    assert!(!claim.retire_for_selected_figure_close());
    let mut active = claim.begin().unwrap();
    assert!(claim.retire_for_selected_figure_close());
    assert!(!claim.is_live());
    assert!(claim.begin().is_none());
    // Dropping the control still revokes the ingress. Until the callback
    // returns that does not imply its remaining work succeeded.
    assert_eq!(claim.retire(), GraphicsCallbackDisposition::Indeterminate);
    assert!(claim.selected_figure_closed());
    active.terminal();
    drop(active);
    assert_eq!(claim.retire(), GraphicsCallbackDisposition::Published);

    let replaced = Arc::new(CallbackClaim::default());
    let _active = replaced.begin().unwrap();
    assert_eq!(
        replaced.retire(),
        GraphicsCallbackDisposition::Indeterminate
    );
    assert!(!replaced.retire_for_selected_figure_close());
    assert!(!replaced.selected_figure_closed());
}

#[test]
fn source_deletion_keeps_only_the_running_invocation_authorized() {
    // Deleted while its callback runs: that run keeps its authority.
    let claim = Arc::new(CallbackClaim::default());
    let mut active = claim.begin().unwrap();
    assert_eq!(claim.interruptible_at_source_deletion(), None);
    claim.retire_for_source_deletion(true);
    assert!(!claim.is_live());
    assert!(claim.source_deleted_during_invocation());
    assert_eq!(claim.interruptible_at_source_deletion(), Some(true));
    assert!(claim.authorizes_running_invocation());
    assert!(claim.begin().is_none());
    active.terminal();
    drop(active);
    assert_eq!(claim.retire(), GraphicsCallbackDisposition::Published);

    // The running invocation keeps Interruptible 'off' from deletion,
    // and a later retirement does not change it.
    let off = Arc::new(CallbackClaim::default());
    let _active = off.begin().unwrap();
    off.retire_for_source_deletion(false);
    assert!(off.authorizes_running_invocation());
    off.retire_for_source_deletion(true);
    assert_eq!(off.interruptible_at_source_deletion(), Some(false));

    // Deleted with no running callback: plain retirement.
    let idle = Arc::new(CallbackClaim::default());
    idle.retire_for_source_deletion(true);
    assert_eq!(idle.interruptible_at_source_deletion(), None);
    assert!(!idle.authorizes_running_invocation());
    assert!(idle.begin().is_none());

    // A replacement before the deletion keeps its meaning.
    let replaced = Arc::new(CallbackClaim::default());
    let _active = replaced.begin().unwrap();
    assert_eq!(
        replaced.retire(),
        GraphicsCallbackDisposition::Indeterminate
    );
    replaced.retire_for_source_deletion(true);
    assert!(!replaced.authorizes_running_invocation());

    // A close of the callback's own Figure keeps its own flag.
    let closed = Arc::new(CallbackClaim::default());
    let _active = closed.begin().unwrap();
    assert!(closed.retire_for_selected_figure_close());
    closed.retire_for_source_deletion(true);
    assert!(closed.selected_figure_closed());
    assert!(!closed.source_deleted_during_invocation());
}
