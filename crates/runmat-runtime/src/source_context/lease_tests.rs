use super::*;
use crate::context::{RuntimeContext, RuntimeServicePorts};
use crate::execution::RuntimeExecutionService;
use std::future::Future;
use std::task::{Context, Poll, Wake};

struct NoopWake;

impl Wake for NoopWake {
    fn wake(self: Arc<Self>) {}
}

fn runtime() -> RuntimeContext {
    RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
}

#[test]
fn poll_catalog_snapshot_retains_exact_map_generation() {
    let id = SourceId(11);
    let mut map = HashMap::new();
    map.insert(
        id,
        SourceInfo {
            source_id: Some(id),
            name: Arc::from("snapshot.m"),
            fullpath_name: None,
            text: Arc::from("one"),
            lexical_file: None,
            portable_identity: None,
        },
    );
    let mut view = SourceCatalogProjection::new(Rc::new(map));
    let first = view.snapshot_catalog();
    assert!(Rc::ptr_eq(&first, &view.snapshot_catalog()));
    let token = view.push(HashMap::new()).expect("overlay token");
    assert!(view.current().is_empty());
    view.remove(token);
    assert_eq!(
        first.get(&id).expect("retained source").text.as_ref(),
        "one"
    );
    assert!(Rc::ptr_eq(&first, &view.snapshot_catalog()));
}

#[test]
fn imported_large_ids_cannot_poison_the_session_issuer() {
    let runtime = runtime();
    Rc::make_mut(&mut runtime.state().source.borrow_mut().catalog).insert(
        SourceId(usize::MAX - 1),
        SourceInfo {
            source_id: Some(SourceId(usize::MAX - 1)),
            name: Arc::from("imported"),
            fullpath_name: None,
            text: Arc::from("old"),
            lexical_file: None,
            portable_identity: None,
        },
    );
    let first = lease_source_context_in_context(&runtime, "first", None, "one").unwrap();
    let second = lease_source_context_in_context(&runtime, "second", None, "two").unwrap();
    assert_eq!(first.source_id(), SourceId(0));
    assert_eq!(second.source_id(), SourceId(1));
    assert_eq!(
        source_info_in_context(&runtime, SourceId(usize::MAX - 1))
            .unwrap()
            .text
            .as_ref(),
        "old"
    );
}

#[test]
fn exhausted_issuer_never_wraps_or_reuses_retired_identity() {
    let runtime = runtime();
    runtime.state().source.borrow_mut().next_issued_id = Some(usize::MAX);
    let last = lease_source_context_in_context(&runtime, "last", None, "last text")
        .expect("final representable identity");
    assert_eq!(last.source_id(), SourceId(usize::MAX));
    drop(last);
    assert!(matches!(
        lease_source_context_in_context(&runtime, "extra", None, "no"),
        Err(SourceIdExhausted)
    ));
}

#[test]
fn program_binding_maps_ordinals_to_issued_ids_and_retains_pending_text() {
    let runtime = runtime();
    let unrelated = lease_source_context_in_context(&runtime, "unrelated", None, "older").unwrap();
    let selected = runtime
        .clone()
        .with_program_sources([
            ProgramSourceRecord {
                ordinal: runmat_types::ProgramSourceId(0),
                name: Arc::from("main.m"),
                fullpath_name: None,
                text: Arc::from("primary"),
            },
            ProgramSourceRecord {
                ordinal: runmat_types::ProgramSourceId(1),
                name: Arc::from("helper.m"),
                fullpath_name: None,
                text: Arc::from("companion"),
            },
        ])
        .unwrap();
    let primary = selected
        .program_source_id(runmat_types::ProgramSourceId(0))
        .unwrap();
    let companion = selected
        .program_source_id(runmat_types::ProgramSourceId(1))
        .unwrap();
    assert_ne!(primary, unrelated.source_id());
    assert_ne!(companion, unrelated.source_id());
    drop(unrelated);
    assert_eq!(
        source_info_in_context(&runtime, companion)
            .unwrap()
            .text
            .as_ref(),
        "companion"
    );
    drop(selected);
    assert!(source_info_in_context(&runtime, primary).is_none());
    assert!(source_info_in_context(&runtime, companion).is_none());
}

#[test]
fn duplicate_program_ordinals_fail_before_issuing_any_source() {
    let runtime = runtime();
    let records = ["first", "second"].map(|text| ProgramSourceRecord {
        ordinal: runmat_types::ProgramSourceId(0),
        name: Arc::from("main.m"),
        fullpath_name: None,
        text: Arc::from(text),
    });
    assert!(matches!(
        runtime.clone().with_program_sources(records),
        Err(ProgramSourceBindingError::DuplicateOrdinal(_))
    ));
    let first = lease_source_context_in_context(&runtime, "later", None, "later").unwrap();
    assert_eq!(first.source_id(), SourceId(0));
}

#[test]
fn alternating_pending_invocations_keep_distinct_current_sources() {
    let session = runtime();
    let bind = |name: &'static str| {
        session
            .clone()
            .with_program_sources([ProgramSourceRecord {
                ordinal: runmat_types::ProgramSourceId(0),
                name: Arc::from(name),
                fullpath_name: None,
                text: Arc::from(name),
            }])
            .unwrap()
    };
    let first = bind("first");
    let second = bind("second");
    let pending = |runtime: RuntimeContext, expected: &'static str| {
        let source_id = runtime
            .program_source_id(runmat_types::ProgramSourceId(0))
            .unwrap();
        let scoped = runtime.clone();
        runtime.scope(async move {
            let _source = replace_current_source_id_in_context(&scoped, Some(source_id));
            std::future::poll_fn(|_| {
                assert_eq!(current_source().as_deref(), Some(expected));
                Poll::<()>::Pending
            })
            .await;
        })
    };
    let mut first_future = Box::pin(pending(first, "first"));
    let mut second_future = Box::pin(pending(second, "second"));
    let waker = std::task::Waker::from(Arc::new(NoopWake));
    let mut cx = Context::from_waker(&waker);
    assert!(first_future.as_mut().poll(&mut cx).is_pending());
    assert!(second_future.as_mut().poll(&mut cx).is_pending());
    assert!(first_future.as_mut().poll(&mut cx).is_pending());
    drop(first_future);
    assert!(second_future.as_mut().poll(&mut cx).is_pending());
    drop(second_future);
    assert!(current_source().is_none());
}

#[test]
fn sibling_futures_from_one_bound_program_keep_separate_source_views() {
    let selected = runtime()
        .with_program_sources([
            ProgramSourceRecord {
                ordinal: runmat_types::ProgramSourceId(0),
                name: Arc::from("primary.m"),
                fullpath_name: None,
                text: Arc::from("primary"),
            },
            ProgramSourceRecord {
                ordinal: runmat_types::ProgramSourceId(1),
                name: Arc::from("helper.m"),
                fullpath_name: None,
                text: Arc::from("helper"),
            },
        ])
        .unwrap();
    let pending = |ordinal: runmat_types::ProgramSourceId,
                   imported: SourceId,
                   expected_program: &'static str,
                   expected_import: &'static str| {
        let scoped = selected.clone();
        selected.scope(async move {
            let source_id = scoped.program_source_id(ordinal).unwrap();
            let _source = replace_current_source_id_in_context(&scoped, Some(source_id));
            let _catalog = replace_source_catalog(vec![(
                imported,
                expected_import.into(),
                expected_import.into(),
            )])
            .expect("sibling catalog admission");
            std::future::poll_fn(|_| {
                assert_eq!(current_source().as_deref(), Some(expected_program));
                assert_eq!(
                    source_info(imported).unwrap().text.as_ref(),
                    expected_import
                );
                assert_eq!(
                    source_info_in_context(&scoped, imported)
                        .unwrap()
                        .text
                        .as_ref(),
                    expected_import
                );
                Poll::<()>::Pending
            })
            .await;
        })
    };
    let mut first = Box::pin(pending(
        runmat_types::ProgramSourceId(0),
        SourceId(31),
        "primary",
        "first",
    ));
    let mut second = Box::pin(pending(
        runmat_types::ProgramSourceId(1),
        SourceId(32),
        "helper",
        "second",
    ));
    let waker = std::task::Waker::from(Arc::new(NoopWake));
    let mut cx = Context::from_waker(&waker);
    assert!(first.as_mut().poll(&mut cx).is_pending());
    assert!(second.as_mut().poll(&mut cx).is_pending());
    assert!(first.as_mut().poll(&mut cx).is_pending());
    drop(first);
    assert!(second.as_mut().poll(&mut cx).is_pending());
    drop(second);
    assert!(selected
        .source_current()
        .unwrap()
        .borrow()
        .snapshot()
        .is_none());
}

#[test]
fn current_source_guard_out_of_order_drop_preserves_newer_source() {
    let selected = runtime()
        .with_program_sources([
            ProgramSourceRecord {
                ordinal: runmat_types::ProgramSourceId(0),
                name: Arc::from("first.m"),
                fullpath_name: None,
                text: Arc::from("first"),
            },
            ProgramSourceRecord {
                ordinal: runmat_types::ProgramSourceId(1),
                name: Arc::from("second.m"),
                fullpath_name: None,
                text: Arc::from("second"),
            },
        ])
        .unwrap();
    let first_id = selected
        .program_source_id(runmat_types::ProgramSourceId(0))
        .unwrap();
    let second_id = selected
        .program_source_id(runmat_types::ProgramSourceId(1))
        .unwrap();
    let _scope = selected.enter();
    let first = replace_current_source_id_in_context(&selected, Some(first_id));
    let second = replace_current_source_id_in_context(&selected, Some(second_id));
    assert_eq!(current_source().as_deref(), Some("second"));
    drop(first);
    assert_eq!(current_source().as_deref(), Some("second"));
    drop(second);
    assert!(current_source().is_none());
}

#[test]
fn pending_foreground_catalog_guards_are_poll_local() {
    let session = runtime();
    let pending = |id: SourceId, text: &'static str| {
        session.scope(async move {
            let _catalog = replace_source_catalog(vec![(id, text.into(), text.into())])
                .expect("poll-local source catalog admission");
            std::future::poll_fn(|_| {
                assert_eq!(source_info(id).unwrap().text.as_ref(), text);
                Poll::<()>::Pending
            })
            .await;
        })
    };
    let mut first = Box::pin(pending(SourceId(11), "first"));
    let mut second = Box::pin(pending(SourceId(12), "second"));
    let waker = std::task::Waker::from(Arc::new(NoopWake));
    let mut cx = Context::from_waker(&waker);
    assert!(first.as_mut().poll(&mut cx).is_pending());
    assert!(second.as_mut().poll(&mut cx).is_pending());
    assert!(first.as_mut().poll(&mut cx).is_pending());
    drop(first);
    assert!(second.as_mut().poll(&mut cx).is_pending());
    drop(second);
    assert!(source_info_in_context(&session, SourceId(11)).is_none());
    assert!(source_info_in_context(&session, SourceId(12)).is_none());
}

#[test]
fn out_of_order_foreground_guard_drop_preserves_newer_overlay() {
    let runtime = runtime();
    futures::executor::block_on(runtime.scope(async {
        let first = replace_source_catalog(vec![(SourceId(21), "first".into(), "one".into())])
            .expect("first catalog");
        let second = replace_source_catalog(vec![(SourceId(22), "second".into(), "two".into())])
            .expect("second catalog");
        assert!(source_info(SourceId(21)).is_none());
        assert_eq!(source_info(SourceId(22)).unwrap().text.as_ref(), "two");
        drop(first);
        assert_eq!(source_info(SourceId(22)).unwrap().text.as_ref(), "two");
        drop(second);
        assert!(source_info(SourceId(21)).is_none());
        assert!(source_info(SourceId(22)).is_none());
    }));
}

#[test]
fn interleaved_foreground_guards_do_not_remove_leased_sources() {
    let runtime = runtime();
    let _scope = runtime.enter();
    let first = lease_source_context_in_context(&runtime, "first", None, "one").unwrap();
    let guard = replace_source_catalog_with_fullpaths(vec![(
        SourceId(5),
        "foreground".into(),
        None,
        "statement".into(),
    )])
    .expect("foreground source catalog admission");
    let second = lease_source_context_in_context(&runtime, "second", None, "two").unwrap();
    drop(guard);
    assert_eq!(source_info(first.source_id()).unwrap().text.as_ref(), "one");
    assert_eq!(
        source_info(second.source_id()).unwrap().text.as_ref(),
        "two"
    );
    drop(first);
    assert!(source_info(SourceId(0)).is_none());
    assert_eq!(
        source_info(second.source_id()).unwrap().text.as_ref(),
        "two"
    );
}

#[test]
fn colliding_raw_import_cannot_relabel_a_live_issued_source() {
    let runtime = runtime();
    let lease = lease_source_context_in_context(&runtime, "issued", None, "issued text").unwrap();
    let _scope = runtime.enter();
    let error = replace_source_catalog_with_fullpaths(vec![(
        lease.source_id(),
        "untrusted".into(),
        None,
        "untrusted text".into(),
    )])
    .err()
    .expect("live issued source must reject a raw import before publication");
    assert_eq!(
        error,
        SourceCatalogAdmissionError::LeasedSourceId(lease.source_id())
    );
    assert_eq!(
        source_info(lease.source_id()).unwrap().text.as_ref(),
        "issued text"
    );
    assert_eq!(lease.source_info().text.as_ref(), "issued text");
}

#[test]
fn raw_import_rejects_retired_ids_and_conflicting_reuse_without_issuer_poisoning() {
    let runtime = runtime();
    let issued = lease_source_context_in_context(&runtime, "issued", None, "first").unwrap();
    let retired = issued.source_id();
    drop(issued);
    let _scope = runtime.enter();
    let error = replace_source_catalog(vec![(retired, "old".into(), "wrong".into())])
        .err()
        .expect("retired runtime identity must remain reserved");
    assert_eq!(
        error,
        SourceCatalogAdmissionError::PreviouslyIssuedSourceId(retired)
    );
    let future = SourceId(usize::MAX - 1);
    let first = replace_source_catalog(vec![(future, "imported".into(), "text".into())])
        .expect("independent raw identity");
    drop(first);
    let conflict = replace_source_catalog(vec![(future, "imported".into(), "changed".into())])
        .err()
        .expect("one raw identity cannot denote different text later");
    assert_eq!(
        conflict,
        SourceCatalogAdmissionError::ConflictingImport(future)
    );
    let same = replace_source_catalog(vec![(future, "imported".into(), "text".into())])
        .expect("identical raw provenance may be scoped again");
    drop(same);
    let next = lease_source_context_in_context(&runtime, "next", None, "second").unwrap();
    assert_eq!(next.source_id(), SourceId(1));
}

#[test]
fn live_raw_import_reserves_exact_id_until_and_after_guard_drop() {
    let runtime = runtime();
    runtime.state().source.borrow_mut().next_issued_id = Some(5);
    let _scope = runtime.enter();
    let guard = replace_source_catalog(vec![(SourceId(5), "raw".into(), "text".into())])
        .expect("raw import admission");
    let first = lease_source_context_in_context(&runtime, "issued", None, "other").unwrap();
    assert_eq!(first.source_id(), SourceId(6));
    drop(guard);
    let second = lease_source_context_in_context(&runtime, "later", None, "later").unwrap();
    assert_eq!(second.source_id(), SourceId(7));
    assert!(source_info(SourceId(5)).is_none());
}

#[test]
fn duplicate_raw_rows_reject_before_catalog_mutation() {
    let runtime = runtime();
    let _scope = runtime.enter();
    let error = replace_source_catalog(vec![
        (SourceId(5), "first".into(), "one".into()),
        (SourceId(5), "second".into(), "two".into()),
    ])
    .err()
    .expect("duplicate source identity");
    assert_eq!(
        error,
        SourceCatalogAdmissionError::DuplicateSourceId(SourceId(5))
    );
    assert!(source_info(SourceId(5)).is_none());
    assert!(runtime
        .state()
        .source
        .borrow()
        .imported_identities
        .is_empty());
}

#[test]
fn lease_retirement_keeps_cloned_text_and_fork_snapshot_is_independent() {
    let runtime = runtime();
    let lease = lease_source_context_in_context(&runtime, "callback", None, "retained").unwrap();
    let id = lease.source_id();
    let retained = lease.source_info();
    let child = runtime
        .fork_parallel_lab(RuntimeServicePorts::default())
        .expect("idle session fork");
    drop(lease);
    assert!(source_info_in_context(&runtime, id).is_none());
    assert_eq!(retained.text.as_ref(), "retained");
    assert_eq!(
        source_info_in_context(&child, id).unwrap().text.as_ref(),
        "retained"
    );
    let child_lease = lease_source_context_in_context(&child, "child", None, "new").unwrap();
    assert_ne!(child_lease.source_id(), id);
}

#[test]
fn parallel_lab_keeps_program_projection_after_parent_invocation_retires() {
    let session = runtime();
    let selected = session
        .clone()
        .with_program_sources([
            ProgramSourceRecord {
                ordinal: runmat_types::ProgramSourceId(0),
                name: Arc::from("main.m"),
                fullpath_name: None,
                text: Arc::from("main source"),
            },
            ProgramSourceRecord {
                ordinal: runmat_types::ProgramSourceId(1),
                name: Arc::from("helper.m"),
                fullpath_name: None,
                text: Arc::from("helper source"),
            },
        ])
        .unwrap();
    let primary = selected
        .program_source_id(runmat_types::ProgramSourceId(0))
        .unwrap();
    let companion = selected
        .program_source_id(runmat_types::ProgramSourceId(1))
        .unwrap();
    let current = replace_current_source_id_in_context(&selected, Some(companion));
    let child = selected
        .fork_parallel_lab(RuntimeServicePorts::default())
        .expect("idle session fork");
    drop(current);
    drop(selected);
    assert!(source_info_in_context(&session, primary).is_none());
    assert!(source_info_in_context(&session, companion).is_none());
    assert_eq!(
        child.program_source_id(runmat_types::ProgramSourceId(0)),
        Some(primary)
    );
    assert_eq!(
        child.program_source_id(runmat_types::ProgramSourceId(1)),
        Some(companion)
    );
    assert_eq!(
        source_info_in_context(&child, primary)
            .unwrap()
            .text
            .as_ref(),
        "main source"
    );
    assert_eq!(
        source_info_in_context(&child, companion)
            .unwrap()
            .text
            .as_ref(),
        "helper source"
    );
    assert_eq!(
        child
            .source_current()
            .unwrap()
            .borrow()
            .snapshot()
            .as_ref()
            .unwrap()
            .text
            .as_ref(),
        "helper source"
    );
    let later = lease_source_context_in_context(&child, "later", None, "other").unwrap();
    assert_ne!(later.source_id(), primary);
    assert_ne!(later.source_id(), companion);
}

#[test]
fn last_lease_drop_under_catalog_borrow_is_nonpanicking_and_pruned() {
    let runtime = runtime();
    let lease = lease_source_context_in_context(&runtime, "held", None, "text").unwrap();
    let retired = lease.source_id();
    let borrow = runtime.state().source.borrow_mut();
    drop(lease);
    drop(borrow);
    assert!(source_info_in_context(&runtime, retired).is_none());
    let next = lease_source_context_in_context(&runtime, "next", None, "next").unwrap();
    assert_ne!(next.source_id(), retired);
    assert!(!runtime
        .state()
        .source
        .borrow()
        .leased_catalog
        .contains_key(&retired));
}
