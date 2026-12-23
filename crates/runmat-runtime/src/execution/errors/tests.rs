use super::*;

#[test]
fn localized_worker_failure_keeps_its_exact_runtime_owner_across_cached_fetches() {
    let original: crate::runtime_error::RuntimeErrorOwner =
        crate::runtime_error::semantic_error("RunMat:worker:Exact", "selected failure").into();
    let cached = ExecutionServiceError::LocalizedRuntimeFailure(original.clone());
    assert_eq!(cached, cached.clone());
    for visible in [
        cached.clone().into_runtime_error(),
        cached.into_runtime_error(),
    ] {
        assert_eq!(visible.identifier(), Some("RunMat:worker:Exact"));
        let shared = visible
            .source
            .as_deref()
            .and_then(|source| {
                source.downcast_ref::<crate::runtime_error::SharedRuntimeErrorSource>()
            })
            .expect("each fetch retains the same original typed cause");
        assert!(std::ptr::eq(shared.original(), original.as_ref()));
    }
}

#[test]
fn detached_frame_keeps_exact_presentation_after_source_retirement() {
    let runtime = crate::context::RuntimeContext::new(std::rc::Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ));
    let diagnostic = crate::CallFrameDiagnosticSource::new(
        std::sync::Arc::from("retired.m"),
        std::sync::Arc::from("first\nsecond"),
    );
    let error = build_runtime_error("failure")
        .with_call_frames(vec![CallFrame {
            function: "retired".into(),
            source_id: None,
            span: Some((6, 1)),
            source_owner: None,
            diagnostic_source: Some(diagnostic),
        }])
        .build();
    assert_eq!(
        render_source_call_stack_in_context(&error, &runtime),
        vec!["retired @ retired.m:2:1".to_owned()]
    );

    let without_location = build_runtime_error("failure")
        .with_call_frames(vec![CallFrame {
            function: "retired".into(),
            source_id: Some(7),
            span: None,
            source_owner: None,
            diagnostic_source: Some(crate::CallFrameDiagnosticSource::new(
                std::sync::Arc::from("retired.m"),
                std::sync::Arc::from("first\nsecond"),
            )),
        }])
        .build();
    assert_eq!(
        render_source_call_stack_in_context(&without_location, &runtime),
        vec!["retired".to_owned()],
        "captured presentation without a span cannot fall through to a later source table"
    );
}

#[test]
fn service_outcomes_have_distinct_stable_runtime_identifiers() {
    let cases = [
        (
            ExecutionServiceError::Cancelled,
            "RunMat:parallel:Cancelled",
        ),
        (
            ExecutionServiceError::WorkerLost("rank 2 disconnected".into()),
            "RunMat:parallel:WorkerLost",
        ),
        (
            ExecutionServiceError::Infrastructure("host spawn failed".into()),
            "RunMat:parallel:InfrastructureFailure",
        ),
        (
            ExecutionServiceError::Failed("program rejected input".into()),
            "RunMat:parallel:ExecutionFailed",
        ),
        (
            ExecutionServiceError::InvalidOutputContract,
            "RunMat:parallel:InvalidOutputContract",
        ),
    ];
    for (failure, identifier) in cases {
        let visible = failure.clone().into_runtime_error();
        assert_eq!(visible.identifier(), Some(identifier));
        if matches!(&failure, ExecutionServiceError::Cancelled) {
            assert_eq!(visible.gpu_gather_retry, crate::GpuGatherRetry::Never);
            assert!(crate::runtime_error::error_has_control_cancellation_origin(
                &visible
            ));
        }
        let cause = visible
            .source
            .as_deref()
            .and_then(|source| source.downcast_ref::<ExecutionServiceError>());
        assert_eq!(cause, Some(&failure));
    }
}

#[test]
fn runtime_failure_round_trip_preserves_semantic_diagnostics() {
    let base = crate::context::RuntimeContext::new(std::rc::Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ));
    let _unrelated = crate::source_context::lease_source_context_in_context(
        &base,
        "unrelated.m",
        None,
        "unrelated = 1;",
    )
    .expect("advance source issuer before worker map");
    let text = "error('bad parallel value')";
    let map = runmat_execution::ExecutableSourceMapV2::new(vec![
        runmat_execution::ExecutableSourceRecordV2 {
            source_id: runmat_types::ProgramSourceId(0),
            owner_identity: "worker-fixture".into(),
            relative_path: "remote_spmd.m".into(),
            display_name: "remote_spmd.m".into(),
            text: text.into(),
            content_revision: runmat_execution::Digest::sha256(text.as_bytes()),
        },
    ])
    .expect("portable source map");
    let runtime = crate::source_context::bind_portable_source_map_v2(base, &map)
        .expect("selected program source");
    let source_id = runtime
        .program_source_id(runmat_types::ProgramSourceId(0))
        .expect("issued source");
    let error = build_runtime_error("bad parallel value")
        .with_identifier("RunMat:ParallelValue")
        .with_builtin("sample")
        .with_task_id("task-7")
        .with_phase("execute")
        .with_span((11usize, 4usize).into())
        .with_call_frames(vec![CallFrame {
            function: "workerFunction".into(),
            source_id: Some(source_id.0),
            span: Some((7, 2)),
            source_owner: None,
            diagnostic_source: None,
        }])
        .with_call_frames_elided(1)
        .with_call_stack(vec!["workerFunction at sample.m:2:4".into()])
        .build();
    let portable = encode_runtime_failure_in_context(&error, &runtime).unwrap();
    assert_eq!(
        portable.call_frames[0].program_source_id,
        Some(runmat_types::ProgramSourceId(0))
    );
    assert_ne!(
        portable.call_frames[0]
            .program_source_id
            .map(|id| id.0 as usize),
        Some(source_id.0)
    );
    let selected = runtime
        .call_frame_source_owner_for_program_source(runmat_types::ProgramSourceId(0))
        .unwrap();
    for (owner, accepted) in [
        (selected, true),
        (crate::CallFrameSourceOwner::issue(), false),
    ] {
        let frame_error = build_runtime_error("worker failure")
            .with_call_frames(vec![CallFrame {
                function: "workerFunction".into(),
                source_id: Some(source_id.0),
                span: Some((7, 2)),
                source_owner: Some(owner),
                diagnostic_source: None,
            }])
            .build();
        assert_eq!(
            encode_runtime_failure_in_context(&frame_error, &runtime).is_ok(),
            accepted,
            "portable worker failure must honor the exact source-table issuer"
        );
    }
    let decoded = decode_runtime_failure(portable).unwrap();
    assert_eq!(decoded.message(), "bad parallel value");
    assert_eq!(decoded.identifier(), Some("RunMat:ParallelValue"));
    assert_eq!(
        decoded.span.map(|span| (span.offset(), span.len())),
        Some((11, 4))
    );
    assert_eq!(decoded.context.builtin.as_deref(), Some("sample"));
    assert_eq!(decoded.context.task_id.as_deref(), Some("task-7"));
    assert_eq!(decoded.context.phase.as_deref(), Some("execute"));
    assert_eq!(decoded.context.call_frames[0].function, "workerFunction");
    assert_eq!(decoded.context.call_frames[0].source_id, None);
    assert_eq!(decoded.context.call_frames[0].span, Some((7, 2)));
    assert_eq!(decoded.context.call_frames_elided, 1);
    assert_eq!(decoded.context.call_stack, error.context.call_stack);

    let mut unrendered = error;
    unrendered.context.call_stack.clear();
    preserve_source_call_stack_in_context(&mut unrendered, &runtime);
    assert_eq!(
        unrendered.context.call_stack,
        vec![
            "... 1 frames elided ...".to_string(),
            "workerFunction @ remote_spmd.m:1:8".to_string(),
        ]
    );
    let portable = encode_runtime_failure_in_context(&unrendered, &runtime).unwrap();
    assert_eq!(
        portable.call_frames[0].program_source_id,
        Some(runmat_types::ProgramSourceId(0))
    );
    assert_eq!(
        portable.call_stack,
        vec![
            "... 1 frames elided ...".to_string(),
            "workerFunction @ remote_spmd.m:1:8".to_string(),
        ]
    );
}
