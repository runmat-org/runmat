use super::*;
use std::rc::Rc;

fn runtime() -> RuntimeContext {
    RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
}
fn start(runtime: &RuntimeContext, invocations: usize, history: usize, mode: ProfilerHistoryMode) {
    let prepared = runtime
        .prepare_profiler_collector(
            ProfilerCapacities {
                invocations,
                history,
                lines: 0,
            },
            mode,
        )
        .unwrap();
    runtime.commit_profiler_collector(prepared).unwrap();
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn nested_invocations_keep_parent_identity_and_history_saturation_keeps_timings() {
    let runtime = runtime();
    start(&runtime, 4, 1, ProfilerHistoryMode::Timestamp);
    let parent = runtime.begin_profiler_invocation(None).unwrap();
    let parent_id = parent.id();
    let child = runtime
        .clone()
        .begin_profiler_invocation(Some(parent_id))
        .unwrap();
    let child_id = child.id();
    let definition = std::sync::Arc::new(runmat_value::FunctionDefinitionOwner::default());
    let child_definition = std::sync::Arc::new(runmat_value::FunctionDefinitionOwner::default());
    {
        let mut state = runtime.state().profiler.borrow_mut();
        let collector = state.collector.as_mut().unwrap();
        collector.invocations[parent_id.ordinal].semantic = Some(SemanticIdentity {
            _definition: DefinitionIdentity::Function(
                runmat_value::FunctionDefinitionOwner::issue(&definition, 1),
            ),
            source: None,
        });
        collector.invocations[child_id.ordinal].semantic = Some(SemanticIdentity {
            _definition: DefinitionIdentity::Function(
                runmat_value::FunctionDefinitionOwner::issue(&child_definition, 2),
            ),
            source: None,
        });
    }
    let replacement = runtime
        .prepare_profiler_collector(
            ProfilerCapacities {
                invocations: 2,
                history: 0,
                lines: 0,
            },
            ProfilerHistoryMode::None,
        )
        .unwrap();
    assert!(matches!(
        runtime.commit_profiler_collector(replacement),
        Err(ProfilerCollectorError::ActiveInvocations)
    ));
    assert_eq!(runtime.profiler_collector_status().unwrap().active, 2);
    assert!(matches!(
        runtime.pause_profiler_collector(),
        Err(ProfilerCollectorError::ActiveInvocations)
    ));
    let child_elapsed = child.finish(&runtime).unwrap();
    let parent_elapsed = parent.finish(&runtime).unwrap();
    assert!(parent_elapsed >= child_elapsed);
    let status = runtime.profiler_collector_status().unwrap();
    assert_eq!(status.active, 0);
    assert_eq!(status.invocations, 2);
    assert_eq!(status.history, 1);
    assert!(status.history_truncated);
    assert_eq!(status.fault, None);
    {
        let state = runtime.state().profiler.borrow();
        let collector = state.collector.as_ref().unwrap();
        assert_eq!(
            collector.invocations[child_id.ordinal].parent,
            Some(parent_id)
        );
        assert_eq!(
            collector.invocations[parent_id.ordinal].elapsed,
            Some(parent_elapsed)
        );
    }
    let event = runtime.profiler_history_observation(0).unwrap();
    assert_eq!(event.invocation_ordinal, parent_id.ordinal);
    assert!(!event.is_exit);
    assert!(event.timestamp.is_some());
    assert!(runtime.profiler_history_observation(1).is_none());
    runtime.pause_profiler_collector().unwrap();
    let frozen = futures::executor::block_on(runtime.snapshot_stopped_profiler()).unwrap();
    assert_eq!(frozen.functions().len(), 2);
    assert!(frozen.functions()[0].matches_definition(&definition));
    assert!(frozen.functions()[1].matches_definition(&child_definition));
    assert_eq!(frozen.functions()[0].inclusive_elapsed, parent_elapsed);
    assert_eq!(frozen.functions()[0].nonrecursive_elapsed, parent_elapsed);
    assert_eq!(frozen.functions()[0].child_elapsed, child_elapsed);
    assert_eq!(frozen.edges().len(), 1);
    assert_eq!((frozen.edges()[0].parent, frozen.edges()[0].child), (0, 1));
    assert_eq!(frozen.edges()[0].elapsed, child_elapsed);
    assert_eq!(frozen.history()[0].function, Some(0));
    assert!(!frozen.history()[0].exit);
    assert!(frozen.history()[0].timestamp.is_some());
    assert_eq!(
        event.invocation_ordinal,
        frozen.history()[0].invocation_ordinal
    );
    assert_eq!(event.is_exit, frozen.history()[0].exit);
    assert!(frozen.status.history_truncated);
    let projected = futures::executor::block_on(frozen.project_recorded_function_history(&runtime))
        .unwrap()
        .unwrap();
    let runmat_value::Value::Tensor(history) = projected.value() else {
        panic!("double FunctionHistory");
    };
    let epoch = event.timestamp.unwrap().epoch_since_unix();
    assert_eq!(history.shape(), &[4, 1]);
    assert_eq!(
        history.as_f64_slice().unwrap(),
        [
            0.0,
            1.0,
            epoch.as_secs() as f64,
            f64::from(epoch.subsec_micros())
        ]
    );
    assert!(!frozen.complete_call_coverage());
    assert!(
        futures::executor::block_on(frozen.project_known_report_fields(&self::runtime())).is_err()
    );
    let paired = futures::executor::block_on(frozen.project_known_report_fields(&runtime)).unwrap();
    let runmat_value::Value::Struct(fields) = paired.fields().value() else {
        panic!("known report fields")
    };
    let precision = frozen.clock_precision();
    let speed_hz = frozen.clock_speed_hz();
    assert_eq!(
        speed_hz,
        runtime
            .state()
            .profiler
            .borrow()
            .collector
            .as_ref()
            .unwrap()
            .processor_frequency_hz
            .map(|sample| sample.get() as f64)
    );
    assert_eq!(
        paired.prerequisites.clock_speed_unavailable,
        speed_hz.is_none()
    );
    let mut expected_fields = vec!["FunctionTable", "FunctionHistory"];
    if let Some(precision) = precision {
        expected_fields.push("ClockPrecision");
        assert_eq!(
            fields.fields["ClockPrecision"],
            runmat_value::Value::Num(precision.as_secs_f64())
        );
    }
    if let Some(speed_hz) = speed_hz {
        expected_fields.push("ClockSpeed");
        assert_eq!(
            fields.fields["ClockSpeed"],
            runmat_value::Value::Num(speed_hz)
        );
    }
    expected_fields.push("Name");
    assert_eq!(fields.fields.keys().collect::<Vec<_>>(), expected_fields);
    let runmat_value::Value::CharArray(name) = &fields.fields["Name"] else {
        panic!("profiler identity is a character row");
    };
    assert_eq!(name.try_row_string().unwrap().as_deref(), Some("RunMat"));
    assert!(!fields.fields.contains_key("Overhead"));
    assert_eq!(&fields.fields["FunctionHistory"], projected.value());
    assert!(paired.history_truncated);
    assert_eq!(paired.row_availability().len(), frozen.functions().len());
    assert!(paired.prerequisites.function_table_schema_unqualified);
    assert_eq!(
        frozen.clock_precision(),
        frozen.clock_domain.nominal_resolution()
    );
    assert!(matches!(
        runtime.begin_profiler_invocation(None),
        Err(ProfilerCollectorError::NotRunning)
    ));
    runtime.resume_profiler_collector().unwrap();
    runtime
        .begin_profiler_invocation(None)
        .unwrap()
        .finish(&runtime)
        .unwrap();
    assert_eq!(runtime.profiler_collector_status().unwrap().invocations, 3);
    runtime.clear_profiler_collector().unwrap();
    assert_eq!(frozen.clock_speed_hz(), speed_hz);
    assert_eq!(frozen.functions()[0].inclusive_elapsed, parent_elapsed);
    assert_eq!(frozen.history().len(), 1);
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn control_options_persist_without_reinterpreting_recorded_history() {
    use futures::executor::block_on;
    let runtime = runtime();
    let apply = |tokens: &[&str]| {
        block_on(runtime.control_profiler(
            ProfilerControlRequest::parse(tokens).unwrap(),
            ProfilerControlBudget {
                invocations: 4,
                lines: 0,
                maximum_history: 8,
            },
        ))
    };
    apply(&["-historysize", "2", "-history"]).unwrap();
    assert_eq!(runtime.profiler_control_status().options.history_size, 2);
    apply(&["on"]).unwrap();
    assert!(matches!(
        apply(&["-timestamp"]),
        Err(ProfilerCollectorError::TransitionConflict)
    ));
    runtime
        .begin_profiler_invocation(None)
        .unwrap()
        .finish(&runtime)
        .unwrap();
    let ProfilerControlResult::Info(snapshot) = apply(&["info"]).unwrap() else {
        panic!("expected frozen observations");
    };
    assert!(!runtime.profiler_control_status().collector.unwrap().running);
    assert_eq!(snapshot.history().len(), 2);
    assert!(snapshot
        .history()
        .iter()
        .all(|event| event.timestamp.is_none()));
    assert_eq!(
        block_on(snapshot.project_recorded_function_history(&runtime))
            .unwrap_err()
            .identifier(),
        Some("RunMat:Profiler:IncompleteReport")
    );
    assert!(matches!(
        apply(&["resume", "-timestamp"]),
        Err(ProfilerCollectorError::TransitionConflict)
    ));
    apply(&["-historysize", "4"]).unwrap();
    assert_eq!(runtime.profiler_control_status().options.history_size, 4);
    assert_eq!(runtime.profiler_configuration().unwrap().0.history, 4);
    assert_eq!(runtime.profiler_collector_status().unwrap().history, 2);
    assert!(matches!(
        apply(&["-historysize", "1"]),
        Err(ProfilerCollectorError::InvalidCapacities)
    ));
    assert_eq!(runtime.profiler_control_status().options.history_size, 4);
    assert!(matches!(
        apply(&["-historysize", "9"]),
        Err(ProfilerCollectorError::InvalidCapacities)
    ));
    assert!(matches!(
        apply(&["-timestamp"]),
        Err(ProfilerCollectorError::TransitionConflict)
    ));
    apply(&["-historysize", "3"]).unwrap();
    apply(&["-historysize", "2"]).unwrap();
    assert_eq!(runtime.profiler_configuration().unwrap().0.history, 2);
    assert_eq!(
        snapshot.history().len(),
        2,
        "prior snapshot stays immutable"
    );
    apply(&["resume"]).unwrap();
    assert_eq!(runtime.profiler_collector_status().unwrap().invocations, 1);
    apply(&["off"]).unwrap();
    apply(&["clear"]).unwrap();
    assert_eq!(
        runtime.profiler_control_status().options.history,
        ProfilerHistoryMode::Sequence
    );
    assert_eq!(runtime.profiler_control_status().options.history_size, 2);
    apply(&["resume"]).unwrap();
    assert_eq!(runtime.profiler_collector_status().unwrap().invocations, 0);
    assert_eq!(snapshot.history().len(), 2);
    let definition = std::sync::Arc::new(runmat_value::FunctionDefinitionOwner::default());
    let (observed, frame) = runtime
        .clone()
        .enter_semantic_profiler_frame(
            runmat_value::FunctionDefinitionOwner::issue(&definition, 1),
            None,
        )
        .unwrap();
    frame.complete(&observed, Ok(())).unwrap();
    let ProfilerControlResult::Info(known) = apply(&["info"]).unwrap() else {
        panic!("expected frozen observations");
    };
    let projected = block_on(known.project_recorded_function_history(&runtime))
        .unwrap()
        .unwrap();
    let runmat_value::Value::Tensor(history) = projected.value() else {
        panic!("double FunctionHistory");
    };
    assert_eq!(history.shape(), &[2, 2]);
    assert_eq!(history.as_f64_slice().unwrap(), [0.0, 1.0, 1.0, 1.0]);
    assert!(matches!(
        ProfilerControlRequest::parse(&["on", "-historysize", "0"]),
        Err(ProfilerControlParseError::UnsupportedHistorySize)
    ));
    assert!(matches!(
        apply(&["clear"]),
        Ok(ProfilerControlResult::Changed)
    ));
    // Every documented timer collects; options persist after clear.
    assert!(matches!(
        apply(&["on", "-timer", "cpu"]),
        Ok(ProfilerControlResult::Changed)
    ));
    assert_eq!(
        runtime.profiler_control_status().options.timer,
        RuntimeObservationClockMode::Cpu
    );
    assert!(matches!(
        apply(&["clear"]),
        Ok(ProfilerControlResult::Changed)
    ));
    assert!(matches!(
        apply(&["-timer", "performance"]),
        Ok(ProfilerControlResult::Changed)
    ));
    assert!(runtime.profiler_collector_status().is_none());
    assert_eq!(
        runtime.profiler_control_status().options.timer,
        RuntimeObservationClockMode::Performance
    );

    start(&runtime, 3, 4, ProfilerHistoryMode::Timestamp);
    runtime
        .begin_profiler_invocation(None)
        .unwrap()
        .finish(&runtime)
        .unwrap();
    runtime.pause_profiler_collector().unwrap();
    let before = runtime.profiler_history_observation(0).unwrap();
    apply(&["-historysize", "6"]).unwrap();
    let after = runtime.profiler_history_observation(0).unwrap();
    assert_eq!(after.invocation_ordinal, before.invocation_ordinal);
    assert_eq!(after.is_exit, before.is_exit);
    assert_eq!(
        after
            .timestamp
            .unwrap()
            .checked_elapsed_since(before.timestamp.as_ref().unwrap()),
        Ok(Duration::ZERO)
    );
    assert_eq!(runtime.profiler_collector_status().unwrap().completed, 1);
    assert_eq!(runtime.profiler_configuration().unwrap().0.invocations, 3);
    let other_clock = runtime
        .clone()
        .with_service_ports(super::super::RuntimeServicePorts::default());
    for tokens in [&["resume"][..], &["resume", "-historysize", "7"][..]] {
        assert!(matches!(
            block_on(other_clock.control_profiler(
                ProfilerControlRequest::parse(tokens).unwrap(),
                ProfilerControlBudget {
                    invocations: 3,
                    lines: 0,
                    maximum_history: 8
                }
            )),
            Err(ProfilerCollectorError::TransitionConflict)
        ));
        let status = runtime.profiler_collector_status().unwrap();
        assert!(!status.running);
        assert_eq!(
            (status.completed, status.history, status.fault),
            (1, 2, None)
        );
        assert_eq!(runtime.profiler_control_status().options.history_size, 6);
        assert_eq!(runtime.profiler_configuration().unwrap().0.history, 6);
        let retained = runtime.profiler_history_observation(0).unwrap();
        assert_eq!(
            retained
                .timestamp
                .unwrap()
                .checked_elapsed_since(before.timestamp.as_ref().unwrap()),
            Ok(Duration::ZERO)
        );
    }
    apply(&["-historysize", "2"]).unwrap();
    apply(&["resume"]).unwrap();
    runtime
        .begin_profiler_invocation(None)
        .unwrap()
        .finish(&runtime)
        .unwrap();
    apply(&["off"]).unwrap();
    assert!(
        runtime
            .profiler_collector_status()
            .unwrap()
            .history_truncated
    );
    assert!(matches!(
        apply(&["-historysize", "6"]),
        Err(ProfilerCollectorError::TransitionConflict)
    ));
    start(&runtime, 3, 0, ProfilerHistoryMode::None);
    runtime.pause_profiler_collector().unwrap();
    apply(&["-historysize", "8"]).unwrap();
    assert_eq!(runtime.profiler_control_status().options.history_size, 8);
    assert_eq!(runtime.profiler_configuration().unwrap().0.history, 0);
    assert_eq!(runtime.profiler_collector_status().unwrap().history, 0);
    let generation = runtime.state().profiler.borrow().generation;
    apply(&["resume", "-history", "-historysize", "4"]).unwrap();
    assert!(runtime.profiler_collector_status().unwrap().running);
    assert_eq!(runtime.state().profiler.borrow().generation, generation);
    assert_eq!(runtime.profiler_configuration().unwrap().0.history, 4);
    assert_eq!(
        runtime.profiler_configuration().unwrap().1,
        ProfilerHistoryMode::Sequence
    );
    runtime
        .begin_profiler_invocation(None)
        .unwrap()
        .finish(&runtime)
        .unwrap();
    apply(&["off"]).unwrap();
    let before = runtime.profiler_history_observation(0).unwrap();
    assert!(matches!(
        apply(&["resume", "-historysize", "9"]),
        Err(ProfilerCollectorError::InvalidCapacities)
    ));
    assert!(!runtime.profiler_collector_status().unwrap().running);
    assert_eq!(runtime.profiler_control_status().options.history_size, 4);
    apply(&["resume", "-historysize", "6"]).unwrap();
    assert!(runtime.profiler_collector_status().unwrap().running);
    assert_eq!(runtime.state().profiler.borrow().generation, generation);
    assert_eq!(runtime.profiler_configuration().unwrap().0.invocations, 3);
    assert_eq!(runtime.profiler_configuration().unwrap().0.history, 6);
    assert_eq!(runtime.profiler_collector_status().unwrap().history, 2);
    let after = runtime.profiler_history_observation(0).unwrap();
    assert_eq!(
        (after.invocation_ordinal, after.is_exit),
        (before.invocation_ordinal, before.is_exit)
    );
    assert!(after.timestamp.is_none());
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn stopped_settings_preparation_retires_on_drop_clear_and_cancellation() {
    use crate::execution::{CpuCooperationPolicy, ExecutionServiceError, RuntimeExecutionService};
    use runmat_execution::cancellation::CancellationSource;
    use std::{
        future::Future,
        num::NonZeroU64,
        task::{Context, Poll},
    };
    fn turn() -> super::super::RuntimeServiceFuture<Result<(), ExecutionServiceError>> {
        let mut yielded = false;
        Box::pin(futures::future::poll_fn(move |context| {
            if std::mem::replace(&mut yielded, true) {
                Poll::Ready(Ok(()))
            } else {
                context.waker().wake_by_ref();
                Poll::Pending
            }
        }))
    }
    let cancellation = CancellationSource::new();
    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new().with_cpu_task_turn(
        CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(1).unwrap()),
        turn,
    )))
    .with_cancellation_token(cancellation.token());
    start(&runtime, 3, 2, ProfilerHistoryMode::Sequence);
    runtime
        .begin_profiler_invocation(None)
        .unwrap()
        .finish(&runtime)
        .unwrap();
    runtime.pause_profiler_collector().unwrap();
    let apply = || {
        runtime.control_profiler(
            ProfilerControlRequest::parse(&["resume", "-historysize", "4"]).unwrap(),
            ProfilerControlBudget {
                invocations: 3,
                lines: 0,
                maximum_history: 4,
            },
        )
    };
    let waker = futures::task::noop_waker();
    let mut context = Context::from_waker(&waker);
    let mut pending = Box::pin(apply());
    // Reach a cooperative pause after replacement admission and one copied
    // event, with the original full history still installed.
    for _ in 0..3 {
        assert!(pending.as_mut().poll(&mut context).is_pending());
    }
    assert!(runtime.state().profiler.borrow().snapshot_busy);
    drop(pending);
    assert!(!runtime.state().profiler.borrow().snapshot_busy);
    assert_eq!(runtime.profiler_configuration().unwrap().0.history, 2);
    assert_eq!(runtime.profiler_collector_status().unwrap().history, 2);
    assert!(!runtime.profiler_collector_status().unwrap().running);
    let mut pending = Box::pin(apply());
    for _ in 0..3 {
        assert!(pending.as_mut().poll(&mut context).is_pending());
    }
    runtime.clear_profiler_collector().unwrap();
    start(&runtime, 3, 1, ProfilerHistoryMode::Sequence);
    assert!(matches!(
        pending.as_mut().poll(&mut context),
        Poll::Ready(Err(ProfilerCollectorError::TransitionConflict))
    ));
    drop(pending);
    assert!(runtime.profiler_collector_status().unwrap().running);
    assert_eq!(runtime.profiler_configuration().unwrap().0.history, 1);
    runtime.pause_profiler_collector().unwrap();
    let mut pending = Box::pin(apply());
    assert!(pending.as_mut().poll(&mut context).is_pending());
    cancellation.cancel(runmat_execution::CancellationReason::User);
    assert!(matches!(
        pending.as_mut().poll(&mut context),
        Poll::Ready(Err(_))
    ));
    drop(pending);
    assert!(!runtime.state().profiler.borrow().snapshot_busy);
    assert_eq!(runtime.profiler_configuration().unwrap().0.history, 1);
    assert_eq!(runtime.profiler_control_status().options.history_size, 1);
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn language_dispatch_projects_status_and_refuses_missing_report_metadata_after_stop() {
    use futures::executor::block_on;
    use runmat_value::Value;
    let runtime = runtime();
    let status = [Value::String("status".into())];
    let unselected = crate::call::BuiltinArguments::from_borrowed(&status, Some(&runtime)).unwrap();
    assert!(matches!(
        block_on(runtime.dispatch_selected_profile_arguments(unselected, 1)),
        Ok(ProfilerLanguageProjection::Status(_))
    ));
    assert!(runtime.profiler_control_budget().is_none());
    assert!(runtime.profiler_collector_status().is_none());
    let on = [Value::String("on".into())];
    let unselected = crate::call::BuiltinArguments::from_borrowed(&on, Some(&runtime)).unwrap();
    match block_on(runtime.dispatch_selected_profile_arguments(unselected, 0)) {
        Err(error) => assert_eq!(
            error.identifier(),
            Some("RunMat:Profiler:ControlUnavailable")
        ),
        Ok(_) => panic!("unselected session must not gain profiler controls"),
    }
    assert!(runtime.profiler_collector_status().is_none());
    let selected = ProfilerControlBudget {
        invocations: 4,
        lines: 0,
        maximum_history: 4,
    };
    runtime.install_profiler_control_budget(selected).unwrap();
    runtime.install_profiler_control_budget(selected).unwrap();
    assert!(runtime
        .install_profiler_control_budget(ProfilerControlBudget {
            maximum_history: 8,
            ..selected
        })
        .is_err());
    assert_eq!(self::runtime().profiler_control_budget(), None);
    let apply = |values: &[Value], outputs| {
        let args = crate::call::BuiltinArguments::from_borrowed(values, Some(&runtime)).unwrap();
        block_on(runtime.dispatch_selected_profile_arguments(args, outputs))
    };
    let initial = block_on(
        apply(&[Value::String("status".into())], 1)
            .unwrap()
            .into_language_value(&runtime),
    )
    .unwrap()
    .unwrap();
    let Value::Struct(status) = initial.value() else {
        panic!("status structure");
    };
    assert_eq!(
        status.fields.keys().collect::<Vec<_>>(),
        [
            "ProfilerStatus",
            "DetailLevel",
            "Timer",
            "HistoryTracking",
            "HistorySize"
        ]
    );
    let Value::CharArray(text) = &status.fields["ProfilerStatus"] else {
        panic!("character status");
    };
    assert_eq!(text.try_row_string().unwrap().as_deref(), Some("off"));
    assert_eq!(status.fields["HistorySize"], Value::Num(5_000_000.));
    assert!(apply(&[Value::String("on".into())], 1).is_err());
    assert!(
        runtime.profiler_collector_status().is_none(),
        "arity fails before effects"
    );
    apply(
        &[
            Value::String("on".into()),
            Value::String("-historysize".into()),
            Value::Num(4.),
        ],
        0,
    )
    .unwrap();
    let (script_runtime, script) = runtime
        .clone()
        .enter_unidentified_profiler_script()
        .unwrap();
    apply(&[Value::String("clear".into())], 0).unwrap();
    assert!(runtime.profiler_collector_status().is_none());
    script.complete(&script_runtime, Ok(())).unwrap();
    apply(&[Value::String("on".into())], 0).unwrap();
    let (script_runtime, script) = runtime
        .clone()
        .enter_unidentified_profiler_script()
        .unwrap();
    script.complete(&script_runtime, Ok(())).unwrap();
    let info = apply(&[Value::String("info".into())], 1).unwrap();
    let ProfilerLanguageProjection::Info(projection) = &info else {
        panic!("typed info");
    };
    assert_eq!(projection.snapshot().history().len(), 2);
    assert_eq!(projection.prerequisites().unidentified_scripts, 1);
    assert_eq!(projection.prerequisites().unidentified_invocations, 1);
    assert_eq!(
        projection.prerequisites().clock_precision_unavailable,
        projection.snapshot().clock_precision().is_none()
    );
    // The unidentified script has no FunctionTable row; the report is still
    // the full structure with an empty 0-by-1 table.
    let report = block_on(info.into_language_value(&runtime))
        .unwrap()
        .unwrap();
    let Value::Struct(report) = report.value() else {
        panic!("info structure");
    };
    let names: Vec<_> = report.fields.keys().map(|k| k.to_string()).collect();
    assert_eq!(
        names,
        [
            "FunctionTable",
            "FunctionHistory",
            "ClockPrecision",
            "ClockSpeed",
            "Name",
            "Overhead"
        ]
    );
    assert!(!runtime.profiler_collector_status().unwrap().running);
    assert_eq!(runtime.profiler_collector_status().unwrap().completed, 1);
    apply(&[Value::String("clear".into())], 0).unwrap();
    assert!(runtime.profiler_collector_status().is_none());
    assert_eq!(runtime.profiler_control_status().options.history_size, 4);
    assert_eq!(runtime.profiler_control_budget(), Some(selected));
    let excessive = ProfilerControlBudget {
        invocations: 100,
        lines: 100,
        maximum_history: 100,
    };
    assert!(matches!(
        block_on(runtime.control_profiler(
            ProfilerControlRequest::parse(&["on", "-historysize", "5"]).unwrap(),
            excessive,
        )),
        Err(ProfilerCollectorError::InvalidCapacities)
    ));
    assert!(runtime.profiler_collector_status().is_none());
    block_on(runtime.control_profiler(ProfilerControlRequest::parse(&["on"]).unwrap(), excessive))
        .unwrap();
    assert_eq!(
        runtime.profiler_configuration(),
        Some((
            ProfilerCapacities {
                invocations: 4,
                lines: 0,
                history: 4
            },
            ProfilerHistoryMode::Timestamp
        ))
    );
    runtime.clear_profiler_collector().unwrap();

    apply(&[Value::String("on".into())], 0).unwrap();
    let (old_context, old_frame) = runtime.clone().enter_unidentified_profiler_frame().unwrap();
    runtime.clear_profiler_collector().unwrap();
    apply(&[Value::String("on".into())], 0).unwrap();
    let (fresh_context, fresh_frame) = runtime.clone().enter_unidentified_profiler_frame().unwrap();
    assert_eq!(old_frame.complete(&old_context, Ok(9)).unwrap(), 9);
    let fresh = runtime.profiler_collector_status().unwrap();
    assert_eq!((fresh.active, fresh.completed, fresh.history), (1, 0, 1));
    assert_eq!(
        fresh.fault, None,
        "an old owner cannot finish the new generation"
    );
    runtime.clear_profiler_collector().unwrap();
    // This fixture tests preservation of an already-issued user diagnostic,
    // not semantic_error's active-session namespace selection.
    let body_failure = crate::build_runtime_error("original user body failure")
        .with_identifier("Profiler:OriginalBodyFailure")
        .build();
    let failure = fresh_frame
        .complete::<()>(&fresh_context, Err(body_failure))
        .unwrap_err();
    assert_eq!(failure.identifier(), Some("Profiler:OriginalBodyFailure"));
    assert_eq!(failure.message(), "original user body failure");
    assert!(runtime.profiler_collector_status().is_none());
    apply(&[Value::String("on".into())], 0).unwrap();
    let (_, old_frame) = runtime.clone().enter_unidentified_profiler_frame().unwrap();
    runtime.clear_profiler_collector().unwrap();
    assert!(
        old_frame.complete(&self::runtime(), Ok(())).is_err(),
        "retirement is not foreign completion authority"
    );
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn frozen_recursive_totals_preserve_observed_intervals_without_double_counting_nonrecursive_time() {
    use runmat_value::Value;
    let runtime = runtime();
    start(&runtime, 3, 6, ProfilerHistoryMode::Timestamp);
    let definition = std::sync::Arc::new(runmat_value::FunctionDefinitionOwner::default());
    let (outer_runtime, outer) = runtime
        .clone()
        .enter_semantic_profiler_frame(
            runmat_value::FunctionDefinitionOwner::issue(&definition, 1),
            None,
        )
        .unwrap();
    let (inner_runtime, inner) = outer_runtime
        .clone()
        .enter_semantic_profiler_frame(
            runmat_value::FunctionDefinitionOwner::issue(&definition, 1),
            None,
        )
        .unwrap();
    inner.complete(&inner_runtime, Ok(())).unwrap();
    outer.complete(&outer_runtime, Ok(())).unwrap();
    let (outer_elapsed, inner_elapsed) = {
        let state = runtime.state().profiler.borrow();
        let collector = state.collector.as_ref().unwrap();
        (
            collector.invocations[0].elapsed.unwrap(),
            collector.invocations[1].elapsed.unwrap(),
        )
    };
    runtime.set_profiler_running(false).unwrap();
    let snapshot = futures::executor::block_on(runtime.snapshot_stopped_profiler()).unwrap();
    assert_eq!(snapshot.functions().len(), 1);
    let function = &snapshot.functions()[0];
    assert_eq!(
        (function.calls, function.completed, function.recursive_calls),
        (2, 2, 1)
    );
    assert_eq!(
        function.inclusive_elapsed,
        outer_elapsed.checked_add(inner_elapsed).unwrap()
    );
    assert_eq!(function.nonrecursive_elapsed, outer_elapsed);
    assert_eq!(function.child_elapsed, inner_elapsed);
    assert_eq!(
        (snapshot.edges()[0].parent, snapshot.edges()[0].child),
        (0, 0)
    );
    let relations =
        futures::executor::block_on(snapshot.project_observed_function_relations(&runtime, 0))
            .unwrap();
    assert_eq!(relations.observed_children, 1);
    assert_eq!(relations.children_without_qualified_time, 1);
    assert_eq!(relations.observed_parents, 1);
    assert!(
        relations.children().is_none(),
        "recursive child time remains unqualified"
    );
    let Value::Struct(parents) = relations.parents().unwrap().value() else {
        panic!("observed recursive parent count");
    };
    assert_eq!(parents.fields["Index"], Value::Num(1.));
    assert_eq!(parents.fields["NumCalls"], Value::Num(1.));
    assert_eq!(snapshot.history().len(), 4);
    assert!(snapshot
        .history()
        .iter()
        .all(|event| event.function == Some(0)));
    let known = snapshot.project_known_function_fields(&runtime, 0).unwrap();
    let Value::Struct(fields) = known.fields().value() else {
        panic!("known fields");
    };
    assert_eq!(fields.fields["NumCalls"], Value::Num(2.));
    assert_eq!(fields.fields["IsRecursive"], Value::Bool(true));
    assert_eq!(
        fields.fields["TotalTime"],
        Value::Num(outer_elapsed.as_secs_f64())
    );
    assert!(!snapshot.has_indirect_recursion());
    assert!(snapshot.functions()[0].definition_metadata().is_none());
    let late_definition = runmat_value::FunctionDefinitionOwner::issue(&definition, 1);
    runtime
        .prepare_profiler_function_metadata(
            &late_definition,
            ProfilerFunctionMetadataRecipe {
                display_name: "fixture",
                qualified_binding_name: None,
                local_name: None,
                source_role: runmat_types::FunctionSourceRole::Unknown,
                class_owner: None,
                name_owner: None,
            },
        )
        .unwrap();
    assert!(late_definition.observation_metadata().is_some());
    assert!(
        snapshot.functions()[0].definition_metadata().is_none(),
        "a later metadata fill does not rewrite a frozen snapshot"
    );
    runtime.clear_profiler_collector().unwrap();
    start(&runtime, 4, 0, ProfilerHistoryMode::None);
    let other = std::sync::Arc::new(runmat_value::FunctionDefinitionOwner::default());
    let caller = std::sync::Arc::new(runmat_value::FunctionDefinitionOwner::default());
    let (caller_context, caller_frame) = runtime
        .clone()
        .enter_semantic_profiler_frame(
            runmat_value::FunctionDefinitionOwner::issue(&caller, 3),
            None,
        )
        .unwrap();
    let (a_context, a) = caller_context
        .clone()
        .enter_semantic_profiler_frame(
            runmat_value::FunctionDefinitionOwner::issue(&definition, 1),
            None,
        )
        .unwrap();
    let (b_context, b) = a_context
        .clone()
        .enter_semantic_profiler_frame(
            runmat_value::FunctionDefinitionOwner::issue(&other, 2),
            None,
        )
        .unwrap();
    let (recursive_context, recursive) = b_context
        .clone()
        .enter_semantic_profiler_frame(
            runmat_value::FunctionDefinitionOwner::issue(&definition, 1),
            None,
        )
        .unwrap();
    recursive.complete(&recursive_context, Ok(())).unwrap();
    b.complete(&b_context, Ok(())).unwrap();
    a.complete(&a_context, Ok(())).unwrap();
    caller_frame.complete(&caller_context, Ok(())).unwrap();
    runtime.pause_profiler_collector().unwrap();
    let indirect = futures::executor::block_on(runtime.snapshot_stopped_profiler()).unwrap();
    assert!(indirect.has_indirect_recursion());
    let relations =
        futures::executor::block_on(indirect.project_observed_function_relations(&runtime, 1))
            .unwrap();
    assert_eq!(relations.observed_parents, 2);
    let Value::StructArray(parents) = relations.parents().unwrap().value() else {
        panic!("multiple observed parent rows");
    };
    assert_eq!(
        parents.field_values("Index").unwrap(),
        &[Value::Num(1.), Value::Num(3.)]
    );
    assert_eq!(
        parents.field_values("NumCalls").unwrap(),
        &[Value::Num(1.), Value::Num(1.)]
    );
    let known = indirect.project_known_function_fields(&runtime, 1).unwrap();
    assert!(!known.availability.total_time);
    let Value::Struct(fields) = known.fields().value() else {
        panic!("known fields");
    };
    assert_eq!(fields.fields["NumCalls"], Value::Num(2.));
    assert_eq!(fields.fields["IsRecursive"], Value::Bool(true));
    assert!(
        fields.fields.get("TotalTime").is_none(),
        "indirect recursion formatting remains unqualified"
    );
    let other = indirect.project_known_function_fields(&runtime, 2).unwrap();
    let Value::Struct(fields) = other.fields().value() else {
        panic!("known fields");
    };
    assert_eq!(fields.fields["NumCalls"], Value::Num(1.));
    assert_eq!(fields.fields["IsRecursive"], Value::Bool(true));
    let caller = indirect.project_known_function_fields(&runtime, 0).unwrap();
    let Value::Struct(fields) = caller.fields().value() else {
        panic!("known fields");
    };
    assert!(!fields.fields.contains_key("IsRecursive"));
    let table = indirect.project_known_function_table(&runtime).unwrap();
    assert!(!table.common_availability.recursion);
    assert!(!table.row_availability()[0].recursion);
    assert!(table.row_availability()[1].recursion && table.row_availability()[2].recursion);
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn known_report_composite_never_adopts_another_selected_ledger() {
    use super::super::{
        host_allocation::CapturedHostAllocation, host_effect::ManagedHostEffectLedger,
        ParallelCapability, RuntimeParallelResources, RuntimeParallelService, RuntimeServicePorts,
    };
    use std::cell::Cell;
    struct SelectedLedgers {
        a: ManagedHostEffectLedger,
        b: ManagedHostEffectLedger,
        use_b: Cell<bool>,
    }
    impl RuntimeParallelService for SelectedLedgers {
        fn supports(&self, _: ParallelCapability) -> bool {
            false
        }
        fn placement_resources(&self) -> RuntimeParallelResources {
            let ledger = if self.use_b.get() { &self.b } else { &self.a };
            RuntimeParallelResources {
                memory_available_bytes: Some(ledger.snapshot().free_bytes()),
                epoch: ledger.snapshot().epoch,
                ..RuntimeParallelResources::default()
            }
        }
        fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
            Some(if self.use_b.get() {
                self.b.clone()
            } else {
                self.a.clone()
            })
        }
    }
    let a = ManagedHostEffectLedger::new(1 << 20);
    let b = ManagedHostEffectLedger::new(1 << 20);
    let selected = Rc::new(SelectedLedgers {
        a: a.clone(),
        b: b.clone(),
        use_b: Cell::new(false),
    });
    let runtime = runtime()
        .with_service_ports(RuntimeServicePorts::default().with_parallel(selected.clone()));
    let definition = std::sync::Arc::new(runmat_value::FunctionDefinitionOwner::default());
    let lease = runmat_value::FunctionDefinitionOwner::issue(&definition, 0);
    runtime
        .prepare_profiler_function_metadata(
            &lease,
            ProfilerFunctionMetadataRecipe {
                display_name: "entry",
                qualified_binding_name: Some("entry"),
                local_name: None,
                source_role: runmat_types::FunctionSourceRole::Primary,
                class_owner: None,
                name_owner: None,
            },
        )
        .unwrap();
    start(&runtime, 2, 2, ProfilerHistoryMode::Sequence);
    let (observed, frame) = runtime
        .clone()
        .enter_semantic_profiler_frame(lease.clone(), None)
        .unwrap();
    frame.complete(&observed, Ok(())).unwrap();
    runtime.pause_profiler_collector().unwrap();
    let snapshot = futures::executor::block_on(runtime.snapshot_stopped_profiler()).unwrap();
    let captured_a = CapturedHostAllocation::capture(&runtime).unwrap();
    let baseline_a = a.snapshot().live_reserved_bytes;
    selected.use_b.set(true);
    match futures::executor::block_on(
        snapshot.project_known_report_fields_captured(&runtime, &captured_a),
    ) {
        Err(error) => assert_eq!(
            error.identifier(),
            Some("RunMat:parallel:InfrastructureFailure")
        ),
        Ok(_) => panic!("nested report cannot adopt B for an already captured A operation"),
    }
    assert_eq!(a.snapshot().live_reserved_bytes, baseline_a);
    assert_eq!(b.snapshot().live_reserved_bytes, 0);
    // A new operation explicitly captured under B is valid. Keep it alive to
    // distinguish historical B ownership from any new charging by the A report.
    let report_b =
        futures::executor::block_on(snapshot.project_known_report_fields(&runtime)).unwrap();
    let retained_b = b.snapshot().live_reserved_bytes;
    assert!(retained_b > 0);
    selected.use_b.set(false);
    let report_a = futures::executor::block_on(
        snapshot.project_known_report_fields_captured(&runtime, &captured_a),
    )
    .unwrap();
    assert!(a.snapshot().live_reserved_bytes > baseline_a);
    assert_eq!(b.snapshot().live_reserved_bytes, retained_b);
    assert!(report_a.common_availability.function_name);
    assert_eq!(report_a.row_availability().len(), 1);
    assert_eq!(report_a.fields().value(), report_b.fields().value());
    drop(report_a);
    assert_eq!(a.snapshot().live_reserved_bytes, baseline_a);
    drop(report_b);
    assert_eq!(b.snapshot().live_reserved_bytes, 0);

    // Status uses the same composite binding for every text field and the
    // final structure, even when another live ledger is temporarily selected.
    let status = runtime.profiler_control_status();
    selected.use_b.set(true);
    assert!(status
        .project_language_status_captured(&runtime, &captured_a)
        .is_err());
    assert_eq!(a.snapshot().live_reserved_bytes, baseline_a);
    assert_eq!(b.snapshot().live_reserved_bytes, 0);
    let status_b = status.project_language_status(&runtime).unwrap();
    let status_b_bytes = b.snapshot().live_reserved_bytes;
    assert!(status_b_bytes > 0);
    selected.use_b.set(false);
    let status_a = status
        .project_language_status_captured(&runtime, &captured_a)
        .unwrap();
    assert!(a.snapshot().live_reserved_bytes > baseline_a);
    assert_eq!(b.snapshot().live_reserved_bytes, status_b_bytes);
    assert_eq!(status_a.value(), status_b.value());
    drop(status_a);
    assert_eq!(a.snapshot().live_reserved_bytes, baseline_a);
    drop(status_b);
    assert_eq!(b.snapshot().live_reserved_bytes, 0);
    runtime.clear_profiler_collector().unwrap();
    drop((snapshot, lease, definition));
    assert_eq!(a.snapshot().live_reserved_bytes, 0);
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn known_fields_keep_real_paths_and_omit_unobserved_exit_time() {
    use runmat_value::Value;
    let runtime = runtime();
    let source = crate::source_context::lease_source_context_in_context(
        &runtime,
        "file.m",
        Some("/fixture/file.m".into()),
        "value=1;",
    )
    .unwrap();
    let reference = source.source_ref();
    let runtime = runtime
        .with_existing_program_source(runmat_types::ProgramSourceId(0), source)
        .unwrap();
    start(&runtime, 2, 0, ProfilerHistoryMode::None);
    let definition = runtime
        .prepare_profiler_script_definition(Some(reference))
        .unwrap();
    let (context, frame) = runtime
        .clone()
        .enter_selected_profiler_script(definition.clone())
        .unwrap();
    frame.complete(&context, Ok(())).unwrap();
    runtime.pause_profiler_collector().unwrap();
    let snapshot = futures::executor::block_on(runtime.snapshot_stopped_profiler()).unwrap();
    assert!(snapshot
        .project_known_function_fields(&self::runtime(), 0)
        .is_err());
    let projected = snapshot.project_known_function_fields(&runtime, 0).unwrap();
    assert!(projected.availability.file_name && projected.availability.total_time);
    assert!(!projected.complete_call_coverage);
    let Value::Struct(fields) = projected.fields().value() else {
        panic!("known fields");
    };
    assert_eq!(
        fields.fields.keys().collect::<Vec<_>>(),
        ["FileName", "NumCalls", "TotalTime"]
    );
    let Value::CharArray(path) = &fields.fields["FileName"] else {
        panic!("character file name");
    };
    assert_eq!(
        path.try_row_string().unwrap().as_deref(),
        Some("/fixture/file.m")
    );
    let singleton = snapshot.project_known_function_table(&runtime).unwrap();
    assert_eq!(
        snapshot.known_function_table_evidence(),
        ProfilerKnownFunctionTableEvidence {
            rows: 1,
            missing_function_names: 1,
            missing_file_names: 0,
            missing_total_times: 0,
            missing_recursion_rows: 1,
        }
    );
    assert!(matches!(singleton.table().value(), Value::Struct(_)));
    assert_eq!(singleton.table().value(), projected.fields().value());
    assert_eq!(singleton.row_availability(), &[projected.availability]);
    runtime.resume_profiler_collector().unwrap();
    let (_, abandoned) = runtime
        .clone()
        .enter_selected_profiler_script(definition)
        .unwrap();
    drop(abandoned);
    let incomplete = futures::executor::block_on(runtime.snapshot_stopped_profiler()).unwrap();
    let projected = incomplete
        .project_known_function_fields(&runtime, 0)
        .unwrap();
    assert_eq!(projected.collection_fault, Some(ProfilerFault::Abandoned));
    assert!(!projected.availability.total_time);
    let Value::Struct(fields) = projected.fields().value() else {
        panic!("known fields");
    };
    assert_eq!(fields.fields["NumCalls"], Value::Num(2.));
    assert!(fields.fields.get("TotalTime").is_none());
    let unfinished = incomplete.project_known_function_table(&runtime).unwrap();
    assert_eq!(
        incomplete
            .known_function_table_evidence()
            .missing_total_times,
        1
    );
    assert!(!unfinished.common_availability.total_time);
    assert_eq!(unfinished.collection_fault, Some(ProfilerFault::Abandoned));
    let Value::Struct(unfinished_row) = unfinished.table().value() else {
        panic!("scalar table")
    };
    assert!(unfinished_row.fields.get("TotalTime").is_none());

    runtime.clear_profiler_collector().unwrap();
    use runmat_types::FunctionSourceRole as Role;
    use runmat_value::FunctionObservationNameOwnerKind as OwnerKind;
    let primary = ProfilerNameOwnerRecipe {
        display_name: "outer",
        source_role: Role::Primary,
        origin: runmat_execution::FunctionBindingOrigin {
            program: runmat_execution::Digest::sha256("known field declaration fixture"),
            function: runmat_types::ProgramFunctionId(0),
        },
        kind: OwnerKind::SourcePrimary,
    };
    let cases = [
        (
            Role::Primary,
            "outer",
            Some("outer"),
            None,
            None,
            Some("outer"),
        ),
        (
            Role::Local,
            "leaf",
            None,
            Some("leaf"),
            Some(primary),
            Some("outer>leaf"),
        ),
        (Role::Local, "leaf", None, Some("leaf"), None, None),
        (
            Role::Nested,
            "leaf",
            None,
            Some("leaf"),
            Some(ProfilerNameOwnerRecipe {
                kind: OwnerKind::LexicalParent,
                ..primary
            }),
            None,
        ),
        (
            Role::Primary,
            "pkg.outer",
            Some("pkg.outer"),
            None,
            None,
            None,
        ),
        (Role::Method, "step", None, None, None, None),
        (Role::Unknown, "outer", Some("outer"), None, None, None),
        (
            Role::Local,
            "leaf",
            None,
            Some("leaf"),
            Some(ProfilerNameOwnerRecipe {
                source_role: Role::Local,
                ..primary
            }),
            None,
        ),
    ];
    start(
        &runtime,
        cases.len() * (cases.len() + 1) / 2,
        0,
        ProfilerHistoryMode::None,
    );
    for (index, (role, display, qualified, local, owner, _)) in cases.iter().enumerate() {
        let definition = std::sync::Arc::new(runmat_value::FunctionDefinitionOwner::default());
        let lease = runmat_value::FunctionDefinitionOwner::issue(&definition, index);
        runtime
            .prepare_profiler_function_metadata(
                &lease,
                ProfilerFunctionMetadataRecipe {
                    display_name: display,
                    qualified_binding_name: *qualified,
                    local_name: *local,
                    source_role: *role,
                    class_owner: None,
                    name_owner: *owner,
                },
            )
            .unwrap();
        for _ in 0..=index {
            let (context, frame) = runtime
                .clone()
                .enter_semantic_profiler_frame(lease.clone(), None)
                .unwrap();
            frame.complete(&context, Ok(())).unwrap();
        }
    }
    runtime.pause_profiler_collector().unwrap();
    let names = futures::executor::block_on(runtime.snapshot_stopped_profiler()).unwrap();
    for (index, (_, _, _, _, _, expected)) in cases.iter().enumerate() {
        let projected = names
            .project_known_function_fields(&runtime, index)
            .unwrap();
        assert_eq!(projected.availability.function_name, expected.is_some());
        let Value::Struct(fields) = projected.fields().value() else {
            panic!("known fields")
        };
        match (expected, fields.fields.get("FunctionName")) {
            (Some(expected), Some(Value::CharArray(name))) => {
                assert_eq!(name.try_row_string().unwrap().as_deref(), Some(*expected))
            }
            (None, None) => {}
            _ => panic!("unexpected FunctionName projection"),
        }
        assert!(fields.fields.get("CompleteName").is_none());
        assert!(fields.fields.get("Type").is_none());
        assert!(
            fields.fields.get("FileName").is_none(),
            "names never imply a path"
        );
    }
    assert!(names
        .project_known_function_table(&self::runtime())
        .is_err());
    let table = names.project_known_function_table(&runtime).unwrap();
    let evidence = names.known_function_table_evidence();
    assert_eq!(evidence.rows, table.row_availability().len());
    assert_eq!(evidence.missing_function_names, cases.len() - 2);
    assert_eq!(evidence.missing_file_names, cases.len());
    assert_eq!(evidence.missing_total_times, 0);
    assert_eq!(
        evidence.missing_function_names,
        table
            .row_availability()
            .iter()
            .filter(|row| !row.function_name)
            .count()
    );
    assert!(!table.common_availability.function_name);
    assert!(!table.common_availability.file_name);
    assert!(table.common_availability.total_time);
    assert_eq!(table.row_availability().len(), cases.len());
    assert!(table.row_availability()[0].function_name);
    assert!(table.row_availability()[1].function_name);
    assert!(!table.row_availability()[2].function_name);
    let Value::StructArray(array) = table.table().value() else {
        panic!("FunctionTable column array")
    };
    assert_eq!(array.shape(), &[cases.len(), 1]);
    assert!(array.field_values("FunctionName").is_none());
    assert!(array.field_values("FileName").is_none());
    let counts = array.field_values("NumCalls").unwrap();
    for (index, count) in counts.iter().enumerate() {
        assert_eq!(
            count,
            &Value::Num((index + 1) as f64),
            "table rows retain snapshot identity order"
        );
    }
    drop(names);
    runtime.clear_profiler_collector().unwrap();
    let Value::StructArray(retained) = table.table().value() else {
        panic!("retained table")
    };
    assert_eq!(
        retained.field_values("NumCalls").unwrap()[1],
        Value::Num(2.)
    );
    start(&runtime, 1, 0, ProfilerHistoryMode::None);
    runtime.pause_profiler_collector().unwrap();
    let empty = futures::executor::block_on(runtime.snapshot_stopped_profiler()).unwrap();
    assert!(futures::executor::block_on(empty.project_known_report_fields(&runtime)).is_err());
    assert_eq!(
        empty.known_function_table_evidence(),
        ProfilerKnownFunctionTableEvidence::default()
    );
    assert!(empty.project_known_function_table(&runtime).is_err());
    start(&runtime, 3, 6, ProfilerHistoryMode::Sequence);
    let (parent, parent_frame) = runtime.clone().enter_unidentified_profiler_frame().unwrap();
    let definition = std::sync::Arc::new(runmat_value::FunctionDefinitionOwner::default());
    let (child, child_frame) = parent
        .clone()
        .enter_semantic_profiler_frame(
            runmat_value::FunctionDefinitionOwner::issue(&definition, 1),
            None,
        )
        .unwrap();
    let (leaf, leaf_frame) = child.clone().enter_unidentified_profiler_frame().unwrap();
    leaf_frame.complete(&leaf, Ok(())).unwrap();
    child_frame.complete(&child, Ok(())).unwrap();
    parent_frame.complete(&parent, Ok(())).unwrap();
    runtime.pause_profiler_collector().unwrap();
    let unindexed = futures::executor::block_on(runtime.snapshot_stopped_profiler()).unwrap();
    assert_eq!(unindexed.functions().len(), 1);
    assert_eq!(unindexed.history()[0].function, None);
    assert!(unindexed.edges().is_empty());
    let relations =
        futures::executor::block_on(unindexed.project_observed_function_relations(&runtime, 0))
            .unwrap();
    assert_eq!(
        (relations.observed_parents, relations.observed_children),
        (0, 0)
    );
    assert_eq!(relations.unidentified_direct_parent_calls, 1);
    assert_eq!(relations.unidentified_direct_child_calls, 1);
    assert!(relations.parents().is_none() && relations.children().is_none());
    let prerequisites = unindexed.report_prerequisites();
    assert_eq!(prerequisites.unidentified_direct_parent_calls, 1);
    assert_eq!(prerequisites.unidentified_direct_child_calls, 1);
    match futures::executor::block_on(unindexed.project_known_report_fields(&runtime)) {
        Err(error) => assert_eq!(error.identifier(), Some("RunMat:Profiler:IncompleteReport")),
        Ok(_) => panic!("a known child row cannot supply its unnamed parent's history index"),
    }
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn preparation_conflicts_and_clear_fence_old_guards_without_mutating_new_generation() {
    let runtime = runtime();
    start(&runtime, 3, 0, ProfilerHistoryMode::None);
    let before = runtime.profiler_configuration();
    assert!(matches!(
        runtime.prepare_profiler_collector(
            ProfilerCapacities {
                invocations: usize::MAX,
                history: 0,
                lines: 0
            },
            ProfilerHistoryMode::None
        ),
        Err(ProfilerCollectorError::Allocation(_))
    ));
    assert_eq!(runtime.profiler_configuration(), before);
    let staged = runtime
        .prepare_profiler_collector(
            ProfilerCapacities {
                invocations: 2,
                history: 2,
                lines: 0,
            },
            ProfilerHistoryMode::Sequence,
        )
        .unwrap();
    runtime.set_profiler_running(false).unwrap();
    assert!(matches!(
        runtime.commit_profiler_collector(staged),
        Err(ProfilerCollectorError::TransitionConflict)
    ));
    assert_eq!(runtime.profiler_configuration(), before);
    runtime.set_profiler_running(true).unwrap();
    let stale = runtime.begin_profiler_invocation(None).unwrap();
    let stale_id = stale.id();
    runtime.clear_profiler_collector().unwrap();
    assert_eq!(
        runtime.profiler_configuration(),
        before,
        "clear preserves established options"
    );
    start(&runtime, 3, 2, ProfilerHistoryMode::Sequence);
    assert!(matches!(
        runtime.begin_profiler_invocation(Some(stale_id)),
        Err(ProfilerCollectorError::InvalidParent)
    ));
    let fresh = runtime.begin_profiler_invocation(None).unwrap();
    assert_ne!(stale_id, fresh.id());
    assert!(matches!(
        stale.finish(&runtime),
        Err(ProfilerCollectorError::TransitionConflict)
    ));
    assert_eq!(runtime.profiler_collector_status().unwrap().fault, None);
    fresh.finish(&runtime).unwrap();
    assert_eq!(runtime.profiler_collector_status().unwrap().history, 2);
    assert!(runtime
        .state()
        .profiler
        .borrow()
        .collector
        .as_ref()
        .unwrap()
        .history
        .iter()
        .all(|event| event.timestamp.is_none()));

    // A host may cancel while selecting the original physical clock. The
    // sample itself remains sealed and genuine; only selection is injected.
    struct CancelOnSelection {
        delegate: Rc<dyn super::super::RuntimeTimingService>,
        cancellation: runmat_execution::cancellation::CancellationSource,
        calls: std::cell::Cell<usize>,
        cancel_at: usize,
    }
    impl super::super::RuntimeTimingService for CancelOnSelection {
        fn physical_observation_clock(
            &self,
            mode: RuntimeObservationClockMode,
        ) -> Option<RuntimePhysicalObservationClock> {
            let calls = self.calls.get() + 1;
            self.calls.set(calls);
            if calls == self.cancel_at {
                self.cancellation
                    .cancel(runmat_execution::CancellationReason::User);
            }
            self.delegate.physical_observation_clock(mode)
        }
        fn monotonic_elapsed(&self) -> Duration {
            self.delegate.monotonic_elapsed()
        }
        fn wall_time_since_epoch(&self) -> Duration {
            self.delegate.wall_time_since_epoch()
        }
        fn local_datetime_to_instant(
            &self,
            local: chrono::NaiveDateTime,
        ) -> Option<super::super::RuntimeCalendarInstant> {
            self.delegate.local_datetime_to_instant(local)
        }
        fn local_datetime_at_instant(
            &self,
            instant: super::super::RuntimeCalendarInstant,
        ) -> Option<chrono::NaiveDateTime> {
            self.delegate.local_datetime_at_instant(instant)
        }
        fn process_cpu_seconds(&self) -> Option<f64> {
            self.delegate.process_cpu_seconds()
        }
        fn sleep(
            &self,
            duration: Duration,
        ) -> super::super::RuntimeServiceFuture<Result<(), crate::RuntimeError>> {
            self.delegate.sleep(duration)
        }
    }
    for (tokens, live, cancel_at) in [
        (&["resume"][..], false, 1),
        (&["resume", "-historysize", "4"][..], false, 1),
        (&["on"][..], true, 2),
    ] {
        let cancellation = runmat_execution::cancellation::CancellationSource::new();
        let runtime = self::runtime().with_cancellation_token(cancellation.token());
        let budget = ProfilerControlBudget {
            invocations: 3,
            lines: 0,
            maximum_history: 4,
        };
        runtime.install_profiler_control_budget(budget).unwrap();
        start(&runtime, 3, 2, ProfilerHistoryMode::Sequence);
        let (active, frame) = runtime.clone().enter_unidentified_profiler_frame().unwrap();
        let frame = if live {
            Some(frame)
        } else {
            frame.complete(&active, Ok(())).unwrap();
            runtime.pause_profiler_collector().unwrap();
            None
        };
        let revision = runtime.state().profiler.borrow().revision;
        let generation = runtime.state().profiler.borrow().generation;
        let before = runtime.profiler_collector_status().unwrap();
        let ports = runtime
            .service_ports()
            .clone()
            .with_timing(Rc::new(CancelOnSelection {
                delegate: runtime.service_ports().timing().unwrap().clone(),
                cancellation,
                calls: std::cell::Cell::new(0),
                cancel_at,
            }));
        let selected = runtime.clone().with_service_ports(ports);
        assert!(matches!(
            futures::executor::block_on(
                selected.control_profiler(ProfilerControlRequest::parse(tokens).unwrap(), budget)
            ),
            Err(ProfilerCollectorError::Cancelled)
        ));
        let after = runtime.profiler_collector_status().unwrap();
        assert_eq!(
            (
                after.running,
                after.active,
                after.completed,
                after.history,
                after.fault
            ),
            (
                before.running,
                before.active,
                before.completed,
                before.history,
                None
            )
        );
        assert_eq!(runtime.profiler_control_status().options.history_size, 2);
        assert_eq!(runtime.profiler_configuration().unwrap().0.history, 2);
        assert_eq!(runtime.state().profiler.borrow().revision, revision);
        assert_eq!(runtime.state().profiler.borrow().generation, generation);
        runtime.clear_profiler_collector().unwrap();
        drop(frame);
    }
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn sessions_reject_foreign_parent_tokens_and_abandoned_guards_never_fabricate_exit() {
    let first = runtime();
    let second = runtime();
    start(&first, 2, 2, ProfilerHistoryMode::Sequence);
    start(&second, 2, 2, ProfilerHistoryMode::Sequence);
    let guard = first.begin_profiler_invocation(None).unwrap();
    assert!(matches!(
        second.begin_profiler_invocation(Some(guard.id())),
        Err(ProfilerCollectorError::InvalidParent)
    ));
    drop(guard);
    let status = first.profiler_collector_status().unwrap();
    assert_eq!(status.fault, Some(ProfilerFault::Abandoned));
    assert!(!status.running);
    assert_eq!(status.history, 1);
    assert!(matches!(
        first.set_profiler_running(true),
        Err(ProfilerCollectorError::Invalidated)
    ));
    second
        .begin_profiler_invocation(None)
        .unwrap()
        .finish(&second)
        .unwrap();
    assert_eq!(second.profiler_collector_status().unwrap().fault, None);
    let live = second.begin_profiler_invocation(None).unwrap();
    let weak = Rc::downgrade(second.state());
    // This internal test retains no RuntimeContext in the invocation guard.
    drop(second);
    assert!(weak.upgrade().is_none());
    drop(live);
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn invocation_capacity_exhaustion_is_a_fault_not_silent_history_truncation() {
    let runtime = runtime();
    start(&runtime, 1, 0, ProfilerHistoryMode::None);
    runtime
        .begin_profiler_invocation(None)
        .unwrap()
        .finish(&runtime)
        .unwrap();
    assert!(matches!(
        runtime.begin_profiler_invocation(None),
        Err(ProfilerCollectorError::CapacityExhausted)
    ));
    let status = runtime.profiler_collector_status().unwrap();
    assert_eq!(status.fault, Some(ProfilerFault::Capacity));
    assert!(!status.history_truncated);
}

#[cfg(not(target_arch = "wasm32"))]
fn line_frame(
    capacity: usize,
) -> (
    RuntimeContext,
    RuntimeProfilerFrame,
    std::sync::Arc<runmat_value::FunctionDefinitionOwner>,
) {
    line_frame_with_policy(capacity, false)
}

#[cfg(not(target_arch = "wasm32"))]
fn line_frame_with_policy(
    capacity: usize,
    selected: bool,
) -> (
    RuntimeContext,
    RuntimeProfilerFrame,
    std::sync::Arc<runmat_value::FunctionDefinitionOwner>,
) {
    use runmat_execution::{Digest, ExecutableSourceMapV2, ExecutableSourceRecordV2};
    use runmat_types::ProgramSourceId;
    let text = "a=1;\nb=2;";
    let map = ExecutableSourceMapV2::new(vec![ExecutableSourceRecordV2 {
        source_id: ProgramSourceId(0),
        owner_identity: "profiler fixture".into(),
        relative_path: "line.m".into(),
        content_revision: Digest::sha256(text.as_bytes()),
        display_name: "line.m".into(),
        text: text.into(),
    }])
    .unwrap();
    let runtime = crate::source_context::bind_portable_source_map_v2(runtime(), &map).unwrap();
    if selected {
        runtime
            .install_profiler_control_budget(ProfilerControlBudget {
                invocations: 4,
                lines: capacity,
                maximum_history: 4,
            })
            .unwrap();
    }
    let owner = crate::source_context::SelectedProgramSourceOwner::capture(&runtime, &map).unwrap();
    let reference = runtime.program_source_ref(ProgramSourceId(0)).unwrap();
    let prepared = runtime
        .prepare_profiler_collector(
            ProfilerCapacities {
                invocations: if selected { 4 } else { 2 },
                history: 0,
                lines: capacity,
            },
            ProfilerHistoryMode::None,
        )
        .unwrap();
    runtime.commit_profiler_collector(prepared).unwrap();
    let definition = std::sync::Arc::new(runmat_value::FunctionDefinitionOwner::default());
    let lease = runmat_value::FunctionDefinitionOwner::issue(&definition, 1);
    let (runtime, frame) = runtime
        .enter_semantic_profiler_frame(lease, Some((owner, reference)))
        .unwrap();
    (runtime, frame, definition)
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn selected_live_controls_separate_stop_intervals_and_retire_old_frame_and_line_owners() {
    use futures::executor::block_on;
    let (outer, outer_frame, definition) = line_frame_with_policy(2, true);
    outer.profiler_install_line_sites(&definition);
    assert!(outer
        .profiler_begin_line_instruction(
            &definition,
            0,
            ProfilerLineInstructionSite::StatementEntry((0, 4))
        )
        .unwrap());
    let (inner, inner_frame) = outer.clone().enter_unidentified_profiler_frame().unwrap();
    assert!(
        matches!(
            outer.pause_profiler_collector(),
            Err(ProfilerCollectorError::ActiveInvocations)
        ),
        "raw embedding pause keeps its existing contract"
    );
    let stopped = inner.stop_selected_profiler_at_control_boundary().unwrap();
    assert_eq!((stopped.stopped_invocations, stopped.stopped_lines), (2, 1));
    let status = outer.profiler_collector_status().unwrap();
    assert_eq!(
        (
            status.active,
            status.completed,
            status.control_stopped,
            status.open_lines,
            status.abandoned_lines
        ),
        (0, 0, 2, 0, 0)
    );
    assert_eq!(status.fault, None);
    outer.profiler_finish_line_instruction(false).unwrap();
    let line = outer.profiler_line_observation(0).unwrap();
    assert_eq!(line.instructions(), Some((1, 0, 0)));
    assert_eq!(
        line.statement_evidence(),
        Some(ProfilerStatementLineEvidence {
            entries: 1,
            instructions_started: 1,
            ..ProfilerStatementLineEvidence::default()
        })
    );
    assert_eq!(line.control_stopped_instructions(), Some(1));
    let budget = outer.profiler_control_budget().unwrap();
    let ProfilerControlResult::Info(snapshot) =
        block_on(inner.control_profiler(ProfilerControlRequest::parse(&["info"]).unwrap(), budget))
            .unwrap()
    else {
        panic!("stopped snapshot")
    };
    assert_eq!(snapshot.invocations().len(), 2);
    assert!(snapshot
        .invocations()
        .iter()
        .all(|entry| entry.completed_elapsed.is_none() && entry.control_stopped_elapsed.is_some()));
    let a = snapshot.invocations()[0].control_stopped_elapsed.unwrap();
    let b = snapshot.invocations()[1].control_stopped_elapsed.unwrap();
    assert!(a >= b, "nested intervals use the same real end observation");
    assert_eq!(snapshot.functions()[0].completed, 0);
    assert_eq!(snapshot.functions()[0].control_stopped_calls, 1);
    assert_eq!(snapshot.functions()[0].control_stopped_elapsed, a);
    assert_eq!(
        snapshot.functions()[0].observed_line_coverage(),
        &ProfilerFunctionLineCoverage {
            calls_with_line_sites: 1,
            mapped_instructions_started: 1,
            mapped_instructions_control_stopped: 1,
            ..ProfilerFunctionLineCoverage::default()
        }
    );
    let mut retained = snapshot.lines_for_function(0);
    assert_eq!(
        retained.next().unwrap().control_stopped_elapsed(),
        line.control_stopped_elapsed()
    );
    assert!(retained.next().is_none());
    assert!(snapshot.lines_for_function(1).next().is_none());
    block_on(inner.control_profiler(ProfilerControlRequest::parse(&["resume"]).unwrap(), budget))
        .unwrap();
    let (fresh, fresh_frame) = inner.clone().enter_unidentified_profiler_frame().unwrap();
    assert_eq!(outer_frame.complete(&outer, Ok(1)).unwrap(), 1);
    assert_eq!(inner_frame.complete(&inner, Ok(2)).unwrap(), 2);
    assert_eq!(outer.profiler_collector_status().unwrap().active, 1);
    assert_eq!(outer.profiler_collector_status().unwrap().completed, 0);
    block_on(fresh.control_profiler(ProfilerControlRequest::parse(&["on"]).unwrap(), budget))
        .unwrap();
    assert_eq!(fresh_frame.complete(&fresh, Ok(3)).unwrap(), 3);
    outer.profiler_finish_line_instruction(false).unwrap();
    assert_eq!(
        outer.profiler_collector_status().unwrap().invocations,
        0,
        "On cannot infer elapsed observations before its call"
    );
    let (new, new_frame) = inner.clone().enter_unidentified_profiler_frame().unwrap();
    new_frame.complete(&new, Ok(())).unwrap();
    let status = outer.profiler_collector_status().unwrap();
    assert_eq!(
        (
            status.invocations,
            status.completed,
            status.control_stopped,
            status.parented
        ),
        (1, 1, 0, 0)
    );
    assert!(
        matches!(
            new.begin_profiler_invocation(new.profiler_parent),
            Err(ProfilerCollectorError::InvalidParent)
        ),
        "a completed body cannot authorize a new child observation"
    );
    // The retained pre-On context has a retired generation, so the selected
    // frame owner admits a fresh root rather than an inactive parent.
    let (pending, pending_frame) = inner.clone().enter_unidentified_profiler_frame().unwrap();
    block_on(pending.control_profiler(ProfilerControlRequest::parse(&["off"]).unwrap(), budget))
        .unwrap();
    drop(pending_frame);
    let status = outer.profiler_collector_status().unwrap();
    assert!(!status.running);
    assert_eq!(
        (status.active, status.completed, status.control_stopped),
        (0, 1, 1)
    );
    assert_eq!(
        status.fault, None,
        "dropping a stopped frame is not abandonment"
    );
    assert_eq!(
        snapshot.status.control_stopped, 2,
        "prior stop evidence stays immutable"
    );
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn pending_line_interval_is_unsettled_after_drop_not_a_zero_duration_exit() {
    use std::future::Future;
    let (runtime, frame, definition) = line_frame(2);
    let observer = runtime.clone();
    let mut pending = Box::pin(async move {
        assert!(runtime
            .profiler_begin_line_instruction(
                &definition,
                0,
                ProfilerLineInstructionSite::StatementEntry((0, 4))
            )
            .unwrap());
        futures::future::pending::<()>().await;
        runtime.profiler_finish_line_instruction(false).unwrap();
        frame.complete(&runtime, Ok(()))
    });
    let mut context = std::task::Context::from_waker(futures::task::noop_waker_ref());
    assert!(pending.as_mut().poll(&mut context).is_pending());
    assert_eq!(observer.profiler_collector_status().unwrap().open_lines, 1);
    drop(pending);
    let status = observer.profiler_collector_status().unwrap();
    assert_eq!(
        (status.completed, status.open_lines, status.abandoned_lines),
        (0, 0, 1)
    );
    assert_eq!(status.fault, Some(ProfilerFault::Abandoned));
    let row = observer.profiler_line_observation(0).unwrap();
    assert_eq!(row.instructions(), Some((1, 0, 0)));
    assert_eq!(row.statement_evidence().unwrap().instructions_completed, 0);
    observer.clear_profiler_collector().unwrap();
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn line_backing_does_not_grow_and_exceptional_instruction_exit_is_measured() {
    let (runtime, frame, definition) = line_frame(1);
    runtime
        .profiler_begin_line_instruction(
            &definition,
            0,
            ProfilerLineInstructionSite::StatementEntry((0, 4)),
        )
        .unwrap();
    runtime.profiler_finish_line_instruction(true).unwrap();
    assert_eq!(
        runtime.profiler_line_observation(0).unwrap().instructions(),
        Some((1, 1, 1))
    );
    assert!(runtime
        .profiler_begin_line_instruction(
            &definition,
            1,
            ProfilerLineInstructionSite::StatementEntry((5, 9))
        )
        .is_err());
    assert_eq!(runtime.profiler_collector_status().unwrap().line_records, 1);
    assert_eq!(
        runtime.profiler_collector_status().unwrap().fault,
        Some(ProfilerFault::Capacity)
    );
    drop(frame);
    runtime.clear_profiler_collector().unwrap();

    let (selected, frame, definition) = line_frame_with_policy(1, true);
    assert!(selected
        .profiler_begin_line_instruction(
            &definition,
            0,
            ProfilerLineInstructionSite::StatementEntry((0, 4))
        )
        .unwrap());
    selected.profiler_finish_line_instruction(false).unwrap();
    assert!(!selected
        .profiler_begin_line_instruction(
            &definition,
            1,
            ProfilerLineInstructionSite::StatementEntry((5, 9))
        )
        .unwrap());
    assert_eq!(frame.complete(&selected, Ok(23)).unwrap(), 23);
    let status = selected.profiler_collector_status().unwrap();
    assert_eq!(status.truncated_by, Some(ProfilerTruncatedBy::Lines));
    assert_eq!(
        (status.active, status.completed, status.line_records),
        (0, 0, 1)
    );
    assert!(status.fault.is_none());
    assert!(matches!(
        selected.resume_profiler_collector(),
        Err(ProfilerCollectorError::CapacityExhausted)
    ));
}
