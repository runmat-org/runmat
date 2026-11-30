use std::rc::Rc;

use runmat_execution::{cancellation::CancellationSource, CancellationReason};
use runmat_value::{
    ExactHostAllocationPermit, ExactHostTensor2dAllocation, NumericDType, NumericScalar, Value,
};

use super::*;
use crate::context::host_effect::ManagedHostEffectLedger;
use crate::context::{
    ParallelCapability, RuntimeContext, RuntimeParallelResources, RuntimeParallelService,
    RuntimeServicePorts,
};

struct ManagedParallel(ManagedHostEffectLedger);

struct StaleReportedParallel(ManagedHostEffectLedger, u64);

impl RuntimeParallelService for StaleReportedParallel {
    fn supports(&self, _: ParallelCapability) -> bool {
        false
    }

    fn placement_resources(&self) -> RuntimeParallelResources {
        RuntimeParallelResources {
            memory_available_bytes: Some(self.0.snapshot().free_bytes()),
            epoch: self.1,
            ..RuntimeParallelResources::default()
        }
    }

    fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
        Some(self.0.clone())
    }
}

impl RuntimeParallelService for ManagedParallel {
    fn supports(&self, _: ParallelCapability) -> bool {
        false
    }

    fn placement_resources(&self) -> RuntimeParallelResources {
        let snapshot = self.0.snapshot();
        RuntimeParallelResources {
            memory_available_bytes: Some(snapshot.free_bytes()),
            epoch: snapshot.epoch,
            ..RuntimeParallelResources::default()
        }
    }

    fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
        Some(self.0.clone())
    }
}

#[test]
fn finite_cpu_worker_gpu_count_publishes_and_retires_its_exact_empty_indices() {
    use runmat_execution::identity::{AttemptId, ExecutionScopeId, PoolId, TaskId, WorkerId};
    let ledger = ManagedHostEffectLedger::new(65_536);
    let context = runtime(
        RuntimeServicePorts::default().with_parallel(Rc::new(ManagedParallel(ledger.clone()))),
    );
    let _assignment =
        context.enter_execution_assignment(Some(runmat_execution::ProgramExecutionAssignment {
            scope_id: ExecutionScopeId::derive(&[b"finite CPU worker"]),
            pool_id: PoolId::derive(&[b"pool"]),
            task_id: TaskId::derive(&[b"task"]),
            attempt_id: AttemptId::derive(&[b"attempt"]),
            worker_id: WorkerId::derive(&[b"worker"]),
            backend: runmat_execution::PoolBackend::LocalProcesses,
            resources: Default::default(),
        }));
    let baseline = ledger.snapshot().live_reserved_bytes;
    let outputs =
        futures::executor::block_on(crate::call_builtin_sequence_async_with_outputs_in_context(
            &context,
            "gpuDeviceCount",
            &[Value::from("available")],
            2,
        ))
        .unwrap();
    let [Value::Num(count), Value::Tensor(indices)] = outputs.value().as_slice() else {
        panic!("expected a count and an index row");
    };
    assert_eq!(*count, 0.0);
    assert_eq!(indices.shape(), &[1, 0]);
    assert_eq!(indices.numeric_dtype(), runmat_value::NumericDType::F64);
    assert!(ledger.snapshot().live_reserved_bytes > baseline);
    drop(outputs);
    assert_eq!(ledger.snapshot().live_reserved_bytes, baseline);
}

#[test]
fn finite_case_insensitive_count_uses_measured_literal_workspace() {
    use runmat_value::{CellArray, CharArray, ObjectArray, StringArray};

    let ledger = ManagedHostEffectLedger::new(65_536);
    let context = runtime(
        RuntimeServicePorts::default().with_parallel(Rc::new(ManagedParallel(ledger.clone()))),
    );
    let baseline = ledger.snapshot().live_reserved_bytes;
    let invoke = |name, args: &[Value]| {
        futures::executor::block_on(crate::call_builtin_sequence_async_with_outputs_in_context(
            &context, name, args, 1,
        ))
    };
    for (text, pattern, count) in [
        ("KkK-ss", "k", 3.0),
        ("aaaB-aaaab-AAAAB", "aAb", 3.0),
        ("🍀Kſks-Kſ", "ks", 3.0),
        ("a🙂", "", 3.0),
    ] {
        let outputs = invoke(
            "count",
            &[
                Value::from(text),
                Value::from(pattern),
                Value::from("IgnoreCase"),
                Value::Bool(true),
            ],
        )
        .unwrap();
        assert_eq!(outputs.value().as_slice(), &[Value::Num(count)]);
        drop(outputs);
        assert_eq!(ledger.snapshot().live_reserved_bytes, baseline);
    }

    let char_cells = |text: &[&str], rows, columns| {
        Value::Cell(
            CellArray::new(
                text.iter()
                    .map(|text| Value::CharArray(CharArray::new_row(text)))
                    .collect(),
                rows,
                columns,
            )
            .unwrap(),
        )
    };
    let output = invoke(
        "count",
        &[
            char_cells(&["KsRED", "blue", "ks-ks", ""], 2, 2),
            char_cells(&["ks", "red"], 1, 2),
            Value::CharArray(CharArray::new_row("IgnoreCase")),
            Value::Bool(true),
        ],
    )
    .unwrap();
    let [Value::Tensor(counts)] = output.value().as_slice() else {
        panic!("expected the two-dimensional count array")
    };
    assert_eq!(counts.shape(), &[2, 2]);
    assert_eq!(counts.as_f64_slice(), Some(&[2.0, 2.0, 0.0, 0.0][..]));
    assert!(ledger.snapshot().live_reserved_bytes > baseline);
    drop(output);
    assert_eq!(ledger.snapshot().live_reserved_bytes, baseline);

    for (subj, arms) in [
        ("aaaa", ["a", "aa"]),
        ("aaaa", ["aa", "a"]),
        ("🙂aa", ["a", ""]),
        ("🙂aa", ["", "aa"]),
    ] {
        let ordinary = runtime(RuntimeServicePorts::default());
        let patterns = Value::StringArray(
            StringArray::new(arms.into_iter().map(Into::into).collect(), vec![2, 1]).unwrap(),
        );
        let args = [Value::from(subj), patterns];
        let expected = futures::executor::block_on(
            crate::call_builtin_sequence_async_with_outputs_in_context(
                &ordinary, "count", &args, 1,
            ),
        )
        .unwrap();
        let actual = invoke("count", &args).unwrap();
        assert_eq!(actual.value().as_slice(), expected.value().as_slice());
        drop(actual);
        assert_eq!(ledger.snapshot().live_reserved_bytes, baseline);
    }

    {
        let literal = invoke("pattern", &[Value::from("X")]).unwrap();
        let digit_run = invoke("digitsPattern", &[Value::Num(1.0), Value::Num(2.0)]).unwrap();
        let elements = [literal.value().as_slice(), digit_run.value().as_slice()].concat();
        let class = runmat_types::standard::PATTERN.display_name();
        let alternatives = Value::ObjectArray(ObjectArray::row(class, elements).unwrap());
        assert_eq!(
            invoke(
                "count",
                &[
                    Value::from("x ٣٤5 - 6 X"),
                    alternatives,
                    Value::from("IgnoreCase"),
                    Value::Bool(true)
                ]
            )
            .unwrap()
            .value()
            .as_slice(),
            &[Value::Num(5.0)]
        );

        let composed = futures::executor::block_on(
            crate::builtins::strings::core::pattern::pattern_plus_builtin(
                Some(context.clone()),
                digit_run.value().as_slice()[0].clone(),
                Value::from("2"),
            ),
        )
        .unwrap();
        assert_eq!(
            invoke("count", &[Value::from("١2 / 2"), composed])
                .unwrap()
                .value()
                .as_slice(),
            &[Value::Num(1.0)]
        );
    }
    assert_eq!(ledger.snapshot().live_reserved_bytes, baseline);

    // A typed prefix can match at every digit while its suffix never matches.
    // The work bound proves the finite matcher does not rescan that run per
    // position. Later rows also prove that each subject resets its cursors.
    {
        use crate::execution::{CpuCooperationPolicy, RuntimeExecutionService};
        use std::{
            num::NonZeroU64,
            sync::atomic::{AtomicUsize, Ordering},
        };

        static TURNS: AtomicUsize = AtomicUsize::new(0);
        let native_digits = invoke("digitsPattern", &[]).unwrap();
        let plus = |left, right| {
            futures::executor::block_on(
                crate::builtins::strings::core::pattern::pattern_plus_builtin(
                    Some(context.clone()),
                    left,
                    right,
                ),
            )
            .unwrap()
        };
        let pattern = plus(
            plus(
                Value::from("11"),
                native_digits.value().as_slice()[0].clone(),
            ),
            Value::from("1X"),
        );
        let args = [
            Value::StringArray(
                StringArray::new(
                    vec!["1".repeat(4096), "1111X 11111X".into(), "11111X".into()],
                    vec![3, 1],
                )
                .unwrap(),
            ),
            pattern,
        ];
        let execution = RuntimeExecutionService::new().with_cpu_task_turn(
            CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(256).unwrap()),
            || {
                TURNS.fetch_add(1, Ordering::Relaxed);
                Box::pin(async { Ok(()) })
            },
        );
        let finite = RuntimeContext::new(Rc::new(execution)).with_service_ports(
            RuntimeServicePorts::default().with_parallel(Rc::new(ManagedParallel(ledger.clone()))),
        );
        let ordinary = runtime(RuntimeServicePorts::default());
        let count_in = |runtime| {
            futures::executor::block_on(crate::call_builtin_sequence_async_with_outputs_in_context(
                runtime, "count", &args, 1,
            ))
            .unwrap()
        };
        TURNS.store(0, Ordering::Relaxed);
        let actual = count_in(&finite);
        let expected = count_in(&ordinary);
        let [Value::Tensor(counts)] = actual.value().as_slice() else {
            panic!("expected a count column")
        };
        assert_eq!(counts.shape(), &[3, 1]);
        assert_eq!(counts.as_f64_slice(), Some(&[0.0, 2.0, 1.0][..]));
        assert_eq!(actual.value().as_slice(), expected.value().as_slice());
        assert!((1..=200).contains(&TURNS.load(Ordering::Relaxed)));
    }
    assert_eq!(ledger.snapshot().live_reserved_bytes, baseline);

    // count admits the shared regex owner's scratch peak in finite sessions;
    // a denied admission is count's allocation failure (strings/search/count.rs).
    let regex = crate::builtins::strings::core::compat::pattern_object(r"\p{L}+");
    assert_eq!(
        invoke("count", &[Value::from("word"), regex])
            .unwrap_err()
            .identifier(),
        // General regular expressions are funded through the shared regex
        // owner in finite sessions; this scratch peak exceeds the ledger.
        Some("RunMat:count:AllocationFailed")
    );
    assert_eq!(ledger.snapshot().live_reserved_bytes, baseline);

    let output = invoke(
        "count",
        &[
            Value::StringArray(StringArray::new(Vec::new(), vec![2, 0, 3]).unwrap()),
            Value::StringArray(StringArray::new(Vec::new(), vec![0, 1]).unwrap()),
        ],
    )
    .unwrap();
    assert!(
        matches!(output.value().as_slice(), [Value::Tensor(result)] if result.shape() == [2, 0, 3])
    );
    drop(output);
    assert_eq!(ledger.snapshot().live_reserved_bytes, baseline);
}

#[cfg(feature = "plot-core")]
#[test]
fn finite_app_data_keeps_atomic_value_and_refunds_on_close() {
    use crate::builtins::plotting::state;
    use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
    use crate::{
        call_builtin_async_with_outputs_in_context,
        call_builtin_sequence_async_with_outputs_in_context,
    };
    use futures::executor::block_on;

    let _registry = lock_plot_registry();
    ensure_plot_test_env();
    const LIMIT: u64 = 65_536;
    let ledger = ManagedHostEffectLedger::new(LIMIT);
    let context = runtime(
        RuntimeServicePorts::default().with_parallel(Rc::new(ManagedParallel(ledger.clone()))),
    );
    let figure = state::FigureHandle::from(209_019);
    state::select_figure(figure);
    let object = Value::Num(f64::from(figure.as_u32()));
    let field = Value::string("payload");
    let write = |value| {
        block_on(call_builtin_sequence_async_with_outputs_in_context(
            &context,
            "setappdata",
            &[object.clone(), field.clone(), Value::Bool(value)],
            0,
        ))
    };
    let read = || {
        block_on(call_builtin_async_with_outputs_in_context(
            &context,
            "getappdata",
            &[object.clone(), field.clone()],
            1,
        ))
    };

    assert!(write(true).unwrap().is_empty());
    let used = ledger.snapshot().live_reserved_bytes;
    assert!(used > 0);
    assert_eq!(context.state().graphics_values.borrow().len(), 1);
    {
        let captured = CapturedHostAllocation::capture(&context).unwrap();
        let plan = HostAllocationPlan::new(0, ledger.snapshot().free_bytes()).unwrap();
        let held = captured.admit(&context, plan).unwrap().unwrap();
        let full = ledger.snapshot().live_reserved_bytes;
        assert!(write(false).is_err());
        assert_eq!(context.state().graphics_values.borrow().len(), 1);
        assert_eq!(ledger.snapshot().live_reserved_bytes, full);
        drop(held);
    }
    assert_eq!(ledger.snapshot().live_reserved_bytes, used);
    assert!(matches!(&*read().unwrap(), Value::Bool(true)));
    {
        let peer = runtime(
            RuntimeServicePorts::default().with_parallel(Rc::new(ManagedParallel(ledger.clone()))),
        );
        let missing = block_on(call_builtin_async_with_outputs_in_context(
            &peer,
            "getappdata",
            &[object.clone(), field.clone()],
            1,
        ))
        .unwrap();
        assert!(matches!(&*missing, Value::Tensor(tensor) if tensor.shape() == [0, 0]));
        assert!(
            block_on(call_builtin_sequence_async_with_outputs_in_context(
                &peer,
                "setappdata",
                &[object.clone(), field.clone(), Value::Bool(false)],
                0,
            ))
            .is_err()
        );
        assert!(matches!(&*read().unwrap(), Value::Bool(true)));
    }
    {
        let result = block_on(call_builtin_async_with_outputs_in_context(
            &context,
            "getappdata",
            std::slice::from_ref(&object),
            1,
        ))
        .unwrap();
        let Value::Struct(fields) = &*result else {
            panic!("expected scalar struct")
        };
        assert!(matches!(
            fields.fields.get("payload"),
            Some(Value::Bool(true))
        ));
        assert!(ledger.snapshot().live_reserved_bytes > used);
    }
    assert_eq!(ledger.snapshot().live_reserved_bytes, used);

    assert!(write(false).unwrap().is_empty());
    assert_eq!(context.state().graphics_values.borrow().len(), 1);
    assert!(matches!(&*read().unwrap(), Value::Bool(false)));
    assert_eq!(ledger.snapshot().live_reserved_bytes, used);
    block_on(context.scope(async { state::close_figure(Some(figure)).unwrap() }));
    assert!(context.state().graphics_values.borrow().is_empty());
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);

    // Create genuine classic native handles through the normal language
    // producers. Their original chart allocations are independent of the
    // finite policy used for application data.
    let producer = runtime(RuntimeServicePorts::default());
    let make_axes_and_line = || {
        state::select_figure(figure);
        let axes = block_on(call_builtin_async_with_outputs_in_context(
            &producer,
            "axes",
            std::slice::from_ref(&object),
            1,
        ))
        .unwrap();
        let chart = block_on(call_builtin_async_with_outputs_in_context(
            &producer,
            "line",
            &[
                axes.value().clone(),
                Value::Tensor(runmat_value::Tensor::new(vec![0.0, 1.0], vec![1, 2]).unwrap()),
                Value::Tensor(runmat_value::Tensor::new(vec![2.0, 3.0], vec![1, 2]).unwrap()),
            ],
            1,
        ))
        .unwrap();
        [axes.value().clone(), chart.value().clone()]
    };
    let former = make_axes_and_line();
    let coordinates = Value::Num((u64::from(figure.as_u32()) << 20) as f64);
    assert!(
        block_on(call_builtin_sequence_async_with_outputs_in_context(
            &context,
            "setappdata",
            &[coordinates, field.clone(), Value::Bool(true)],
            0,
        ))
        .is_err(),
        "an unissued axes coordinate must not mint authority"
    );
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    for (index, receiver) in former.iter().enumerate() {
        let value = Value::Int(runmat_value::IntValue::U64(u64::MAX - index as u64));
        assert!(
            block_on(call_builtin_sequence_async_with_outputs_in_context(
                &context,
                "setappdata",
                &[receiver.clone(), field.clone(), value.clone()],
                0,
            ))
            .unwrap()
            .is_empty()
        );
        let named = block_on(call_builtin_async_with_outputs_in_context(
            &context,
            "getappdata",
            &[receiver.clone(), field.clone()],
            1,
        ))
        .unwrap();
        let aggregate = block_on(call_builtin_async_with_outputs_in_context(
            &context,
            "getappdata",
            std::slice::from_ref(receiver),
            1,
        ))
        .unwrap();
        let Value::Struct(fields) = &*aggregate else {
            panic!("expected scalar struct")
        };
        assert_eq!(named.value(), &value);
        assert_eq!(fields.fields.get("payload"), Some(&value));
    }
    assert_eq!(context.state().graphics_values.borrow().len(), 2);
    block_on(context.scope(async { state::reset_plot_state() }));
    assert!(context.state().graphics_values.borrow().is_empty());
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    let replacement = make_axes_and_line();
    for (receiver, former) in replacement.iter().zip(&former) {
        assert_ne!(receiver, former, "registry reset reissued a public alias");
        assert!(
            block_on(call_builtin_async_with_outputs_in_context(
                &context,
                "getappdata",
                &[former.clone(), field.clone()],
                1,
            ))
            .is_err(),
            "a former alias resolved to a replacement"
        );
        let missing = block_on(call_builtin_async_with_outputs_in_context(
            &context,
            "getappdata",
            &[receiver.clone(), field.clone()],
            1,
        ))
        .unwrap();
        assert!(matches!(&*missing, Value::Tensor(tensor) if tensor.shape() == [0, 0]));
    }
    block_on(context.scope(async { state::close_figure(Some(figure)).unwrap() }));
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);

    // A terminal session may leave a Figure alive for another session.
    // Both its root fields and its own fields on that Figure must refund;
    // the peer's independently admitted fields must remain untouched.
    state::select_figure(figure);
    let graphics_root = Value::Num(0.0);
    let terminal_name = Value::string("terminal");
    let write_owned = |owner: &RuntimeContext, target: &Value, name: &Value, scalar| {
        block_on(call_builtin_sequence_async_with_outputs_in_context(
            owner,
            "setappdata",
            &[target.clone(), name.clone(), Value::Num(scalar)],
            0,
        ))
        .unwrap()
    };
    write_owned(&context, &graphics_root, &terminal_name, 7.0);
    write_owned(&context, &object, &field, 8.0);
    let survivor_bytes = ledger.snapshot().live_reserved_bytes;
    let terminal_ledger = ManagedHostEffectLedger::new(LIMIT);
    let terminal = runtime(
        RuntimeServicePorts::default()
            .with_parallel(Rc::new(ManagedParallel(terminal_ledger.clone()))),
    );
    write_owned(&terminal, &graphics_root, &terminal_name, 92.0);
    write_owned(&terminal, &object, &terminal_name, 93.0);
    assert!(terminal_ledger.snapshot().live_reserved_bytes > 0);
    drop(terminal);
    assert_eq!(terminal_ledger.snapshot().live_reserved_bytes, 0);
    assert_eq!(terminal_ledger.snapshot().live_claimed_bytes, 0);
    assert_eq!(ledger.snapshot().live_reserved_bytes, survivor_bytes);
    {
        let result = block_on(call_builtin_async_with_outputs_in_context(
            &context,
            "getappdata",
            &[graphics_root, terminal_name.clone()],
            1,
        ))
        .unwrap();
        assert_eq!(result.value(), &Value::Num(7.0));
        assert_eq!(read().unwrap().value(), &Value::Num(8.0));
    }
    write_owned(&context, &object, &terminal_name, 9.0);
    context.retire_graphics_app_data();
    assert!(state::figure_handle_exists(figure));
    assert!(
        write(true).is_err(),
        "retirement cannot be undone by a later callback"
    );
    assert!(
        read().is_err(),
        "a disposed session cannot publish a replacement read"
    );
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    block_on(context.scope(async { state::close_figure(Some(figure)).unwrap() }));
}

struct UnmanagedFinite;

#[test]
fn provider_control_admission_is_original_owner_bound_and_retained_until_last_alias() {
    use runmat_execution::resource::{ProviderHostMetadataAdmission, ProviderHostMetadataError};
    let ledger = ManagedHostEffectLedger::new(65_536);
    let context = runtime(
        RuntimeServicePorts::default().with_parallel(Rc::new(ManagedParallel(ledger.clone()))),
    );
    let admission = ProviderHostControlAdmission::capture(Some(&context))
        .unwrap()
        .unwrap();
    assert_eq!(
        ledger.snapshot().live_reserved_bytes,
        0,
        "capture grants no bytes"
    );
    let record = admission.claim_record(128).unwrap();
    let bytes = HostAllocationPlan::retained_metadata_bytes(128).unwrap();
    assert_eq!(ledger.snapshot().live_reserved_bytes, bytes);
    let alias = record.clone();
    drop(record);
    assert_eq!(ledger.snapshot().live_reserved_bytes, bytes);
    assert!(matches!(
        admission.claim_record(65_536),
        Err(ProviderHostMetadataError::ExceedsCapacity)
    ));
    assert_eq!(
        ledger.snapshot().live_reserved_bytes,
        bytes,
        "denial leaves original owner charged"
    );
    ledger.revoke();
    assert!(matches!(
        admission.claim_record(1),
        Err(ProviderHostMetadataError::StaleAuthority)
    ));
    assert_eq!(ledger.snapshot().live_reserved_bytes, bytes);
    drop(alias);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    let missing = runtime(RuntimeServicePorts::default().with_parallel(Rc::new(UnmanagedFinite)));
    assert!(matches!(
        ProviderHostControlAdmission::capture(Some(&missing)),
        Err(HostAllocationError::MissingManagedOwner)
    ));
}

#[path = "tests/sparse_indexing.rs"]
mod sparse_indexing;

impl RuntimeParallelService for UnmanagedFinite {
    fn supports(&self, _: ParallelCapability) -> bool {
        false
    }

    fn placement_resources(&self) -> RuntimeParallelResources {
        RuntimeParallelResources {
            memory_available_bytes: Some(64),
            ..RuntimeParallelResources::default()
        }
    }
}

fn runtime(ports: RuntimeServicePorts) -> RuntimeContext {
    RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(ports)
}

#[test]
fn console_text_retains_one_backing_through_clones_and_rejects_partial_formatting() {
    use crate::console::ConsoleText;

    let ledger = ManagedHostEffectLedger::new(65_536);
    let context = runtime(
        RuntimeServicePorts::default().with_parallel(Rc::new(ManagedParallel(ledger.clone()))),
    );
    let charged = ConsoleText::retained_bytes(5).unwrap();
    let receipt =
        HostAllocationReceipt::admit(Some(&context), HostAllocationPlan::new(0, charged).unwrap())
            .unwrap()
            .unwrap();
    let text =
        ConsoleText::try_initialize(5, &receipt.output_permit(&context).unwrap(), |writer| {
            writer.write_str("hello")
        })
        .unwrap();
    let shared = text.clone();
    assert_eq!(text.as_str().as_ptr(), shared.as_str().as_ptr());
    assert_eq!(text, "hello");
    assert!(shared.has_managed_backing());
    assert!(text.try_into_unbounded().is_err());
    drop(receipt);
    assert_eq!(ledger.snapshot().live_claimed_bytes, charged);
    drop(shared);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);

    let receipt =
        HostAllocationReceipt::admit(Some(&context), HostAllocationPlan::new(0, charged).unwrap())
            .unwrap()
            .unwrap();
    let failure =
        ConsoleText::try_initialize(5, &receipt.output_permit(&context).unwrap(), |writer| {
            writer.write_str("hello")?;
            // Ignoring a failed write cannot publish the earlier prefix.
            let _ = writer.write_str("!");
            Ok(())
        });
    assert!(matches!(failure, Err(HostTextError::CapacityExceeded)));
    let formatter_failure =
        ConsoleText::try_initialize(0, &receipt.output_permit(&context).unwrap(), |_| {
            Err(std::fmt::Error)
        });
    assert!(matches!(
        formatter_failure,
        Err(HostTextError::FormattingFailed)
    ));
    assert_eq!(ConsoleText::retained_bytes(0).unwrap(), 0);
    drop(receipt);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);

    for (contents, capacity) in [("short", 8192), ("", 64)] {
        let mut original = String::with_capacity(capacity);
        original.push_str(contents);
        let pointer = original.as_ptr();
        let source = ConsoleText::from(original);
        let charged = source.adoption_retained_bytes().unwrap();
        assert!(charged >= capacity as u64);
        let receipt = HostAllocationReceipt::admit(
            Some(&context),
            HostAllocationPlan::new(0, charged).unwrap(),
        )
        .unwrap()
        .unwrap();
        let adopted = source
            .try_adopt(&receipt.output_permit(&context).unwrap())
            .unwrap();
        assert_eq!(adopted.as_str(), contents);
        assert_eq!(adopted.as_str().as_ptr(), pointer);
        assert!(adopted.has_managed_backing());
        drop(receipt);
        assert_eq!(ledger.snapshot().live_claimed_bytes, charged);
        drop(adopted);
        assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    }

    let original = String::from("ordinary");
    let pointer = original.as_ptr();
    let ordinary = ConsoleText::from(original);
    assert_eq!(ordinary.as_str().as_ptr(), pointer);
    let ordinary = ordinary.try_into_unbounded().unwrap();
    assert_eq!(ordinary.as_ptr(), pointer);
}

#[test]
fn settled_scratch_handoff_respects_cancellation_and_retained_lifetime() {
    let ledger = ManagedHostEffectLedger::new_with_epoch(16, 5);
    let cancellation = CancellationSource::new();
    let context = runtime(
        RuntimeServicePorts::default().with_parallel(Rc::new(ManagedParallel(ledger.clone()))),
    )
    .with_cancellation_token(cancellation.token());
    let receipt =
        HostAllocationReceipt::admit(Some(&context), HostAllocationPlan::new(16, 0).unwrap())
            .unwrap()
            .unwrap();
    receipt
        .transfer_settled_scratch_to_output(&context, 8)
        .expect("settled capacity transfer");
    let claim = receipt
        .output_permit(&context)
        .unwrap()
        .reserve_exact(8)
        .expect("retained backing");
    assert_eq!(ledger.snapshot().live_reserved_bytes, 16);
    cancellation.cancel(CancellationReason::User);
    assert_eq!(
        receipt.transfer_settled_scratch_to_output(&context, 1),
        Err(HostAllocationError::Cancelled)
    );
    drop(receipt);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 8);
    drop(claim);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}

#[test]
fn index_planner_retains_exact_owners_and_rejects_denial_or_cancel_before_callbacks() {
    use crate::indexing::plan::{
        build_expr_index_plan_in_context, build_index_plan_in_context, ExprPlanSpec,
    };
    use crate::indexing::selectors::SliceSelector;
    use crate::indexing::EndExpr;
    use std::cell::Cell;

    let ledger = ManagedHostEffectLedger::new(65_536);
    let context = runtime(
        RuntimeServicePorts::default().with_parallel(Rc::new(ManagedParallel(ledger.clone()))),
    );
    let plan = build_index_plan_in_context(
        &context,
        &[SliceSelector::Colon, SliceSelector::Scalar(2)],
        2,
        &[3, 4],
    )
    .unwrap();
    assert_eq!(plan.indices, vec![3, 4, 5]);
    assert_eq!(plan.output_shape, vec![3, 1]);
    assert!(plan.indices.is_exact());
    assert!(
        plan.output_shape.is_admitted()
            && plan.selection_lengths.is_admitted()
            && plan.base_shape.is_admitted()
    );
    let charged = ledger.snapshot().live_claimed_bytes;
    assert!(charged > 0);
    let retained = plan.clone();
    assert_eq!(plan.indices.as_ptr(), retained.indices.as_ptr());
    assert_eq!(plan.output_shape.as_ptr(), retained.output_shape.as_ptr());
    assert_eq!(
        plan.selection_lengths.as_ptr(),
        retained.selection_lengths.as_ptr()
    );
    assert_eq!(plan.base_shape.as_ptr(), retained.base_shape.as_ptr());
    assert_eq!(ledger.snapshot().live_claimed_bytes, charged);
    drop(plan);
    assert_eq!(ledger.snapshot().live_claimed_bytes, charged);
    drop(retained);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);

    let calls = Cell::new(0usize);
    for reason in [
        None,
        Some(CancellationReason::User),
        Some(CancellationReason::Deadline),
    ] {
        let capacity = if reason.is_none() { 0 } else { 65_536 };
        let ledger = ManagedHostEffectLedger::new(capacity);
        let cancellation = CancellationSource::new();
        if let Some(reason) = reason {
            cancellation.cancel(reason);
        }
        let context = runtime(
            RuntimeServicePorts::default().with_parallel(Rc::new(ManagedParallel(ledger.clone()))),
        )
        .with_cancellation_token(cancellation.token());
        let result = futures::executor::block_on(build_expr_index_plan_in_context(
            &context,
            ExprPlanSpec {
                dims: 1,
                colon_mask: 0,
                end_mask: 0,
                range_dims: &[0],
                range_params: &[(1.0, 1.0)],
                range_start_exprs: &[None],
                range_step_exprs: &[None],
                range_end_exprs: &[EndExpr::End],
                numeric: &[],
                shape: &[1, 4],
            },
            |_, _| {
                calls.set(calls.get() + 1);
                std::future::ready(Ok(4.0))
            },
        ));
        assert!(result.is_err());
        assert_eq!(calls.get(), 0);
        if reason.is_some() {
            let expected = crate::execution::ExecutionServiceError::Cancelled
                .into_runtime_error_in_context(Some(&context));
            assert_eq!(result.unwrap_err().identifier(), expected.identifier());
        }
        assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    }

    let failed = futures::executor::block_on(build_expr_index_plan_in_context(
        &context,
        ExprPlanSpec {
            dims: 1,
            colon_mask: 0,
            end_mask: 0,
            range_dims: &[0],
            range_params: &[(1.0, 1.0)],
            range_start_exprs: &[None],
            range_step_exprs: &[None],
            range_end_exprs: &[EndExpr::End],
            numeric: &[],
            shape: &[1, 4],
        },
        |_, _| {
            std::future::ready(Err(crate::runtime_error::semantic_error(
                "PlannerOriginal",
                "original end callback failure",
            )))
        },
    ));
    assert_eq!(
        failed.unwrap_err().identifier(),
        Some("RunMat:PlannerOriginal")
    );
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);

    // The downstream gather keeps only its final payload, not a mirror of
    // the full input; its own explicit owner survives the planner's return.
    use crate::indexing::read_slice::{
        read_complex_slice_from_plan_in_context, read_tensor_slice_from_plan_in_context,
    };
    use runmat_value::{ComplexElement, ComplexStorage, ComplexTensor, Tensor};
    let selection =
        crate::indexing::plan::IndexPlan::new(vec![2, 0], vec![1, 2], vec![2], 1, vec![1, 3]);
    let tensor = Tensor::from_numeric_storage(
        runmat_value::NumericStorage::U64(vec![1, 2, u64::MAX]),
        vec![1, 3],
    )
    .unwrap();
    let complex = ComplexTensor::from_complex_storage(
        ComplexStorage::F32(
            vec![
                ComplexElement(f32::from_bits(0x7fc01234), -0.0),
                ComplexElement(2.0, 3.0),
                ComplexElement(4.0, 5.0),
            ]
            .into(),
        ),
        vec![1, 3],
    )
    .unwrap();
    let Value::Tensor(output) =
        read_tensor_slice_from_plan_in_context(Some(&context), &tensor, &selection).unwrap()
    else {
        panic!("typed tensor")
    };
    assert_eq!(
        output.numeric_value_at(0),
        Some(NumericScalar::U64(u64::MAX))
    );
    assert!(ledger.snapshot().live_claimed_bytes > 0);
    let retained = output.clone();
    drop(output);
    assert!(ledger.snapshot().live_claimed_bytes > 0);
    drop(retained);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    let Value::ComplexTensor(output) =
        read_complex_slice_from_plan_in_context(Some(&context), &complex, &selection).unwrap()
    else {
        panic!("complex tensor")
    };
    assert_eq!(output.numeric_dtype(), NumericDType::F32);
    let (NumericScalar::F32(real), NumericScalar::F32(imag)) = output.numeric_value_at(1).unwrap()
    else {
        panic!("single components")
    };
    assert_eq!(real.to_bits(), 0x7fc01234);
    assert_eq!(imag.to_bits(), (-0.0f32).to_bits());
    drop(output);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    for reason in [
        None,
        Some(CancellationReason::User),
        Some(CancellationReason::Deadline),
    ] {
        let ledger = ManagedHostEffectLedger::new(if reason.is_none() { 0 } else { 65_536 });
        let cancellation = CancellationSource::new();
        if let Some(reason) = reason {
            cancellation.cancel(reason);
        }
        let context = runtime(
            RuntimeServicePorts::default().with_parallel(Rc::new(ManagedParallel(ledger.clone()))),
        )
        .with_cancellation_token(cancellation.token());
        for result in [
            read_tensor_slice_from_plan_in_context(Some(&context), &tensor, &selection),
            read_complex_slice_from_plan_in_context(Some(&context), &complex, &selection),
        ] {
            let error = result.expect_err("deny or cancel before output publication");
            if reason.is_some() {
                assert_eq!(
                    error.identifier(),
                    crate::execution::ExecutionServiceError::Cancelled
                        .into_runtime_error_in_context(Some(&context))
                        .identifier()
                );
            }
        }
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    }
}

#[test]
fn indexed_deletion_retains_only_native_survivors_and_rejects_denial_or_cancel() {
    use crate::indexing::plan::IndexPlan;
    use crate::indexing::write_slice::{
        delete_complex_with_plan_in_context, delete_tensor_with_plan_in_context,
    };
    use runmat_value::{
        ComplexElement, ComplexStorage, ComplexTensor, IntegerComplexStorage, IntegerStorage,
        Tensor,
    };
    let tensor =
        Tensor::new_integer(IntegerStorage::U64(vec![1, 2, u64::MAX]), vec![1, 3]).unwrap();
    let complex = ComplexTensor::from_complex_storage(
        ComplexStorage::F32(
            vec![
                ComplexElement(f32::from_bits(0x7fc01234), -0.0),
                ComplexElement(2.0, 3.0),
                ComplexElement(4.0, 5.0),
            ]
            .into(),
        ),
        vec![1, 3],
    )
    .unwrap();
    let paired = ComplexTensor::new_integer(
        IntegerComplexStorage::new(
            IntegerStorage::U64(vec![1, 2, u64::MAX]),
            IntegerStorage::U64(vec![3, 4, u64::MAX]),
        )
        .unwrap(),
        vec![1, 3],
    )
    .unwrap();
    let delete = IndexPlan::new(vec![0, 1, 1], vec![1, 3], vec![3], 1, vec![1, 3]);
    let keep_first = IndexPlan::new(vec![1, 2, 2], vec![1, 3], vec![3], 1, vec![1, 3]);
    let empty = Value::Tensor(Tensor::zeros(vec![0, 0]));
    let ledger = ManagedHostEffectLedger::new(65_536);
    let context = runtime(
        RuntimeServicePorts::default().with_parallel(Rc::new(ManagedParallel(ledger.clone()))),
    );
    let Value::Tensor(output) =
        delete_tensor_with_plan_in_context(Some(&context), tensor.clone(), &delete, &empty)
            .unwrap()
    else {
        panic!("deletion must not scalarize singleton")
    };
    assert_eq!(output.shape(), [1, 1]);
    assert_eq!(
        output.numeric_value_at(0),
        Some(NumericScalar::U64(u64::MAX))
    );
    assert_eq!(tensor.numeric_value_at(0), Some(NumericScalar::U64(1)));
    let retained = output.clone();
    drop(output);
    assert!(ledger.snapshot().live_claimed_bytes > 0);
    drop(retained);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    let Value::ComplexTensor(output) =
        delete_complex_with_plan_in_context(Some(&context), complex.clone(), &keep_first, &empty)
            .unwrap()
    else {
        panic!("complex tensor")
    };
    assert_eq!(output.numeric_dtype(), NumericDType::F32);
    let (NumericScalar::F32(real), NumericScalar::F32(imag)) = output.numeric_value_at(0).unwrap()
    else {
        panic!("single complex")
    };
    assert_eq!(real.to_bits(), 0x7fc01234);
    assert_eq!(imag.to_bits(), (-0.0f32).to_bits());
    drop(output);
    let Value::ComplexTensor(output) =
        delete_complex_with_plan_in_context(Some(&context), paired, &delete, &empty).unwrap()
    else {
        panic!("integer complex tensor")
    };
    assert_eq!(
        output.numeric_value_at(0),
        Some((NumericScalar::U64(u64::MAX), NumericScalar::U64(u64::MAX)))
    );
    drop(output);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    {
        let _guard = context.enter();
        let Value::Tensor(output) = futures::executor::block_on(
            crate::indexing::write_linear::assign_tensor_scalar(tensor.clone(), &[2], &empty, true),
        )
        .unwrap() else {
            panic!("scalar deletion must retain tensor class")
        };
        assert_eq!(output.shape(), [1, 2]);
        assert_eq!(
            output.numeric_value_at(1),
            Some(NumericScalar::U64(u64::MAX))
        );
        drop(output);
        let Value::ComplexTensor(output) =
            futures::executor::block_on(crate::indexing::write_linear::assign_complex_scalar(
                complex.clone(),
                &[2],
                &empty,
                true,
            ))
            .unwrap()
        else {
            panic!("complex scalar deletion must retain tensor class")
        };
        let (NumericScalar::F32(real), NumericScalar::F32(imag)) =
            output.numeric_value_at(0).unwrap()
        else {
            panic!("single complex components")
        };
        assert_eq!(real.to_bits(), 0x7fc01234);
        assert_eq!(imag.to_bits(), (-0.0f32).to_bits());
        drop(output);
    }
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    for reason in [
        None,
        Some(CancellationReason::User),
        Some(CancellationReason::Deadline),
    ] {
        let ledger = ManagedHostEffectLedger::new(if reason.is_none() { 0 } else { 65_536 });
        let cancellation = CancellationSource::new();
        if let Some(reason) = reason {
            cancellation.cancel(reason);
        }
        let context = runtime(
            RuntimeServicePorts::default().with_parallel(Rc::new(ManagedParallel(ledger.clone()))),
        )
        .with_cancellation_token(cancellation.token());
        if reason.is_none() {
            let noop = IndexPlan::new(vec![], vec![1, 0], vec![0], 1, vec![1, 3]);
            let Value::Tensor(output) =
                delete_tensor_with_plan_in_context(Some(&context), tensor.clone(), &noop, &empty)
                    .unwrap()
            else {
                panic!("no-op tensor")
            };
            assert!(output
                .host_buffer()
                .shares_allocation_with(tensor.host_buffer()));
        }
        for result in [
            delete_tensor_with_plan_in_context(Some(&context), tensor.clone(), &delete, &empty),
            delete_complex_with_plan_in_context(
                Some(&context),
                complex.clone(),
                &keep_first,
                &empty,
            ),
        ] {
            let error = result.expect_err("deny or cancel before deletion publication");
            if reason.is_some() {
                assert_eq!(
                    error.identifier(),
                    crate::execution::ExecutionServiceError::Cancelled
                        .into_runtime_error_in_context(Some(&context))
                        .identifier()
                );
            }
        }
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    }
}

#[test]
fn dense_planned_assignment_reuses_unique_owners_and_funds_only_required_copies() {
    use crate::indexing::plan::IndexPlan;
    use crate::indexing::write_slice::{
        assign_complex_with_plan_host_in_context, assign_tensor_with_plan_host_in_context,
    };
    use runmat_value::{
        ComplexElement, ComplexStorage, ComplexTensor, IntegerComplexStorage, IntegerStorage,
        Tensor,
    };
    let ledger = ManagedHostEffectLedger::new(65_536);
    let context = runtime(
        RuntimeServicePorts::default().with_parallel(Rc::new(ManagedParallel(ledger.clone()))),
    );
    let source =
        Tensor::from_f32(vec![f32::from_bits(0x7fc01234), -0.0, 3.0, 4.0], vec![2, 2]).unwrap();
    let alias = source.clone();
    let rhs =
        Value::Tensor(Tensor::from_f32(vec![f32::from_bits(0x7fc05678)], vec![1, 1]).unwrap());
    let growth = IndexPlan::new(vec![2, 5], vec![1, 2], vec![1, 2], 2, vec![3, 2]);
    let Value::Tensor(grown) =
        assign_tensor_with_plan_host_in_context(Some(&context), source, &growth, &rhs).unwrap()
    else {
        panic!("single tensor")
    };
    let values = grown.as_f32_slice().unwrap();
    assert_eq!(grown.shape(), [3, 2]);
    assert_eq!(values[0].to_bits(), 0x7fc01234);
    assert_eq!(values[1].to_bits(), (-0.0f32).to_bits());
    assert_eq!(values[2].to_bits(), 0x7fc05678);
    assert_eq!(&values[3..5], &[3.0, 4.0]);
    assert_eq!(values[5].to_bits(), 0x7fc05678);
    assert_eq!(alias.shape(), [2, 2]);
    let pointer = grown.as_f32_slice().unwrap().as_ptr();
    let charged = ledger.snapshot().live_claimed_bytes;
    let repeated = IndexPlan::new(vec![1, 1], vec![1, 2], vec![2], 1, vec![3, 2]);
    let rhs =
        Value::Tensor(Tensor::from_f32(vec![2.0, f32::from_bits(0x7fc07890)], vec![1, 2]).unwrap());
    let Value::Tensor(updated) =
        assign_tensor_with_plan_host_in_context(Some(&context), grown, &repeated, &rhs).unwrap()
    else {
        panic!("unique tensor")
    };
    assert_eq!(updated.as_f32_slice().unwrap().as_ptr(), pointer);
    assert_eq!(updated.as_f32_slice().unwrap()[1].to_bits(), 0x7fc07890);
    assert_eq!(ledger.snapshot().live_claimed_bytes, charged);
    drop(updated);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);

    let complex = ComplexTensor::from_complex_storage(
        ComplexStorage::F32(vec![ComplexElement(1.0, 2.0)].into()),
        vec![1, 1],
    )
    .unwrap();
    let complex_alias = complex.clone();
    let pointer = complex.as_f32_slice().unwrap().as_ptr();
    let singleton = IndexPlan::new(vec![0], vec![1, 1], vec![1], 1, vec![1, 1]);
    let rhs = Value::ComplexTensor(
        ComplexTensor::from_complex_storage(
            ComplexStorage::F32(vec![ComplexElement(f32::from_bits(0x7fc01234), -0.0)].into()),
            vec![1, 1],
        )
        .unwrap(),
    );
    let Value::ComplexTensor(updated) =
        assign_complex_with_plan_host_in_context(Some(&context), complex, &singleton, &rhs)
            .unwrap()
    else {
        panic!("unique complex")
    };
    assert_ne!(updated.as_f32_slice().unwrap().as_ptr(), pointer);
    assert_eq!(updated.as_f32_slice().unwrap()[0].0.to_bits(), 0x7fc01234);
    assert_eq!(
        updated.as_f32_slice().unwrap()[0].1.to_bits(),
        (-0.0f32).to_bits()
    );
    assert_eq!(
        complex_alias.as_f32_slice().unwrap()[0],
        ComplexElement(1.0, 2.0)
    );
    let pointer = updated.as_f32_slice().unwrap().as_ptr();
    let charged = ledger.snapshot().live_claimed_bytes;
    let Value::ComplexTensor(updated) =
        assign_complex_with_plan_host_in_context(Some(&context), updated, &singleton, &rhs)
            .unwrap()
    else {
        panic!("unique retained complex")
    };
    assert_eq!(updated.as_f32_slice().unwrap().as_ptr(), pointer);
    assert_eq!(ledger.snapshot().live_claimed_bytes, charged);
    drop(updated);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);

    let source = Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX]), vec![1, 1]).unwrap();
    let promotion = IndexPlan::new(vec![1], vec![1, 1], vec![1], 1, vec![1, 2]);
    let rhs = Value::ComplexTensor(
        ComplexTensor::new_integer(
            IntegerComplexStorage::new(
                IntegerStorage::U64(vec![9_007_199_254_740_993]),
                IntegerStorage::U64(vec![u64::MAX]),
            )
            .unwrap(),
            vec![1, 1],
        )
        .unwrap(),
    );
    let Value::ComplexTensor(output) =
        assign_tensor_with_plan_host_in_context(Some(&context), source, &promotion, &rhs).unwrap()
    else {
        panic!("promoted exact complex")
    };
    assert_eq!(
        output.numeric_value_at(0),
        Some((NumericScalar::U64(u64::MAX), NumericScalar::U64(0)))
    );
    assert_eq!(
        output.numeric_value_at(1),
        Some((
            NumericScalar::U64(9_007_199_254_740_993),
            NumericScalar::U64(u64::MAX)
        ))
    );
    let pointer = match output.integer_storage().unwrap().real() {
        IntegerStorage::U64(values) => values.as_ptr(),
        _ => unreachable!("uint64 target"),
    };
    let charged = ledger.snapshot().live_claimed_bytes;
    let update = IndexPlan::new(vec![0], vec![1, 1], vec![1], 1, vec![1, 2]);
    let Value::ComplexTensor(output) = assign_complex_with_plan_host_in_context(
        Some(&context),
        output,
        &update,
        &Value::Complex(2.6, -2.6),
    )
    .unwrap() else {
        panic!("unique exact integer complex")
    };
    let retained_pointer = match output.integer_storage().unwrap().real() {
        IntegerStorage::U64(values) => values.as_ptr(),
        _ => unreachable!("uint64 target"),
    };
    assert_eq!(retained_pointer, pointer);
    assert_eq!(
        output.numeric_value_at(0),
        Some((NumericScalar::U64(3), NumericScalar::U64(0)))
    );
    assert_eq!(ledger.snapshot().live_claimed_bytes, charged);
    drop(output);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);

    for reason in [
        None,
        Some(CancellationReason::User),
        Some(CancellationReason::Deadline),
    ] {
        let ledger = ManagedHostEffectLedger::new(if reason.is_none() { 0 } else { 65_536 });
        let cancellation = CancellationSource::new();
        if let Some(reason) = reason {
            cancellation.cancel(reason);
        }
        let context = runtime(
            RuntimeServicePorts::default().with_parallel(Rc::new(ManagedParallel(ledger.clone()))),
        )
        .with_cancellation_token(cancellation.token());
        let source = Tensor::from_f32(vec![1.0], vec![1, 1]).unwrap();
        let alias = source.clone();
        let error = assign_tensor_with_plan_host_in_context(
            Some(&context),
            source,
            &singleton,
            &Value::Num(2.0),
        )
        .expect_err("shared output requires funding or cancellation");
        if reason.is_some() {
            assert_eq!(
                error.identifier(),
                crate::execution::ExecutionServiceError::Cancelled
                    .into_runtime_error_in_context(Some(&context))
                    .identifier()
            );
        }
        assert_eq!(alias.as_f32_slice().unwrap(), &[1.0]);
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
        if reason.is_none() {
            let unique = Tensor::from_f32(vec![1.0], vec![1, 1]).unwrap();
            let pointer = unique.as_f32_slice().unwrap().as_ptr();
            let Value::Tensor(output) = assign_tensor_with_plan_host_in_context(
                Some(&context),
                unique,
                &singleton,
                &Value::Num(2.0),
            )
            .unwrap() else {
                panic!("unique zero-budget update")
            };
            assert_eq!(output.as_f32_slice().unwrap().as_ptr(), pointer);
            assert_eq!(output.as_f32_slice().unwrap(), &[2.0]);
        }
    }
}

#[test]
fn dense_scalar_assignment_retains_unique_and_funds_growth_or_promotion() {
    use crate::indexing::write_linear::{
        assign_complex_scalar_in_context, assign_tensor_scalar_in_context,
    };
    use futures::executor::block_on;
    use runmat_value::{ComplexTensor, IntegerComplexStorage, IntegerStorage, Tensor};
    let ledger = ManagedHostEffectLedger::new(65_536);
    let context = runtime(
        RuntimeServicePorts::default().with_parallel(Rc::new(ManagedParallel(ledger.clone()))),
    );
    let source = Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX]), vec![1, 1]).unwrap();
    let alias = source.clone();
    let Value::Tensor(grown) = block_on(assign_tensor_scalar_in_context(
        Some(&context),
        source,
        &[3],
        &Value::Int(runmat_value::IntValue::U64(9_007_199_254_740_993)),
        false,
    ))
    .unwrap() else {
        panic!("integer growth")
    };
    assert_eq!(grown.shape(), [1, 3]);
    assert_eq!(
        grown.numeric_value_at(0),
        Some(NumericScalar::U64(u64::MAX))
    );
    assert_eq!(grown.numeric_value_at(1), Some(NumericScalar::U64(0)));
    assert_eq!(
        grown.numeric_value_at(2),
        Some(NumericScalar::U64(9_007_199_254_740_993))
    );
    assert_eq!(
        alias.numeric_value_at(0),
        Some(NumericScalar::U64(u64::MAX))
    );
    drop(grown);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    let rhs = Value::ComplexTensor(
        ComplexTensor::new_integer(
            IntegerComplexStorage::new(
                IntegerStorage::U64(vec![9_007_199_254_740_993]),
                IntegerStorage::U64(vec![u64::MAX]),
            )
            .unwrap(),
            vec![1, 1],
        )
        .unwrap(),
    );
    let Value::ComplexTensor(promoted) = block_on(assign_tensor_scalar_in_context(
        Some(&context),
        alias,
        &[3],
        &rhs,
        false,
    ))
    .unwrap() else {
        panic!("direct promoted final owner")
    };
    assert_eq!(promoted.shape(), [1, 3]);
    assert_eq!(
        promoted.numeric_value_at(0),
        Some((NumericScalar::U64(u64::MAX), NumericScalar::U64(0)))
    );
    assert_eq!(
        promoted.numeric_value_at(1),
        Some((NumericScalar::U64(0), NumericScalar::U64(0)))
    );
    assert_eq!(
        promoted.numeric_value_at(2),
        Some((
            NumericScalar::U64(9_007_199_254_740_993),
            NumericScalar::U64(u64::MAX)
        ))
    );
    let pointer = match promoted.integer_storage().unwrap().real() {
        IntegerStorage::U64(values) => values.as_ptr(),
        _ => unreachable!("uint64 class"),
    };
    let charged = ledger.snapshot().live_claimed_bytes;
    let Value::ComplexTensor(updated) = block_on(assign_complex_scalar_in_context(
        Some(&context),
        promoted,
        &[1],
        &Value::Complex(2.6, -2.6),
        false,
    ))
    .unwrap() else {
        panic!("unique retained scalar complex")
    };
    assert_eq!(
        updated.numeric_value_at(0),
        Some((NumericScalar::U64(3), NumericScalar::U64(0)))
    );
    assert_eq!(
        match updated.integer_storage().unwrap().real() {
            IntegerStorage::U64(values) => values.as_ptr(),
            _ => unreachable!("uint64 class"),
        },
        pointer
    );
    assert_eq!(ledger.snapshot().live_claimed_bytes, charged);
    drop(updated);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);

    for reason in [
        None,
        Some(CancellationReason::User),
        Some(CancellationReason::Deadline),
    ] {
        let ledger = ManagedHostEffectLedger::new(if reason.is_none() { 0 } else { 65_536 });
        let cancellation = CancellationSource::new();
        if let Some(reason) = reason {
            cancellation.cancel(reason);
        }
        let context = runtime(
            RuntimeServicePorts::default().with_parallel(Rc::new(ManagedParallel(ledger.clone()))),
        )
        .with_cancellation_token(cancellation.token());
        let source = Tensor::from_f32(vec![1.0], vec![1, 1]).unwrap();
        let alias = source.clone();
        let error = block_on(assign_tensor_scalar_in_context(
            Some(&context),
            source,
            &[1],
            &Value::Num(2.0),
            false,
        ))
        .expect_err("copy denied or cancelled");
        if reason.is_some() {
            assert_eq!(
                error.identifier(),
                crate::execution::ExecutionServiceError::Cancelled
                    .into_runtime_error_in_context(Some(&context))
                    .identifier()
            );
        }
        assert_eq!(alias.as_f32_slice().unwrap(), &[1.0]);
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
        if reason.is_none() {
            let source = Tensor::from_f32(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
            let pointer = source.as_f32_slice().unwrap().as_ptr();
            let rhs = Value::Tensor(
                Tensor::from_f32(vec![f32::from_bits(0x7fc01234)], vec![1, 1]).unwrap(),
            );
            let Value::Tensor(output) = block_on(assign_tensor_scalar_in_context(
                Some(&context),
                source,
                &[1, 99],
                &rhs,
                false,
            ))
            .unwrap() else {
                panic!("unique clamped subscript")
            };
            assert_eq!(output.shape(), [2, 2]);
            assert_eq!(output.as_f32_slice().unwrap().as_ptr(), pointer);
            assert_eq!(output.as_f32_slice().unwrap()[2].to_bits(), 0x7fc01234);
            assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
        }
    }
}

#[test]
fn single_assignment_uses_canonical_direct_wide_integer_cast_on_every_owner() {
    use crate::indexing::plan::IndexPlan;
    use crate::indexing::write_linear::{
        assign_complex_scalar_in_context, assign_tensor_scalar_in_context,
    };
    use crate::indexing::write_slice::{
        assign_complex_with_plan_host_in_context, assign_tensor_with_plan_host_in_context,
    };
    use runmat_value::{ComplexElement, ComplexStorage, ComplexTensor, IntValue, Tensor};
    let witness = (1u64 << 63) + (1u64 << 39) + 1;
    let rhs = Value::Int(IntValue::U64(witness));
    let plan = IndexPlan::new(vec![0], vec![1, 1], vec![1], 1, vec![1, 1]);
    let ledger = ManagedHostEffectLedger::new(65_536);
    let context = runtime(
        RuntimeServicePorts::default().with_parallel(Rc::new(ManagedParallel(ledger.clone()))),
    );
    for shared in [false, true] {
        for scalar in [false, true] {
            let tensor = Tensor::from_f32(vec![0.0], vec![1, 1]).unwrap();
            let alias = shared.then(|| tensor.clone());
            let result = if scalar {
                futures::executor::block_on(assign_tensor_scalar_in_context(
                    Some(&context),
                    tensor,
                    &[1],
                    &rhs,
                    false,
                ))
            } else {
                assign_tensor_with_plan_host_in_context(Some(&context), tensor, &plan, &rhs)
            };
            let Value::Tensor(output) = result.unwrap() else {
                panic!("native single result")
            };
            assert_eq!(output.numeric_dtype(), NumericDType::F32);
            assert_eq!(output.as_f32_slice().unwrap()[0].to_bits(), 0x5f000001);
            if let Some(alias) = alias {
                assert_eq!(alias.as_f32_slice().unwrap(), &[0.0]);
            }
            drop(output);
            let complex = ComplexTensor::from_complex_storage(
                ComplexStorage::F32(vec![ComplexElement(0.0, 0.0)].into()),
                vec![1, 1],
            )
            .unwrap();
            let alias = shared.then(|| complex.clone());
            let result = if scalar {
                futures::executor::block_on(assign_complex_scalar_in_context(
                    Some(&context),
                    complex,
                    &[1],
                    &rhs,
                    false,
                ))
            } else {
                assign_complex_with_plan_host_in_context(Some(&context), complex, &plan, &rhs)
            };
            let Value::ComplexTensor(output) = result.unwrap() else {
                panic!("native single complex result")
            };
            assert_eq!(output.numeric_dtype(), NumericDType::F32);
            assert_eq!(output.as_f32_slice().unwrap()[0].0.to_bits(), 0x5f000001);
            if let Some(alias) = alias {
                assert_eq!(alias.as_f32_slice().unwrap()[0], ComplexElement(0.0, 0.0));
            }
            drop(output);
            assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
        }
        let mut tensor = Tensor::from_f32(vec![0.0], vec![1, 1]).unwrap();
        let alias = shared.then(|| tensor.clone());
        tensor
            .set_numeric_assignment_at(0, NumericScalar::U64(witness))
            .unwrap();
        assert_eq!(tensor.as_f32_slice().unwrap()[0].to_bits(), 0x5f000001);
        if let Some(alias) = alias {
            assert_eq!(alias.as_f32_slice().unwrap(), &[0.0]);
        }
    }
    assert_eq!(rhs, Value::Int(IntValue::U64(witness)));
}

#[test]
fn captured_output_builders_keep_selected_owner_across_a_b_a() {
    runmat_gc::gc_test_context(|| {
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
        fn characters(
            context: &RuntimeContext,
            captured: &CapturedHostAllocation,
        ) -> crate::BuiltinResult<runmat_value::CharArray> {
            crate::builtins::common::character_output::build_captured(
                context,
                captured,
                2,
                2,
                0,
                |axis| Ok(if axis == 0 { 1 } else { 2 }),
                |units, _, _| {
                    units[0] = runmat_value::Utf16CodeUnit::from_raw(65);
                    units[1] = runmat_value::Utf16CodeUnit::from_raw(66);
                    Ok(())
                },
                crate::builtins::common::character_output::CharacterBuildErrors {
                    admission: |context, cause| {
                        host_allocation_runtime_error(
                            Some(context),
                            "RunMat:Captured:Allocation",
                            "captured character admission",
                            cause,
                        )
                    },
                    invalid: crate::RuntimeError::new,
                },
            )
        }
        let a = ManagedHostEffectLedger::new(1 << 20);
        let b = ManagedHostEffectLedger::new(1 << 20);
        let selected = Rc::new(SelectedLedgers {
            a: a.clone(),
            b: b.clone(),
            use_b: Cell::new(false),
        });
        let context = runtime(RuntimeServicePorts::default().with_parallel(selected.clone()));
        let captured = CapturedHostAllocation::capture(&context).unwrap();
        let source = Value::Num(7.);
        selected.use_b.set(true);
        // B is a real live authority, not a missing/denied fixture. Its ordinary
        // constructor works; the original A-bound nested operations must refuse.
        let ordinary_b = crate::execution::structure::construct_struct_from_fields_in_context(
            &context,
            std::iter::once(("value", &source)),
        )
        .unwrap();
        assert!(b.snapshot().live_reserved_bytes > 0);
        drop(ordinary_b);
        assert_eq!(b.snapshot().live_reserved_bytes, 0);
        assert!(characters(&context, &captured).is_err());
        assert!(
            crate::execution::structure::construct_struct_from_fields_in_captured_context(
                &context,
                &captured,
                std::iter::once(("value", &source))
            )
            .is_err()
        );
        assert!(
            crate::execution::structure::construct_generated_structure_captured(
                &context,
                &captured,
                ["value"].into_iter(),
                &[2, 1],
                |_, _| Ok(&source)
            )
            .is_err()
        );
        assert!(crate::execution::RootedValue::in_captured_context(
            source.clone(),
            &context,
            &captured
        )
        .is_err());
        assert_eq!(
            (
                a.snapshot().live_reserved_bytes,
                b.snapshot().live_reserved_bytes
            ),
            (0, 0)
        );
        selected.use_b.set(false);
        let text = Value::CharArray(characters(&context, &captured).unwrap());
        let fields = crate::execution::structure::construct_struct_from_fields_in_captured_context(
            &context,
            &captured,
            std::iter::once(("value", &text)),
        )
        .unwrap();
        let table = crate::execution::structure::construct_generated_structure_captured(
            &context,
            &captured,
            ["value"].into_iter(),
            &[2, 1],
            |_, _| Ok(&text),
        )
        .unwrap();
        assert!(a.snapshot().live_reserved_bytes > 0);
        assert_eq!(b.snapshot().live_reserved_bytes, 0);
        drop((table, fields, text));
        assert_eq!(a.snapshot().live_reserved_bytes, 0);
        // Exercise actual root registration while its original source is protected.
        let original = runmat_gc::gc_allocate_rooted(Value::Num(9.)).unwrap();
        let handle = original.handle();
        let rooted = crate::execution::RootedValue::in_captured_context(
            Value::HandleObject(runmat_value::HandleRef {
                class_name: "CapturedFixture".into(),
                target: handle,
                valid: true,
            }),
            &context,
            &captured,
        )
        .unwrap();
        original.unroot().unwrap();
        runmat_gc::gc_collect_major().unwrap();
        assert!(runmat_gc::gc_clone_value(&handle).is_ok());
        assert!(a.snapshot().live_reserved_bytes > 0);
        assert_eq!(b.snapshot().live_reserved_bytes, 0);
        drop(rooted);
        runmat_gc::gc_collect_major().unwrap();
        assert!(runmat_gc::gc_clone_value(&handle).is_err());
        assert_eq!(a.snapshot().live_reserved_bytes, 0);
    });
}

#[test]
fn trace_scratch_growth_claims_exact_live_bytes_and_revokes_new_growth() {
    let ledger = ManagedHostEffectLedger::new_with_epoch(4_096, 7);
    let cancellation = CancellationSource::new();
    let runtime = runtime(
        RuntimeServicePorts::default().with_parallel(Rc::new(ManagedParallel(ledger.clone()))),
    )
    .with_cancellation_token(cancellation.token());
    let captured = CapturedHostAllocation::capture(&runtime).unwrap();
    let scratch = captured.trace_scratch().expect("finite trace issuer");
    let claim = scratch.reserve_exact_claim(128).expect("admitted growth");
    let charged = 128 + crate::context::host_effect::owned_output_claim_metadata_bytes();
    assert_eq!(ledger.snapshot().live_reserved_bytes, charged as u64);
    assert_eq!(ledger.snapshot().live_claimed_bytes, charged as u64);

    cancellation.cancel(CancellationReason::User);
    assert!(scratch.reserve_exact_claim(1).is_err());
    assert_eq!(
        scratch.source_failure(runmat_value::ExactHostNumericAllocationError::ExceedsPermit),
        HostAllocationError::Cancelled
    );
    drop(claim);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
}

#[test]
fn control_backing_keeps_exact_claim_through_iteration_and_owner_cancellation() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<HostControlAllocationOwner>();
    let ledger = ManagedHostEffectLedger::new_with_epoch(4_096, 7);
    let cancellation = CancellationSource::new();
    let runtime = runtime(
        RuntimeServicePorts::default().with_parallel(Rc::new(ManagedParallel(ledger.clone()))),
    )
    .with_cancellation_token(cancellation.token());
    let owner = HostControlAllocationOwner::capture(&runtime)
        .unwrap()
        .unwrap();
    let owner = std::thread::spawn(move || {
        // No RuntimeContext or thread-affine service crosses this boundary.
        let claim = owner.claim(19).unwrap();
        drop(claim);
        owner
    })
    .join()
    .unwrap();
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    owner.checkpoint(&runtime).unwrap();
    struct PendingControl {
        ledger: ManagedHostEffectLedger,
        _bytes: [u8; 8],
    }
    impl std::future::Future for PendingControl {
        type Output = ();
        fn poll(
            self: std::pin::Pin<&mut Self>,
            _: &mut std::task::Context<'_>,
        ) -> std::task::Poll<()> {
            std::task::Poll::Pending
        }
    }
    impl Drop for PendingControl {
        fn drop(&mut self) {
            assert!(self.ledger.snapshot().live_claimed_bytes > 0);
        }
    }
    let control = HostControlFuture::new(Some(&owner), || PendingControl {
        ledger: ledger.clone(),
        _bytes: [7; 8],
    })
    .unwrap();
    assert_eq!(
        ledger.snapshot().live_claimed_bytes,
        (std::mem::size_of::<PendingControl>()
            + crate::context::host_effect::owned_output_claim_metadata_bytes()) as u64
    );
    drop(control);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    let mut values = HostControlVec::<u64>::with_capacity(2, Some(&owner)).unwrap();
    values.try_push(13).unwrap();
    values.try_push(29).unwrap();
    assert_eq!(values.try_push(41), Err(41));
    let header = crate::context::host_effect::owned_output_claim_metadata_bytes();
    assert_eq!(ledger.snapshot().live_claimed_bytes, (16 + header) as u64);
    values.reserve_capacity(4).unwrap();
    values.try_push(41).unwrap();
    let charged = 32 + header;
    assert_eq!(ledger.snapshot().live_claimed_bytes, charged as u64);
    assert_eq!(
        ledger.snapshot().peak_claimed_bytes,
        (16 + 32 + 2 * header) as u64
    );
    let mut iteration = values.into_iter();
    assert_eq!(iteration.next(), Some(13));
    cancellation.cancel(CancellationReason::User);
    assert!(matches!(
        HostControlFuture::<PendingControl>::new(Some(&owner), || {
            panic!("revoked owner cannot construct a process supervisor")
        }),
        Err(HostAllocationError::Cancelled)
    ));
    assert!(matches!(
        owner.claim(1),
        Err(HostAllocationError::Cancelled)
    ));
    drop(owner);
    assert_eq!(ledger.snapshot().live_claimed_bytes, charged as u64);
    assert_eq!(iteration.next(), Some(29));
    assert_eq!(iteration.next(), Some(41));
    drop(iteration);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn profiler_report_keeps_original_cancellation_when_host_rebinds_during_capture() {
    use crate::context::{ProfilerCapacities, ProfilerHistoryMode};
    use std::cell::{Cell, RefCell};
    fn turn(
    ) -> crate::context::RuntimeServiceFuture<Result<(), crate::execution::ExecutionServiceError>>
    {
        let mut yielded = false;
        Box::pin(futures::future::poll_fn(move |context| {
            if std::mem::replace(&mut yielded, true) {
                std::task::Poll::Ready(Ok(()))
            } else {
                context.waker().wake_by_ref();
                std::task::Poll::Pending
            }
        }))
    }
    struct RebindingParallel {
        ledger: Option<ManagedHostEffectLedger>,
        original: CancellationSource,
        successor: runmat_execution::CancellationToken,
        context: std::rc::Weak<RefCell<Option<RuntimeContext>>>,
        armed: Cell<bool>,
    }
    impl RuntimeParallelService for RebindingParallel {
        fn supports(&self, _: ParallelCapability) -> bool {
            false
        }
        fn placement_resources(&self) -> RuntimeParallelResources {
            if self.armed.replace(false) {
                self.original.cancel(CancellationReason::User);
                let _previous = self
                    .context
                    .upgrade()
                    .unwrap()
                    .borrow()
                    .as_ref()
                    .unwrap()
                    .replace_cancellation_token(self.successor.clone());
            }
            let mut resources = RuntimeParallelResources::default();
            if let Some(ledger) = &self.ledger {
                resources.memory_available_bytes = Some(ledger.snapshot().free_bytes());
                resources.epoch = ledger.snapshot().epoch;
            }
            resources
        }
        fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
            self.ledger.clone()
        }
    }
    for (finite, status_only) in [(false, false), (true, false), (false, true), (true, true)] {
        let ledger = finite.then(|| ManagedHostEffectLedger::new(65_536));
        let original = CancellationSource::new();
        let successor = CancellationSource::new();
        let slot = Rc::new(RefCell::new(None));
        let parallel = Rc::new(RebindingParallel {
            ledger: ledger.clone(),
            original: original.clone(),
            successor: successor.token(),
            context: Rc::downgrade(&slot),
            armed: Cell::new(false),
        });
        let context = runtime(RuntimeServicePorts::default().with_parallel(parallel.clone()))
            .with_cancellation_token(original.token());
        if status_only {
            let status = context.profiler_control_status();
            *slot.borrow_mut() = Some(context.clone());
            parallel.armed.set(true);
            let Err(error) = status.project_language_status(&context) else {
                panic!("successor token cannot uncancel the original status operation");
            };
            assert!(crate::runtime_error::error_has_control_cancellation_origin(
                &error
            ));
            assert!(original.token().is_cancelled());
            assert!(!context.cancellation().is_cancelled());
            if let Some(ledger) = &ledger {
                assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
            }
            drop(slot.borrow_mut().take());
            continue;
        }
        let staged = context
            .prepare_profiler_collector(
                ProfilerCapacities {
                    invocations: 2,
                    history: 2,
                    lines: 0,
                },
                ProfilerHistoryMode::Sequence,
            )
            .unwrap();
        context.commit_profiler_collector(staged).unwrap();
        let definition = std::sync::Arc::new(runmat_value::FunctionDefinitionOwner::default());
        let (observed, frame) = context
            .clone()
            .enter_semantic_profiler_frame(
                runmat_value::FunctionDefinitionOwner::issue(&definition, 0),
                None,
            )
            .unwrap();
        frame.complete(&observed, Ok(())).unwrap();
        context.pause_profiler_collector().unwrap();
        let snapshot = futures::executor::block_on(context.snapshot_stopped_profiler()).unwrap();
        let before = ledger
            .as_ref()
            .map(|ledger| ledger.snapshot().live_reserved_bytes);
        *slot.borrow_mut() = Some(context.clone());
        parallel.armed.set(true);
        match futures::executor::block_on(snapshot.project_known_report_fields(&context)) {
            Err(error) => assert!(crate::runtime_error::error_has_control_cancellation_origin(
                &error
            )),
            Ok(_) => panic!("successor token cannot uncancel the original report operation"),
        }
        assert!(original.token().is_cancelled());
        assert!(!context.cancellation().is_cancelled());
        assert_eq!(
            ledger
                .as_ref()
                .map(|ledger| ledger.snapshot().live_reserved_bytes),
            before
        );
        drop(slot.borrow_mut().take());
        context.clear_profiler_collector().unwrap();
        drop(snapshot);
        if let Some(ledger) = &ledger {
            assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
        }
        // Preserve the original token while actual history filling is pending,
        // even if the caller temporarily installs a fresh uncancelled scope.
        use std::future::Future;
        let original = CancellationSource::new();
        let successor = CancellationSource::new();
        let ports = ledger
            .as_ref()
            .map_or_else(RuntimeServicePorts::default, |ledger| {
                RuntimeServicePorts::default()
                    .with_parallel(Rc::new(ManagedParallel(ledger.clone())))
            });
        let context = RuntimeContext::new(Rc::new(
            crate::execution::RuntimeExecutionService::new().with_cpu_task_turn(
                crate::execution::CpuCooperationPolicy::WorkQuantum(
                    std::num::NonZeroU64::new(1).unwrap(),
                ),
                turn,
            ),
        ))
        .with_service_ports(ports)
        .with_cancellation_token(original.token());
        let staged = context
            .prepare_profiler_collector(
                ProfilerCapacities {
                    invocations: 2,
                    history: 2,
                    lines: 0,
                },
                ProfilerHistoryMode::Sequence,
            )
            .unwrap();
        context.commit_profiler_collector(staged).unwrap();
        let definition = std::sync::Arc::new(runmat_value::FunctionDefinitionOwner::default());
        let (observed, frame) = context
            .clone()
            .enter_semantic_profiler_frame(
                runmat_value::FunctionDefinitionOwner::issue(&definition, 0),
                None,
            )
            .unwrap();
        frame.complete(&observed, Ok(())).unwrap();
        context.pause_profiler_collector().unwrap();
        let snapshot = futures::executor::block_on(context.snapshot_stopped_profiler()).unwrap();
        let baseline = ledger
            .as_ref()
            .map(|ledger| ledger.snapshot().live_reserved_bytes);
        let mut pending = Box::pin(snapshot.project_known_report_fields(&context));
        let mut poll_context = std::task::Context::from_waker(futures::task::noop_waker_ref());
        assert!(pending.as_mut().poll(&mut poll_context).is_pending());
        if let Some(ledger) = &ledger {
            assert!(
                ledger.snapshot().live_reserved_bytes > baseline.unwrap(),
                "table/history backing is already admitted before this turn"
            );
        }
        let scope = context.scoped_cancellation_token(successor.token());
        original.cancel(CancellationReason::User);
        match pending.as_mut().poll(&mut poll_context) {
            std::task::Poll::Ready(Err(error)) => assert!(
                crate::runtime_error::error_has_control_cancellation_origin(&error)
            ),
            _ => panic!("original cancellation must retire a partially built report"),
        }
        assert!(!context.cancellation().is_cancelled());
        drop(pending);
        assert_eq!(
            ledger
                .as_ref()
                .map(|ledger| ledger.snapshot().live_reserved_bytes),
            baseline
        );
        drop(scope);
        context.clear_profiler_collector().unwrap();
        drop(snapshot);
        if let Some(ledger) = &ledger {
            assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
        }
    }
}

#[test]
fn profiler_language_ingress_refuses_a_replacement_generation_after_yield() {
    use crate::context::{ProfilerCapacities, ProfilerControlBudget, ProfilerHistoryMode};
    use crate::execution::{CpuCooperationPolicy, ExecutionServiceError, RuntimeExecutionService};
    use std::{error::Error, future::Future, num::NonZeroU64, task::Poll};

    for finite in [false, true] {
        for (words, outputs) in [
            (&["status"][..], 1),
            (&["-nohistory"][..], 0),
            (&["info"][..], 1),
            (&["-historysize", "2"][..], 0),
            (&["resume", "-historysize", "2"][..], 0),
        ] {
            let snapshot = words == ["info"];
            let resize = words.contains(&"-historysize");
            if (snapshot || resize) && cfg!(target_arch = "wasm32") {
                continue;
            }
            let ledger = finite.then(|| ManagedHostEffectLedger::new(65_536));
            let ports = ledger
                .as_ref()
                .map_or_else(RuntimeServicePorts::default, |ledger| {
                    RuntimeServicePorts::default()
                        .with_parallel(Rc::new(ManagedParallel(ledger.clone())))
                });
            let execution = RuntimeExecutionService::new().with_cpu_task_turn(
                CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(1).unwrap()),
                || {
                    let mut yielded = false;
                    Box::pin(futures::future::poll_fn(move |cx| {
                        if std::mem::replace(&mut yielded, true) {
                            Poll::Ready(Ok(()))
                        } else {
                            cx.waker().wake_by_ref();
                            Poll::Pending
                        }
                    }))
                },
            );
            let original = CancellationSource::new();
            let successor = CancellationSource::new();
            let runtime = RuntimeContext::new(Rc::new(execution))
                .with_service_ports(ports)
                .with_cancellation_token(original.token());
            runtime
                .install_profiler_control_budget(ProfilerControlBudget {
                    invocations: 4,
                    lines: 0,
                    maximum_history: 4,
                })
                .unwrap();
            if snapshot || resize {
                let prepared = runtime
                    .prepare_profiler_collector(
                        ProfilerCapacities {
                            invocations: 4,
                            history: 4,
                            lines: 0,
                        },
                        ProfilerHistoryMode::Timestamp,
                    )
                    .unwrap();
                runtime.commit_profiler_collector(prepared).unwrap();
                if resize {
                    runtime.pause_profiler_collector().unwrap();
                }
            }
            let values: Vec<_> = words
                .iter()
                .map(|word| Value::CharArray(runmat_value::CharArray::new_row(word)))
                .collect();
            let args =
                crate::call::BuiltinArguments::from_borrowed(&values, Some(&runtime)).unwrap();
            let mut call = Box::pin(runtime.dispatch_selected_profile_arguments(args, outputs));
            let mut cx = std::task::Context::from_waker(futures::task::noop_waker_ref());
            assert!(call.as_mut().poll(&mut cx).is_pending());
            if snapshot || resize {
                // Decode every argument and let the control operation reach its
                // first task turn before replacing the cancellation generation.
                for _ in 0..words.len() {
                    assert!(call.as_mut().poll(&mut cx).is_pending());
                }
                assert!(
                    !runtime.profiler_collector_status().unwrap().running,
                    "the command reached the stopped collector, past argument decoding"
                );
            }
            let scope = runtime.scoped_cancellation_token(successor.token());
            let Poll::Ready(Err(error)) = call.as_mut().poll(&mut cx) else {
                panic!("a pending profiler command must keep its original generation");
            };
            assert!(matches!(
                error
                    .source()
                    .and_then(|source| source.downcast_ref::<ExecutionServiceError>()),
                Some(ExecutionServiceError::Infrastructure(_))
            ));
            assert!(!original.token().is_cancelled());
            assert!(!runtime.cancellation().is_cancelled());
            assert_eq!(
                runtime.profiler_control_status().options.history,
                ProfilerHistoryMode::Timestamp
            );
            if resize {
                assert_eq!(runtime.profiler_control_status().options.history_size, 4);
                assert_eq!(runtime.profiler_configuration().unwrap().0.history, 4);
                assert!(!runtime.profiler_collector_status().unwrap().running);
            }
            drop(call);
            drop(scope);
            if snapshot || resize {
                runtime.clear_profiler_collector().unwrap();
            }
            if let Some(ledger) = ledger {
                assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
                assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
            }
        }
    }
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn profiler_backing_is_admitted_and_clear_retires_it_before_stale_guard_drop() {
    use crate::context::profiler::{
        ProfilerCapacities, ProfilerCollectorError, ProfilerFault, ProfilerHistoryMode,
    };
    let ledger = ManagedHostEffectLedger::new(65_536);
    let cancellation = CancellationSource::new();
    let context = runtime(
        RuntimeServicePorts::default().with_parallel(Rc::new(ManagedParallel(ledger.clone()))),
    )
    .with_cancellation_token(cancellation.token());
    let capacities = ProfilerCapacities {
        invocations: 3,
        history: 2,
        lines: 2,
    };
    context
        .install_profiler_control_budget(crate::context::ProfilerControlBudget {
            invocations: capacities.invocations,
            lines: capacities.lines,
            maximum_history: 4,
        })
        .unwrap();
    assert_eq!(
        ledger.snapshot().live_reserved_bytes,
        0,
        "a ceiling does not allocate or grant collector backing"
    );
    let staged = context
        .prepare_profiler_collector(capacities, ProfilerHistoryMode::Timestamp)
        .unwrap();
    assert!(ledger.snapshot().live_reserved_bytes > 0);
    assert!(context.profiler_collector_status().is_none());
    drop(staged);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    let staged = context
        .prepare_profiler_collector(capacities, ProfilerHistoryMode::Timestamp)
        .unwrap();
    context.commit_profiler_collector(staged).unwrap();
    let funded = ledger.snapshot().live_reserved_bytes;
    assert!(matches!(
        context.prepare_profiler_collector(
            ProfilerCapacities {
                invocations: 100_000,
                history: 2,
                lines: 0
            },
            ProfilerHistoryMode::Timestamp
        ),
        Err(ProfilerCollectorError::Allocation(_))
    ));
    assert_eq!(ledger.snapshot().live_reserved_bytes, funded);
    let stale = context.begin_profiler_invocation(None).unwrap();
    assert_eq!(
        ledger.snapshot().live_reserved_bytes,
        funded,
        "entry cannot allocate beyond the admitted backing"
    );
    context.clear_profiler_collector().unwrap();
    assert_eq!(
        ledger.snapshot().live_reserved_bytes,
        0,
        "weak guard owns no retired collector backing"
    );
    drop(stale);
    let staged = context
        .prepare_profiler_collector(capacities, ProfilerHistoryMode::Sequence)
        .unwrap();
    context.commit_profiler_collector(staged).unwrap();
    let next_command = context
        .clone()
        .with_cancellation_token(CancellationSource::new().token());
    assert!(matches!(
        next_command.begin_profiler_invocation(None),
        Err(ProfilerCollectorError::Allocation(
            HostAllocationError::StaleAuthority
        ))
    ));
    assert_eq!(
        next_command.profiler_collector_status().unwrap().fault,
        Some(ProfilerFault::Authority)
    );
    next_command.clear_profiler_collector().unwrap();
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    let staged = context
        .prepare_profiler_collector(capacities, ProfilerHistoryMode::Sequence)
        .unwrap();
    context.commit_profiler_collector(staged).unwrap();
    context
        .begin_profiler_invocation(None)
        .unwrap()
        .finish(&context)
        .unwrap();
    context.set_profiler_running(false).unwrap();
    let collector_bytes = ledger.snapshot().live_reserved_bytes;
    let owner = HostControlAllocationOwner::capture(&context)
        .unwrap()
        .unwrap();
    let header = crate::context::host_effect::owned_output_claim_metadata_bytes();
    let blocker = owner
        .claim(usize::try_from(ledger.snapshot().free_bytes()).unwrap() - header)
        .unwrap();
    assert!(matches!(
        futures::executor::block_on(context.snapshot_stopped_profiler()),
        Err(ProfilerCollectorError::Allocation(_))
    ));
    let resize = |size| {
        futures::executor::block_on(context.control_profiler(
            crate::context::ProfilerControlRequest::parse(&["-historysize", size]).unwrap(),
            crate::context::ProfilerControlBudget {
                invocations: capacities.invocations,
                lines: capacities.lines,
                maximum_history: 4,
            },
        ))
    };
    assert!(matches!(
        resize("4"),
        Err(ProfilerCollectorError::Allocation(_))
    ));
    let resume = || {
        futures::executor::block_on(
            context.control_profiler(
                crate::context::ProfilerControlRequest::parse(&["resume", "-historysize", "4"])
                    .unwrap(),
                context.profiler_control_budget().unwrap(),
            ),
        )
    };
    assert!(matches!(
        resume(),
        Err(ProfilerCollectorError::Allocation(_))
    ));
    assert_eq!(context.profiler_control_status().options.history_size, 2);
    assert_eq!(context.profiler_collector_status().unwrap().history, 2);
    assert!(!context.profiler_collector_status().unwrap().running);
    drop(blocker);
    assert_eq!(ledger.snapshot().live_reserved_bytes, collector_bytes);
    resume().unwrap();
    assert!(context.profiler_collector_status().unwrap().running);
    context.pause_profiler_collector().unwrap();
    assert!(ledger.snapshot().live_reserved_bytes > collector_bytes);
    assert_eq!(context.profiler_configuration().unwrap().0.history, 4);
    assert_eq!(context.profiler_collector_status().unwrap().history, 2);
    resize("2").unwrap();
    assert_eq!(ledger.snapshot().live_reserved_bytes, collector_bytes);
    let snapshot = futures::executor::block_on(context.snapshot_stopped_profiler()).unwrap();
    assert!(ledger.snapshot().live_reserved_bytes > collector_bytes);
    assert_eq!(snapshot.history().len(), 2);
    assert_eq!(
        snapshot.history()[0].function,
        None,
        "raw lifecycle has no definition identity"
    );
    context.clear_profiler_collector().unwrap();
    assert!(
        ledger.snapshot().live_reserved_bytes > 0,
        "snapshot retains its own funded backing"
    );
    assert_eq!(snapshot.history().len(), 2);
    drop(snapshot);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    let no_history = context
        .prepare_profiler_collector(
            ProfilerCapacities {
                history: 0,
                ..capacities
            },
            ProfilerHistoryMode::None,
        )
        .unwrap();
    context.commit_profiler_collector(no_history).unwrap();
    context.pause_profiler_collector().unwrap();
    let without_events = ledger.snapshot().live_reserved_bytes;
    resize("4").unwrap();
    assert_eq!(ledger.snapshot().live_reserved_bytes, without_events);
    assert_eq!(context.profiler_configuration().unwrap().0.history, 0);
    assert_eq!(context.profiler_control_status().options.history_size, 4);
    context.clear_profiler_collector().unwrap();
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    let args = crate::call::BuiltinArguments::from_borrowed(
        &[Value::String("status".into())],
        Some(&context),
    )
    .unwrap();
    let projection = futures::executor::block_on(context.dispatch_profile_arguments(
        args,
        1,
        crate::context::ProfilerControlBudget {
            invocations: 3,
            lines: 0,
            maximum_history: 2,
        },
    ))
    .unwrap();
    let status = futures::executor::block_on(projection.into_language_value(&context))
        .unwrap()
        .unwrap();
    let Value::Struct(fields) = status.value() else {
        panic!("status structure");
    };
    assert!(matches!(
        fields.fields.get("ProfilerStatus"),
        Some(Value::CharArray(_))
    ));
    assert!(ledger.snapshot().live_reserved_bytes > 0);
    drop(status);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    let staged = context
        .prepare_profiler_collector(capacities, ProfilerHistoryMode::Sequence)
        .unwrap();
    context.commit_profiler_collector(staged).unwrap();
    let funded = ledger.snapshot().live_reserved_bytes;
    let (frame_context, frame) = context.clone().enter_unidentified_profiler_frame().unwrap();
    let owner = HostControlAllocationOwner::capture(&context)
        .unwrap()
        .unwrap();
    let blocker = owner
        .claim(usize::try_from(ledger.snapshot().free_bytes()).unwrap() - header)
        .unwrap();
    assert!(matches!(
        frame_context.stop_selected_profiler_at_control_boundary(),
        Err(ProfilerCollectorError::Allocation(_))
    ));
    let unchanged = context.profiler_collector_status().unwrap();
    assert!(unchanged.running);
    assert_eq!((unchanged.active, unchanged.control_stopped), (1, 0));
    drop(blocker);
    let stop = frame_context
        .stop_selected_profiler_at_control_boundary()
        .unwrap();
    assert_eq!(stop.stopped_invocations, 1);
    assert_eq!(
        ledger.snapshot().live_reserved_bytes,
        funded,
        "temporary stop plans physically retire"
    );
    let blocker = owner
        .claim(usize::try_from(ledger.snapshot().free_bytes()).unwrap() - header)
        .unwrap();
    assert!(matches!(
        futures::executor::block_on(frame_context.control_profiler(
            crate::context::ProfilerControlRequest::parse(&["resume"]).unwrap(),
            context.profiler_control_budget().unwrap(),
        )),
        Err(ProfilerCollectorError::Allocation(_))
    ));
    assert!(!context.profiler_collector_status().unwrap().running);
    drop(blocker);
    assert_eq!(ledger.snapshot().live_reserved_bytes, funded);
    context.clear_profiler_collector().unwrap();
    let epoch_only = ledger.snapshot().live_reserved_bytes;
    assert!(
        epoch_only > 0 && epoch_only < funded,
        "selected live frame retains only its charged epoch, not collector backing"
    );
    assert_eq!(frame.complete(&frame_context, Ok(42)).unwrap(), 42);
    drop(frame_context);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    let staged = context
        .prepare_profiler_collector(capacities, ProfilerHistoryMode::Sequence)
        .unwrap();
    context.commit_profiler_collector(staged).unwrap();
    let definition = context.prepare_profiler_script_definition(None).unwrap();
    assert!(definition.source_info().is_none());
    let (script_runtime, script) = context
        .clone()
        .enter_selected_profiler_script(definition.clone())
        .unwrap();
    script.complete(&script_runtime, Ok(())).unwrap();
    context.pause_profiler_collector().unwrap();
    let script_snapshot = futures::executor::block_on(context.snapshot_stopped_profiler()).unwrap();
    assert_eq!(script_snapshot.functions().len(), 1);
    assert_eq!(script_snapshot.invocations()[0].function, Some(0));
    assert!(script_snapshot.functions()[0].source_facts().is_none());
    let snapshot_bytes = ledger.snapshot().live_reserved_bytes;
    let evidence = script_snapshot.known_function_table_evidence();
    assert_eq!(
        (
            evidence.rows,
            evidence.missing_function_names,
            evidence.missing_file_names,
            evidence.missing_total_times
        ),
        (1, 1, 1, 0)
    );
    assert_eq!(
        ledger.snapshot().live_reserved_bytes,
        snapshot_bytes,
        "immutable evidence reading allocates no projection backing"
    );
    let known = script_snapshot
        .project_known_function_fields(&context, 0)
        .unwrap();
    assert!(!known.availability.file_name && known.availability.total_time);
    let Value::Struct(fields) = known.fields().value() else {
        panic!("known fields");
    };
    assert_eq!(
        fields.fields.keys().collect::<Vec<_>>(),
        ["NumCalls", "TotalTime"]
    );
    assert!(ledger.snapshot().live_reserved_bytes > snapshot_bytes);
    drop(known);
    assert_eq!(ledger.snapshot().live_reserved_bytes, snapshot_bytes);
    assert!(script_snapshot.invocations()[0]
        .script_definition()
        .unwrap()
        .same_definition(&definition));
    drop(definition);
    context.clear_profiler_collector().unwrap();
    assert!(
        ledger.snapshot().live_reserved_bytes > 0,
        "snapshot retains its exact script receipt"
    );
    assert_eq!(script_snapshot.known_function_table_evidence(), evidence);
    drop(script_snapshot);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    let definition_owner = std::sync::Arc::new(runmat_value::FunctionDefinitionOwner::default());
    let weak_owner = std::sync::Arc::downgrade(&definition_owner);
    let definition = runmat_value::FunctionDefinitionOwner::issue(&definition_owner, 9);
    let recipe = || crate::context::ProfilerFunctionMetadataRecipe {
        display_name: "leaf",
        qualified_binding_name: None,
        local_name: Some("leaf"),
        source_role: runmat_types::FunctionSourceRole::Local,
        class_owner: None,
        name_owner: Some(crate::context::ProfilerNameOwnerRecipe {
            display_name: "outer",
            source_role: runmat_types::FunctionSourceRole::Primary,
            origin: runmat_execution::FunctionBindingOrigin {
                program: runmat_execution::Digest::sha256("metadata owner fixture"),
                function: runmat_types::ProgramFunctionId(1),
            },
            kind: runmat_value::FunctionObservationNameOwnerKind::SourcePrimary,
        }),
    };
    context
        .prepare_profiler_function_metadata(&definition, recipe())
        .unwrap();
    let metadata_bytes = ledger.snapshot().live_reserved_bytes;
    let name_owner = definition
        .observation_metadata()
        .unwrap()
        .name_owner()
        .unwrap();
    assert_eq!(name_owner.display_name(), "outer");
    assert_eq!(
        name_owner.source_role(),
        runmat_types::FunctionSourceRole::Primary
    );
    assert_eq!(
        name_owner.kind(),
        runmat_value::FunctionObservationNameOwnerKind::SourcePrimary
    );
    assert!(metadata_bytes > 0);
    assert_eq!(
        definition.observation_metadata().unwrap().local_name(),
        Some("leaf")
    );
    context
        .prepare_profiler_function_metadata(&definition, recipe())
        .unwrap();
    assert_eq!(
        ledger.snapshot().live_reserved_bytes,
        metadata_bytes,
        "cached metadata performs no new allocation"
    );
    context
        .prepare_profiler_function_metadata(
            &definition,
            crate::context::ProfilerFunctionMetadataRecipe {
                name_owner: None,
                ..recipe()
            },
        )
        .unwrap();
    assert_eq!(
        definition
            .observation_metadata()
            .unwrap()
            .name_owner()
            .unwrap()
            .display_name(),
        "outer",
        "a narrower selected view cannot erase frozen facts"
    );
    assert!(context
        .prepare_profiler_function_metadata(
            &definition,
            crate::context::ProfilerFunctionMetadataRecipe {
                name_owner: Some(crate::context::ProfilerNameOwnerRecipe {
                    display_name: "wrong",
                    ..recipe().name_owner.unwrap()
                }),
                ..recipe()
            }
        )
        .is_err());
    assert!(context
        .prepare_profiler_function_metadata(
            &definition,
            crate::context::ProfilerFunctionMetadataRecipe {
                display_name: "replacement",
                ..recipe()
            }
        )
        .is_err());
    assert_eq!(
        definition.observation_metadata().unwrap().display_name(),
        "leaf"
    );
    assert_eq!(ledger.snapshot().live_reserved_bytes, metadata_bytes);
    let staged = context
        .prepare_profiler_collector(capacities, ProfilerHistoryMode::Sequence)
        .unwrap();
    context.commit_profiler_collector(staged).unwrap();
    let (observed, frame) = context
        .clone()
        .enter_semantic_profiler_frame(definition.clone(), None)
        .unwrap();
    let other_definition = std::sync::Arc::new(runmat_value::FunctionDefinitionOwner::default());
    let (child_context, child_frame) = observed
        .clone()
        .enter_semantic_profiler_frame(
            runmat_value::FunctionDefinitionOwner::issue(&other_definition, 11),
            None,
        )
        .unwrap();
    child_frame.complete(&child_context, Ok(())).unwrap();
    drop(child_context);
    frame.complete(&observed, Ok(())).unwrap();
    drop(observed);
    drop(other_definition);
    context.pause_profiler_collector().unwrap();
    let snapshot = futures::executor::block_on(context.snapshot_stopped_profiler()).unwrap();
    let projection_baseline = ledger.snapshot().live_reserved_bytes;
    let owner = HostControlAllocationOwner::capture(&context)
        .unwrap()
        .unwrap();
    let header = crate::context::host_effect::owned_output_claim_metadata_bytes();
    let blocker = owner
        .claim(usize::try_from(ledger.snapshot().free_bytes()).unwrap() - header)
        .unwrap();
    assert!(snapshot.project_known_function_fields(&context, 0).is_err());
    assert!(snapshot.project_known_function_table(&context).is_err());
    assert!(
        futures::executor::block_on(snapshot.project_observed_function_relations(&context, 0))
            .is_err()
    );
    assert!(futures::executor::block_on(snapshot.project_known_report_fields(&context)).is_err());
    drop(blocker);
    assert_eq!(ledger.snapshot().live_reserved_bytes, projection_baseline);
    let projected = snapshot.project_known_function_fields(&context, 0).unwrap();
    assert!(projected.availability.function_name);
    let Value::Struct(fields) = projected.fields().value() else {
        panic!("known fields")
    };
    let Value::CharArray(name) = &fields.fields["FunctionName"] else {
        panic!("character name")
    };
    assert_eq!(
        name.try_row_string().unwrap().as_deref(),
        Some("outer>leaf")
    );
    drop(projected);
    assert_eq!(ledger.snapshot().live_reserved_bytes, projection_baseline);
    let table = snapshot.project_known_function_table(&context).unwrap();
    assert!(!table.common_availability.function_name);
    assert!(table.row_availability()[0].function_name);
    assert!(!table.row_availability()[1].function_name);
    let Value::StructArray(values) = table.table().value() else {
        panic!("managed FunctionTable")
    };
    assert_eq!(values.shape(), &[2, 1]);
    assert_eq!(
        values.field_values("NumCalls").unwrap(),
        &[Value::Num(1.), Value::Num(1.)]
    );
    drop(table);
    assert_eq!(ledger.snapshot().live_reserved_bytes, projection_baseline);
    let relations =
        futures::executor::block_on(snapshot.project_observed_function_relations(&context, 0))
            .unwrap();
    let Value::Struct(child) = relations.children().unwrap().value() else {
        panic!("funded child relation");
    };
    assert_eq!(child.fields["Index"], Value::Num(2.));
    assert!(ledger.snapshot().live_reserved_bytes > projection_baseline);
    drop(relations);
    assert_eq!(ledger.snapshot().live_reserved_bytes, projection_baseline);
    let paired =
        futures::executor::block_on(snapshot.project_known_report_fields(&context)).unwrap();
    assert_eq!(paired.row_availability().len(), 2);
    assert!(paired.history_truncated);
    let Value::Struct(report) = paired.fields().value() else {
        panic!("funded paired report")
    };
    assert_eq!(snapshot.clock_speed_hz(), None);
    assert!(paired.prerequisites.clock_speed_unavailable);
    assert!(!report.fields.contains_key("ClockSpeed"));
    let Value::Tensor(history) = &report.fields["FunctionHistory"] else {
        panic!("funded double history")
    };
    assert_eq!(history.shape(), &[2, 2]);
    assert_eq!(history.as_f64_slice().unwrap(), &[0., 1., 0., 2.]);
    assert!(ledger.snapshot().live_reserved_bytes > projection_baseline);
    drop(paired);
    assert_eq!(ledger.snapshot().live_reserved_bytes, projection_baseline);
    drop(snapshot);
    context.clear_profiler_collector().unwrap();
    assert_eq!(ledger.snapshot().live_reserved_bytes, metadata_bytes);
    let staged = context
        .prepare_profiler_collector(capacities, ProfilerHistoryMode::Sequence)
        .unwrap();
    context.commit_profiler_collector(staged).unwrap();
    let (parent, parent_frame) = context.clone().enter_unidentified_profiler_frame().unwrap();
    let (child, child_frame) = parent
        .clone()
        .enter_semantic_profiler_frame(definition.clone(), None)
        .unwrap();
    child_frame.complete(&child, Ok(())).unwrap();
    parent_frame.complete(&parent, Ok(())).unwrap();
    context.pause_profiler_collector().unwrap();
    let unindexed = futures::executor::block_on(context.snapshot_stopped_profiler()).unwrap();
    let failure_baseline = ledger.snapshot().live_reserved_bytes;
    assert_eq!(unindexed.functions().len(), 1);
    assert_eq!(unindexed.history()[0].function, None);
    match futures::executor::block_on(unindexed.project_known_report_fields(&context)) {
        Err(error) => assert_eq!(error.identifier(), Some("RunMat:Profiler:IncompleteReport")),
        Ok(_) => panic!("unnamed parent cannot borrow the child's row index"),
    }
    assert_eq!(
        ledger.snapshot().live_reserved_bytes,
        failure_baseline,
        "a failed history projection releases its admitted table and temporary output"
    );
    drop(unindexed);
    context.clear_profiler_collector().unwrap();
    assert_eq!(ledger.snapshot().live_reserved_bytes, metadata_bytes);
    drop(definition);
    assert!(
        !definition_owner.has_handles(),
        "metadata has no counted lease backedge"
    );
    assert_eq!(
        ledger.snapshot().live_reserved_bytes,
        metadata_bytes,
        "the actual definition owner still retains metadata"
    );
    drop(definition_owner);
    assert!(weak_owner.upgrade().is_none());
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    let method_owner = std::sync::Arc::new(runmat_value::FunctionDefinitionOwner::default());
    let method = runmat_value::FunctionDefinitionOwner::issue(&method_owner, 10);
    let class = runmat_types::ClassMethodOwner {
        declaring_class: runmat_types::ClassIdentity::new("pkg.Example").unwrap(),
        method: runmat_types::MethodName("step".into()),
        is_static: false,
        role: runmat_types::ClassMethodRole::Ordinary,
    };
    context
        .prepare_profiler_function_metadata(
            &method,
            crate::context::ProfilerFunctionMetadataRecipe {
                display_name: "step",
                qualified_binding_name: None,
                local_name: None,
                source_role: runmat_types::FunctionSourceRole::Method,
                class_owner: Some(&class),
                name_owner: None,
            },
        )
        .unwrap();
    let observed = method
        .observation_metadata()
        .unwrap()
        .class_owner()
        .unwrap();
    assert_eq!(observed.declaring_class(), "pkg.Example");
    assert_eq!(observed.method(), "step");
    assert!(!observed.is_static());
    assert_eq!(observed.role(), runmat_types::ClassMethodRole::Ordinary);
    let method_bytes = ledger.snapshot().live_reserved_bytes;
    context
        .prepare_profiler_function_metadata(
            &method,
            crate::context::ProfilerFunctionMetadataRecipe {
                display_name: "step",
                qualified_binding_name: None,
                local_name: None,
                source_role: runmat_types::FunctionSourceRole::Method,
                class_owner: Some(&class),
                name_owner: recipe().name_owner,
            },
        )
        .unwrap();
    assert!(
        method
            .observation_metadata()
            .unwrap()
            .name_owner()
            .is_none(),
        "a later view does not mutate the first unknown descriptor"
    );
    assert_eq!(ledger.snapshot().live_reserved_bytes, method_bytes);
    drop(method);
    assert!(!method_owner.has_handles());
    drop(method_owner);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    let staged = context
        .prepare_profiler_collector(capacities, ProfilerHistoryMode::Sequence)
        .unwrap();
    context.commit_profiler_collector(staged).unwrap();
    let active = context.begin_profiler_invocation(None).unwrap();
    cancellation.cancel(CancellationReason::User);
    assert!(matches!(
        active.finish(&context),
        Err(ProfilerCollectorError::Cancelled)
    ));
    assert_eq!(
        context.profiler_collector_status().unwrap().fault,
        Some(ProfilerFault::Cancelled)
    );
    context.clear_profiler_collector().unwrap();
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
}

#[test]
fn admitted_collection_blocks_survive_retirement_without_new_growth() {
    use allocator_api2::alloc::Allocator;
    use std::alloc::Layout;

    for layout in [
        Layout::from_size_align(37, 64).unwrap(),
        Layout::from_size_align(0, 64).unwrap(),
    ] {
        let ledger = ManagedHostEffectLedger::new(65_536);
        let context = runtime(
            RuntimeServicePorts::default().with_parallel(Rc::new(ManagedParallel(ledger.clone()))),
        );
        let physical = AdmittedCollectionAllocator::requested_bytes(layout).unwrap();
        let charged = HostAllocationPlan::retained_exact_output_bytes(
            physical as u64,
            AdmittedCollectionAllocator::retained_claim_count(),
        )
        .unwrap();
        let receipt = HostAllocationReceipt::admit(
            Some(&context),
            HostAllocationPlan::new(0, charged).unwrap(),
        )
        .unwrap()
        .unwrap();
        let allocator = AdmittedCollectionAllocator::new(receipt.output_permit(&context).unwrap());
        let block = allocator.allocate(layout).unwrap();
        let pointer = block.cast::<u8>();
        assert_eq!(pointer.as_ptr().align_offset(layout.align()), 0);
        // SAFETY: the returned block has exactly the requested writable size.
        unsafe { pointer.as_ptr().write_bytes(0x5a, layout.size()) };
        drop(receipt);
        assert_eq!(ledger.snapshot().live_claimed_bytes, charged);
        assert_eq!(ledger.snapshot().live_reserved_bytes, charged);
        let replacement = Layout::from_size_align(layout.size() + 1, layout.align()).unwrap();
        // SAFETY: pointer/layout identify the live block. Failed growth must
        // leave it owned by the original allocation, even after revocation.
        assert!(unsafe { allocator.clone().grow(pointer, layout, replacement) }.is_err());
        for index in 0..layout.size() {
            // SAFETY: the original block remains live after failed growth.
            assert_eq!(unsafe { pointer.as_ptr().add(index).read() }, 0x5a);
        }
        // SAFETY: consume the sole block with its original exact layout.
        unsafe { allocator.deallocate(pointer, layout) };
        assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    }
}

#[test]
fn operation_collection_growth_uses_only_the_installed_receipt() {
    use allocator_api2::alloc::Allocator;
    use std::alloc::Layout;

    let ledger = ManagedHostEffectLedger::new(65_536);
    let context = runtime(
        RuntimeServicePorts::default().with_parallel(Rc::new(ManagedParallel(ledger.clone()))),
    );
    let layout = Layout::from_size_align(41, 16).unwrap();
    let block = HostAllocationPlan::retained_exact_output_bytes(
        AdmittedCollectionAllocator::requested_bytes(layout).unwrap() as u64,
        AdmittedCollectionAllocator::retained_claim_count(),
    )
    .unwrap();
    let first = HostAllocationReceipt::admit(
        Some(&context),
        HostAllocationPlan::new(0, OperationPermitGate::retained_bytes().unwrap() + block).unwrap(),
    )
    .unwrap()
    .unwrap();
    let gate = OperationPermitGate::prepare(&first.output_permit(&context).unwrap()).unwrap();
    let allocator = OperationCollectionAllocator::new(gate.clone());
    assert!(allocator.allocate(layout).is_err());
    let installed = gate
        .install(first.output_permit(&context).unwrap())
        .unwrap();
    assert!(matches!(
        gate.install(first.output_permit(&context).unwrap()),
        Err(OperationPermitGateError::AlreadyInstalled)
    ));
    let first_block = allocator.allocate(layout).unwrap().cast::<u8>();
    drop(installed);
    drop(first);
    assert!(allocator.allocate(layout).is_err());

    let second =
        HostAllocationReceipt::admit(Some(&context), HostAllocationPlan::new(0, block).unwrap())
            .unwrap()
            .unwrap();
    let installed = gate
        .install(second.output_permit(&context).unwrap())
        .unwrap();
    let second_block = allocator.allocate(layout).unwrap().cast::<u8>();
    drop(installed);
    drop(second);
    unsafe {
        allocator.deallocate(first_block, layout);
        allocator.deallocate(second_block, layout);
    }
    assert_eq!(
        ledger.snapshot().live_claimed_bytes,
        OperationPermitGate::retained_bytes().unwrap()
    );
    drop(allocator);
    drop(gate);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
}

#[test]
fn session_random_state_claim_survives_snapshot_and_rehomes_before_cow() {
    use crate::builtins::common::random::RandomState;

    let ledger = ManagedHostEffectLedger::new_with_epoch(16_384, 19);
    let runtime = runtime(
        RuntimeServicePorts::default().with_parallel(Rc::new(ManagedParallel(ledger.clone()))),
    );
    let mut state = RandomState::seeded(41);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    state.prepare_mutation(Some(&runtime)).unwrap();
    let one_state = ledger.snapshot().live_claimed_bytes;
    assert!(one_state > 624 * 4);
    let saved = state.clone();
    state.advance_uniforms(1, Some(&runtime)).unwrap();
    assert_eq!(ledger.snapshot().live_claimed_bytes, 2 * one_state);

    let next_ledger = ManagedHostEffectLedger::new_with_epoch(16_384, 20);
    let rebound = runtime.clone().with_service_ports(
        RuntimeServicePorts::default().with_parallel(Rc::new(ManagedParallel(next_ledger.clone()))),
    );
    state.advance_uniforms(1, Some(&rebound)).unwrap();
    assert_eq!(ledger.snapshot().live_claimed_bytes, one_state);
    assert_eq!(next_ledger.snapshot().live_claimed_bytes, one_state);
    drop(saved);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    drop(state);
    assert_eq!(next_ledger.snapshot().live_claimed_bytes, 0);
}

#[test]
fn session_random_state_rejects_missing_owner_and_cancel_before_claim() {
    use crate::builtins::common::random::RandomState;

    let unmanaged = runtime(RuntimeServicePorts::default().with_parallel(Rc::new(UnmanagedFinite)));
    let mut state = RandomState::seeded(41);
    assert!(state.prepare_mutation(Some(&unmanaged)).is_err());
    assert_eq!(state, RandomState::seeded(41));

    let ledger = ManagedHostEffectLedger::new_with_epoch(16_384, 21);
    let cancellation = CancellationSource::new();
    let cancelled = runtime(
        RuntimeServicePorts::default().with_parallel(Rc::new(ManagedParallel(ledger.clone()))),
    )
    .with_cancellation_token(cancellation.token());
    cancellation.cancel(CancellationReason::User);
    assert!(state.prepare_mutation(Some(&cancelled)).is_err());
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
}

#[test]
fn retained_state_rechecks_ledgers_epoch_even_if_service_reports_stale_epoch() {
    use crate::builtins::common::random::RandomState;

    let ledger = ManagedHostEffectLedger::new_with_epoch(16_384, 27);
    let runtime = runtime(
        RuntimeServicePorts::default()
            .with_parallel(Rc::new(StaleReportedParallel(ledger.clone(), 27))),
    );
    let mut state = RandomState::seeded(41);
    state.prepare_mutation(Some(&runtime)).unwrap();
    let live = ledger.snapshot().live_claimed_bytes;
    ledger.set_epoch_for_test(28);
    assert!(state.prepare_mutation(Some(&runtime)).is_err());
    assert_eq!(ledger.snapshot().live_claimed_bytes, live);
    drop(state);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
}

#[test]
fn ordinary_numeric_call_shares_one_ledger_and_transfers_retained_output() {
    let scratch = HostAllocationPlan::numeric_workspace_bytes(NumericDType::F64, 4).unwrap();
    let output = HostAllocationPlan::retained_tensor_bytes(NumericDType::F64, &[1, 4]).unwrap();
    let plan = HostAllocationPlan::new(scratch, output).unwrap();
    let ledger = ManagedHostEffectLedger::new_with_epoch(scratch + output, 7);
    let runtime = runtime(
        RuntimeServicePorts::default().with_parallel(Rc::new(ManagedParallel(ledger.clone()))),
    );
    let receipt = HostAllocationReceipt::admit(Some(&runtime), plan)
        .unwrap()
        .unwrap();
    assert_eq!(ledger.snapshot().live_reserved_bytes, scratch + output);
    let mut workspace = receipt
        .temporary_numeric(&runtime, NumericDType::F64, 4)
        .unwrap();
    workspace
        .as_f64_slice_mut()
        .unwrap()
        .copy_from_slice(&[1.0, 2.0, 3.0, 4.0]);
    assert_eq!(ledger.snapshot().live_claimed_bytes, scratch);
    drop(workspace);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);

    let mut native_samples = receipt
        .temporary_numeric(&runtime, NumericDType::I16, 4)
        .unwrap();
    native_samples.set_value(0, NumericScalar::I16(17)).unwrap();
    assert!(matches!(
        native_samples.data_view(),
        runmat_accelerate_api::HostNumericDataView::I16(values) if values == [17, 0, 0, 0]
    ));
    drop(native_samples);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);

    let tensor = receipt
        .with_output_allocation(&runtime, |permit| {
            let mut allocation = ExactHostTensor2dAllocation::new(NumericDType::F64, 1, 4, permit)?;
            allocation
                .as_f64_slice_mut()
                .unwrap()
                .copy_from_slice(&[1.0, 2.0, 3.0, 4.0]);
            allocation.into_tensor()
        })
        .unwrap();
    assert_eq!(tensor.materialize_f64(), vec![1.0, 2.0, 3.0, 4.0]);
    drop(receipt);
    assert_eq!(ledger.snapshot().live_reserved_bytes, output);
    assert_eq!(ledger.snapshot().live_claimed_bytes, output);
    drop(tensor);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);

    // Character conversion retains exactly the same final double owner.
    let chars = runmat_value::CharArray::from_code_units(
        [65, 233, 0xD800, 4]
            .map(runmat_value::Utf16CodeUnit::from_raw)
            .to_vec(),
        2,
        2,
    )
    .unwrap();
    let converted =
        crate::builtins::common::tensor::character_numeric::to_double(Some(&runtime), &chars)
            .unwrap();
    assert_eq!(converted.shape(), [2, 2]);
    assert_eq!(converted.materialize_f64(), vec![65., 55296., 233., 4.]);
    assert_eq!(ledger.snapshot().live_claimed_bytes, output);
    drop(converted);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
}

#[test]
fn complex_scratch_uses_one_claimed_interleaved_real_backing() {
    let scratch = HostAllocationPlan::complex_workspace_bytes(3).unwrap();
    let ledger = ManagedHostEffectLedger::new_with_epoch(scratch, 7);
    let runtime = runtime(
        RuntimeServicePorts::default().with_parallel(Rc::new(ManagedParallel(ledger.clone()))),
    );
    let receipt =
        HostAllocationReceipt::admit(Some(&runtime), HostAllocationPlan::new(scratch, 0).unwrap())
            .unwrap()
            .unwrap();
    let mut workspace = receipt.temporary_complex(&runtime, 3).unwrap();
    assert_eq!(workspace.len(), 3);
    assert_eq!(
        workspace.get(2),
        Some(num_complex::Complex64::new(0.0, 0.0))
    );
    assert_eq!(
        workspace.set(2, num_complex::Complex64::new(4.0, -1.0)),
        Some(())
    );
    assert_eq!(
        workspace.get(2),
        Some(num_complex::Complex64::new(4.0, -1.0))
    );
    assert_eq!(workspace.get(3), None);
    assert_eq!(ledger.snapshot().live_claimed_bytes, scratch);
    drop(workspace);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);

    let mut lanes = receipt
        .temporary_numeric(&runtime, NumericDType::F64, 6)
        .unwrap();
    lanes.as_complex_f64_slice_mut().unwrap()[1] = runmat_value::ComplexElement(2.0, -3.0);
    assert_eq!(lanes.as_f64_slice().unwrap()[2..4], [2.0, -3.0]);
    drop(lanes);
    let mut singles = receipt
        .temporary_numeric(&runtime, NumericDType::F32, 6)
        .unwrap();
    singles.as_complex_f32_slice_mut().unwrap()[2] = runmat_value::ComplexElement(4.0, -5.0);
    assert_eq!(singles.as_f32_slice_mut().unwrap()[4..6], [4.0, -5.0]);
    drop(singles);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
}

#[test]
fn builtin_continuation_keeps_box_claim_after_ready_and_rechecks_before_poll() {
    let ledger = ManagedHostEffectLedger::new_with_epoch(1 << 20, 19);
    let cancellation = CancellationSource::new();
    let runtime = runtime(
        RuntimeServicePorts::default().with_parallel(Rc::new(ManagedParallel(ledger.clone()))),
    )
    .with_cancellation_token(cancellation.token());
    runtime.set_error_namespace("ContinuationScope");

    let polled = Rc::new(std::cell::Cell::new(false));
    let observed = polled.clone();
    let mut pending =
        crate::builtin::admitted_builtin_future(Some(&runtime), "continuation_test", async move {
            observed.set(true);
            Ok(crate::execution::RootedValueSequence::new(
                runmat_value::ValueSequence::single(Value::Num(4.0)).unwrap(),
            )
            .unwrap())
        });
    let charged = ledger.snapshot().live_reserved_bytes;
    assert!(charged > 0);
    cancellation.cancel(CancellationReason::User);
    let error = futures::executor::block_on(pending.as_mut()).unwrap_err();
    assert_eq!(error.identifier(), Some("ContinuationScope:Cancelled"));
    assert!(
        !polled.get(),
        "revoked continuation must not enter builtin body"
    );
    assert!(error
        .source
        .as_deref()
        .and_then(|source| source.downcast_ref::<crate::execution::ExecutionServiceError>())
        .is_some_and(|source| matches!(
            source,
            crate::execution::ExecutionServiceError::Cancelled
        )));
    assert_eq!(ledger.snapshot().live_reserved_bytes, charged);
    drop(pending);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);

    let fresh = runtime.with_cancellation_token(CancellationSource::new().token());
    let mut completed =
        crate::builtin::admitted_builtin_future(Some(&fresh), "continuation_test", async {
            Ok(crate::execution::RootedValueSequence::new(
                runmat_value::ValueSequence::single(Value::Num(5.0)).unwrap(),
            )
            .unwrap())
        });
    let charged = ledger.snapshot().live_reserved_bytes;
    assert!(charged > 0);
    let output = futures::executor::block_on(completed.as_mut()).unwrap();
    assert_eq!(ledger.snapshot().live_reserved_bytes, charged);
    drop(output);
    drop(completed);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);

    // An unbounded invocation has no allocation receipt, but still owns its
    // cancellation boundary both before entry and after a successful poll.
    for cancel_before_poll in [true, false] {
        let source = CancellationSource::new();
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                .with_cancellation_token(source.token());
        runtime.set_error_namespace("UnboundedContinuation");
        let polled = Rc::new(std::cell::Cell::new(false));
        let observed = polled.clone();
        let inside = source.clone();
        let pending = crate::builtin::admitted_builtin_future(
            Some(&runtime),
            "continuation_test",
            async move {
                observed.set(true);
                inside.cancel(CancellationReason::User);
                Ok(crate::execution::RootedValueSequence::new(
                    runmat_value::ValueSequence::single(Value::Num(6.0)).unwrap(),
                )
                .unwrap())
            },
        );
        if cancel_before_poll {
            source.cancel(CancellationReason::User);
        }
        let error = futures::executor::block_on(pending).unwrap_err();
        assert_eq!(polled.get(), !cancel_before_poll);
        assert_eq!(error.identifier(), Some("UnboundedContinuation:Cancelled"));
    }
}

#[test]
fn owned_cpu_work_retains_scratch_after_cancelled_caller_retires_receipt() {
    let scratch = HostAllocationPlan::numeric_workspace_bytes(NumericDType::F64, 4).unwrap();
    let ledger = ManagedHostEffectLedger::new_with_epoch(scratch, 13);
    let runtime = runtime(
        RuntimeServicePorts::default().with_parallel(Rc::new(ManagedParallel(ledger.clone()))),
    );
    let receipt =
        HostAllocationReceipt::admit(Some(&runtime), HostAllocationPlan::new(scratch, 0).unwrap())
            .unwrap()
            .unwrap();
    let retained = receipt.retain_scratch_for_cpu_work();
    drop(receipt);
    assert_eq!(ledger.snapshot().live_reserved_bytes, scratch);
    drop(retained);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}

#[test]
fn output_allocation_restores_control_cause_and_drops_unpublished_claim() {
    let output = HostAllocationPlan::retained_tensor_bytes(NumericDType::F64, &[1, 2]).unwrap();
    let plan = HostAllocationPlan::new(0, output).unwrap();
    let ledger = ManagedHostEffectLedger::new_with_epoch(output, 11);
    let cancellation = CancellationSource::new();
    let runtime = runtime(
        RuntimeServicePorts::default().with_parallel(Rc::new(ManagedParallel(ledger.clone()))),
    )
    .with_cancellation_token(cancellation.token());
    let receipt = HostAllocationReceipt::admit(Some(&runtime), plan)
        .unwrap()
        .unwrap();
    let result = receipt.with_output_allocation(&runtime, |permit| {
        let mut allocation = ExactHostTensor2dAllocation::new(NumericDType::F64, 1, 2, permit)?;
        allocation
            .as_f64_slice_mut()
            .unwrap()
            .copy_from_slice(&[3.0, 4.0]);
        cancellation.cancel(CancellationReason::User);
        allocation.into_tensor()
    });
    assert!(matches!(result, Err(HostAllocationError::Cancelled)));
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    drop(receipt);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);

    let fresh = runtime.with_cancellation_token(CancellationSource::new().token());
    let receipt = HostAllocationReceipt::admit(Some(&fresh), plan)
        .unwrap()
        .unwrap();
    let result = receipt.with_output_allocation(&fresh, |permit| {
        fresh.invalidate_host_effect_session_authority();
        ExactHostTensor2dAllocation::new(NumericDType::F64, 1, 2, permit)
    });
    assert!(matches!(result, Err(HostAllocationError::StaleAuthority)));
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    drop(receipt);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}

#[test]
fn retained_view_claim_outlives_stage_receipt_without_holding_scratch() {
    let view = 80;
    let per_view = HostAllocationPlan::retained_view_bytes(view).unwrap();
    let issuer_bytes = HostAllocationPlan::retained_view_issuer_bytes().unwrap();
    let retained = per_view + issuer_bytes;
    let ledger = ManagedHostEffectLedger::new_with_epoch(retained + per_view + 32, 11);
    let runtime = runtime(
        RuntimeServicePorts::default().with_parallel(Rc::new(ManagedParallel(ledger.clone()))),
    );
    let receipt = HostAllocationReceipt::admit(
        Some(&runtime),
        HostAllocationPlan::new(32, retained).unwrap(),
    )
    .unwrap()
    .unwrap();
    let permit = receipt.retained_view_permit(&runtime).unwrap();
    let claim = permit.claim_view(view).unwrap();
    let issuer = claim.issuer();
    drop(receipt);
    assert_eq!(ledger.snapshot().live_claimed_bytes, retained);
    assert_eq!(ledger.snapshot().live_reserved_bytes, retained);
    drop(permit);
    let derived = issuer.clone().reserve_view(view).unwrap();
    assert_eq!(ledger.snapshot().live_claimed_bytes, retained + per_view);
    assert!(matches!(
        issuer.clone().reserve_view(view),
        Err(runmat_execution::resource::RetainedHostViewError::ExceedsCapacity)
    ));
    drop(claim);
    assert_eq!(
        ledger.snapshot().live_claimed_bytes,
        issuer_bytes + per_view
    );
    drop(derived);
    assert_eq!(ledger.snapshot().live_claimed_bytes, issuer_bytes);
    drop(issuer);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}

#[test]
fn finite_requires_its_managed_owner_and_cancellation_or_rebind_revokes_new_claims() {
    let plan = HostAllocationPlan::new(16, 16).unwrap();
    let unmanaged = runtime(RuntimeServicePorts::default().with_parallel(Rc::new(UnmanagedFinite)));
    assert!(matches!(
        HostAllocationReceipt::admit(Some(&unmanaged), plan),
        Err(HostAllocationError::MissingManagedOwner)
    ));
    let unbounded = runtime(RuntimeServicePorts::default());
    assert!(HostAllocationReceipt::admit(Some(&unbounded), plan)
        .unwrap()
        .is_none());
    assert!(HostAllocationReceipt::admit(None, plan).unwrap().is_none());
    assert!(HostAllocationPlan::new(u64::MAX, 1).is_err());

    // Actual sparse product ingress must use the explicit original policy even
    // when there is no ambient owner or a foreign unbounded owner is installed.
    let sparse = Value::SparseTensor(
        runmat_value::SparseTensor::new(2, 2, vec![0, 1, 2], vec![0, 1], vec![2., 3.]).unwrap(),
    );
    let dense = Value::Tensor(runmat_value::Tensor::new(vec![1., 2., 3., 4.], vec![2, 2]).unwrap());
    let product = |original: &RuntimeContext| {
        futures::executor::block_on(
            crate::builtins::math::linalg::ops::matrix_arithmetic::mtimes::mtimes_eval_in_context(
                original, &sparse, &dense,
            ),
        )
    };
    assert!(crate::context::legacy::active().is_none());
    let small_ledger = ManagedHostEffectLedger::new_with_epoch(31, 3);
    let small_runtime = runtime(
        RuntimeServicePorts::default()
            .with_parallel(Rc::new(ManagedParallel(small_ledger.clone()))),
    );
    for foreign in [false, true] {
        let _ambient = foreign.then(|| unbounded.enter());
        let error = product(&small_runtime).expect_err("explicit finite sparse owner");
        assert_eq!(
            error.identifier(),
            Some("RunMat:Placement:InsufficientResourceEvidence")
        );
    }
    assert!(matches!(
        HostAllocationReceipt::admit(Some(&small_runtime), plan),
        Err(HostAllocationError::Resource(_))
    ));
    assert_eq!(small_ledger.snapshot().live_reserved_bytes, 0);

    let ledger = ManagedHostEffectLedger::new_with_epoch(32, 3);
    let cancellation = CancellationSource::new();
    let runtime = runtime(
        RuntimeServicePorts::default().with_parallel(Rc::new(ManagedParallel(ledger.clone()))),
    )
    .with_cancellation_token(cancellation.token());
    let owner = HostAllocationReceipt::capture_owner(Some(&runtime))
        .unwrap()
        .unwrap();
    assert_eq!(
        ledger.snapshot().live_reserved_bytes,
        0,
        "a read-only checkpoint grants no bytes"
    );
    let probe = HostAllocationReceipt::admit(Some(&runtime), plan)
        .unwrap()
        .unwrap();
    drop(probe);
    owner.check(&runtime).unwrap();
    let receipt = HostAllocationReceipt::admit(Some(&runtime), plan)
        .unwrap()
        .unwrap();
    cancellation.cancel(CancellationReason::User);
    assert!(matches!(
        owner.check(&runtime),
        Err(HostAllocationError::Cancelled)
    ));
    assert!(matches!(
        receipt.checkpoint(&runtime),
        Err(HostAllocationError::Cancelled)
    ));
    drop(receipt);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);

    for foreign in [false, true] {
        let _ambient = foreign.then(|| unbounded.enter());
        let error = product(&runtime).expect_err("explicit cancelled sparse owner");
        assert_eq!(
            error.identifier(),
            Some(format!("{}:Cancelled", runtime.error_namespace()).as_str())
        );
        assert_eq!(
            error.failure_origin(),
            crate::runtime_error::RuntimeFailureOrigin::ExecutionControlCancellation
        );
        assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
        let mut cause: &(dyn std::error::Error + 'static) = &error;
        let mut typed_cancelled = false;
        loop {
            typed_cancelled |= matches!(
                cause.downcast_ref::<crate::execution::ExecutionServiceError>(),
                Some(crate::execution::ExecutionServiceError::Cancelled)
            );
            let Some(next) = cause.source() else { break };
            cause = next;
        }
        assert!(
            typed_cancelled,
            "original typed cancellation cause must survive any presentation wrapper"
        );
    }

    let fresh = runtime.with_cancellation_token(CancellationSource::new().token());
    let receipt = HostAllocationReceipt::admit(Some(&fresh), plan)
        .unwrap()
        .unwrap();
    let owner = HostAllocationReceipt::capture_owner(Some(&fresh))
        .unwrap()
        .unwrap();
    {
        let other = CancellationSource::new();
        let _scope = fresh.scoped_cancellation_token(other.token());
        assert!(matches!(
            owner.check(&fresh),
            Err(HostAllocationError::StaleAuthority)
        ));
    }
    owner.check(&fresh).unwrap();
    fresh.invalidate_host_effect_session_authority();
    assert!(matches!(
        owner.check(&fresh),
        Err(HostAllocationError::StaleAuthority)
    ));
    assert!(matches!(
        receipt.checkpoint(&fresh),
        Err(HostAllocationError::StaleAuthority)
    ));
    drop(receipt);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    let owner = HostAllocationReceipt::capture_owner(Some(&fresh))
        .unwrap()
        .unwrap();
    ledger.set_epoch_for_test(4);
    assert!(matches!(
        owner.check(&fresh),
        Err(HostAllocationError::StaleAuthority)
    ));
}

#[test]
fn destination_end_rejects_rotated_owner_before_preparing_receiver() {
    use crate::sequence::SequenceDestinationBuilder;
    use futures::executor::block_on;

    let ledger = ManagedHostEffectLedger::new(65_536);
    let context = runtime(
        RuntimeServicePorts::default().with_parallel(Rc::new(ManagedParallel(ledger.clone()))),
    );
    let builder = SequenceDestinationBuilder::new_in_context(&context, &Value::Num(3.0))
        .expect("destination with original owner");
    let before = ledger.snapshot().live_reserved_bytes;
    {
        let rotated = CancellationSource::new();
        let _scope = context.scoped_cancellation_token(rotated.token());
        block_on(builder.prepare_current_receiver_for_end_in_context(&context, None))
            .expect_err("end must validate the original owner before receiver preparation");
        assert_eq!(ledger.snapshot().live_reserved_bytes, before);
    }
    block_on(builder.prepare_current_receiver_for_end_in_context(&context, None))
        .expect("original owner remains usable after the temporary scope");
    // Ordinary destinations retain finite metadata support, but capturing
    // presently unquoted method-frame backing must refuse before its factory.
    let called = std::cell::Cell::new(false);
    let frame_builder = SequenceDestinationBuilder::new_in_context(&context, &Value::Num(3.0))
        .expect("ordinary finite builder");
    let error = frame_builder
        .with_method_frame_factory_in_context(&context, || {
            called.set(true);
            Ok(crate::object::protocol::ObjectAccessContext::default())
        })
        .expect_err("method-frame backing needs a complete quote");
    assert_eq!(
        error.identifier(),
        Some("RunMat:Placement:InsufficientResourceEvidence")
    );
    assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
    assert!(!called.get());
    assert_eq!(ledger.snapshot().live_reserved_bytes, before);
    context.invalidate_host_effect_session_authority();
    block_on(builder.prepare_current_receiver_for_end_in_context(&context, None))
        .expect_err("session invalidation revokes the original builder");
    drop(builder);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}
