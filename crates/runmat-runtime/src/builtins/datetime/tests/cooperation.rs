use super::*;
use crate::context::{RuntimeContext, RuntimeServiceFuture};
use crate::execution::RootedValueSequence;
use crate::execution::{
    AwaitAction, CpuCooperationPolicy, DeferredCall, ExecutionServiceError,
    RuntimeExecutionServices,
};
use runmat_execution::cancellation::CancellationSource;
use runmat_execution::{
    CancellationReason, ExecutionHandleSnapshot, ExecutionScopeId, FutureHandle, PoolHandle,
    PoolRequest, PoolSnapshot, TaskHandle, TaskResultClaim,
};
use std::cell::Cell;
use std::error::Error;
use std::future::Future;
use std::num::NonZeroU64;
use std::pin::Pin;
use std::rc::Rc;
use std::task::{Context, Poll};

struct PendingTurn {
    dropped: Rc<Cell<bool>>,
    ready: Option<Rc<Cell<bool>>>,
}
impl Future for PendingTurn {
    type Output = Result<(), ExecutionServiceError>;
    fn poll(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Self::Output> {
        if self.ready.as_ref().is_some_and(|ready| ready.get()) {
            Poll::Ready(Ok(()))
        } else {
            Poll::Pending
        }
    }
}
impl Drop for PendingTurn {
    fn drop(&mut self) {
        self.dropped.set(true);
    }
}

struct PendingDateService {
    turns: Rc<Cell<usize>>,
    dropped: Rc<Cell<bool>>,
    quantum: u64,
    ready: Option<Rc<Cell<bool>>>,
}
impl RuntimeExecutionServices for PendingDateService {
    fn cpu_cooperation_policy(&self) -> CpuCooperationPolicy {
        CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(self.quantum).unwrap())
    }
    fn cooperate_cpu(&self) -> RuntimeServiceFuture<Result<(), ExecutionServiceError>> {
        self.turns.set(self.turns.get() + 1);
        Box::pin(PendingTurn {
            dropped: self.dropped.clone(),
            ready: self.ready.clone(),
        })
    }
    fn scope_id(&self) -> ExecutionScopeId {
        ExecutionScopeId::derive(&[b"datetime-cellstr-test"])
    }
    fn current_pool(&self) -> Result<Option<PoolSnapshot>, ExecutionServiceError> {
        Ok(None)
    }
    fn ensure_pool(&self, _: PoolRequest) -> Result<PoolSnapshot, ExecutionServiceError> {
        Err(ExecutionServiceError::UnknownHandle)
    }
    fn close_pool(&self, _: &PoolHandle) -> Result<(), ExecutionServiceError> {
        Err(ExecutionServiceError::UnknownHandle)
    }
    fn create_future(&self, _: DeferredCall) -> Result<FutureHandle, ExecutionServiceError> {
        Err(ExecutionServiceError::UnknownHandle)
    }
    fn spawn(&self, _: &FutureHandle) -> Result<TaskHandle, ExecutionServiceError> {
        Err(ExecutionServiceError::UnknownHandle)
    }
    fn inspect_future(
        &self,
        _: &FutureHandle,
    ) -> Result<ExecutionHandleSnapshot, ExecutionServiceError> {
        Err(ExecutionServiceError::UnknownHandle)
    }
    fn inspect_task(
        &self,
        _: &TaskHandle,
    ) -> Result<ExecutionHandleSnapshot, ExecutionServiceError> {
        Err(ExecutionServiceError::UnknownHandle)
    }
    fn claim_next_task_result(
        &self,
        _: &[runmat_value::SharedTaskHandle],
    ) -> Result<TaskResultClaim, ExecutionServiceError> {
        Err(ExecutionServiceError::UnknownHandle)
    }
    fn mark_task_result_read(&self, _: &TaskHandle) -> Result<(), ExecutionServiceError> {
        Err(ExecutionServiceError::UnknownHandle)
    }
    fn begin_await(&self, _: Value) -> Result<AwaitAction, ExecutionServiceError> {
        Err(ExecutionServiceError::UnknownHandle)
    }
    fn complete_future(
        &self,
        _: crate::execution::FutureCompletionRef<'_>,
        _: Result<RootedValueSequence, ExecutionServiceError>,
    ) -> Result<(), ExecutionServiceError> {
        Err(ExecutionServiceError::UnknownHandle)
    }
    fn cancel(&self, _: &Value, _: CancellationReason) -> Result<(), ExecutionServiceError> {
        Err(ExecutionServiceError::UnknownHandle)
    }
    fn drain_scope(&self, _: CancellationReason) {}
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn public_datetime_cellstr_parse_turn_cancels_or_drops_without_publication() {
    for cancel in [false, true] {
        let cells = (0..256)
            .map(|_| Value::CharArray(CharArray::new_row("2024-04-09")))
            .collect();
        let input = Value::Cell(runmat_value::CellArray::new(cells, 256, 1).unwrap());
        let source = CancellationSource::new();
        let turns = Rc::new(Cell::new(0));
        let dropped = Rc::new(Cell::new(false));
        let runtime = RuntimeContext::with_cancellation(
            Rc::new(PendingDateService {
                turns: turns.clone(),
                dropped: dropped.clone(),
                ready: None,
                // Preflight and owned gather each charge 256 cells; the first
                // decoded character reaches the parse-phase service turn.
                quantum: 513,
            }),
            source.token(),
        );
        let mut call = Box::pin(super::super::constructor_builtin::datetime_builtin_source(
            Some(runtime),
            vec![input, Value::from("InputFormat"), Value::from("yyyy-MM-dd")],
        ));
        let waker = futures::task::noop_waker();
        assert!(matches!(
            call.as_mut().poll(&mut Context::from_waker(&waker)),
            Poll::Pending
        ));
        assert_eq!(turns.get(), 1);
        if cancel {
            source.cancel(CancellationReason::User);
            let error = match call.as_mut().poll(&mut Context::from_waker(&waker)) {
                Poll::Ready(Err(error)) => error,
                _ => panic!("cancelled datetime constructor must finish"),
            };
            assert_eq!(error.identifier(), Some("RunMat:Cancelled"));
            assert!(matches!(
                error
                    .source()
                    .and_then(|source| source.downcast_ref::<ExecutionServiceError>()),
                Some(ExecutionServiceError::Cancelled)
            ));
        }
        drop(call);
        assert!(
            dropped.get(),
            "pending service turn must retire on cancellation/drop"
        );
        let fresh = futures::executor::block_on(
            super::super::constructor_builtin::datetime_builtin_source(
                None,
                vec![Value::CharArray(CharArray::new_row("2024-04-09"))],
            ),
        )
        .expect("subsequent invocation remains usable");
        assert_eq!(
            serial_tensor_for_object(&as_datetime(fresh))
                .unwrap()
                .shape(),
            [1, 1]
        );
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn canonical_dispatcher_passes_invocation_cooperation_to_datetime() {
    let source = CancellationSource::new();
    let turns = Rc::new(Cell::new(0));
    let dropped = Rc::new(Cell::new(false));
    let runtime = RuntimeContext::with_cancellation(
        Rc::new(PendingDateService {
            turns: turns.clone(),
            dropped: dropped.clone(),
            ready: None,
            quantum: 1,
        }),
        source.token(),
    );
    let args = [Value::Cell(
        runmat_value::CellArray::new(
            vec![Value::CharArray(CharArray::new_row("2024-04-09"))],
            1,
            1,
        )
        .unwrap(),
    )];
    let mut call = Box::pin(crate::dispatcher::call_builtin_async_in_context(
        &runtime, "datetime", &args,
    ));
    let waker = futures::task::noop_waker();
    assert!(matches!(
        call.as_mut().poll(&mut Context::from_waker(&waker)),
        Poll::Pending
    ));
    assert_eq!(turns.get(), 1);
    source.cancel(CancellationReason::User);
    let error = match call.as_mut().poll(&mut Context::from_waker(&waker)) {
        Poll::Ready(Err(error)) => error,
        _ => panic!("canonical datetime cancellation must complete"),
    };
    assert_eq!(error.identifier(), Some("RunMat:Cancelled"));
    drop(call);
    assert!(dropped.get());
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn one_large_cellstr_character_vector_suspends_during_bounded_decode() {
    let text = format!("  2024-04-09{}", " ".repeat(16_384));
    let input = Value::Cell(
        runmat_value::CellArray::new(vec![Value::CharArray(CharArray::new_row(&text))], 1, 1)
            .unwrap(),
    );
    let source = CancellationSource::new();
    let turns = Rc::new(Cell::new(0));
    let dropped = Rc::new(Cell::new(false));
    let runtime = RuntimeContext::with_cancellation(
        Rc::new(PendingDateService {
            turns: turns.clone(),
            dropped: dropped.clone(),
            ready: None,
            quantum: 2048,
        }),
        source.token(),
    );
    let mut call = Box::pin(super::super::constructor_builtin::datetime_builtin_source(
        Some(runtime),
        vec![
            input.clone(),
            Value::from("InputFormat"),
            Value::from("yyyy-MM-dd"),
        ],
    ));
    let waker = futures::task::noop_waker();
    assert!(matches!(
        call.as_mut().poll(&mut Context::from_waker(&waker)),
        Poll::Pending
    ));
    assert_eq!(
        turns.get(),
        1,
        "second 1024-character decode chunk suspends"
    );
    source.cancel(CancellationReason::User);
    assert!(matches!(
        call.as_mut().poll(&mut Context::from_waker(&waker)),
        Poll::Ready(Err(_))
    ));
    drop(call);
    assert!(dropped.get());

    let result =
        futures::executor::block_on(super::super::constructor_builtin::datetime_builtin_source(
            None,
            vec![input, Value::from("InputFormat"), Value::from("yyyy-MM-dd")],
        ))
        .expect("cooperative whitespace scanning preserves the original date grammar");
    let object = as_datetime(result);
    assert_eq!(serial_tensor_for_object(&object).unwrap().shape(), [1, 1]);
    assert_eq!(
        serial_tensor_for_object(&object).unwrap().materialize_f64(),
        vec![serial_for_date(2024, 4, 9)]
    );
}

struct ComponentParallel {
    finite: Cell<bool>,
    ledger: crate::context::host_effect::ManagedHostEffectLedger,
}
impl crate::context::RuntimeParallelService for ComponentParallel {
    fn supports(&self, _: crate::context::ParallelCapability) -> bool {
        false
    }
    fn placement_resources(&self) -> crate::context::RuntimeParallelResources {
        let snapshot = self.ledger.snapshot();
        crate::context::RuntimeParallelResources {
            memory_available_bytes: self.finite.get().then_some(snapshot.free_bytes()),
            epoch: snapshot.epoch,
            ..Default::default()
        }
    }
    fn managed_host_effect_ledger(
        &self,
    ) -> Option<crate::context::host_effect::ManagedHostEffectLedger> {
        Some(self.ledger.clone())
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn public_datetime_posix_refuses_an_allocation_mode_change_after_numeric_admission() {
    use crate::context::{host_effect::ManagedHostEffectLedger, RuntimeServicePorts};
    for initially_finite in [false, true] {
        let ledger = ManagedHostEffectLedger::new(1 << 20);
        let parallel = Rc::new(ComponentParallel {
            finite: Cell::new(initially_finite),
            ledger: ledger.clone(),
        });
        let turns = Rc::new(Cell::new(0));
        let dropped = Rc::new(Cell::new(false));
        let ready = Rc::new(Cell::new(false));
        let token = CancellationSource::new();
        let runtime = RuntimeContext::with_cancellation(
            Rc::new(PendingDateService {
                turns: turns.clone(),
                dropped: dropped.clone(),
                ready: Some(ready.clone()),
                // Two input axes pass geometry preflight. The first element of the
                // allocated planes consumes the remaining unit before suspension.
                quantum: 3,
            }),
            token.token(),
        )
        .with_service_ports(RuntimeServicePorts::default().with_parallel(parallel.clone()));
        let mut call = Box::pin(super::super::constructor_builtin::datetime_builtin_source(
            Some(runtime),
            vec![
                Value::Tensor(Tensor::new(vec![-0.25, 1.0], vec![1, 2]).unwrap()),
                Value::from("ConvertFrom"),
                Value::from("posixtime"),
                Value::from("TimeZone"),
                Value::from("UTC"),
            ],
        ));
        let waker = futures::task::noop_waker();
        let mut context = Context::from_waker(&waker);
        assert!(matches!(call.as_mut().poll(&mut context), Poll::Pending));
        assert_eq!(turns.get(), 1);
        assert_eq!(ledger.snapshot().live_claimed_bytes > 0, initially_finite);
        parallel.finite.set(!initially_finite);
        ready.set(true);
        let error = match call.as_mut().poll(&mut context) {
            Poll::Ready(Err(error)) => error,
            _ => panic!("the original invocation must refuse changed allocation policy"),
        };
        assert_eq!(
            error.identifier(),
            Some("RunMat:parallel:InfrastructureFailure")
        );
        drop(call);
        assert!(dropped.get());
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    }
}

#[test]
fn public_datetime_posix_agrees_on_rank_zero_and_empty_geometry() {
    use crate::context::{host_effect::ManagedHostEffectLedger, RuntimeServicePorts};
    use runmat_value::zoned_datetime::ZonedArray;
    let ledger = ManagedHostEffectLedger::new(1 << 20);
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(RuntimeServicePorts::default().with_parallel(Rc::new(
            ComponentParallel {
                finite: Cell::new(true),
                ledger: ledger.clone(),
            },
        )));
    for selected in [None, Some(runtime)] {
        let use_chars = selected.is_some();
        let text = |value: &str| {
            if use_chars {
                Value::CharArray(runmat_value::CharArray::new_row(value))
            } else {
                Value::from(value)
            }
        };
        for (shape, data, expected) in [
            (Vec::new(), vec![-0.25], vec![1, 1]),
            (vec![2, 0, 3], Vec::new(), vec![2, 0, 3]),
        ] {
            let result = futures::executor::block_on(
                super::super::constructor_builtin::datetime_builtin_source(
                    selected.clone(),
                    vec![
                        Value::Tensor(Tensor::new(data, shape).unwrap()),
                        text("ConvertFrom"),
                        text("posixtime"),
                        text("TimeZone"),
                        text("UTC"),
                        text("Format"),
                        text("yyyy-MM-dd"),
                    ],
                ),
            )
            .unwrap();
            let object = as_datetime(result);
            let array = ZonedArray::from_object(&object).unwrap().unwrap();
            assert_eq!(array.shape(), expected.as_slice());
            assert_eq!(array.zone(), "UTC");
            assert_eq!(object.property("Format"), Some(&Value::from("yyyy-MM-dd")));
            if use_chars {
                assert!(object.clone().into_unbounded_builder().is_err());
                let workspace = [("t".to_owned(), Value::Object(object.clone()))];
                assert!(!futures::executor::block_on(
                    crate::builtins::io::mat::save::encode_workspace_to_mat_bytes(&workspace)
                )
                .unwrap()
                .is_empty());
            }
            if expected == [1, 1] {
                assert_eq!(array.at(0).unwrap().unwrap().parts(), (-1, 750_000_000));
            } else {
                assert!(array.is_empty());
            }
        }
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    }
}

#[test]
fn datetime_mat_text_and_instant_scans_yield_under_original_authority() {
    use crate::builtins::introspection::object_serialization::{
        resolve_mat_object_class, restore_mat_object_element, MatDatetimeReadAuthority,
    };
    use crate::context::{host_effect::ManagedHostEffectLedger, RuntimeServicePorts};
    use runmat_types::standard::{
        DATETIME_INSTANT_NANOS_PROPERTY as NANOS, DATETIME_INSTANT_SECONDS_PROPERTY as SECONDS,
    };
    use runmat_value::{CharArray, IntegerStorage, StructValue};

    for long_text in [true, false] {
        let ledger = ManagedHostEffectLedger::new(1 << 20);
        let parallel = Rc::new(ComponentParallel {
            finite: Cell::new(false),
            ledger: ledger.clone(),
        });
        let turns = Rc::new(Cell::new(0));
        let dropped = Rc::new(Cell::new(false));
        let ready = Rc::new(Cell::new(false));
        let runtime = RuntimeContext::new(Rc::new(PendingDateService {
            turns: turns.clone(),
            dropped: dropped.clone(),
            ready: Some(ready.clone()),
            quantum: 64,
        }))
        .with_service_ports(RuntimeServicePorts::default().with_parallel(parallel.clone()));
        let count = if long_text { 1 } else { 129 };
        let datetime_authority = MatDatetimeReadAuthority::capture(Some(&runtime));
        let (class, product) =
            futures::executor::block_on(resolve_mat_object_class("datetime", Some(&runtime)))
                .unwrap();
        let payload = Value::Struct(StructValue::from_fields_unbounded([
            (
                SECONDS.to_owned(),
                Value::Tensor(
                    Tensor::new_integer(IntegerStorage::I64(vec![0; count]), vec![count, 1])
                        .unwrap(),
                ),
            ),
            (
                NANOS.to_owned(),
                Value::Tensor(
                    Tensor::new_integer(IntegerStorage::U32(vec![0; count]), vec![count, 1])
                        .unwrap(),
                ),
            ),
            ("TimeZone".to_owned(), Value::from("UTC")),
            (
                "Format".to_owned(),
                if long_text {
                    Value::CharArray(CharArray::new_row(&"😀".repeat(129)))
                } else {
                    Value::from("yyyy-MM-dd")
                },
            ),
        ]));
        // Exercise the schema directly: a yield in the earlier generic MAT
        // preflight must not satisfy this test.
        let mut task = Box::pin(restore_mat_object_element(
            &class,
            &product,
            false,
            payload,
            Some(&runtime),
            &datetime_authority,
        ));
        let waker = futures::task::noop_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(task.as_mut().poll(&mut cx).is_pending());
        assert_eq!(turns.get(), 1);
        parallel.finite.set(true);
        ready.set(true);
        let Poll::Ready(Err(error)) = task.as_mut().poll(&mut cx) else {
            panic!("the MAT validation must stop when its initial owner changes");
        };
        assert_eq!(
            error.identifier(),
            Some("RunMat:parallel:InfrastructureFailure")
        );
        drop(task);
        assert!(dropped.get());
        assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    }
}

#[test]
fn builtin_datetime_mat_rejects_allocation_policy_changed_before_class_resolution() {
    use crate::builtins::io::mat::{
        format::{MatArray, MatClass, MatData},
        load::restore_typed_mat_array_for_test,
    };
    use crate::context::{host_effect::ManagedHostEffectLedger, RuntimeServicePorts};
    use runmat_value::NumericStorage;

    let parallel = Rc::new(ComponentParallel {
        finite: Cell::new(false),
        ledger: ManagedHostEffectLedger::new(1 << 20),
    });
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(RuntimeServicePorts::default().with_parallel(parallel.clone()));
    let record = MatArray {
        class: MatClass::Object,
        dims: vec![1, 1],
        data: MatData::Object {
            class_name: "datetime".into(),
            field_names: vec![
                "__runmat_saved_kind".into(),
                "__runmat_saved_payload".into(),
            ],
            field_values: vec![
                MatArray {
                    class: MatClass::Logical,
                    dims: vec![1, 1],
                    data: MatData::Logical { data: vec![0] },
                },
                MatArray {
                    class: MatClass::Struct,
                    dims: vec![1, 1],
                    data: MatData::Struct {
                        field_names: vec![runmat_types::standard::DATETIME_SERIAL_PROPERTY.into()],
                        field_values: vec![MatArray {
                            class: MatClass::Double,
                            dims: vec![1, 1],
                            data: MatData::Numeric {
                                real: NumericStorage::F64(vec![1.]),
                                imag: None,
                            },
                        }],
                    },
                },
            ],
        },
    };
    let pending = restore_typed_mat_array_for_test(record, &runtime);
    parallel.finite.set(true);
    let error = futures::executor::block_on(pending).unwrap_err();
    assert_eq!(
        error.identifier(),
        Some("RunMat:parallel:InfrastructureFailure")
    );
    assert_eq!(parallel.ledger.snapshot().live_claimed_bytes, 0);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn date_retains_only_its_managed_character_result() {
    use crate::context::host_effect::ManagedHostEffectLedger;
    use crate::context::{
        DeterministicTimingService, RuntimeCalendarInstant, RuntimeServicePorts,
        RuntimeTimingService,
    };
    use runmat_execution::host::{NativeClockInputs, NATIVE_CLOCK_INPUTS_SCHEMA_VERSION};
    use std::time::Duration;

    struct Clock {
        delegate: DeterministicTimingService,
        parallel: Rc<ComponentParallel>,
        change_policy: Cell<Option<bool>>,
        change_policy_at_wall: Cell<Option<bool>>,
    }
    impl RuntimeTimingService for Clock {
        fn monotonic_elapsed(&self) -> Duration {
            self.delegate.monotonic_elapsed()
        }
        fn wall_time_since_epoch(&self) -> Duration {
            let instant = self.delegate.wall_time_since_epoch();
            if let Some(finite) = self.change_policy_at_wall.take() {
                self.parallel.finite.set(finite);
            }
            instant
        }
        fn local_datetime_to_instant(
            &self,
            local: chrono::NaiveDateTime,
        ) -> Option<RuntimeCalendarInstant> {
            self.delegate.local_datetime_to_instant(local)
        }
        fn local_datetime_at_instant(
            &self,
            instant: RuntimeCalendarInstant,
        ) -> Option<chrono::NaiveDateTime> {
            let date = self.delegate.local_datetime_at_instant(instant);
            if let Some(finite) = self.change_policy.take() {
                self.parallel.finite.set(finite);
            }
            date
        }
        fn process_cpu_seconds(&self) -> Option<f64> {
            self.delegate.process_cpu_seconds()
        }
        fn sleep(
            &self,
            duration: Duration,
        ) -> RuntimeServiceFuture<Result<(), crate::RuntimeError>> {
            self.delegate.sleep(duration)
        }
    }

    let source = CancellationSource::new();
    let ledger = ManagedHostEffectLedger::new(4096);
    let parallel = Rc::new(ComponentParallel {
        finite: Cell::new(true),
        ledger: ledger.clone(),
    });
    let clock = Rc::new(Clock {
        delegate: DeterministicTimingService::new(
            NativeClockInputs {
                schema_version: NATIVE_CLOCK_INPUTS_SCHEMA_VERSION,
                initial_monotonic_nanos: 0,
                initial_wall_unix_seconds: 1_700_000_000,
                initial_wall_nanosecond: 123_456_789,
                read_step_nanos: 1_000_000_000,
                local_offset_seconds: 19_800,
                process_cpu: None,
            },
            source.token(),
        )
        .unwrap(),
        parallel: parallel.clone(),
        change_policy: Cell::new(None),
        change_policy_at_wall: Cell::new(None),
    });
    let runtime = RuntimeContext::with_cancellation(
        Rc::new(crate::execution::RuntimeExecutionService::new()),
        source.token(),
    )
    .with_service_ports(
        RuntimeServicePorts::default()
            .with_parallel(parallel.clone())
            .with_timing(clock.clone()),
    );

    let result = date_builtin(Some(runtime.clone())).unwrap();
    assert_eq!(result, Value::CharArray(CharArray::new_row("15-Nov-2023")));
    let retained = ledger.snapshot().live_claimed_bytes;
    assert!(retained > 0);
    let alias = result.clone();
    drop(result);
    assert_eq!(ledger.snapshot().live_claimed_bytes, retained);
    drop(alias);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);

    let zoned_now = |runtime: RuntimeContext| {
        futures::executor::block_on(super::super::constructor_builtin::datetime_builtin_source(
            Some(runtime),
            vec![
                Value::from("now"),
                Value::from("TimeZone"),
                Value::from("Asia/Seoul"),
            ],
        ))
    };
    {
        let value = zoned_now(runtime.clone()).unwrap();
        let Value::Object(object) = &value else {
            panic!("finite zoned datetime")
        };
        let dates = runmat_value::zoned_datetime::ZonedArray::from_object(object)
            .unwrap()
            .unwrap();
        assert_eq!(dates.zone(), "Asia/Seoul");
        assert_eq!(
            dates.at(0).unwrap().unwrap().parts(),
            (1_700_000_001, 123_456_789)
        );
        assert!(ledger.snapshot().live_claimed_bytes > 0);
    }
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);

    enum Read {
        Date,
        Clock,
        Calendar(usize),
        ZonedNow,
    }
    for read in [
        Read::Date,
        Read::Clock,
        Read::Calendar(1),
        Read::Calendar(0),
        Read::ZonedNow,
    ] {
        for replacement in [false, true] {
            assert_ne!(parallel.finite.get(), replacement);
            if matches!(read, Read::ZonedNow) {
                clock.change_policy_at_wall.set(Some(replacement));
            } else {
                clock.change_policy.set(Some(replacement));
            }
            // Give each call its own output-count projection. A retired count
            // slot can keep that projection's managed backing until it drops.
            let call_runtime = RuntimeContext::with_cancellation(
                Rc::new(crate::execution::RuntimeExecutionService::new()),
                source.token(),
            )
            .with_service_ports(
                RuntimeServicePorts::default()
                    .with_parallel(parallel.clone())
                    .with_timing(clock.clone()),
            );
            let error = match read {
                Read::Date => date_builtin(Some(call_runtime)),
                Read::Clock => super::super::component_builtins::clock_builtin(Some(call_runtime)),
                Read::ZonedNow => zoned_now(call_runtime),
                Read::Calendar(outputs) => {
                    let _count = {
                        let _scope = call_runtime.enter();
                        crate::output_count::push_output_count(Some(outputs)).unwrap()
                    };
                    super::super::calendar::calendar_builtin(
                        Some(call_runtime),
                        crate::builtins::common::test_support::builtin_arguments(vec![]),
                    )
                }
            }
            .unwrap_err();
            assert!(matches!(
                error
                    .source()
                    .and_then(|cause| cause.downcast_ref::<ExecutionServiceError>()),
                Some(ExecutionServiceError::Infrastructure(_))
            ));
            assert_eq!(parallel.finite.get(), replacement);
            assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
        }
    }

    source.cancel(CancellationReason::User);
    assert!(date_builtin(Some(runtime)).is_err());
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn stored_second_pending_work_releases_exact_output_on_cancel_rotation_or_upgrade() {
    #[derive(Clone, Copy)]
    enum Stop {
        Cancel,
        Rotate,
        Upgrade,
        Downgrade,
    }
    for stop in [Stop::Cancel, Stop::Rotate, Stop::Upgrade, Stop::Downgrade] {
        let ledger = crate::context::host_effect::ManagedHostEffectLedger::new(1_048_576);
        let parallel = Rc::new(ComponentParallel {
            finite: Cell::new(!matches!(stop, Stop::Upgrade)),
            ledger: ledger.clone(),
        });
        let source = CancellationSource::new();
        let ready = Rc::new(Cell::new(false));
        let turns = Rc::new(Cell::new(0));
        let dropped = Rc::new(Cell::new(false));
        let runtime = RuntimeContext::with_cancellation(
            Rc::new(PendingDateService {
                turns: turns.clone(),
                dropped: dropped.clone(),
                quantum: 1,
                ready: Some(ready.clone()),
            }),
            source.token(),
        )
        .with_service_ports(
            crate::context::RuntimeServicePorts::default().with_parallel(parallel.clone()),
        );
        let input = super::super::datetime_object_from_serials(
            None,
            vec![719_529.0; 2],
            vec![1, 2],
            "yyyy-MM-dd",
        )
        .unwrap();
        let mut call = Box::pin(super::super::second_builtin::second_builtin(
            Some(runtime),
            input,
        ));
        let waker = futures::task::noop_waker();
        assert!(matches!(
            call.as_mut().poll(&mut Context::from_waker(&waker)),
            Poll::Pending
        ));
        assert_eq!(turns.get(), 1);
        if !matches!(stop, Stop::Upgrade) {
            assert!(ledger.snapshot().live_claimed_bytes > 0);
        }
        match stop {
            Stop::Cancel => {
                source.cancel(CancellationReason::User);
            }
            Stop::Rotate => ledger.revoke(),
            Stop::Upgrade => parallel.finite.set(true),
            Stop::Downgrade => parallel.finite.set(false),
        }
        ready.set(true);
        let Poll::Ready(Err(error)) = call.as_mut().poll(&mut Context::from_waker(&waker)) else {
            panic!("authority loss cannot publish a component")
        };
        assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
        match stop {
            Stop::Cancel => assert!(matches!(
                error
                    .source()
                    .and_then(|e| e.downcast_ref::<ExecutionServiceError>()),
                Some(ExecutionServiceError::Cancelled)
            )),
            Stop::Rotate | Stop::Upgrade | Stop::Downgrade => assert!(matches!(
                error
                    .source()
                    .and_then(|e| e.downcast_ref::<ExecutionServiceError>()),
                Some(ExecutionServiceError::Infrastructure(_))
            )),
        }
        drop(call);
        assert!(dropped.get());
        assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    }
}
