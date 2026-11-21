//! Fence legacy calendar scratch until it has a complete finite owner.
use crate::context::host_allocation::{
    host_allocation_runtime_error, CapturedHostAllocation, HostAllocationError, HostAllocationPlan,
    HostAllocationPolicy, HostAllocationReceipt,
};
use crate::context::RuntimeContext;
use crate::BuiltinResult;

#[path = "allocation/datenum.rs"]
pub(super) mod datenum;
#[path = "allocation/dateshift.rs"]
pub(super) mod dateshift;
#[path = "allocation/numeric_view.rs"]
pub(super) mod numeric_view;

/// A fixed calendar result keeps its starting allocation policy across host
/// callbacks. Its computation stays on the stack; only the output is admitted.
pub(super) struct FixedCalendarOutput<'a> {
    owner: Option<(&'a RuntimeContext, CapturedHostAllocation)>,
    identifier: &'static str,
    message: &'static str,
}

impl<'a> FixedCalendarOutput<'a> {
    pub(super) fn capture(
        runtime: Option<&'a RuntimeContext>,
        identifier: &'static str,
        message: &'static str,
    ) -> BuiltinResult<Self> {
        let owner = runtime
            .map(|runtime| CapturedHostAllocation::capture(runtime).map(|owner| (runtime, owner)))
            .transpose()
            .map_err(|source| {
                host_allocation_runtime_error(runtime, identifier, message, source)
            })?;
        Ok(Self {
            owner,
            identifier,
            message,
        })
    }

    fn failure(&self, source: HostAllocationError) -> crate::RuntimeError {
        host_allocation_runtime_error(
            self.owner.as_ref().map(|(runtime, _)| *runtime),
            self.identifier,
            self.message,
            source,
        )
    }

    pub(super) fn check(&self) -> BuiltinResult<()> {
        if let Some((runtime, owner)) = &self.owner {
            owner
                .check(runtime)
                .map_err(|source| self.failure(source))?;
        }
        Ok(())
    }

    pub(super) fn numeric(
        &self,
        shape: [usize; 2],
        values: &[f64],
    ) -> BuiltinResult<runmat_value::Value> {
        let failure = |source| self.failure(source);
        if let Some((runtime, owner)) = &self.owner {
            let dtype = runmat_value::NumericDType::F64;
            let bytes =
                HostAllocationPlan::retained_tensor_bytes(dtype, &shape).map_err(failure)?;
            let plan = HostAllocationPlan::new(0, bytes).map_err(failure)?;
            if let Some(receipt) = owner.admit(runtime, plan).map_err(failure)? {
                let mut output = receipt
                    .exact_output_tensor(runtime, dtype, &shape)
                    .map_err(failure)?;
                output
                    .as_f64_slice_mut()
                    .expect("fixed calendar output allocation is double")
                    .copy_from_slice(values);
                let tensor = output
                    .into_tensor()
                    .map_err(|source| failure(source.into()))?;
                receipt.checkpoint(runtime).map_err(failure)?;
                self.check()?;
                return Ok(runmat_value::Value::Tensor(tensor));
            }
        }
        self.check()?;
        let tensor = runmat_value::Tensor::new(values.to_vec(), shape.to_vec())
            .map_err(|source| super::datetime_error(format!("{}: {source}", self.message)))?;
        Ok(runmat_value::Value::Tensor(tensor))
    }
}

/// This retains the invocation context, not an allocation grant. Every policy
/// decision comes from the canonical host allocation owner. An initially
/// unbounded call must still be unbounded after each suspension and at publish.
pub(super) struct UnboundedCalendarWork<'a> {
    runtime: Option<&'a RuntimeContext>,
    builtin: &'static str,
}

impl<'a> UnboundedCalendarWork<'a> {
    pub(super) fn admit(
        runtime: Option<&'a RuntimeContext>,
        builtin: &'static str,
    ) -> BuiltinResult<Self> {
        let work = Self { runtime, builtin };
        work.check()?;
        Ok(work)
    }

    pub(super) fn check(&self) -> BuiltinResult<()> {
        let source = match HostAllocationReceipt::policy(self.runtime) {
            Ok(HostAllocationPolicy::Unbounded) => return Ok(()),
            Ok(HostAllocationPolicy::Managed) => HostAllocationError::MissingManagedOwner,
            Err(source) => source,
        };
        let mut error = host_allocation_runtime_error(
            self.runtime,
            "RunMat:datetime:CalendarWorkspace",
            format!(
                "{}: calendar workspace requires unrestricted allocation; {source}",
                self.builtin
            ),
            source,
        );
        error.gpu_gather_retry = crate::GpuGatherRetry::Never;
        Err(error)
    }

    /// The producer is evaluated before this call, so even a synchronous
    /// construction observes the current authority again before publication.
    pub(super) fn finish<T>(&self, result: BuiltinResult<T>) -> BuiltinResult<T> {
        let output = result?;
        self.check()?;
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::host_effect::ManagedHostEffectLedger;
    use crate::context::{
        ParallelCapability, RuntimeParallelResources, RuntimeParallelService, RuntimeServicePorts,
    };
    use crate::execution::{ExecutionServiceError, RuntimeExecutionService};
    use runmat_execution::{cancellation::CancellationSource, CancellationReason};
    use std::cell::Cell;
    use std::error::Error;
    use std::rc::Rc;

    struct CalendarPolicy {
        finite: Cell<bool>,
        ledger: ManagedHostEffectLedger,
    }
    impl RuntimeParallelService for CalendarPolicy {
        fn supports(&self, _: ParallelCapability) -> bool {
            false
        }
        fn placement_resources(&self) -> RuntimeParallelResources {
            let snapshot = self.ledger.snapshot();
            RuntimeParallelResources {
                memory_available_bytes: self.finite.get().then_some(snapshot.free_bytes()),
                epoch: snapshot.epoch,
                ..RuntimeParallelResources::default()
            }
        }
        fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
            Some(self.ledger.clone())
        }
    }

    #[test]
    fn legacy_unbounded_work_refuses_after_policy_upgrade_without_publishing() {
        let ledger = ManagedHostEffectLedger::new(65_536);
        let policy = Rc::new(CalendarPolicy {
            finite: Cell::new(false),
            ledger: ledger.clone(),
        });
        let source = CancellationSource::new();
        let runtime = RuntimeContext::with_cancellation(
            Rc::new(RuntimeExecutionService::new()),
            source.token(),
        )
        .with_service_ports(RuntimeServicePorts::default().with_parallel(policy.clone()));
        let work = UnboundedCalendarWork::admit(Some(&runtime), "dateshift").unwrap();
        assert_eq!(work.finish(Ok(42_u8)).unwrap(), 42);
        let before = ledger.snapshot().free_bytes();
        policy.finite.set(true);
        let error = work.check().unwrap_err();
        assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
        assert!(error
            .message()
            .contains("dateshift: calendar workspace requires unrestricted allocation;"));
        let publication_error = work.finish(Ok(42_u8)).unwrap_err();
        assert_eq!(
            publication_error.gpu_gather_retry,
            crate::GpuGatherRetry::Never
        );
        assert!(matches!(
            error
                .source()
                .and_then(|cause| cause.downcast_ref::<ExecutionServiceError>()),
            Some(ExecutionServiceError::Infrastructure(_))
        ));
        // Selected component and dateshift operations now have their own
        // finite receipts; this test exercises only an already-issued legacy
        // work token when its policy is upgraded.
        assert_eq!(ledger.snapshot().free_bytes(), before);
        policy.finite.set(false);
        source.cancel(CancellationReason::User);
        let cancelled = work.finish(Ok(42_u8)).unwrap_err();
        assert_eq!(cancelled.gpu_gather_retry, crate::GpuGatherRetry::Never);
        assert!(matches!(
            cancelled
                .source()
                .and_then(|cause| cause.downcast_ref::<ExecutionServiceError>()),
            Some(ExecutionServiceError::Cancelled)
        ));
    }

    #[test]
    fn date_holds_its_managed_character_output_until_drop() {
        use crate::context::DeterministicTimingService;
        use runmat_execution::host::NativeClockInputs;

        let ledger = ManagedHostEffectLedger::new(65_536);
        let policy = Rc::new(CalendarPolicy {
            finite: Cell::new(true),
            ledger: ledger.clone(),
        });
        let cancellation = CancellationSource::new();
        let clock = Rc::new(
            DeterministicTimingService::new(
                NativeClockInputs {
                    schema_version: runmat_execution::host::NATIVE_CLOCK_INPUTS_SCHEMA_VERSION,
                    initial_monotonic_nanos: 0,
                    initial_wall_unix_seconds: 1_700_000_000,
                    initial_wall_nanosecond: 0,
                    read_step_nanos: 1_000_000_000,
                    local_offset_seconds: 19_800,
                    process_cpu: None,
                },
                cancellation.token(),
            )
            .unwrap(),
        );
        let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
            .with_service_ports(
                RuntimeServicePorts::default()
                    .with_parallel(policy)
                    .with_timing(clock),
            );
        let before = ledger.snapshot().free_bytes();
        let date = super::super::component_builtins::date_builtin(Some(runtime)).unwrap();
        assert_eq!(
            date,
            runmat_value::Value::CharArray(runmat_value::CharArray::new_row("15-Nov-2023")),
        );
        let after = ledger.snapshot().free_bytes();
        assert!(after < before);
        let retained = date.clone();
        drop(date);
        assert_eq!(ledger.snapshot().free_bytes(), after);
        drop(retained);
        assert_eq!(ledger.snapshot().free_bytes(), before);
    }

    #[test]
    fn calendar_charges_only_its_grid_for_a_named_zone() {
        use runmat_value::{NumericDType, Value};

        let ledger = ManagedHostEffectLedger::new(65_536);
        let policy = Rc::new(CalendarPolicy {
            finite: Cell::new(true),
            ledger: ledger.clone(),
        });
        let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
            .with_service_ports(RuntimeServicePorts::default().with_parallel(policy));
        let call = |name, args: &[Value]| {
            futures::executor::block_on(crate::call_builtin_async_in_context(&runtime, name, args))
                .unwrap()
        };
        let named = call(
            "datetime",
            &[
                Value::Num(1_709_253_000.),
                Value::from("ConvertFrom"),
                Value::from("posixtime"),
                Value::from("TimeZone"),
                Value::from("America/New_York"),
            ],
        );
        let before = ledger.snapshot().free_bytes();
        let grid = call("calendar", &[named.value().clone()]);
        let Value::Tensor(grid_value) = grid.value() else {
            panic!("calendar grid");
        };
        // This instant falls in March in UTC and February in New York.
        assert_eq!(grid_value.shape(), &[6, 7]);
        let days = grid_value.as_f64_slice().unwrap();
        assert_eq!(&days[4 * 6..5 * 6], &[1.0, 8.0, 15.0, 22.0, 29.0, 0.0]);
        assert_eq!(days.iter().filter(|&&day| day != 0.0).count(), 29);
        let retained =
            HostAllocationPlan::retained_tensor_bytes(NumericDType::F64, &[6, 7]).unwrap();
        assert_eq!(before - ledger.snapshot().free_bytes(), retained);
        drop(grid);
        assert_eq!(ledger.snapshot().free_bytes(), before);
    }

    #[test]
    fn stored_second_managed_scalar_empty_native_geometry_and_output_lifetime() {
        let ledger = ManagedHostEffectLedger::new(1_048_576);
        let policy = Rc::new(CalendarPolicy {
            finite: Cell::new(true),
            ledger: ledger.clone(),
        });
        let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
            .with_service_ports(RuntimeServicePorts::default().with_parallel(policy));
        let initial = ledger.snapshot().free_bytes();
        let clock = FixedCalendarOutput::capture(
            Some(&runtime),
            "RunMat:clock:AllocationFailed",
            "clock: component output allocation failed",
        )
        .unwrap()
        .numeric([1, 6], &[2026.0, 10.0, 21.0, 1.0, 2.0, 3.0])
        .unwrap();
        let runmat_value::Value::Tensor(ref tensor) = clock else {
            panic!("clock component tensor")
        };
        assert_eq!(tensor.shape(), &[1, 6]);
        assert_eq!(
            tensor.as_f64_slice().unwrap(),
            &[2026.0, 10.0, 21.0, 1.0, 2.0, 3.0]
        );
        let quote =
            HostAllocationPlan::retained_tensor_bytes(runmat_value::NumericDType::F64, &[1, 6])
                .unwrap();
        assert_eq!(initial - ledger.snapshot().free_bytes(), quote);
        let retained = clock.clone();
        drop(clock);
        assert_eq!(initial - ledger.snapshot().free_bytes(), quote);
        drop(retained);
        assert_eq!(initial, ledger.snapshot().free_bytes());
        let scalar_fields = [(
            runmat_builtins::DATETIME_SERIAL_PROPERTY,
            runmat_value::Value::Num(719_529.0),
        )];
        let scalar = crate::execution::object::construct_object_from_borrowed_fields(
            None,
            runmat_types::standard::DATETIME.display_name(),
            scalar_fields.iter().map(|(key, value)| (*key, value)),
        )
        .unwrap()
        .into_value_and_lease()
        .0;
        let before = ledger.snapshot().free_bytes();
        let result = futures::executor::block_on(super::super::second_builtin::second_builtin(
            Some(runtime.clone()),
            scalar,
        ))
        .unwrap();
        assert_eq!(result, runmat_value::Value::Num(0.0));
        assert_eq!(ledger.snapshot().free_bytes(), before);
        for shape in [vec![0, 2, 1], vec![2, 1, 3]] {
            let len: usize = shape.iter().product();
            let source =
                runmat_value::Tensor::from_f32(vec![719_529.0; len], shape.clone()).unwrap();
            let input =
                super::super::datetime_object_from_serial_tensor(None, source, "yyyy-MM-dd")
                    .unwrap();
            let before = ledger.snapshot().free_bytes();
            let quote = crate::context::host_allocation::HostAllocationPlan::retained_tensor_bytes(
                runmat_value::NumericDType::F64,
                &shape,
            )
            .unwrap();
            let result = futures::executor::block_on(super::super::second_builtin::second_builtin(
                Some(runtime.clone()),
                input,
            ))
            .unwrap();
            let runmat_value::Value::Tensor(tensor) = &result else {
                panic!("nonscalar component tensor")
            };
            assert_eq!(tensor.shape(), shape);
            assert_eq!(tensor.as_f64_slice().unwrap(), vec![0.0; len]);
            assert_eq!(before - ledger.snapshot().free_bytes(), quote);
            let shared = result.clone();
            drop(result);
            assert_eq!(before - ledger.snapshot().free_bytes(), quote);
            drop(shared);
            assert_eq!(ledger.snapshot().free_bytes(), before);
        }
        for serial in [f64::NAN, f64::INFINITY] {
            let input = super::super::datetime_object_from_serials(
                None,
                vec![serial],
                vec![1, 1],
                "yyyy-MM-dd",
            )
            .unwrap();
            let result = futures::executor::block_on(super::super::second_builtin::second_builtin(
                Some(runtime.clone()),
                input,
            ));
            if serial.is_nan() {
                assert!(matches!(result, Ok(runmat_value::Value::Num(value)) if value.is_nan()));
            } else {
                assert!(result.is_err(), "infinity is not a missing datetime");
            }
            assert_eq!(ledger.snapshot().free_bytes(), before);
        }
    }
}
