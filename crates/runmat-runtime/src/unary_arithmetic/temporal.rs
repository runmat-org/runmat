//! Unary temporal operations preserve the existing object generation metadata.
use super::*;
use crate::context::host_allocation::{
    host_allocation_runtime_error, CapturedHostAllocation, HostAllocationError, HostAllocationPlan,
};
use crate::context::RuntimeContext;
use crate::execution::CpuCooperationBudget;
use crate::RuntimeError;
use runmat_types::standard;
use runmat_value::{NumericDType, Tensor};

pub(crate) async fn evaluate(
    runtime: Option<&RuntimeContext>,
    operation: UnaryArithmeticOperation,
    value: Value,
    calendar: bool,
) -> BuiltinResult<RootedValue> {
    let name = match (calendar, operation) {
        (false, UnaryArithmeticOperation::Plus) => "duration.uplus",
        (false, UnaryArithmeticOperation::Minus) => "duration.uminus",
        (true, UnaryArithmeticOperation::Plus) => "calendarDuration.uplus",
        (true, UnaryArithmeticOperation::Minus) => "calendarDuration.uminus",
    };
    let invalid = |message: &str| {
        crate::build_runtime_error(format!("{name}: {message}"))
            .with_builtin(name)
            .with_identifier("RunMat:UnaryTemporal:InvalidInput")
            .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
            .build()
    };
    if crate::output_count::current_output_count_in(runtime).is_some_and(|count| count > 1) {
        return Err(invalid("expected at most one output"));
    }
    let fields = if calendar
        && matches!(&value,Value::Object(o) if o.property(runmat_builtins::CALENDAR_SECONDS_PROPERTY).is_some())
    {
        &[
            runmat_builtins::CALENDAR_MONTHS_PROPERTY,
            runmat_builtins::CALENDAR_DAYS_PROPERTY,
            runmat_builtins::CALENDAR_SECONDS_PROPERTY,
        ][..]
    } else if calendar {
        &[
            runmat_builtins::CALENDAR_MONTHS_PROPERTY,
            runmat_builtins::CALENDAR_DAYS_PROPERTY,
        ][..]
    } else {
        &[runmat_builtins::DURATION_DAYS_PROPERTY][..]
    };
    let Value::Object(object) = &value else {
        return Err(invalid("expected a temporal value object"));
    };
    let class = if calendar {
        standard::CALENDAR_DURATION
    } else {
        standard::DURATION
    };
    if !object.is_class(class) || object.selected_class().is_some() || object.has_native_payload() {
        return Err(invalid("incorrect temporal receiver class"));
    }
    let mut previous_shape: Option<&[usize]> = None;
    for field in fields {
        let shape = match object.property(field) {
            Some(Value::Num(_)) => &[1, 1][..],
            Some(Value::Tensor(tensor))
                if matches!(
                    tensor.numeric_dtype(),
                    NumericDType::F32 | NumericDType::F64
                ) =>
            {
                tensor.validate_shape().map_err(|cause| invalid(&cause))?;
                tensor.shape()
            }
            _ => {
                return Err(invalid(
                    "temporal components must use real floating host storage",
                ))
            }
        };
        if previous_shape.is_some_and(|previous| previous != shape) {
            return Err(invalid(
                "calendar duration components must have matching sizes",
            ));
        }
        previous_shape = Some(shape);
    }
    let mut work = TemporalSignWork::capture(runtime)?;
    let source = work.root(value)?;
    if matches!(operation, UnaryArithmeticOperation::Plus) {
        return Ok(source);
    }
    let Value::Object(object) = source.value() else {
        unreachable!("validated object")
    };
    let first = work
        .negate(
            object
                .property(fields[0])
                .expect("validated first component"),
        )
        .await?;
    let second = if let Some(key) = fields.get(1) {
        Some(
            work.negate(object.property(key).expect("validated calendar days"))
                .await?,
        )
    } else {
        None
    };
    let third = if let Some(key) = fields.get(2) {
        Some(
            work.negate(object.property(key).expect("validated elapsed seconds"))
                .await?,
        )
    } else {
        None
    };
    let mut destination = object.clone();
    let retained = [Some(first), second, third];
    let updates = fields.iter().zip(retained.iter()).map(|(&field, v)| {
        (
            field,
            v.as_ref().expect("retained temporal component").value(),
        )
    });
    let allocation = |message: &'static str, cause| work.allocation_error(message, cause);
    use crate::execution::object::replacement::{replace_properties, replace_properties_captured};
    match work.authority() {
        Some((runtime, captured)) => replace_properties_captured(
            runtime,
            captured,
            &mut destination,
            updates,
            allocation,
            |message| invalid(&message),
        ),
        None => replace_properties(None, &mut destination, updates, allocation, |message| {
            invalid(&message)
        }),
    }?;
    work.root(Value::Object(destination))
}

/// One temporal operation owns the original workspace across both planes.
/// The host tensor receipt retains physical shape and native dtype; scalar
/// signs do not enter binary broadcasting or numeric-provider dispatch.
struct TemporalSignWork<'a> {
    runtime: Option<&'a RuntimeContext>,
    captured: Option<CapturedHostAllocation>,
    cooperation: Option<CpuCooperationBudget>,
}

impl<'a> TemporalSignWork<'a> {
    fn capture(runtime: Option<&'a RuntimeContext>) -> BuiltinResult<Self> {
        let mut work = Self {
            runtime,
            captured: None,
            cooperation: None,
        };
        if let Some(runtime) = runtime {
            let owner = CapturedHostAllocation::capture(runtime)
                .map_err(|cause| work.allocation_error("admit temporal sign", cause))?;
            work.captured = Some(owner);
            work.cooperation = Some(runtime.cpu_cooperation());
        }
        work.check()?;
        Ok(work)
    }

    fn authority(&self) -> Option<(&'a RuntimeContext, &CapturedHostAllocation)> {
        self.runtime.zip(self.captured.as_ref())
    }

    fn check(&self) -> BuiltinResult<()> {
        if let Some((runtime, captured)) = self.authority() {
            captured.check(runtime).map_err(|cause| {
                self.allocation_error("check original temporal workspace", cause)
            })?;
        }
        Ok(())
    }

    fn allocation_error(&self, message: &'static str, cause: HostAllocationError) -> RuntimeError {
        let mut error = host_allocation_runtime_error(
            self.runtime,
            "RunMat:UnaryTemporal:AllocationFailed",
            message,
            cause,
        );
        error.gpu_gather_retry = crate::GpuGatherRetry::Never;
        error
    }

    fn root(&self, value: Value) -> BuiltinResult<RootedValue> {
        let result = match self.authority() {
            Some((runtime, captured)) => {
                RootedValue::in_captured_context(value, runtime, captured)?
            }
            None => RootedValue::in_optional_context(value, None)?,
        };
        self.check()?;
        Ok(result)
    }

    async fn negate(&mut self, component: &Value) -> BuiltinResult<RootedValue> {
        self.check()?;
        let Value::Tensor(input) = component else {
            let Value::Num(value) = component else {
                unreachable!("validated elapsed plane")
            };
            return self.root(Value::Num(-value));
        };
        let dtype = input.numeric_dtype();
        let shape = input.shape();
        let failure = |cause| self.allocation_error("allocate negated temporal plane", cause);
        let receipt = match self.authority() {
            Some((runtime, captured)) => {
                let bytes =
                    HostAllocationPlan::retained_tensor_bytes(dtype, shape).map_err(failure)?;
                let plan = HostAllocationPlan::new(0, bytes).map_err(failure)?;
                captured.admit(runtime, plan).map_err(failure)?
            }
            None => None,
        };
        let result = if let Some(receipt) = receipt {
            let runtime = self
                .runtime
                .expect("temporal receipt has an original workspace");
            let mut output = receipt
                .exact_output_tensor(runtime, dtype, shape)
                .map_err(failure)?;
            if let Some(values) = input.as_f32_slice() {
                let dst = output.as_f32_slice_mut().expect("admitted single plane");
                self.apply(values, |i, atom| dst[i] = atom).await?;
            } else {
                let values = input.as_f64_slice().expect("validated double plane");
                let dst = output.as_f64_slice_mut().expect("admitted double plane");
                self.apply(values, |i, atom| dst[i] = atom).await?;
            }
            let result = output.into_tensor().map_err(|cause| {
                self.allocation_error("publish negated temporal plane", cause.into())
            })?;
            receipt.checkpoint(runtime).map_err(|cause| {
                self.allocation_error("check negated temporal plane receipt", cause)
            })?;
            result
        } else {
            let fail = |cause| self.allocation_error("allocate negated temporal plane", cause);
            let finalize = |message| {
                crate::build_runtime_error(message)
                    .with_identifier("RunMat:UnaryTemporal:InvalidInput")
                    .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
                    .build()
            };
            if let Some(values) = input.as_f32_slice() {
                let mut output = runmat_value::exact_capacity_vec(values.len())
                    .map_err(|cause| fail(cause.into()))?;
                self.apply(values, |_, atom| output.push(atom)).await?;
                Tensor::from_f32(output, input.shared_shape()).map_err(finalize)?
            } else {
                let values = input.as_f64_slice().expect("validated double plane");
                let mut output = runmat_value::exact_capacity_vec(values.len())
                    .map_err(|cause| fail(cause.into()))?;
                self.apply(values, |_, atom| output.push(atom)).await?;
                Tensor::new(output, input.shared_shape()).map_err(finalize)?
            }
        };
        self.root(Value::Tensor(result))
    }

    async fn apply<T: Copy + std::ops::Neg<Output = T>>(
        &mut self,
        values: &[T],
        mut write: impl FnMut(usize, T),
    ) -> BuiltinResult<()> {
        const CHUNK: usize = 1024;
        for (chunk, values) in values.chunks(CHUNK).enumerate() {
            for (offset, &value) in values.iter().enumerate() {
                write(chunk * CHUNK + offset, -value);
            }
            if let Some(budget) = &mut self.cooperation {
                budget
                    .checkpoint(values.len() as u64)
                    .await
                    .map_err(|cause| cause.into_runtime_error_in_context(self.runtime))?;
            }
            self.check()?;
        }
        self.check()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::{
        host_effect::ManagedHostEffectLedger, ParallelCapability, RuntimeParallelResources,
        RuntimeParallelService, RuntimeServicePorts,
    };
    use futures::executor::block_on;
    use std::rc::Rc;

    struct Finite(ManagedHostEffectLedger);
    impl RuntimeParallelService for Finite {
        fn supports(&self, _: ParallelCapability) -> bool {
            false
        }
        fn placement_resources(&self) -> RuntimeParallelResources {
            let snapshot = self.0.snapshot();
            RuntimeParallelResources {
                memory_available_bytes: Some(snapshot.free_bytes()),
                epoch: snapshot.epoch,
                ..Default::default()
            }
        }
        fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
            Some(self.0.clone())
        }
    }

    #[test]
    fn finite_temporal_negation_retains_owned_results_and_source_metadata() {
        for calendar in [false, true] {
            let days = Tensor::from_f32(vec![1.0, -2.0], vec![2]).unwrap();
            let input = if calendar {
                crate::builtins::datetime::calendar_duration_object_from_tensors(
                    None,
                    Tensor::new(vec![3.0, -4.0], vec![2]).unwrap(),
                    days,
                )
                .unwrap()
            } else {
                crate::builtins::duration::duration_object_from_days_tensor(None, days, "hh:mm")
                    .unwrap()
            };
            let original = input.clone();
            let ledger = ManagedHostEffectLedger::new(1024 * 1024);
            let runtime =
                RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                    .with_service_ports(
                        RuntimeServicePorts::default()
                            .with_parallel(Rc::new(Finite(ledger.clone()))),
                    );
            let before = ledger.snapshot().free_bytes();
            let Value::Object(source_object) = &original else {
                panic!("source temporal object")
            };
            let quote = source_object.unclaimed_metadata_quote().unwrap();
            let source_metadata =
                crate::context::host_allocation::HostAllocationPlan::retained_exact_output_bytes(
                    u64::try_from(quote.requested_bytes).unwrap(),
                    quote.retained_claims,
                )
                .unwrap();
            assert!(source_metadata > 0);
            let result = block_on(crate::call_builtin_async_in_context(
                &runtime,
                "uminus",
                &[input],
            ))
            .unwrap();
            let Value::Object(object) = result.value() else {
                panic!("temporal object")
            };
            let field = if calendar {
                runmat_builtins::CALENDAR_DAYS_PROPERTY
            } else {
                runmat_builtins::DURATION_DAYS_PROPERTY
            };
            let Value::Tensor(days) = object.property(field).unwrap() else {
                panic!("day tensor")
            };
            assert_eq!(days.shape(), &[2]);
            assert_eq!(days.as_f32_slice(), Some(&[-1.0_f32, 2.0][..]));
            assert_eq!(days.materialize_f64(), vec![-1.0, 2.0]);
            if calendar {
                let Some(Value::Tensor(months)) =
                    object.property(runmat_builtins::CALENDAR_MONTHS_PROPERTY)
                else {
                    panic!("calendar month tensor")
                };
                assert_eq!(months.shape(), &[2]);
                assert_eq!(months.as_f64_slice(), Some(&[-3.0, 4.0][..]));
            }
            if !calendar {
                assert_eq!(object.property("Format"), Some(&Value::from("hh:mm")));
            }
            assert!(ledger.snapshot().free_bytes() < before - source_metadata);
            drop(result);
            // The source alias retains its admitted immutable class/key
            // backing until the original object itself is dropped.
            assert_eq!(ledger.snapshot().free_bytes(), before - source_metadata);
            let Value::Object(source) = original else {
                panic!("source")
            };
            let Value::Tensor(days) = source.property(field).unwrap() else {
                panic!("source days")
            };
            assert_eq!(days.materialize_f64(), vec![1.0, -2.0]);
            drop(source);
            assert_eq!(ledger.snapshot().free_bytes(), before);
        }
    }

    #[test]
    fn malformed_temporal_values_do_not_receive_identity_success() {
        let missing = Value::Object(runmat_value::ObjectInstance::new("duration"));
        assert!(block_on(evaluate(
            None,
            UnaryArithmeticOperation::Plus,
            missing,
            false
        ))
        .is_err());
        assert!(block_on(evaluate(
            None,
            UnaryArithmeticOperation::Minus,
            Value::Num(1.0),
            true
        ))
        .is_err());

        let datetime = block_on(crate::call_builtin_async(
            "datetime",
            &[Value::Num(2024.0), Value::Num(6.0), Value::Num(12.0)],
        ))
        .unwrap();
        for (name, operation, identifier) in [
            (
                "uplus",
                UnaryArithmeticOperation::Plus,
                "RunMat:uplus:UnsupportedInput",
            ),
            (
                "uminus",
                UnaryArithmeticOperation::Minus,
                "RunMat:uminus:UnsupportedInput",
            ),
        ] {
            let input = datetime.value();
            let operator = block_on(super::super::evaluate(operation, input.clone())).unwrap_err();
            assert_eq!(operator.identifier(), Some(identifier));
            let callable =
                block_on(crate::call_builtin_async(name, std::slice::from_ref(input))).unwrap_err();
            assert_eq!(callable.identifier(), Some(identifier));
        }
    }
}
