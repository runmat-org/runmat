//! Select the last rows through the array and tabular indexing owners.
use super::*;
use crate::builtins::table::object::temporal_row_fields;
use crate::context::{
    host_allocation::{
        host_allocation_runtime_error, require_unbounded_workspace, CapturedHostAllocation,
        HostAllocationError,
    },
    RuntimeContext,
};
use crate::indexing::{plan, value as indexing};
use crate::parallel::distribution::{check_row_preview_geometry, validate_row_preview};
use runmat_value::NumericScalar;

pub(super) async fn evaluate(
    runtime: Option<&RuntimeContext>,
    value: Value,
    rest: &crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let outputs = crate::output_count::current_output_count_in(runtime);
    crate::output_count::validate_bounded_outputs_in(
        &runmat_builtins::TAIL_DESCRIPTOR,
        &runmat_builtins::TAIL_TOO_MANY_OUTPUTS,
        "tail",
        runtime,
    )?;
    if rest.len() > 1 {
        return Err(invalid(
            "expected an array and an optional positive row count",
        ));
    }
    let limit = rest.first().map(row_limit).transpose()?.unwrap_or(8);
    if let Value::Distributed(handle) = value {
        return select_distributed(runtime, handle, limit, outputs).await;
    }
    let preview = runtime
        .filter(|_| outputs == Some(0))
        .map(LocalPreview::capture)
        .transpose()?;
    if let Value::Object(object) = &value {
        if object.is_class(runmat_types::standard::TALL) {
            let result = super::super::tall::tail_tall(runtime, object, limit)?;
            if outputs == Some(0) {
                let gather = super::super::tall::gather_tall(runtime, &result);
                let materialized = match &preview {
                    Some(preview) => preview.wait(gather).await?,
                    None => gather.await?,
                }
                .ok_or_else(|| invalid("the deferred row selection has no tall plan"))?;
                return materialized
                    .with_owned_async(|value| display(preview.as_ref(), value))
                    .await;
            }
            return Ok(result);
        }
    }
    let selected = select(runtime, value, limit)?;
    if outputs == Some(0) {
        display(preview.as_ref(), selected).await
    } else {
        Ok(selected)
    }
}

struct LocalPreview<'a> {
    runtime: &'a RuntimeContext,
    authority: CapturedHostAllocation,
}

impl<'a> LocalPreview<'a> {
    fn capture(runtime: &'a RuntimeContext) -> BuiltinResult<Self> {
        let authority = CapturedHostAllocation::capture(runtime)
            .map_err(|cause| preview_error(runtime, cause))?;
        Ok(Self { runtime, authority })
    }

    fn check(&self) -> BuiltinResult<()> {
        self.authority
            .check(self.runtime)
            .map_err(|cause| preview_error(self.runtime, cause))
    }

    async fn wait<T>(
        &self,
        stage: impl std::future::Future<Output = BuiltinResult<T>>,
    ) -> BuiltinResult<T> {
        await_row_preview_stage(self.runtime, &self.authority, || self.check(), stage).await
    }
}

fn preview_error(runtime: &RuntimeContext, cause: HostAllocationError) -> crate::RuntimeError {
    host_allocation_runtime_error(
        Some(runtime),
        "RunMat:tail:HostAllocation",
        "row preview lost the selected workspace",
        cause,
    )
}

async fn display(preview: Option<&LocalPreview<'_>>, selected: Value) -> BuiltinResult<Value> {
    let runtime = preview.map(|preview| preview.runtime);
    if let Some(preview) = preview {
        preview.check()?;
    }
    let host = if matches!(selected, Value::GpuTensor(_)) {
        let gather = crate::dispatcher::gather_if_needed_in_context_async(&selected, runtime);
        Some(match preview {
            Some(preview) => preview.wait(gather).await?,
            None => gather.await?,
        })
    } else {
        None
    };
    let _scope = runtime.map(RuntimeContext::enter);
    let value = host.as_ref().unwrap_or(&selected);
    if let Some(preview) = preview {
        preview.check()?;
        if preview.authority.is_managed() {
            if !crate::builtins::io::disp::record_managed_preview(
                preview.runtime,
                &preview.authority,
                value,
            )? {
                return Err(crate::runtime_error::semantic_error(
                    "RunMat:tail:ManagedDisplayUnavailable",
                    "tail: row preview formatting for this type requires an unrestricted workspace",
                ));
            }
            return Ok(Value::output_list(Vec::<Value>::new()));
        }
    }
    let lines = crate::builtins::io::disp::format_for_disp(value);
    if !lines.is_empty() {
        let text = lines.join("\n");
        let stream = crate::console::ConsoleStream::Stdout;
        if let Some(preview) = preview {
            crate::console::record_console_line_guarded(stream, text, &|| {
                preview.authority.check(preview.runtime)
            })?;
        } else {
            crate::console::record_console_line(stream, text)?;
        }
    } else if let Some(preview) = preview {
        preview.check()?;
    }
    Ok(Value::output_list(Vec::<Value>::new()))
}

/// Fence every resumed stage against the original invocation, including
/// provider readback, deferred row selection, and distributed assembly.
async fn await_row_preview_stage<T>(
    runtime: &RuntimeContext,
    authority: &CapturedHostAllocation,
    check: impl Fn() -> BuiltinResult<()>,
    stage: impl std::future::Future<Output = BuiltinResult<T>>,
) -> BuiltinResult<T> {
    use std::{future::Future, task::Poll};

    let budget = crate::execution::CpuCooperationBudget::new(
        runtime.execution().clone(),
        authority.cancellation_token(),
    );
    check()?;
    let scope = runtime.prepare_poll_scope()?;
    let mut stage = std::pin::pin!(scope.construct_result_unboxed(|_| stage));
    budget
        .await_cancellable(std::future::poll_fn(|cx| {
            let _scope = runtime.enter();
            if let Err(error) = check() {
                return Poll::Ready(Err(error));
            }
            let output = stage.as_mut().poll(cx);
            match check() {
                Ok(()) => output,
                Err(error) => Poll::Ready(Err(error)),
            }
        }))
        .await
        .map_err(|error| error.into_runtime_error_in_context(Some(runtime)))?
}

async fn select_distributed(
    runtime: Option<&RuntimeContext>,
    handle: runmat_value::SharedDistributedHandle,
    limit: usize,
    outputs: Option<usize>,
) -> BuiltinResult<Value> {
    let runtime = runtime.ok_or_else(|| {
        crate::runtime_error::semantic_error(
            "RunMat:tail:DistributedPlacementUnavailable",
            "tail: distributed row selection requires an active execution context",
        )
    })?;
    let service = runtime
        .service_ports()
        .require_distributed("tail")
        .map_err(|error| error.into_runtime_error())?;
    if outputs == Some(0) {
        use runmat_execution::console::MAX_CONSOLE_TEXT_BYTES;
        let allocation = |cause| {
            host_allocation_runtime_error(
                Some(runtime),
                "RunMat:tail:HostAllocation",
                "distributed console preview lost its allocation authority",
                cause,
            )
        };
        let authority = CapturedHostAllocation::capture(runtime).map_err(allocation)?;
        require_unbounded_workspace(
            Some(runtime),
            "tail",
            "distributed row selection requires an unrestricted workspace",
        )?;
        if authority.control_owner().is_some() {
            return Err(allocation(HostAllocationError::StaleAuthority));
        }
        let check = || {
            authority.check(runtime).map_err(allocation)?;
            crate::parallel::lease::validate_distributed(runtime, &handle)?;
            authority.check(runtime).map_err(allocation)?;
            if !runtime
                .service_ports()
                .distributed()
                .is_some_and(|current| std::rc::Rc::ptr_eq(current, service))
            {
                return Err(crate::runtime_error::semantic_error(
                    "RunMat:tail:DistributedDisplayUnavailable",
                    "tail: the selected distributed owner changed before console preview",
                ));
            }
            Ok(())
        };
        check()?;
        let (extent, trailing) = handle.global_shape.split_first().ok_or_else(|| {
            crate::runtime_error::semantic_error(
                "RunMat:tail:DistributedDisplayUnavailable",
                "tail: the distributed source has no row axis",
            )
        })?;
        let rows = (*extent).min(u64::try_from(limit).unwrap_or(u64::MAX));
        check_row_preview_geometry(rows, trailing)?;
        let preview = await_row_preview_stage(runtime, &authority, check, async {
            service
                .preview_row_suffix(runtime.clone(), handle.clone(), limit)
                .await
        })
        .await?;
        check()?;
        validate_row_preview(&preview, rows, trailing, &handle.value.kind)?;
        let _scope = runtime.enter();
        let console_bytes = runtime
            .service_ports()
            .host()
            .and_then(|host| host.console_limits())
            .map_or(MAX_CONSOLE_TEXT_BYTES, |limits| {
                limits.max_text_bytes.min(MAX_CONSOLE_TEXT_BYTES)
            });
        check()?;
        let lines = crate::builtins::io::disp::format_for_disp(&preview);
        let bytes = lines.iter().try_fold(0_u64, |total, line| {
            total
                .checked_add(u64::try_from(line.len()).ok()?)?
                .checked_add(1)
        });
        if bytes.is_none_or(|bytes| bytes > console_bytes) {
            return Err(crate::runtime_error::semantic_error(
                "RunMat:tail:DistributedDisplayUnavailable",
                "tail: selected rows exceed the console text budget",
            ));
        }
        if !lines.is_empty() {
            let text = lines.join("\n");
            check()?;
            crate::console::record_console_line_guarded(
                crate::console::ConsoleStream::Stdout,
                text,
                &|| {
                    authority.check(runtime)?;
                    crate::parallel::lease::validate_distributed(runtime, &handle)
                        .map_err(|_| HostAllocationError::StaleAuthority)?;
                    if !runtime
                        .service_ports()
                        .distributed()
                        .is_some_and(|current| std::rc::Rc::ptr_eq(current, service))
                    {
                        return Err(HostAllocationError::StaleAuthority);
                    }
                    authority.check(runtime)
                },
            )?;
        }
        return Ok(Value::output_list(Vec::<Value>::new()));
    }
    require_unbounded_workspace(
        Some(runtime),
        "tail",
        "distributed row selection requires an unrestricted workspace",
    )?;
    crate::parallel::lease::validate_distributed(runtime, &handle)?;
    service
        .select_row_suffix(runtime.clone(), handle, limit)
        .await
        .map(Value::Distributed)
}

pub(in crate::builtins::table::builtins) fn select(
    runtime: Option<&RuntimeContext>,
    value: Value,
    limit: usize,
) -> BuiltinResult<Value> {
    let owner = plan::admission::Owner::new(runtime)?;
    if let Some(object) = table_object(&value) {
        let rows = table_height(object)?;
        if rows <= limit {
            return Ok(value);
        }
        let managed =
            crate::context::host_allocation::HostAllocationReceipt::capture_owner(runtime)
                .map_err(|cause| {
                    crate::context::host_allocation::host_allocation_runtime_error(
                        runtime,
                        "RunMat:tail:HostAllocation",
                        "table selection authority failed",
                        cause,
                    )
                })?;
        let selected = plan::admission::array(runtime, limit, |index| Ok(rows - limit + index))?;
        if managed.is_none() {
            let result = select_tabular_preview(runtime, object, selected.as_slice(), "tail")?;
            owner.check()?;
            return Ok(result);
        }
        let result = table_select_observations_owned(runtime, object, selected.as_slice())?;
        owner.check()?;
        return Ok(result.into_value_and_lease().0);
    }
    let temporal = temporal_row_fields(&value).is_some();
    if temporal || matches!(&value, Value::Object(object) if object.is_class(CATEGORICAL_CLASS)) {
        let rows = value_row_count(&value)?;
        if rows <= limit {
            return Ok(value);
        }
        let selected = plan::admission::array(runtime, limit, |index| Ok(rows - limit + index))?;
        let result = select_rows_in_context(runtime, &value, selected.as_slice())?;
        owner.check()?;
        return Ok(result);
    }
    if let Value::Complex(..) = value {
        return Ok(value);
    }
    if indexing::shape_borrowed(&value).is_none() {
        return Err(invalid("expected an indexable array, table, or timetable"));
    }
    let dimensions = crate::builtins::common::shape::value_dimensions_borrowed(&value)?;
    let rows = dimensions.first().copied().unwrap_or(1);
    if rows <= limit {
        return Ok(value);
    }
    let plan = plan::build_row_span_plan(runtime, dimensions.as_slice(), rows - limit..rows)?;
    let result = indexing::read_with_plan_in_context(runtime, value, &plan)?;
    owner.check()?;
    Ok(result)
}

fn row_limit(value: &Value) -> BuiltinResult<usize> {
    let error = || invalid("row count must be a positive real integer scalar");
    let value = match value {
        Value::Num(value) => Some(NumericScalar::F64(*value)),
        Value::Int(value) => Some(value.clone().into()),
        Value::Tensor(value) if value.len() == 1 => value.numeric_value_at(0),
        Value::SparseTensor(value) if value.rows == 1 && value.cols == 1 && !value.is_logical() => {
            value.numeric_value_at(0)
        }
        _ => None,
    }
    .ok_or_else(error)?;
    if let Some(integer) = value.into_int_value() {
        let exact = integer.to_i128();
        return if exact > 0 {
            Ok(usize::try_from(exact).unwrap_or(usize::MAX))
        } else {
            Err(error())
        };
    }
    let number = value.materialize_f64();
    if number.is_finite() && number >= 1.0 && number.fract() == 0.0 {
        // A count above the platform's possible row count selects every row.
        Ok(number as usize)
    } else {
        Err(error())
    }
}

fn invalid(message: &str) -> crate::RuntimeError {
    crate::build_runtime_error(format!("tail: {message}"))
        .with_builtin("tail")
        .with_identifier("RunMat:tail:InvalidArgument")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

#[cfg(test)]
mod preview_tests {
    use super::*;
    use std::{
        cell::Cell,
        future::{poll_fn, Future},
        rc::Rc,
        task::{Context, Poll},
    };

    #[test]
    fn row_preview_keeps_its_original_invocation_after_a_pending_read() {
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
        let preview = LocalPreview::capture(&runtime).unwrap();
        let polls = Cell::new(0);
        let read = poll_fn(|_| {
            let polled = polls.get();
            polls.set(polled + 1);
            if polled == 0 {
                Poll::Pending
            } else {
                Poll::Ready(Ok(Value::Num(3.0)))
            }
        });
        let mut stage = std::pin::pin!(preview.wait(read));
        let mut cx = Context::from_waker(futures::task::noop_waker_ref());
        assert!(stage.as_mut().poll(&mut cx).is_pending());
        assert_eq!(polls.get(), 1);

        let _replacement =
            runtime.scoped_cancellation_token(runmat_execution::CancellationToken::default());
        let Poll::Ready(Err(error)) = stage.as_mut().poll(&mut cx) else {
            panic!("a replacement invocation must not finish an earlier preview");
        };
        assert_eq!(
            error.identifier(),
            Some("RunMat:parallel:InfrastructureFailure")
        );
        assert!(error
            .message()
            .contains("row preview lost the selected workspace"));
        assert_eq!(polls.get(), 1, "the retired read must not be polled again");
    }
}
