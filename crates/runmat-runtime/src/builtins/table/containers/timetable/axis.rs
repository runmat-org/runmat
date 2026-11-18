//! Read-only duration row-axis evidence shared by padding and summaries.
use super::*;
use crate::context::{
    host_allocation::{host_allocation_runtime_error, HostAllocationReceipt},
    RuntimeContext,
};
use crate::execution::{CpuCooperationBudget, RootedValue};

fn unsupported(builtin: &'static str, message: &str) -> crate::RuntimeError {
    if builtin == "paddata" {
        return invalid_argument(format!("paddata: {message}"));
    }
    crate::build_runtime_error(format!("{builtin}: {message}"))
        .with_builtin(builtin)
        .with_identifier("RunMat:summary:UnsupportedForm")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}
fn allocation(
    runtime: Option<&RuntimeContext>,
    cause: crate::context::host_allocation::HostAllocationError,
) -> crate::RuntimeError {
    let mut error = host_allocation_runtime_error(
        runtime,
        "RunMat:summary:HostAllocation",
        "duration axis metadata authority failed",
        cause,
    );
    error.gpu_gather_retry = crate::GpuGatherRetry::Never;
    error
}

/// The caller retains source roots and its original authority across this
/// borrowed scan. No tolerance, cadence or storage is manufactured here.
pub(super) async fn exact_affine_duration_axis(
    runtime: Option<&RuntimeContext>,
    tensor: &Tensor,
    rows: usize,
    builtin: &'static str,
    mut budget: Option<&mut CpuCooperationBudget>,
    check: impl Fn() -> BuiltinResult<()>,
) -> BuiltinResult<(f64, f64)> {
    check()?;
    if rows < 2 {
        return Err(unsupported(
            builtin,
            "singleton duration row-time cadence remains unqualified",
        ));
    }
    if tensor.integer_storage().is_some() {
        return Err(unsupported(
            builtin,
            "duration axis requires canonical floating host storage",
        ));
    }
    let at = |index| crate::builtins::common::tensor::tensor_value_f64(tensor, index);
    let start = at(0);
    let step = at(1) - start;
    if !start.is_finite() || !step.is_finite() || step <= 0.0 {
        return Err(unsupported(
            builtin,
            "duration row times must be finite, ascending and regular",
        ));
    }
    for index in 0..rows {
        if at(index) != start + step * index as f64 {
            return Err(unsupported(
                builtin,
                "duration row-time regularity outside exact affine storage remains unqualified",
            ));
        }
        if let Some(budget) = budget.as_deref_mut() {
            budget
                .checkpoint(1)
                .await
                .map_err(|cause| cause.into_runtime_error_in_context(runtime))?;
        }
        check()?;
    }
    Ok((start, step))
}

/// Ephemeral metadata retains the real RowTimes generation; it is not another
/// persisted axis or a cache of independently inferred regularity.
pub(crate) struct DurationSummaryAxis {
    name: String,
    times: RootedValue,
    start: RootedValue,
    step: RootedValue,
    sample_rate: f64,
    empty: bool,
}
impl DurationSummaryAxis {
    pub(crate) fn name(&self) -> &str {
        &self.name
    }
    pub(crate) fn row_times(&self) -> &Value {
        self.times.value()
    }
    pub(crate) fn days(&self) -> &Value {
        let Value::Object(object) = self.times.value() else {
            unreachable!("validated duration axis")
        };
        object
            .property(runmat_builtins::DURATION_DAYS_PROPERTY)
            .expect("validated duration component")
    }
    pub(crate) fn start(&self) -> &Value {
        self.start.value()
    }
    pub(crate) fn step(&self) -> &Value {
        self.step.value()
    }
    pub(crate) fn sample_rate(&self) -> f64 {
        self.sample_rate
    }
    pub(crate) fn is_empty(&self) -> bool {
        self.empty
    }
    pub(crate) fn duration_result(
        &self,
        runtime: Option<&RuntimeContext>,
        component: &Value,
    ) -> BuiltinResult<RootedValue> {
        duration_with_days(runtime, self.times.value(), component)
    }
}
fn duration_with_days(
    runtime: Option<&RuntimeContext>,
    source: &Value,
    component: &Value,
) -> BuiltinResult<RootedValue> {
    let component = RootedValue::in_optional_context(component.clone(), runtime)?;
    let Value::Object(object) = source else {
        unreachable!("validated duration axis")
    };
    let mut object = object.clone();
    crate::execution::object::replacement::replace_properties(
        runtime,
        &mut object,
        std::iter::once((runmat_builtins::DURATION_DAYS_PROPERTY, component.value())),
        |_, cause| allocation(runtime, cause),
        invalid_variable,
    )?;
    RootedValue::in_optional_context(Value::Object(object), runtime)
}

pub(crate) async fn prepare_duration_summary_axis(
    runtime: Option<&RuntimeContext>,
    object: &ObjectInstance,
) -> BuiltinResult<DurationSummaryAxis> {
    crate::context::host_allocation::require_unbounded_workspace(
        runtime,
        "summary",
        "duration-axis summary metadata requires an unrestricted workspace",
    )?;
    let rows = table_height(object)?;
    let properties = table_public_properties(object)?;
    let dimensions = properties
        .fields
        .get(DIMENSION_NAMES)
        .ok_or_else(|| invalid_variable("timetable: missing DimensionNames"))?;
    let dimensions = string_list(dimensions)?;
    if dimensions.len() != 2 || dimensions[0].is_empty() {
        return Err(invalid_variable("timetable: invalid DimensionNames"));
    }
    let times = timetable_row_times_ref(object)?
        .ok_or_else(|| invalid_variable("timetable: missing RowTimes"))?;
    validate_explicit_row_times(times, rows)?;
    let times = RootedValue::in_optional_context(times.clone(), runtime)?;
    let Value::Object(axis) = times.value() else {
        unreachable!("validated temporal axis")
    };
    if !axis.is_class(runmat_types::standard::DURATION) {
        return Err(unsupported("summary", "datetime/calendar row-axis metadata and statistics remain unqualified; raw serial values cannot establish calendar cadence"));
    }
    let Some(Value::Tensor(tensor)) = axis.property(runmat_builtins::DURATION_DAYS_PROPERTY) else {
        return Err(unsupported(
            "summary",
            "singleton legacy duration cadence remains unqualified",
        ));
    };
    if tensor.integer_storage().is_some() {
        return Err(invalid_variable(
            "duration RowTimes requires floating host storage",
        ));
    }
    let owner = HostAllocationReceipt::capture_owner(runtime)
        .map_err(|cause| allocation(runtime, cause))?;
    let check = || {
        crate::context::host_allocation::require_unbounded_workspace(
            runtime,
            "summary",
            "duration-axis summary metadata requires an unrestricted workspace",
        )?;
        if let Some(owner) = &owner {
            owner
                .check(runtime.expect("owner has runtime"))
                .map_err(|cause| allocation(runtime, cause))?;
        }
        Ok(())
    };
    let (start, step, sample_rate) = if rows == 0 {
        // The archived timetable Properties contract defines these three
        // empty-axis values as numeric NaN, not invented duration cadence.
        (
            RootedValue::in_optional_context(Value::Num(f64::NAN), runtime)?,
            RootedValue::in_optional_context(Value::Num(f64::NAN), runtime)?,
            f64::NAN,
        )
    } else {
        let mut budget = runtime.map(RuntimeContext::cpu_cooperation);
        let (start, step) =
            exact_affine_duration_axis(runtime, tensor, rows, "summary", budget.as_mut(), &check)
                .await?;
        let sample_rate = (1.0 / 86_400.0) / step;
        if !sample_rate.is_finite() || sample_rate <= 0.0 {
            return Err(unsupported(
                "summary",
                "duration sample rate is outside the finite host range",
            ));
        }
        (
            duration_with_days(runtime, times.value(), &Value::Num(start))?,
            duration_with_days(runtime, times.value(), &Value::Num(step))?,
            sample_rate,
        )
    };
    check()?;
    Ok(DurationSummaryAxis {
        name: dimensions[0].clone(),
        times,
        start,
        step,
        sample_rate,
        empty: rows == 0,
    })
}
