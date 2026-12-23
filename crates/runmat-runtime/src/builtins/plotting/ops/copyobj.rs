//! MATLAB-compatible `copyobj` graphics-object copying builtin.

use runmat_builtins::BuiltinErrorDescriptor;
use runmat_builtins::{
    COPYOBJ_DESCRIPTOR, COPYOBJ_ERROR_INTERNAL, COPYOBJ_ERROR_INVALID_ARGUMENT,
    COPYOBJ_ERROR_TOO_MANY_OUTPUTS, COPYOBJ_INTEGER_HANDLE_EXTENSION,
};

use runmat_macros::runtime_builtin;
use runmat_value::{IntValue, NumericDType, Tensor, Value};

use super::properties::{resolve_plot_handle, PlotHandle};
use super::state::{
    copy_plot_child_to_parent, validate_plot_child_copy_source, CopyParentTarget, FigureError,
};
use crate::builtins::common::tensor as tensor_utils;
use crate::builtins::plotting::op_common::handles::numeric_handle_from_integer;
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

const BUILTIN_NAME: &str = "copyobj";

fn copyobj_error(error: &'static BuiltinErrorDescriptor, detail: impl AsRef<str>) -> RuntimeError {
    let mut builder = build_runtime_error(format!("{}: {}", error.message, detail.as_ref()))
        .with_builtin(BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[runtime_builtin(
    name = "copyobj",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::copyobj"
)]
pub fn copyobj_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    arguments: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let _scope = runtime.as_ref().map(|runtime| runtime.enter());
    crate::output_count::validate_fixed_outputs(
        &COPYOBJ_DESCRIPTOR,
        &COPYOBJ_ERROR_TOO_MANY_OUTPUTS,
        "copyobj",
    )
    .map_err(super::coordinate_admission::terminal)?;
    let work = super::coordinate_admission::CoordinateWork::admit(runtime.as_ref(), "copyobj")?;
    work.finish(copyobj_impl(arguments.view(), &work))
}

fn copyobj_impl(
    args: crate::call::FunctionArgumentView<'_>,
    work: &super::coordinate_admission::CoordinateWork<'_>,
) -> BuiltinResult<Value> {
    let mut iter = args.iter();
    let source = iter.next().ok_or_else(|| {
        copyobj_error(
            &COPYOBJ_ERROR_INVALID_ARGUMENT,
            "expected source graphics handle",
        )
    })?;
    let parent = iter.next().ok_or_else(|| {
        copyobj_error(
            &COPYOBJ_ERROR_INVALID_ARGUMENT,
            "expected destination parent handle",
        )
    })?;
    if iter.next().is_some() {
        return Err(copyobj_error(
            &COPYOBJ_ERROR_INVALID_ARGUMENT,
            "expected exactly two arguments",
        ));
    }

    if is_host_integer_handle_alias(source) || is_host_integer_handle_alias(parent) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &COPYOBJ_INTEGER_HANDLE_EXTENSION,
            BUILTIN_NAME,
        )?;
    }

    let sources = handle_list(source, "source")?;
    let parents = parent_target_list(parent)?;
    let plan = copy_plan(&sources, &parents)?;

    for &(source_handle, _) in &plan.pairs {
        validate_copy_source(source_handle)?;
    }

    work.check()?;
    let mut copied = Vec::with_capacity(plan.pairs.len());
    for (source_handle, target) in plan.pairs {
        work.check()?;
        copied.push(copy_plot_child(source_handle, target)?);
    }

    if plan.scalar_output {
        Ok(Value::Num(copied[0]))
    } else {
        Ok(Value::Tensor(Tensor::new_with_dtype(
            copied,
            plan.output_shape,
            NumericDType::F64,
        )?))
    }
}

#[derive(Clone, Debug)]
struct HandleList {
    handles: Vec<f64>,
    shape: Vec<usize>,
    is_scalar: bool,
}

#[derive(Clone, Debug)]
struct ParentTargetList {
    targets: Vec<CopyParentTarget>,
    shape: Vec<usize>,
    is_scalar: bool,
}

#[derive(Clone, Debug)]
struct CopyPlan {
    pairs: Vec<(f64, CopyParentTarget)>,
    output_shape: Vec<usize>,
    scalar_output: bool,
}

fn copy_plan(sources: &HandleList, parents: &ParentTargetList) -> BuiltinResult<CopyPlan> {
    if sources.handles.is_empty() {
        return Ok(CopyPlan {
            pairs: Vec::new(),
            output_shape: sources.shape.clone(),
            scalar_output: false,
        });
    }
    if parents.targets.is_empty() {
        return Err(copyobj_error(
            &COPYOBJ_ERROR_INVALID_ARGUMENT,
            "parent handle array must not be empty",
        ));
    }

    let (count, output_shape) = if parents.is_scalar {
        (sources.handles.len(), sources.shape.clone())
    } else if sources.is_scalar {
        (parents.targets.len(), parents.shape.clone())
    } else if sources.handles.len() == parents.targets.len() {
        (sources.handles.len(), sources.shape.clone())
    } else {
        return Err(copyobj_error(
            &COPYOBJ_ERROR_INVALID_ARGUMENT,
            "source and parent arrays must be scalar-expandable or have matching element counts",
        ));
    };

    let mut pairs = Vec::with_capacity(count);
    for idx in 0..count {
        let source = if sources.is_scalar {
            sources.handles[0]
        } else {
            sources.handles[idx]
        };
        let target = if parents.is_scalar {
            parents.targets[0]
        } else {
            parents.targets[idx]
        };
        let CopyParentTarget::Axes(figure, axes) = target;
        if pairs.iter().any(|&(prior, prior_target)| {
            let CopyParentTarget::Axes(prior_figure, prior_axes) = prior_target;
            prior == source && prior_figure == figure && prior_axes == axes
        }) {
            return Err(copyobj_error(
                &COPYOBJ_ERROR_INVALID_ARGUMENT,
                "the same object cannot be copied twice to the same parent in one request",
            ));
        }
        pairs.push((source, target));
    }

    Ok(CopyPlan {
        pairs,
        output_shape,
        scalar_output: sources.is_scalar && parents.is_scalar,
    })
}

fn validate_copy_source(source_handle: f64) -> BuiltinResult<()> {
    match resolve_plot_handle(&Value::Num(source_handle), BUILTIN_NAME)
        .map_err(|err| copyobj_error(&COPYOBJ_ERROR_INVALID_ARGUMENT, err.message))?
    {
        PlotHandle::PlotChild(_, state)
            if matches!(
                *state,
                crate::builtins::plotting::state::PlotChildHandleState::TextScatter(_)
                    | crate::builtins::plotting::state::PlotChildHandleState::StackedPlot(_)
            ) =>
        {
            Err(copyobj_error(
                &COPYOBJ_ERROR_INVALID_ARGUMENT,
                "Composite chart handles cannot be copied in this release",
            ))
        }
        PlotHandle::PlotChild(_, _) => validate_plot_child_copy_source(source_handle)
            .map_err(|err| map_copy_error(&COPYOBJ_ERROR_INVALID_ARGUMENT, err)),
        _ => Err(copyobj_error(
            &COPYOBJ_ERROR_INVALID_ARGUMENT,
            "only plot-child graphics objects can be copied in this release",
        )),
    }
}

fn copy_plot_child(source_handle: f64, target: CopyParentTarget) -> BuiltinResult<f64> {
    match resolve_plot_handle(&Value::Num(source_handle), BUILTIN_NAME)
        .map_err(|err| copyobj_error(&COPYOBJ_ERROR_INVALID_ARGUMENT, err.message))?
    {
        PlotHandle::PlotChild(_, state)
            if matches!(
                *state,
                crate::builtins::plotting::state::PlotChildHandleState::TextScatter(_)
                    | crate::builtins::plotting::state::PlotChildHandleState::StackedPlot(_)
            ) =>
        {
            Err(copyobj_error(
                &COPYOBJ_ERROR_INVALID_ARGUMENT,
                "Composite chart handles cannot be copied in this release",
            ))
        }
        PlotHandle::PlotChild(_, _) => copy_plot_child_to_parent(source_handle, target)
            .map_err(|err| map_copy_error(&COPYOBJ_ERROR_INTERNAL, err)),
        _ => Err(copyobj_error(
            &COPYOBJ_ERROR_INVALID_ARGUMENT,
            "only plot-child graphics objects can be copied in this release",
        )),
    }
}

fn handle_list(value: &Value, role: &'static str) -> BuiltinResult<HandleList> {
    match value {
        Value::Tensor(tensor) => {
            let handles = if let Some(storage) = tensor.integer_storage() {
                storage
                    .exact_values()
                    .iter()
                    .map(|value| exact_numeric_handle(value, role))
                    .collect::<BuiltinResult<Vec<_>>>()?
            } else {
                tensor_utils::tensor_values_f64(tensor)
            };
            Ok(HandleList {
                handles,
                shape: tensor.shape().to_vec(),
                is_scalar: tensor_utils::tensor_element_len(tensor) == 1,
            })
        }
        value => Ok(HandleList {
            handles: vec![handle_scalar(value, role)?],
            shape: vec![1, 1],
            is_scalar: true,
        }),
    }
}

fn parent_target_list(value: &Value) -> BuiltinResult<ParentTargetList> {
    let handles = handle_list(value, "parent")?;
    let mut targets = Vec::with_capacity(handles.handles.len());
    for handle in handles.handles {
        targets.push(copy_parent_target(handle)?);
    }
    Ok(ParentTargetList {
        targets,
        shape: handles.shape,
        is_scalar: handles.is_scalar,
    })
}

fn copy_parent_target(handle: f64) -> BuiltinResult<CopyParentTarget> {
    let value = Value::Num(handle);
    match resolve_plot_handle(&value, BUILTIN_NAME)
        .map_err(|err| copyobj_error(&COPYOBJ_ERROR_INVALID_ARGUMENT, err.message))?
    {
        PlotHandle::Axes(handle, axes_index) => Ok(CopyParentTarget::Axes(handle, axes_index)),
        PlotHandle::Figure(_)
        | PlotHandle::PlotChild(_, _)
        | PlotHandle::Root
        | PlotHandle::Ruler(_, _, _)
        | PlotHandle::Text(_, _, _)
        | PlotHandle::Legend(_, _) => Err(copyobj_error(
            &COPYOBJ_ERROR_INVALID_ARGUMENT,
            "plot-child parent must be an axes handle",
        )),
    }
}

fn handle_scalar(value: &Value, role: &'static str) -> BuiltinResult<f64> {
    match value {
        Value::Num(value) => Ok(*value),
        Value::Int(value) => exact_numeric_handle(value, role),
        Value::Tensor(tensor) if tensor_utils::is_scalar_tensor(tensor) => {
            if let Some(storage) = tensor.integer_storage() {
                exact_numeric_handle(
                    &storage
                        .value_at(0)
                        .expect("scalar integer storage has one value"),
                    role,
                )
            } else {
                Ok(tensor_utils::tensor_value_f64(tensor, 0))
            }
        }
        _ => Err(copyobj_error(
            &COPYOBJ_ERROR_INVALID_ARGUMENT,
            format!("expected {role} graphics handle or numeric handle array"),
        )),
    }
}

fn exact_numeric_handle(value: &IntValue, role: &'static str) -> BuiltinResult<f64> {
    numeric_handle_from_integer(value).ok_or_else(|| {
        copyobj_error(
            &COPYOBJ_ERROR_INVALID_ARGUMENT,
            format!("{role} integer handle must be nonnegative and exactly representable"),
        )
    })
}

fn is_host_integer_handle_alias(value: &Value) -> bool {
    matches!(value, Value::Int(_))
        || matches!(value, Value::Tensor(tensor) if tensor.integer_storage().is_some())
}

fn map_copy_error(error: &'static BuiltinErrorDescriptor, source: FigureError) -> RuntimeError {
    let mut builder = build_runtime_error(format!("{}: {}", error.message, source))
        .with_builtin(BUILTIN_NAME)
        .with_source(source);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[cfg(test)]
#[path = "copyobj_tests.rs"]
mod tests;
