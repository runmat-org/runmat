use runmat_builtins::{
    ANCESTOR_DESCRIPTOR, ANCESTOR_ERROR_INVALID_ARGUMENT, ANCESTOR_ERROR_TOO_MANY_OUTPUTS,
};

use runmat_macros::runtime_builtin;
use runmat_value::{GraphicsReceiverKind, NumericDType, Tensor, Value};

use super::properties::{resolve_plot_handle, select_graphics_property, PlotHandle};
use super::state::{
    app_control, axes_metadata_snapshot, encode_axes_handle, figure_has_sg_title,
    graphics_receiver_object, legend_entries_snapshot, FigureHandle, PlotObjectKind,
};
use crate::builtins::common::tensor as tensor_utils;
use crate::context::RuntimeContext;
use crate::{build_runtime_error, RuntimeError};

const BUILTIN_NAME: &str = "ancestor";
#[path = "ancestor/selector.rs"]
mod selector;
use selector::{AncestorKind, TypeName};

#[runtime_builtin(
    name = "ancestor",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::ancestor"
)]
pub fn ancestor_builtin(
    runtime: Option<RuntimeContext>,
    arguments: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    let _scope = runtime.as_ref().map(|runtime| runtime.enter());
    crate::output_count::validate_fixed_outputs(
        &ANCESTOR_DESCRIPTOR,
        &ANCESTOR_ERROR_TOO_MANY_OUTPUTS,
        "ancestor",
    )
    .map_err(super::coordinate_admission::terminal)?;
    let work = super::coordinate_admission::CoordinateWork::admit(runtime.as_ref(), "ancestor")?;
    work.finish(ancestor_impl(arguments.view(), runtime.as_ref()))
}

fn ancestor_impl(
    args: crate::call::FunctionArgumentView<'_>,
    runtime: Option<&RuntimeContext>,
) -> crate::BuiltinResult<Value> {
    if !(2..=3).contains(&args.len()) {
        return Err(invalid_argument(
            "expected ancestor(h, type) or ancestor(h, type, 'toplevel')",
        ));
    }

    let types = TypeSelector::parse(&args[1])?;
    let toplevel = match args.get(2) {
        Some(value) => {
            let Some(option) = text_scalar(value) else {
                return Err(invalid_argument("option must be 'toplevel'"));
            };
            if !option.trim().eq_ignore_ascii_case("toplevel") {
                return Err(invalid_argument("option must be 'toplevel'"));
            }
            true
        }
        None => false,
    };

    match &args[0] {
        Value::Tensor(tensor) => ancestor_array(tensor, &types, toplevel),
        value @ Value::HandleObject(_) => ancestor_app_control(runtime, value, &types, toplevel),
        value => Ok(
            match scalar_handle(value).and_then(|handle| ancestor_scalar(handle, &types, toplevel))
            {
                Some(handle) => Value::Num(handle),
                None => empty_handle_array(),
            },
        ),
    }
}

fn ancestor_app_control(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    types: &TypeSelector,
    toplevel: bool,
) -> crate::BuiltinResult<Value> {
    let selection = match select_graphics_property(value, BUILTIN_NAME) {
        Ok(Some(selection))
            if matches!(
                selection.receiver().kind(),
                GraphicsReceiverKind::AppControl { .. }
            ) =>
        {
            selection
        }
        Err(error) if error.identifier() != Some("RunMat:graphics:ReceiverRetired") => {
            return Err(error);
        }
        _ => return Ok(empty_handle_array()),
    };
    let runtime = runtime.ok_or_else(|| invalid_argument("app control requires its Runtime"))?;
    let result = app_control::find_ancestor(
        runtime,
        &selection,
        !toplevel,
        |class| types.matches(AncestorKind::AppControl(class)),
        types.matches(AncestorKind::Figure),
        BUILTIN_NAME,
    )?;
    let matches_root = types.matches(AncestorKind::Root);
    if matches_root && (toplevel || result.is_none()) {
        return Ok(Value::Num(0.0));
    }
    let Some(receiver) = result else {
        return Ok(empty_handle_array());
    };
    if receiver.shares_lease(selection.receiver()) {
        return Ok(value.clone());
    }
    graphics_receiver_object(receiver)
        .map_err(|source| {
            super::plotting_error_with_source(BUILTIN_NAME, "ancestor allocation failed", source)
        })
        .map(|value| value.unwrap_or_else(empty_handle_array))
}

fn ancestor_array(
    tensor: &Tensor,
    types: &TypeSelector,
    toplevel: bool,
) -> crate::BuiltinResult<Value> {
    if tensor.numeric_dtype() != NumericDType::F64 {
        return Ok(empty_handle_array());
    }
    let values = tensor_utils::tensor_values_f64_cow(tensor);
    if values.len() == 1 {
        return Ok(match ancestor_scalar(values[0], types, toplevel) {
            Some(handle) => Value::Num(handle),
            None => empty_handle_array(),
        });
    }

    let data: Vec<f64> = values
        .iter()
        .filter_map(|&handle| ancestor_scalar(handle, types, toplevel))
        .collect();
    if data.is_empty() {
        return Ok(empty_handle_array());
    }
    let len = data.len();
    Ok(Value::Tensor(
        Tensor::new(data, vec![1, len]).expect("ancestor handle row"),
    ))
}

fn ancestor_scalar(handle_value: f64, types: &TypeSelector, toplevel: bool) -> Option<f64> {
    let handle = resolve_plot_handle(&Value::Num(handle_value), BUILTIN_NAME).ok()?;
    if !ancestor_handle_exists(&handle) {
        return None;
    }
    let chain = ancestor_chain(handle_value, handle);
    if toplevel {
        chain
            .iter()
            .rev()
            .find(|candidate| types.matches(candidate.kind))
            .map(|candidate| candidate.handle)
    } else {
        chain
            .iter()
            .find(|candidate| types.matches(candidate.kind))
            .map(|candidate| candidate.handle)
    }
}

fn ancestor_handle_exists(handle: &PlotHandle) -> bool {
    match handle {
        PlotHandle::Legend(figure, axes_index) => legend_object_exists(*figure, *axes_index),
        PlotHandle::Text(figure, _, PlotObjectKind::SuperTitle) => figure_has_sg_title(*figure),
        _ => true,
    }
}

fn legend_object_exists(figure: FigureHandle, axes_index: usize) -> bool {
    axes_metadata_snapshot(figure, axes_index)
        .map(|meta| meta.legend_enabled)
        .unwrap_or(false)
        && legend_entries_snapshot(figure, axes_index)
            .map(|entries| !entries.is_empty())
            .unwrap_or(false)
}

fn ancestor_chain(raw_handle: f64, handle: PlotHandle) -> Vec<AncestorCandidate> {
    match handle {
        PlotHandle::Root => vec![AncestorCandidate::new(AncestorKind::Root, 0.0)],
        PlotHandle::Figure(figure) => vec![
            AncestorCandidate::new(AncestorKind::Figure, figure.as_u32() as f64),
            AncestorCandidate::new(AncestorKind::Root, 0.0),
        ],
        PlotHandle::Axes(figure, axes_index) => {
            chain_from_axes(AncestorKind::Axes, raw_handle, figure, axes_index)
        }
        PlotHandle::Ruler(figure, axes_index, _) => {
            chain_from_axes(AncestorKind::Ruler, raw_handle, figure, axes_index)
        }
        PlotHandle::Text(figure, _, PlotObjectKind::SuperTitle) => vec![
            AncestorCandidate::new(AncestorKind::Text, raw_handle),
            AncestorCandidate::new(AncestorKind::Figure, figure.as_u32() as f64),
            AncestorCandidate::new(AncestorKind::Root, 0.0),
        ],
        PlotHandle::Text(figure, axes_index, _) => {
            chain_from_axes(AncestorKind::Text, raw_handle, figure, axes_index)
        }
        PlotHandle::Legend(figure, axes_index) => {
            chain_from_axes(AncestorKind::Legend, raw_handle, figure, axes_index)
        }
        PlotHandle::PlotChild(_, state) => {
            if let crate::builtins::plotting::state::PlotChildHandleState::Decoration(dec) =
                state.as_ref()
            {
                let role = match dec.kind {
                    PlotObjectKind::Legend => PlotHandle::Legend(dec.figure, dec.axes),
                    PlotObjectKind::XAxis | PlotObjectKind::YAxis => {
                        PlotHandle::Ruler(dec.figure, dec.axes, dec.kind)
                    }
                    _ => PlotHandle::Text(dec.figure, dec.axes, dec.kind),
                };
                return ancestor_chain(raw_handle, role);
            }
            let (figure, axes_index) = state.figure_axes();
            chain_from_axes(
                AncestorKind::Chart(state.class_identity()),
                raw_handle,
                figure,
                axes_index,
            )
        }
    }
}

fn chain_from_axes(
    kind: AncestorKind,
    handle: f64,
    figure: FigureHandle,
    axes_index: usize,
) -> Vec<AncestorCandidate> {
    vec![
        AncestorCandidate::new(kind, handle),
        AncestorCandidate::new(AncestorKind::Axes, encode_axes_handle(figure, axes_index)),
        AncestorCandidate::new(AncestorKind::Figure, figure.as_u32() as f64),
        AncestorCandidate::new(AncestorKind::Root, 0.0),
    ]
}

#[derive(Clone, Copy)]
struct AncestorCandidate {
    kind: AncestorKind,
    handle: f64,
}

impl AncestorCandidate {
    const fn new(kind: AncestorKind, handle: f64) -> Self {
        Self { kind, handle }
    }
}

struct TypeSelector {
    names: Vec<TypeName>,
}

impl TypeSelector {
    fn parse(value: &Value) -> crate::BuiltinResult<Self> {
        let mut names = Vec::new();
        match value {
            Value::Cell(cell) => {
                for item in cell.data() {
                    push_type_name(item, &mut names)?;
                }
            }
            Value::StringArray(strings) => {
                for item in strings.data() {
                    push_normalized_name(
                        item.as_str()
                            .ok_or_else(|| invalid_argument("type names must be strings"))?,
                        &mut names,
                    )?;
                }
            }
            _ => push_type_name(value, &mut names)?,
        }
        if names.is_empty() {
            return Err(invalid_argument(
                "type selector must contain at least one type name",
            ));
        }
        Ok(Self { names })
    }

    fn matches(&self, kind: AncestorKind) -> bool {
        self.names.iter().any(|name| name.matches(kind))
    }
}

fn push_type_name(value: &Value, names: &mut Vec<TypeName>) -> crate::BuiltinResult<()> {
    match value {
        Value::StringArray(strings) => {
            for item in strings.data() {
                push_normalized_name(
                    item.as_str()
                        .ok_or_else(|| invalid_argument("type names must be strings"))?,
                    names,
                )?;
            }
            Ok(())
        }
        _ => {
            let Some(text) = text_scalar(value) else {
                return Err(invalid_argument("type selector entries must be strings"));
            };
            push_normalized_name(&text, names)
        }
    }
}

fn push_normalized_name(raw: &str, names: &mut Vec<TypeName>) -> crate::BuiltinResult<()> {
    let name = raw.trim().to_ascii_lowercase();
    if name.is_empty() {
        return Err(invalid_argument("type selector entries must not be empty"));
    }
    names.push(TypeName::parse(&name));
    Ok(())
}

fn scalar_handle(value: &Value) -> Option<f64> {
    match value {
        Value::Num(v) => Some(*v),
        Value::Tensor(tensor)
            if tensor.numeric_dtype() == NumericDType::F64
                && tensor_utils::is_scalar_tensor(tensor) =>
        {
            Some(tensor_utils::tensor_value_f64(tensor, 0))
        }
        _ => None,
    }
}

fn text_scalar(value: &Value) -> Option<String> {
    crate::builtins::common::validation::value_text_scalar_string(value)
}

fn empty_handle_array() -> Value {
    Value::Tensor(
        Tensor::new_with_dtype(Vec::new(), vec![0, 0], NumericDType::F64)
            .expect("empty handle tensor shape is valid"),
    )
}

fn invalid_argument(detail: impl AsRef<str>) -> RuntimeError {
    let mut builder = build_runtime_error(format!(
        "{}: {}",
        ANCESTOR_ERROR_INVALID_ARGUMENT.message,
        detail.as_ref()
    ))
    .with_builtin(BUILTIN_NAME);
    if let Some(identifier) = ANCESTOR_ERROR_INVALID_ARGUMENT.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[cfg(test)]
#[path = "ancestor_tests.rs"]
mod tests;
