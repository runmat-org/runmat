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
        Value::ObjectArray(array) => {
            let mut objects = Vec::new();
            let mut aliases = Vec::new();
            for element in array.data() {
                let result = ancestor_object(runtime, element, &types, toplevel)?;
                match result {
                    Value::Num(id) => aliases.push(id),
                    Value::Tensor(t) if t.len() == 0 => continue,
                    _ => objects.push(crate::execution::RootedValue::in_optional_context(
                        result, runtime,
                    )?),
                }
            }
            if objects.is_empty() {
                if aliases.is_empty() {
                    return Ok(empty_handle_array());
                }
                let len = aliases.len();
                return Ok(Value::Tensor(Tensor::new(aliases, vec![1, len])?));
            }
            if !aliases.is_empty() {
                return Err(invalid_argument(
                    "cannot combine numeric and object ancestors",
                ));
            }
            Ok(
                app_control::collect_graphics_handles(runtime, objects, BUILTIN_NAME, true)?
                    .with_owned(|value| value),
            )
        }
        Value::Tensor(tensor) => ancestor_array(tensor, &types, toplevel, runtime),
        value @ Value::HandleObject(_) => ancestor_object(runtime, value, &types, toplevel),
        value => ancestor_result(
            scalar_handle(value)
                .and_then(|h| ancestor_scalar(h, &types, toplevel))
                .into_iter()
                .collect(),
            false,
            runtime,
        ),
    }
}

fn ancestor_object(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    types: &TypeSelector,
    toplevel: bool,
) -> crate::BuiltinResult<Value> {
    let selection = match select_graphics_property(value, BUILTIN_NAME) {
        Ok(Some(selection)) => selection,
        Err(error) if error.identifier() != Some("RunMat:graphics:ReceiverRetired") => {
            return Err(error);
        }
        _ => return Ok(empty_handle_array()),
    };
    match selection.receiver().kind() {
        GraphicsReceiverKind::Axes { figure, .. } | GraphicsReceiverKind::Figure { figure } => {
            let is_axes = matches!(
                selection.receiver().kind(),
                GraphicsReceiverKind::Axes { .. }
            );
            let matches_self = types.matches(if is_axes {
                AncestorKind::Axes
            } else {
                AncestorKind::Figure
            });
            let matches_figure = types.matches(AncestorKind::Figure);
            if types.matches(AncestorKind::Root) && (toplevel || !(matches_self || matches_figure))
            {
                return Ok(Value::Num(0.0));
            }
            if matches_self && !(toplevel && is_axes && matches_figure) {
                return Ok(value.clone());
            }
            if matches_figure {
                let receiver = super::state::figure_graphics_receiver(FigureHandle::from(figure))
                    .map_err(|_| invalid_argument("figure identity is unavailable"))?
                    .ok_or_else(|| invalid_argument("figure is no longer available"))?;
                return super::state::retain_figure_object(receiver, runtime, BUILTIN_NAME);
            }
            return Ok(empty_handle_array());
        }
        GraphicsReceiverKind::PlotChild { .. } => {
            let snapshot = selection
                .child_snapshot()
                .map_err(|err| super::properties::map_figure_error(BUILTIN_NAME, err))?;
            let (figure, index) = snapshot.child.figure_axes();
            let matches_self = types.matches(AncestorKind::Chart(snapshot.child.class_identity()));
            let axes = types.matches(AncestorKind::Axes)
                && !matches!(
                    snapshot.child.as_ref(),
                    super::state::PlotChildHandleState::Canvas { .. }
                );
            let parent = types.matches(AncestorKind::Figure);
            if types.matches(AncestorKind::Root) && (toplevel || !(matches_self || axes || parent))
            {
                return Ok(Value::Num(0.0));
            }
            if matches_self && !(toplevel && (axes || parent)) {
                return Ok(value.clone());
            }
            if axes && !(toplevel && parent) {
                let target =
                    super::state::PropertyMutationTarget::selected(selection).with_runtime(runtime);
                return super::state::publish_axes_handle_for_property(&target, figure, index)
                    .map(Value::Num)
                    .map_err(|err| super::properties::map_figure_error(BUILTIN_NAME, err));
            }
            if parent {
                return super::state::retain_figure_object(
                    selection.figure_receiver().clone(),
                    runtime,
                    BUILTIN_NAME,
                );
            }
            return Ok(empty_handle_array());
        }
        GraphicsReceiverKind::AppControl { .. } => {}
        _ => return Ok(empty_handle_array()),
    }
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
    runtime: Option<&RuntimeContext>,
) -> crate::BuiltinResult<Value> {
    if tensor.numeric_dtype() != NumericDType::F64 {
        return Ok(empty_handle_array());
    }
    let values = tensor_utils::tensor_values_f64_cow(tensor);
    let matches = values
        .iter()
        .filter_map(|&h| ancestor_scalar(h, types, toplevel))
        .collect();
    ancestor_result(matches, values.len() != 1, runtime)
}

fn ancestor_result(
    matches: Vec<AncestorCandidate>,
    array: bool,
    runtime: Option<&RuntimeContext>,
) -> crate::BuiltinResult<Value> {
    if matches.is_empty() {
        return Ok(empty_handle_array());
    }
    if matches.iter().all(|m| m.kind == AncestorKind::Figure) {
        let receivers = matches
            .iter()
            .map(|m| {
                super::state::figure_graphics_receiver(FigureHandle::from(m.handle as u32))
                    .map_err(|_| invalid_argument("figure identity is unavailable"))?
                    .ok_or_else(|| invalid_argument("figure is no longer available"))
            })
            .collect::<crate::BuiltinResult<Vec<_>>>()?;
        return super::state::figure_objects(receivers, false, runtime, BUILTIN_NAME);
    }
    if !array {
        return Ok(Value::Num(matches[0].handle));
    }
    let data: Vec<_> = matches.into_iter().map(|m| m.handle).collect();
    let len = data.len();
    Ok(Value::Tensor(
        Tensor::new(data, vec![1, len]).expect("ancestor handle row"),
    ))
}

fn ancestor_scalar(
    handle_value: f64,
    types: &TypeSelector,
    toplevel: bool,
) -> Option<AncestorCandidate> {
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
            .copied()
    } else {
        chain
            .iter()
            .find(|candidate| types.matches(candidate.kind))
            .copied()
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
            if matches!(
                state.as_ref(),
                super::state::PlotChildHandleState::Canvas { .. }
            ) {
                return vec![
                    AncestorCandidate::new(AncestorKind::Chart(state.class_identity()), raw_handle),
                    AncestorCandidate::new(AncestorKind::Figure, figure.as_u32() as f64),
                    AncestorCandidate::new(AncestorKind::Root, 0.),
                ];
            }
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
mod tests {
    use super::*;
    use crate::builtins::plotting::get::get_builtin;
    use crate::builtins::plotting::legend::legend_builtin;
    use crate::builtins::plotting::plot::plot_builtin;
    use crate::builtins::plotting::set::set_builtin;
    use crate::builtins::plotting::state::{
        current_axes_state, reset_hold_state_for_run, PlotTestLockGuard,
    };
    use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
    use crate::builtins::plotting::{clear_figure, reset_plot_state};
    use futures::executor::block_on;
    use runmat_builtins::BuiltinIntegerAuditKind;
    use runmat_builtins::{ANCESTOR_DESCRIPTOR, ANCESTOR_INTEGER_AUDIT};
    use runmat_value::{CellArray, IntValue, IntegerStorage, Tensor, Value};

    fn setup() -> PlotTestLockGuard {
        let guard = lock_plot_registry();
        ensure_plot_test_env();
        reset_plot_state();
        reset_hold_state_for_run();
        let _ = clear_figure(None);
        guard
    }

    fn vec_tensor(data: Vec<f64>) -> Value {
        Value::Tensor(Tensor::new(data, vec![1, 2]).expect("test tensor"))
    }

    #[test]
    fn descriptor_lists_supported_forms() {
        let labels = ANCESTOR_DESCRIPTOR
            .signatures
            .iter()
            .map(|sig| sig.label)
            .collect::<Vec<_>>();
        assert!(labels.contains(&"p = ancestor(h, type)"));
        assert!(labels.contains(&"p = ancestor(h, type, 'toplevel')"));
        assert_eq!(
            ANCESTOR_INTEGER_AUDIT.kind,
            BuiltinIntegerAuditKind::NotApplicable
        );
    }

    #[test]
    fn line_ancestor_includes_self_axes_figure_and_root() {
        let _guard = setup();
        let line_handle = block_on(plot_builtin(vec![Value::Tensor(
            Tensor::new(vec![1.0, 2.0, 3.0], vec![1, 3]).unwrap(),
        )]))
        .unwrap();

        let axes = current_axes_state();
        let axes_handle = encode_axes_handle(axes.handle, axes.active_index);
        let figure_handle = super::super::gcf::gcf_builtin().unwrap();

        assert_eq!(
            ancestor_builtin(
                None,
                crate::builtins::common::test_support::builtin_arguments(vec![
                    Value::Num(line_handle),
                    Value::String("line".into())
                ])
            )
            .unwrap(),
            Value::Num(line_handle)
        );
        assert_eq!(
            ancestor_builtin(
                None,
                crate::builtins::common::test_support::builtin_arguments(vec![
                    Value::Num(line_handle),
                    Value::String("axes".into())
                ])
            )
            .unwrap(),
            Value::Num(axes_handle)
        );
        assert_eq!(
            ancestor_builtin(
                None,
                crate::builtins::common::test_support::builtin_arguments(vec![
                    Value::Num(line_handle),
                    Value::String("figure".into())
                ])
            )
            .unwrap(),
            figure_handle
        );
        assert_eq!(
            ancestor_builtin(
                None,
                crate::builtins::common::test_support::builtin_arguments(vec![
                    Value::Num(line_handle),
                    Value::String("root".into())
                ])
            )
            .unwrap(),
            Value::Num(0.0)
        );
    }

    #[test]
    fn type_lists_return_nearest_or_top_level_match() {
        let _guard = setup();
        let line_handle = block_on(plot_builtin(vec![Value::Tensor(
            Tensor::new(vec![1.0, 2.0, 3.0], vec![1, 3]).unwrap(),
        )]))
        .unwrap();
        let axes = current_axes_state();
        let axes_handle = encode_axes_handle(axes.handle, axes.active_index);
        let figure_handle = super::super::gcf::gcf_builtin().unwrap();
        let types = CellArray::new(
            vec![Value::String("axes".into()), Value::String("figure".into())],
            1,
            2,
        )
        .unwrap();

        assert_eq!(
            ancestor_builtin(
                None,
                crate::builtins::common::test_support::builtin_arguments(vec![
                    Value::Num(line_handle),
                    Value::Cell(types.clone())
                ])
            )
            .unwrap(),
            Value::Num(axes_handle)
        );
        assert_eq!(
            ancestor_builtin(
                None,
                crate::builtins::common::test_support::builtin_arguments(vec![
                    Value::Num(line_handle),
                    Value::Cell(types),
                    Value::String("toplevel".into())
                ])
            )
            .unwrap(),
            figure_handle
        );
    }

    #[test]
    fn pseudo_objects_use_encoded_parent_chain() {
        let _guard = setup();
        let _line = block_on(plot_builtin(vec![Value::Tensor(
            Tensor::new(vec![1.0, 2.0, 3.0], vec![1, 3]).unwrap(),
        )]))
        .unwrap();
        let axes = current_axes_state();
        let axes_handle = encode_axes_handle(axes.handle, axes.active_index);
        let x_axis =
            get_builtin(vec![Value::Num(axes_handle), Value::String("XAxis".into())]).unwrap();
        let Value::Num(x_axis_handle) = x_axis else {
            panic!("XAxis should be numeric ruler handle");
        };

        assert_eq!(
            ancestor_builtin(
                None,
                crate::builtins::common::test_support::builtin_arguments(vec![
                    Value::Num(x_axis_handle),
                    Value::String("numericruler".into())
                ])
            )
            .unwrap(),
            Value::Num(x_axis_handle)
        );
        assert_eq!(
            ancestor_builtin(
                None,
                crate::builtins::common::test_support::builtin_arguments(vec![
                    Value::Num(x_axis_handle),
                    Value::String("axes".into())
                ])
            )
            .unwrap(),
            Value::Num(axes_handle)
        );
    }

    #[test]
    fn absent_optional_pseudo_objects_return_empty() {
        let _guard = setup();
        let axes = current_axes_state();
        let axes_handle = encode_axes_handle(axes.handle, axes.active_index);
        let legend = get_builtin(vec![
            Value::Num(axes_handle),
            Value::String("Legend".into()),
        ])
        .unwrap();
        assert!(matches!(legend, Value::Tensor(array) if array.shape() == [1, 0]));

        // Only a real legend issues an alias. Retiring it must also retire
        // the captured alias rather than reconstructing it from coordinates.
        let _line = block_on(plot_builtin(vec![Value::Tensor(
            Tensor::new(vec![1.0, 2.0, 3.0], vec![1, 3]).unwrap(),
        )]))
        .unwrap();
        let axes = current_axes_state();
        let axes_handle = encode_axes_handle(axes.handle, axes.active_index);
        let legend_handle = legend_builtin(
            crate::builtins::common::test_support::builtin_arguments(vec![Value::from("signal")]),
        )
        .unwrap();
        assert_eq!(
            get_builtin(vec![Value::Num(axes_handle), Value::from("Legend")]).unwrap(),
            Value::Num(legend_handle),
        );
        legend_builtin(crate::builtins::common::test_support::builtin_arguments(
            vec![Value::from("off")],
        ))
        .unwrap();

        let result = ancestor_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::Num(legend_handle),
                Value::String("legend".into()),
            ]),
        )
        .unwrap();
        assert_empty_handle_array(result);
    }

    #[test]
    fn created_legend_matches_itself_and_axes() {
        let _guard = setup();
        let line_handle = block_on(plot_builtin(vec![Value::Tensor(
            Tensor::new(vec![1.0, 2.0, 3.0], vec![1, 3]).unwrap(),
        )]))
        .unwrap();
        set_builtin(vec![
            Value::Num(line_handle),
            Value::String("DisplayName".into()),
            Value::String("signal".into()),
        ])
        .unwrap();
        let legend_handle = legend_builtin(
            crate::builtins::common::test_support::builtin_arguments(vec![]),
        )
        .unwrap();
        let axes = current_axes_state();
        let axes_handle = encode_axes_handle(axes.handle, axes.active_index);

        assert_eq!(
            ancestor_builtin(
                None,
                crate::builtins::common::test_support::builtin_arguments(vec![
                    Value::Num(legend_handle),
                    Value::String("legend".into())
                ])
            )
            .unwrap(),
            Value::Num(legend_handle)
        );
        assert_eq!(
            ancestor_builtin(
                None,
                crate::builtins::common::test_support::builtin_arguments(vec![
                    Value::Num(legend_handle),
                    Value::String("axes".into())
                ])
            )
            .unwrap(),
            Value::Num(axes_handle)
        );
    }

    #[test]
    fn invalid_scalar_handle_returns_empty() {
        let _guard = setup();
        let result = ancestor_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::Num(f64::NAN),
                Value::String("axes".into()),
            ]),
        )
        .unwrap();
        let Value::Tensor(tensor) = result else {
            panic!("expected empty tensor");
        };
        assert_eq!(tensor.shape(), [0, 0]);
        assert!(tensor.materialize_f64().is_empty());
    }

    #[test]
    fn vector_handles_return_matches_without_placeholder_entries() {
        let _guard = setup();
        let line_handle = block_on(plot_builtin(vec![Value::Tensor(
            Tensor::new(vec![1.0, 2.0, 3.0], vec![1, 3]).unwrap(),
        )]))
        .unwrap();
        let axes = current_axes_state();
        let axes_handle = encode_axes_handle(axes.handle, axes.active_index);

        let result = ancestor_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                vec_tensor(vec![line_handle, f64::NAN]),
                Value::String("axes".into()),
            ]),
        )
        .unwrap();
        let Value::Tensor(tensor) = result else {
            panic!("expected tensor result");
        };
        assert_eq!(tensor.shape(), [1, 1]);
        assert_eq!(tensor.materialize_f64()[0], axes_handle);
    }

    #[test]
    fn root_matches_itself() {
        let _guard = setup();
        assert_eq!(
            ancestor_builtin(
                None,
                crate::builtins::common::test_support::builtin_arguments(vec![
                    Value::Num(0.0),
                    Value::String("root".into())
                ])
            )
            .unwrap(),
            Value::Num(0.0)
        );
    }

    #[test]
    fn integer_values_are_non_graphics_inputs_and_return_empty() {
        let _guard = setup();
        let scalars = [
            IntValue::I8(0),
            IntValue::I16(0),
            IntValue::I32(0),
            IntValue::I64(0),
            IntValue::U8(0),
            IntValue::U16(0),
            IntValue::U32(0),
            IntValue::U64(0),
        ];
        let arrays = [
            IntegerStorage::I8(vec![0]),
            IntegerStorage::I16(vec![0]),
            IntegerStorage::I32(vec![0]),
            IntegerStorage::I64(vec![0]),
            IntegerStorage::U8(vec![0]),
            IntegerStorage::U16(vec![0]),
            IntegerStorage::U32(vec![0]),
            IntegerStorage::U64(vec![0]),
        ];
        for scalar in scalars {
            assert_empty_handle_array(
                ancestor_builtin(
                    None,
                    crate::builtins::common::test_support::builtin_arguments(vec![
                        Value::Int(scalar),
                        Value::String("root".into()),
                    ]),
                )
                .unwrap(),
            );
        }
        for storage in arrays {
            let handle = Tensor::new_integer(storage, vec![1, 1]).expect("typed non-handle");
            assert_empty_handle_array(
                ancestor_builtin(
                    None,
                    crate::builtins::common::test_support::builtin_arguments(vec![
                        Value::Tensor(handle),
                        Value::String("root".into()),
                    ]),
                )
                .unwrap(),
            );
        }
    }

    fn assert_empty_handle_array(value: Value) {
        let Value::Tensor(tensor) = value else {
            panic!("expected empty handle array");
        };
        assert_eq!(tensor.numeric_dtype(), NumericDType::F64);
        assert_eq!(tensor.shape(), [0, 0]);
        assert!(tensor.materialize_f64().is_empty());
    }
}
