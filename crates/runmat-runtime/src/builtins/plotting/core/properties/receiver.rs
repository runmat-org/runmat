//! Exact property admission at the existing get/set boundary.

use super::super::state::{GraphicsPropertySelection, PropertyMutationTarget};
use super::set_target::PropertyPresentation;
use super::*;
use crate::object::handle_validity::graphics_handle_lease;
use runmat_value::GraphicsReceiverKind;

#[cfg(any(test, feature = "app-ui"))]
fn is_menu_attachment_target(value: &Value, selection: &GraphicsPropertySelection) -> bool {
    matches!(
        selection.receiver().kind(),
        GraphicsReceiverKind::Figure { .. }
            | GraphicsReceiverKind::Axes { .. }
            | GraphicsReceiverKind::AppControl { .. }
            | GraphicsReceiverKind::UiTable { .. }
    ) || is_exact_line(value, selection)
}

#[cfg(any(test, feature = "app-ui"))]
fn is_exact_line(value: &Value, selection: &GraphicsPropertySelection) -> bool {
    matches!(
        selection.receiver().kind(),
        GraphicsReceiverKind::PlotChild { .. }
    ) && matches!(value, Value::HandleObject(handle) if handle.class_name.is(runmat_types::standard::GRAPHICS_LINE))
}

#[cfg(any(test, feature = "app-ui"))]
fn is_context_pickability(name: &str) -> bool {
    name.eq_ignore_ascii_case("HitTest") || name.eq_ignore_ascii_case("PickableParts")
}

#[cfg(any(test, feature = "app-ui"))]
fn is_context_menu_name(name: &str) -> bool {
    name.eq_ignore_ascii_case("ContextMenu") || name.eq_ignore_ascii_case("UIContextMenu")
}

#[cfg(any(test, feature = "app-ui"))]
fn matches_context_property(value: &Value, predicate: fn(&str) -> bool) -> bool {
    match value {
        Value::String(name) => name.as_str().is_some_and(predicate),
        Value::CharArray(name) if matches!(name.data().len(), 7 | 11 | 13) => name
            .try_row_string()
            .ok()
            .flatten()
            .as_deref()
            .is_some_and(predicate),
        _ => false,
    }
}

#[cfg(any(test, feature = "app-ui"))]
fn is_axes_context_name(name: &str) -> bool {
    is_context_menu_name(name) || is_context_pickability(name)
}

/// Ordinary axes() and gca() return published numeric aliases. For this
/// property family, resolve the issuer's live lease rather than decoding an
/// alias as a Figure/Axes coordinate or consulting the current Figure.
#[cfg(any(test, feature = "app-ui"))]
fn select_context_axes_alias(
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<Option<GraphicsPropertySelection>> {
    let Some(alias) = super::super::op_common::handles::numeric_handle_scalar(value) else {
        return Ok(None);
    };
    if !alias.is_finite() || alias <= 0.0 || alias >= u64::MAX as f64 || alias.fract() != 0.0 {
        return Ok(None);
    }
    super::super::state::axes_receiver_for_alias(alias as u64)
        .map(GraphicsPropertySelection::capture)
        .transpose()
        .map_err(|error| map_figure_error(builtin, error))
}

pub(super) fn property_unavailable(builtin: &'static str) -> crate::RuntimeError {
    crate::build_runtime_error(
        "graphics object property access requires an exact presentation adapter",
    )
    .with_builtin(builtin)
    .with_identifier("RunMat:graphics:ReceiverPropertyUnavailable")
    .build()
}

pub(crate) fn select(
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<Option<GraphicsPropertySelection>> {
    let receiver = match value {
        Value::HandleObject(handle) => {
            let Some(receiver) = graphics_handle_lease(handle) else {
                return Ok(None);
            };
            if !crate::is_handle_valid(handle) {
                return Err(retired(builtin));
            }
            receiver
        }
        _ => {
            let Ok(alias) = handle_scalar(value, builtin) else {
                return Ok(None);
            };
            if !super::super::state::is_decoration_alias(alias) {
                return Ok(None);
            }
            super::super::state::live_decoration_receiver(alias).ok_or_else(|| retired(builtin))?
        }
    };
    GraphicsPropertySelection::capture(receiver)
        .map(Some)
        .map_err(|error| map_figure_error(builtin, error))
}

fn retired(builtin: &'static str) -> crate::RuntimeError {
    crate::build_runtime_error("graphics object is retired")
        .with_builtin(builtin)
        .with_identifier("RunMat:graphics:ReceiverRetired")
        .build()
}

pub(crate) async fn get_receiver_properties(
    value: &Value,
    property: Option<&str>,
    builtin: &'static str,
) -> BuiltinResult<Option<Value>> {
    let selection = select(value, builtin)?;
    #[cfg(any(test, feature = "app-ui"))]
    let selection = if selection.is_none() && property.is_some_and(is_axes_context_name) {
        select_context_axes_alias(value, builtin)?
    } else {
        selection
    };
    let Some(selection) = selection else {
        return Ok(None);
    };
    #[cfg(any(test, feature = "app-ui"))]
    if let Some(property) = property.filter(|name| is_axes_context_pickability(&selection, name)) {
        let runtime = crate::context::legacy::active();
        return super::super::state::app_menu::read_axes_context_property(
            runtime.as_ref(),
            &selection,
            property,
        )
        .map(Some);
    }
    #[cfg(any(test, feature = "app-ui"))]
    if let Some(property) =
        property.filter(|name| is_exact_line(value, &selection) && is_context_pickability(name))
    {
        let runtime = crate::context::legacy::active();
        return super::super::state::app_menu::read_line_context_property(
            runtime.as_ref(),
            &selection,
            property,
        )
        .map(Some);
    }
    #[cfg(any(test, feature = "app-ui"))]
    if property.is_some_and(is_context_menu_name) && is_menu_attachment_target(value, &selection) {
        let runtime = crate::context::legacy::active();
        return super::super::state::app_menu::read_attachment_property(
            runtime.as_ref(),
            &selection,
        )
        .map(Some);
    }
    if let (GraphicsReceiverKind::Axes { .. }, Some(name)) = (selection.receiver().kind(), property)
    {
        let name = name.to_ascii_lowercase();
        let runtime = crate::context::legacy::active();
        if super::super::state::axes_language::is_language_property(&name) {
            return super::super::state::axes_language::read(
                runtime.as_ref(),
                &selection,
                &name,
                builtin,
            )
            .map(Some);
        }
        if let Some(inner) = measured_position_property(&selection, &name, builtin)? {
            return super::super::state::app_axes::read_measured_position(
                runtime.as_ref(),
                &selection,
                inner,
                builtin,
            )
            .await
            .map(Some);
        }
    }
    let result = match selection.receiver().kind() {
        GraphicsReceiverKind::Figure { .. } => {
            figure_read::get_selected(&selection, property, builtin)?
        }
        GraphicsReceiverKind::Axes { .. } => {
            axes_read::get_selected(&selection, property, builtin)?
        }
        GraphicsReceiverKind::UiTable { .. } => match property {
            Some(name) if name.eq_ignore_ascii_case("Data") => {
                let runtime = crate::context::legacy::active();
                super::super::state::app_table::read_data(&selection, runtime.as_ref(), builtin)?
            }
            Some(name) if name.eq_ignore_ascii_case("StyleConfigurations") => {
                let runtime = crate::context::legacy::active();
                let runtime = runtime
                    .as_ref()
                    .ok_or_else(|| property_unavailable(builtin))?;
                super::super::state::app_table::styles::configurations(runtime, value)?
                    .value()
                    .clone()
            }
            Some(name)
                if ["Layout", "Parent", "Position"]
                    .iter()
                    .any(|property| name.eq_ignore_ascii_case(property)) =>
            {
                let runtime = crate::context::legacy::active();
                super::super::state::app_table::read_grid_property(
                    runtime.as_ref(),
                    &selection,
                    name,
                    builtin,
                )?
            }
            _ => return Err(property_unavailable(builtin)),
        },
        GraphicsReceiverKind::AppControl { .. } => {
            let runtime = crate::context::legacy::active();
            super::super::state::app_control::read(runtime.as_ref(), &selection, property, builtin)?
        }
        GraphicsReceiverKind::Menu => {
            let runtime = crate::context::legacy::active();
            #[cfg(any(test, feature = "app-ui"))]
            if property.is_some_and(|name| name.eq_ignore_ascii_case("Visible")) {
                if let Some(value) = super::super::state::app_menu::read_context_visible(
                    runtime.as_ref(),
                    &selection,
                    builtin,
                )
                .await?
                {
                    return Ok(Some(value));
                }
            }
            super::super::state::app_menu::read(runtime.as_ref(), &selection, property, builtin)?
        }
        GraphicsReceiverKind::GridLayoutOptions { .. } => {
            let runtime = crate::context::legacy::active();
            super::super::state::app_control::read_layout_member(
                runtime.as_ref(),
                &selection,
                property,
                builtin,
            )?
        }
        GraphicsReceiverKind::PlotChild { .. } => {
            async_readback::get_selected_child_properties(&selection, property, builtin).await?
        }
    };
    Ok(Some(result))
}

async fn set_selected_properties_with_runtime(
    runtime: Option<&crate::context::RuntimeContext>,
    selection: GraphicsPropertySelection,
    args: crate::call::FunctionArgumentView<'_>,
    builtin: &'static str,
) -> BuiltinResult<PropertySetOutcome> {
    let kind = selection.receiver().kind();
    let authority = PropertyMutationTarget::selected(selection.clone()).with_runtime(runtime);
    match kind {
        GraphicsReceiverKind::Figure { .. } => set_properties_for_target(
            &authority,
            PropertySetHandle::Figure(selection.figure_handle()),
            args,
            builtin,
            runtime,
        ),
        GraphicsReceiverKind::Axes { index, .. } => {
            let mut ordinary = Vec::with_capacity(args.len());
            for pair in args.chunks_exact(2) {
                let key = ValidatedStyleValue::new(&pair[0], builtin)?
                    .text()
                    .map(|key| key.to_ascii_lowercase());
                match key {
                    Some(key) if super::super::state::axes_language::is_language_property(&key) => {
                        super::super::state::axes_language::set(
                            runtime, &selection, &key, &pair[1], builtin,
                        )?;
                    }
                    Some(key)
                        if key == "innerposition"
                            && !super::super::state::app_axes::owns_grid_layout(
                                &selection, builtin,
                            )? =>
                    {
                        // InnerPosition names the plot box: store it as Position
                        // under PositionConstraint 'innerposition'.
                        ordinary.extend([
                            Value::from("PositionConstraint"),
                            Value::from("innerposition"),
                            Value::from("Position"),
                            pair[1].clone(),
                        ]);
                    }
                    _ => ordinary.extend([pair[0].clone(), pair[1].clone()]),
                }
            }
            if ordinary.is_empty() && !args.is_empty() {
                return Ok(PropertySetOutcome::Complete);
            }
            let args = crate::call::FunctionArgumentView::from_slice(&ordinary);
            if super::super::state::app_axes::owns_grid_layout(&selection, builtin)? {
                for pair in args.chunks_exact(2) {
                    let key = ValidatedStyleValue::new(&pair[0], builtin)?
                        .text()
                        .ok_or_else(|| property_unavailable(builtin))?;
                    match canonical_property_name(&key).as_ref() {
                        "layout" if args.len() == 2 => {
                            super::super::state::app_axes::reaccept_layout(
                                runtime, &selection, &pair[1], builtin,
                            )?;
                            return Ok(PropertySetOutcome::Complete);
                        }
                        "parent" if args.len() == 2 => {
                            super::super::state::app_axes::reparent_grid_axes(
                                runtime, &selection, index, &pair[1], builtin,
                            )
                            .await?;
                            return Ok(PropertySetOutcome::Complete);
                        }
                        "position" | "outerposition" | "innerposition" | "parent" | "layout" => {
                            return Err(plotting_error(
                                builtin,
                                "selected grid owns the axes layout",
                            ))
                        }
                        _ => {}
                    }
                }
            }
            set_properties_for_target(
                &authority,
                PropertySetHandle::Axes(selection.figure_handle(), index),
                args,
                builtin,
                runtime,
            )
        }
        #[cfg(any(test, feature = "app-ui"))]
        GraphicsReceiverKind::Menu => {
            super::super::state::app_menu::set(runtime, &selection, args, builtin).await?;
            Ok(PropertySetOutcome::Complete)
        }
        GraphicsReceiverKind::UiTable { .. } => {
            use crate::builtins::common::arg_tokens::scalar_keyword_eq;
            if args.is_empty() || !args.len().is_multiple_of(2) {
                return Err(property_unavailable(builtin));
            }
            // Check every name before the first change.
            for pair in (0..args.len()).step_by(2) {
                if !scalar_keyword_eq(&args[pair], "Layout", builtin)?
                    && !scalar_keyword_eq(&args[pair], "Data", builtin)?
                {
                    return Err(property_unavailable(builtin));
                }
            }
            for pair in (0..args.len()).step_by(2) {
                if scalar_keyword_eq(&args[pair], "Data", builtin)? {
                    super::super::state::app_table::styles::set_data(
                        runtime,
                        &selection,
                        &args[pair + 1],
                        builtin,
                    )
                    .await?;
                } else {
                    super::super::state::app_table::reaccept_layout(
                        runtime,
                        &selection,
                        &args[pair + 1],
                        builtin,
                    )?;
                }
            }
            Ok(PropertySetOutcome::Complete)
        }
        #[cfg(not(any(test, feature = "app-ui")))]
        GraphicsReceiverKind::Menu => Err(property_unavailable(builtin)),
        GraphicsReceiverKind::AppControl { .. } => {
            super::super::state::app_control::set(runtime, &selection, args, builtin).await?;
            Ok(PropertySetOutcome::Complete)
        }
        GraphicsReceiverKind::GridLayoutOptions { .. } => {
            super::super::state::app_control::set_layout_members(
                runtime, &selection, args, builtin,
            )
            .await?;
            Ok(PropertySetOutcome::Complete)
        }
        GraphicsReceiverKind::PlotChild { id } => {
            async_readback::set_selected_child_properties(
                runtime, &authority, &selection, id, args, builtin,
            )
            .await?;
            Ok(PropertySetOutcome::Complete)
        }
    }
}

pub(crate) async fn set_receiver_properties_with_runtime(
    runtime: Option<&crate::context::RuntimeContext>,
    value: &Value,
    args: crate::call::FunctionArgumentView<'_>,
    builtin: &'static str,
) -> BuiltinResult<Option<()>> {
    let selection = select(value, builtin)?;
    #[cfg(any(test, feature = "app-ui"))]
    let selection = if selection.is_none()
        && args.len() == 2
        && matches_context_property(&args[0], is_axes_context_name)
    {
        select_context_axes_alias(value, builtin)?
    } else {
        selection
    };
    let Some(selection) = selection else {
        return Ok(None);
    };
    #[cfg(any(test, feature = "app-ui"))]
    if args.len() == 2
        && matches!(
            selection.receiver().kind(),
            GraphicsReceiverKind::Axes { .. }
        )
    {
        if let Ok(Some(property)) = crate::builtins::plotting::style::value_as_string(&args[0]) {
            if is_axes_context_pickability(&selection, &property) {
                super::super::state::app_menu::set_axes_context_property(
                    runtime, &selection, &property, &args[1],
                )
                .await?;
                return Ok(Some(()));
            }
        }
    }
    #[cfg(any(test, feature = "app-ui"))]
    if args.len() == 2 && is_exact_line(value, &selection) {
        if let Ok(Some(property)) = crate::builtins::plotting::style::value_as_string(&args[0]) {
            if is_context_pickability(&property) {
                super::super::state::app_menu::set_line_context_property(
                    runtime, &selection, &property, &args[1],
                )
                .await?;
                return Ok(Some(()));
            }
        }
    }
    #[cfg(any(test, feature = "app-ui"))]
    if args.len() == 2
        && matches_context_property(&args[0], is_context_menu_name)
        && is_menu_attachment_target(value, &selection)
    {
        super::super::state::app_menu::set_attachment_property(runtime, &selection, &args[1])
            .await?;
        return Ok(Some(()));
    }
    if matches!(
        selection.receiver().kind(),
        GraphicsReceiverKind::Figure { .. }
    ) {
        let runtime = runtime.ok_or_else(|| property_unavailable(builtin))?;
        // A session with no presentation host (a headless native session)
        // presents the edit the way a numeric Figure handle does.
        let service = runtime.service_ports().graphics_presentation();
        set_selected_figure_properties(
            runtime,
            service.map(|service| service.as_ref()),
            selection,
            args,
            builtin,
            |proposal| match service {
                Some(service) => service.admit_scene_update(proposal),
                None => Ok(()),
            },
        )
        .await?;
        return Ok(Some(()));
    }
    // An Axes change reaches a selected presenter (a bound uifigure in the
    // browser) as a staged scene, as Figure and control changes do.
    let staged_figure = matches!(
        selection.receiver().kind(),
        GraphicsReceiverKind::Axes { .. }
    )
    .then(|| selection.figure_receiver().clone());
    match set_selected_properties_with_runtime(runtime, selection, args, builtin).await? {
        PropertySetOutcome::Complete => {
            #[cfg(all(target_arch = "wasm32", feature = "plot-web"))]
            if let (Some(runtime), Some(figure)) = (runtime, staged_figure) {
                if let Some(service) = runtime.service_ports().graphics_presentation() {
                    service.stage_scene(figure)?;
                }
            }
            #[cfg(not(all(target_arch = "wasm32", feature = "plot-web")))]
            let _ = staged_figure;
            Ok(Some(()))
        }
        PropertySetOutcome::Presentation(_) => Err(property_unavailable(builtin)),
    }
}

pub(super) async fn set_selected_figure_properties(
    runtime: &crate::context::RuntimeContext,
    service: Option<&dyn crate::context::RuntimeGraphicsPresentationService>,
    selection: GraphicsPropertySelection,
    args: crate::call::FunctionArgumentView<'_>,
    builtin: &'static str,
    admit_before_write: impl FnOnce(&crate::context::RuntimeGraphicsSceneProposal) -> BuiltinResult<()>,
) -> BuiltinResult<()> {
    let authority = PropertyMutationTarget::selected(selection.clone()).with_runtime(Some(runtime));
    let plan =
        figure_plan::PreparedFigureProperties::new(selection.figure_handle(), args, builtin)?;
    let proposal = plan.proposal(&selection, builtin)?;
    admit_before_write(&proposal)?;
    let handle = selection.figure_handle();
    let previous = plan
        .edits_theme()
        .then(|| super::super::state::figure_palette(handle))
        .flatten();
    let outcome = plan.apply(&authority, handle, builtin)?;
    complete_selected_property(runtime, service, outcome, builtin).await?;
    if let Some(previous) = previous {
        super::super::state::run_theme_changed(runtime, handle, previous, builtin).await?;
    }
    Ok(())
}

pub(super) async fn set_selected_visibility_group(
    runtime: &crate::context::RuntimeContext,
    service: &dyn crate::context::RuntimeGraphicsPresentationService,
    selections: &[GraphicsPropertySelection],
    visible: bool,
    builtin: &'static str,
    admit_before_write: impl FnOnce(&crate::context::RuntimeGraphicsSceneProposal) -> BuiltinResult<()>,
) -> BuiltinResult<()> {
    let first = selections
        .first()
        .ok_or_else(|| property_unavailable(builtin))?;
    let handle = first.figure_handle();
    let authority = PropertyMutationTarget::selected(first.clone()).with_runtime(Some(runtime));
    // Visibility does not increase the existing retained payload or change
    // the issuing Figure. The transaction revalidates all recipients later.
    let scene = crate::context::RuntimeGraphicsScene {
        receiver: first.figure_receiver().clone(),
        snapshot: first
            .scene_snapshot_entry()
            .map_err(|source| map_figure_error(builtin, source))?,
    };
    admit_before_write(&scene.proposal()?)?;
    drop(scene); // Do not retain a predecessor beyond its admission.
    authority
        .set_group_visibility(selections, visible)
        .map_err(|source| map_figure_error(builtin, source))?;
    let outcome = PropertySetOutcome::presentation(&authority, handle, builtin)?;
    complete_selected_property(runtime, Some(service), outcome, builtin).await
}

async fn complete_selected_property(
    runtime: &crate::context::RuntimeContext,
    service: Option<&dyn crate::context::RuntimeGraphicsPresentationService>,
    outcome: PropertySetOutcome,
    builtin: &'static str,
) -> BuiltinResult<()> {
    match outcome {
        PropertySetOutcome::Complete => Ok(()),
        PropertySetOutcome::Presentation(PropertyPresentation::Selected { selection, figure }) => {
            let Some(service) = service else {
                return present_figure_update(
                    builtin,
                    selection.figure_handle(),
                    figure.as_ref().clone(),
                )
                .map(|_| ());
            };
            let scene = crate::context::RuntimeGraphicsScene::from_property(&selection, &figure)?;
            crate::context::complete_selected_graphics(runtime, service, scene).await
        }
        PropertySetOutcome::Presentation(PropertyPresentation::CompatibilityAlias(_, _)) => {
            Err(property_unavailable(builtin))
        }
    }
}

#[cfg(any(test, feature = "app-ui"))]
fn is_axes_context_pickability(selection: &GraphicsPropertySelection, property: &str) -> bool {
    matches!(
        selection.receiver().kind(),
        GraphicsReceiverKind::Axes { .. }
    ) && is_context_pickability(property)
}

/// `Some(true)` reads the measured InnerPosition and `Some(false)` the
/// measured OuterPosition of a UIAxes outside a grid; `None` uses stored state.
fn measured_position_property(
    selection: &GraphicsPropertySelection,
    name: &str,
    builtin: &'static str,
) -> BuiltinResult<Option<bool>> {
    if !matches!(name, "innerposition" | "outerposition")
        || super::super::state::app_axes::owns_grid_layout(selection, builtin)?
    {
        return Ok(None);
    }
    let GraphicsReceiverKind::Axes { index, .. } = selection.receiver().kind() else {
        return Ok(None);
    };
    let Some(meta) =
        super::super::state::axes_language::axes_metadata_for_selection(selection, index)
    else {
        return Ok(None);
    };
    if meta.presentation != runmat_plot::plots::figure::AxesPresentation::Ui {
        return Ok(None);
    }
    Ok(match (name, meta.ruler.inner_constraint) {
        ("innerposition", false) => Some(true),
        ("outerposition", true) => Some(false),
        _ => None,
    })
}
