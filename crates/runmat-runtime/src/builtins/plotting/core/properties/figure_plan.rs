//! Parse Figure edits once; the same typed values price and commit the update.
use super::super::state::PropertyMutationTarget;
use super::*;
use crate::builtins::plotting::figure::theme::ThemeEdit;
use runmat_plot::plots::{figure::FigureKind, Figure};

pub(super) struct PreparedFigureProperties {
    edits: Vec<FigurePropertyEdit>,
}

enum FigurePropertyEdit {
    Name(String),
    NumberTitle(bool),
    HandleVisibility(&'static str),
    Visible(bool),
    Position([f64; 4]),
    Color(glam::Vec4),
    Theme(ThemeEdit),
    Tag(String),
    /// UserData is rooted when applied, in the Runtime that sets it.
    UserData(Value),
    ThemeChangedFcn(super::super::state::ThemeChangedCallback),
    Units(super::super::state::FigureUnits),
    CurrentAxes {
        index: usize,
        receiver: Option<runmat_value::GraphicsReceiverRef>,
    },
    SuperTitle {
        text: Option<String>,
        style: Option<TextStyle>,
    },
}

impl PreparedFigureProperties {
    pub(super) fn new(
        handle: FigureHandle,
        args: crate::call::FunctionArgumentView<'_>,
        builtin: &'static str,
    ) -> BuiltinResult<Self> {
        if args.is_empty() || !args.len().is_multiple_of(2) {
            return Err(plotting_error(
                builtin,
                format!("{builtin}: property/value arguments must come in pairs"),
            ));
        }
        let mut edits = Vec::with_capacity(args.len() / 2);
        for pair in args.chunks_exact(2) {
            edits.push(FigurePropertyEdit::parse(
                &pair[0],
                &pair[1],
                Some(handle),
                builtin,
            )?);
        }
        Ok(Self { edits })
    }

    /// Whether this plan sets Theme or ThemeMode, so the caller captures the
    /// shown palette before the edit and runs ThemeChangedFcn after it.
    pub(super) fn edits_theme(&self) -> bool {
        self.edits
            .iter()
            .any(|edit| matches!(edit, FigurePropertyEdit::Theme(_)))
    }

    pub(super) fn proposal(
        &self,
        selection: &super::super::state::GraphicsPropertySelection,
        builtin: &'static str,
    ) -> BuiltinResult<crate::context::RuntimeGraphicsSceneProposal> {
        let original = PropertyMutationTarget::selected(selection.clone())
            .figure_snapshot(selection.figure_handle())
            .map_err(|source| map_figure_error(builtin, source))?;
        let mut overlay = original.metadata_overlay();
        let proposed = original
            .retained_snapshot_bytes_with_metadata(self.edits.iter().map(|edit| {
                match edit {
                    FigurePropertyEdit::Name(name) => overlay.name = Some(name),
                    FigurePropertyEdit::CurrentAxes { index, .. } => {
                        overlay.active_axes = Some(*index)
                    }
                    FigurePropertyEdit::SuperTitle { text, style } => {
                        if let Some(text) = text {
                            overlay.sg_title = Some(text);
                        }
                        if let Some(style) = style {
                            overlay.sg_title_style = style;
                        }
                    }
                    FigurePropertyEdit::NumberTitle(_)
                    | FigurePropertyEdit::HandleVisibility(_)
                    | FigurePropertyEdit::Visible(_)
                    | FigurePropertyEdit::Position(_)
                    | FigurePropertyEdit::Color(_)
                    | FigurePropertyEdit::Theme(_)
                    | FigurePropertyEdit::UserData(_)
                    | FigurePropertyEdit::ThemeChangedFcn(_)
                    | FigurePropertyEdit::Units(_)
                    | FigurePropertyEdit::Tag(_) => {}
                }
                overlay
            }))
            .ok_or_else(|| {
                crate::build_runtime_error("proposed Figure snapshot retention cannot be bounded")
                    .with_builtin(builtin)
                    .with_identifier("RunMat:graphics:ProposedSceneBudgetUnavailable")
                    .build()
            })?;
        crate::context::RuntimeGraphicsSceneProposal::from_property(selection, &original, proposed)
    }

    pub(super) fn apply(
        self,
        authority: &PropertyMutationTarget,
        handle: FigureHandle,
        builtin: &'static str,
    ) -> BuiltinResult<PropertySetOutcome> {
        // The original selection is validated again by each actual write guard.
        for edit in self.edits {
            edit.apply(authority, handle, builtin)?;
        }
        PropertySetOutcome::presentation(authority, handle, builtin)
    }
}

/// Build a wait only for the properties observed in the Figure commit path.
/// Equality uses the same scalar normalization as the canonical setter.
#[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
pub(crate) fn figure_wait_condition(
    property: &Value,
    expected: Option<&Value>,
) -> BuiltinResult<crate::context::FigureWaitCondition> {
    use crate::context::FigureWaitCondition;
    let key = property_name(property, "waitfor")?;
    let change = match key.as_str() {
        "name" => FigureWaitCondition::Name(None),
        "tag" => FigureWaitCondition::Tag(None),
        "numbertitle" => FigureWaitCondition::NumberTitle(None),
        "visible" => FigureWaitCondition::Visible(None),
        "position" => FigureWaitCondition::Position(None),
        // waitfor.html: an invalid property name keeps execution blocked
        // until the Figure closes or the wait is cancelled.
        _ => return Ok(FigureWaitCondition::Close),
    };
    let Some(expected) = expected else {
        return Ok(change);
    };
    Ok(
        match FigurePropertyEdit::parse_name(&key, expected, None, "waitfor")? {
            FigurePropertyEdit::Name(name) => FigureWaitCondition::Name(Some(name)),
            FigurePropertyEdit::Tag(tag) => FigureWaitCondition::Tag(Some(tag)),
            FigurePropertyEdit::NumberTitle(title) => FigureWaitCondition::NumberTitle(Some(title)),
            FigurePropertyEdit::Visible(visible) => FigureWaitCondition::Visible(Some(visible)),
            FigurePropertyEdit::Position(position) => FigureWaitCondition::Position(Some(position)),
            _ => return Err(wait_property_unavailable(&key)),
        },
    )
}

#[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
fn wait_property_unavailable(property: &str) -> crate::RuntimeError {
    crate::build_runtime_error(format!(
        "waitfor: no commit-time observer for Figure property `{property}`"
    ))
    .with_builtin("waitfor")
    .with_identifier("RunMat:waitfor:PropertyUnavailable")
    .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
    .build()
}

impl FigurePropertyEdit {
    fn parse(
        key: &Value,
        value: &Value,
        target: Option<FigureHandle>,
        builtin: &'static str,
    ) -> BuiltinResult<Self> {
        Self::parse_name(&property_name(key, builtin)?, value, target, builtin)
    }

    fn parse_name(
        key: &str,
        value: &Value,
        target: Option<FigureHandle>,
        builtin: &'static str,
    ) -> BuiltinResult<Self> {
        let opts = LineStyleParseOptions::generic(builtin);
        Ok(match key {
            "name" => Self::Name(
                value_as_text_string(value)
                    .map_err(|source| {
                        crate::builtins::plotting::plotting_error_with_source(
                            builtin,
                            source.to_string(),
                            source,
                        )
                    })?
                    .ok_or_else(|| {
                        plotting_error(builtin, format!("{builtin}: Name must be text"))
                    })?,
            ),
            "tag" => Self::Tag(
                value_as_text_string(value)
                    .map_err(|source| {
                        crate::builtins::plotting::plotting_error_with_source(
                            builtin,
                            source.to_string(),
                            source,
                        )
                    })?
                    .ok_or_else(|| {
                        plotting_error(builtin, format!("{builtin}: Tag must be text"))
                    })?,
            ),
            "handlevisibility" => {
                let mode = crate::builtins::common::validation::value_text_scalar_string(value)
                    .and_then(|s| crate::builtins::plotting::style::GraphicsHandleVisibility::parse(&s))
                    .ok_or_else(|| plotting_error(builtin, "HandleVisibility must be on, off or callback"))?;
                Self::HandleVisibility(mode.as_str())
            }
            "numbertitle" => Self::NumberTitle(value_as_bool(value).ok_or_else(|| {
                plotting_error(builtin, format!("{builtin}: NumberTitle must be logical"))
            })?),
            "userdata" => Self::UserData(value.clone()),
            "themechangedfcn" => Self::ThemeChangedFcn(
                super::super::state::ThemeChangedCallback::prepare(value, builtin)?,
            ),
            "units" => Self::Units(
                value_as_string(value)
                    .ok()
                    .flatten()
                    .as_deref()
                    .and_then(super::super::state::FigureUnits::parse)
                    .ok_or_else(|| {
                        plotting_error(
                            builtin,
                            format!(
                                "{builtin}: figure Units must be 'pixels', 'normalized', 'inches', 'centimeters' or 'points'"
                            ),
                        )
                    })?,
            ),
            "visible" => Self::Visible(value_as_bool(value).ok_or_else(|| {
                plotting_error(builtin, format!("{builtin}: Visible must be logical"))
            })?),
            "position" => Self::Position(parse_figure_position(value, builtin)?),
            "color" => Self::Color(parse_color_value(&opts, value)?),
            "theme" => Self::Theme(ThemeEdit::palette(value, builtin, false)?),
            "thememode" => Self::Theme(ThemeEdit::selection_mode(value, builtin)?),
            "currentaxes" => {
                let selected = receiver::select(value, builtin)?;
                let (figure, index, receiver) = match selected {
                    Some(selected) => match selected.receiver().kind() {
                        runmat_value::GraphicsReceiverKind::Axes { figure, index } => (
                            FigureHandle::from(figure),
                            index,
                            Some(selected.receiver().clone()),
                        ),
                        _ => {
                            return Err(plotting_error(
                                builtin,
                                format!("{builtin}: CurrentAxes must be an axes handle"),
                            ))
                        }
                    },
                    None => {
                        let PlotHandle::Axes(figure, index) = resolve_plot_handle(value, builtin)?
                        else {
                            return Err(plotting_error(
                                builtin,
                                format!("{builtin}: CurrentAxes must be an axes handle"),
                            ));
                        };
                        (figure, index, None)
                    }
                };
                let Some(target) = target else {
                    return Err(plotting_error(
                        builtin,
                        format!("{builtin}: CurrentAxes requires an existing target figure"),
                    ));
                };
                if figure != target {
                    return Err(plotting_error(
                        builtin,
                        format!("{builtin}: CurrentAxes must belong to the target figure"),
                    ));
                }
                Self::CurrentAxes { index, receiver }
            }
            "sgtitle" => {
                if let Some(text) = value_as_text_string(value).map_err(|source| {
                    crate::builtins::plotting::plotting_error_with_source(
                        builtin,
                        source.to_string(),
                        source,
                    )
                })? {
                    Self::SuperTitle {
                        text: Some(text),
                        style: None,
                    }
                } else {
                    let source =
                        selected_decoration_source(value, PlotObjectKind::SuperTitle, builtin)?;
                    if Some(source.selection.figure_handle()) == target {
                        // Copying this Figure's own title is an identity at this
                        // point in the ordered plan, including earlier edits.
                        Self::SuperTitle {
                            text: None,
                            style: None,
                        }
                    } else {
                        Self::SuperTitle {
                            text: source.figure.sg_title.clone(),
                            style: Some(source.figure.sg_title_style.clone()),
                        }
                    }
                }
            }
            other => {
                return Err(plotting_error(
                    builtin,
                    format!("{builtin}: unsupported figure property `{other}`"),
                ))
            }
        })
    }

    fn apply(
        self,
        authority: &PropertyMutationTarget,
        handle: FigureHandle,
        builtin: &'static str,
    ) -> BuiltinResult<()> {
        use super::super::state;
        match self {
            Self::UserData(value) => {
                return state::set_figure_user_data_for_property(authority, handle, value, builtin)
            }
            Self::Name(name) => state::set_figure_name_for_property(authority, handle, name),
            Self::Tag(tag) => state::set_figure_tag_for_property(authority, handle, tag),
            Self::Units(units) => state::set_figure_units_for_property(authority, handle, units),
            Self::HandleVisibility(mode) => {
                state::set_figure_handle_visibility_for_property(authority, handle, mode)
            }
            Self::NumberTitle(enabled) => {
                state::set_figure_number_title_for_property(authority, handle, enabled)
            }
            Self::Visible(visible) => {
                state::set_figure_visible_for_property(authority, handle, visible).map(|_| ())
            }
            Self::Position(position) => {
                state::set_figure_position_for_property(authority, handle, position)
            }
            Self::Color(color) => {
                state::set_figure_background_color_for_property(authority, handle, color)
            }
            Self::Theme(edit) => state::set_figure_theme_for_property(authority, handle, edit),
            Self::ThemeChangedFcn(callback) => {
                state::set_figure_theme_changed_for_property(authority, handle, callback)
                    .map_err(|source| map_figure_error(builtin, source))?;
                // A host palette change reaches the callback through the
                // session's graphics callback queue.
                #[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
                if let Some(runtime) = crate::context::legacy::active() {
                    state::sync_theme_host_request(&runtime, handle, builtin)?;
                }
                Ok(())
            }
            Self::CurrentAxes { index, receiver } => match receiver {
                Some(receiver) => state::select_axes_receiver_for_property(authority, &receiver),
                None => state::select_axes_for_figure_for_property(authority, handle, index),
            },
            Self::SuperTitle { text, style } => {
                state::set_sg_title_properties_for_figure_for_property(
                    authority, handle, text, style,
                )
                .map(|_| ())
            }
        }
        .map_err(|source| map_figure_error(builtin, source))
    }
}

/// Whether property/value pairs name Theme or ThemeMode.
pub(super) fn args_edit_theme(args: crate::call::FunctionArgumentView<'_>) -> bool {
    args.chunks_exact(2).any(|pair| {
        value_as_string(&pair[0])
            .ok()
            .flatten()
            .is_some_and(|name| {
                name.eq_ignore_ascii_case("theme") || name.eq_ignore_ascii_case("thememode")
            })
    })
}

pub(super) fn validate(
    key: &Value,
    value: &Value,
    target: Option<FigureHandle>,
    builtin: &'static str,
) -> BuiltinResult<()> {
    FigurePropertyEdit::parse(key, value, target, builtin).map(|_| ())
}

/// Build initial properties before any handle or host notification exists.
pub(crate) fn prepare_app_figure(
    args: crate::call::FunctionArgumentView<'_>,
    builtin: &'static str,
) -> BuiltinResult<(Figure, String, super::super::state::AppFigureLanguage)> {
    if !runmat_builtins::UIFIGURE_DESCRIPTOR.accepts_input_count(args.len()) {
        return Err(plotting_error(
            builtin,
            format!("{builtin}: property/value arguments must come in pairs"),
        ));
    }
    let mut initial = Figure::new_with_kind(FigureKind::Ui);
    let mut tag = String::new();
    let mut language = super::super::state::AppFigureLanguage::default();
    for pair in args.chunks_exact(2) {
        match FigurePropertyEdit::parse(&pair[0], &pair[1], None, builtin)? {
            FigurePropertyEdit::Name(value) => initial.set_name(value),
            FigurePropertyEdit::Tag(value) => tag = value,
            FigurePropertyEdit::UserData(value) => language.user_data = Some(value),
            FigurePropertyEdit::ThemeChangedFcn(callback) => {
                language.theme_changed = Some(callback)
            }
            FigurePropertyEdit::Units(units) => language.units = units,
            FigurePropertyEdit::NumberTitle(value) => initial.set_number_title(value),
            FigurePropertyEdit::HandleVisibility(mode) => initial.handle_visibility = mode,
            FigurePropertyEdit::Visible(value) => initial.set_visible(value),
            FigurePropertyEdit::Position(value) => {
                initial.set_position(language.units.to_pixels(value))
            }
            FigurePropertyEdit::Color(value) => initial.set_background_color(value),
            FigurePropertyEdit::Theme(edit) => {
                initial.theme_mode = edit.resolve(initial.theme_mode);
            }
            FigurePropertyEdit::CurrentAxes { .. } | FigurePropertyEdit::SuperTitle { .. } => {
                return Err(plotting_error(
                    builtin,
                    format!("{builtin}: child handles and plot titles require an existing figure"),
                ));
            }
        }
    }
    Ok((initial, tag, language))
}
