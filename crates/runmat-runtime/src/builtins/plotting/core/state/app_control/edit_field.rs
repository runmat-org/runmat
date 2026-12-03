//! Candidate value transactions for the selected Figure editor.
//!
//! A draft from an editor has no authority to change a control. The Figure
//! owner must verify the originating editor and commit the resulting value.

use super::*;
use crate::builtins::common::format::{decode_escape_sequences, format_bounded_scalar_f64};
use crate::builtins::strings::core::classification::is_decimal_digit;
#[cfg(test)]
use crate::call::FunctionArgumentView;
use crate::context::{
    GraphicsCallbackHostEvent, GraphicsCallbackResult, GraphicsCallbackRolePayload,
    SessionSourceEvaluation,
};
use crate::BuiltinResult;
use runmat_plot::plots::app_control::{AppEditorInputMode, MAX_APP_CONTROL_TEXT_BYTES};
use runmat_value::NumericScalar;
use runmat_value::{GraphicsAppEditorChange, GraphicsAppEditorOutcome};

const NAME: &str = "uieditfield";
const DEFAULT_NUMERIC_FORMAT: &str = "%11.4g";

#[derive(Clone, Debug, PartialEq)]
pub(super) enum EditFieldState {
    Text(TextState),
    #[cfg_attr(not(feature = "app-ui"), allow(dead_code))] // used by the app-ui constructors
    Numeric(NumericState),
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum EditFieldValue {
    Text(String),
    Numeric(Option<f64>),
}

impl EditFieldValue {
    pub(super) fn into_value(self) -> BuiltinResult<Value> {
        match self {
            // An empty text Value is '' (0x0), as MATLAB reads it.
            Self::Text(value) => Ok(Value::CharArray(runmat_value::CharArray::literal(&value))),
            Self::Numeric(Some(value)) => Ok(Value::Num(value)),
            Self::Numeric(None) => runmat_value::Tensor::new(Vec::new(), vec![0, 0])
                .map(Value::Tensor)
                .map_err(|error| failure(NAME, error)),
        }
    }
}

impl EditFieldState {
    pub(super) fn classic_text(
        value: &str,
        input_mode: AppEditorInputMode,
        name: &'static str,
    ) -> BuiltinResult<Self> {
        let value = input_mode
            .normalize_text(value)
            .ok_or_else(|| failure(name, "String does not fit the selected editor input mode"))?;
        Ok(Self::Text(TextState {
            value: value.into_owned(),
            input_mode,
            ..TextState::default()
        }))
    }

    #[cfg_attr(not(feature = "app-ui"), allow(dead_code))] // used by the app-ui constructors
    pub(super) fn text() -> Self {
        Self::Text(TextState::default())
    }

    #[cfg_attr(not(feature = "app-ui"), allow(dead_code))] // used by the app-ui constructors
    pub(super) fn numeric() -> Self {
        Self::Numeric(NumericState::default())
    }

    /// The numeric field's `Limits` endpoints, for `waitfor(field,'Limits')`.
    #[cfg_attr(
        not(any(
            test,
            all(feature = "gui", not(target_arch = "wasm32")),
            all(feature = "plot-web", target_arch = "wasm32")
        )),
        allow(dead_code)
    )] // read by the waitfor owners
    pub(super) fn numeric_limits(&self) -> Option<[f64; 2]> {
        match self {
            Self::Numeric(state) => Some(state.bounds.endpoints),
            Self::Text(_) => None,
        }
    }

    pub(super) fn value(&self) -> EditFieldValue {
        match self {
            Self::Text(state) => EditFieldValue::Text(state.value.clone()),
            Self::Numeric(state) => EditFieldValue::Numeric(state.value),
        }
    }

    pub(super) fn property(&self, key: &str) -> BuiltinResult<Option<Value>> {
        let chars = |text| Value::CharArray(runmat_value::CharArray::new_row(text));
        let pair = |entries: [f64; 2]| {
            runmat_value::Tensor::new(entries.to_vec(), vec![1, 2])
                .map(Value::Tensor)
                .map_err(|error| failure(NAME, error))
        };
        let value = match (self, key) {
            (_, "value") => self.value().into_value()?,
            (Self::Text(state), "placeholder") => chars(&state.placeholder),
            (Self::Numeric(state), "placeholder") => chars(&state.placeholder),
            (Self::Text(state), "characterlimits") => pair([
                state.limits.minimum as f64,
                state.limits.maximum.map_or(f64::INFINITY, |max| max as f64),
            ])?,
            (Self::Text(state), "inputtype") => chars(state.input_type.as_str()),
            (Self::Numeric(state), "limits") => pair(state.bounds.endpoints)?,
            (Self::Numeric(state), "lowerlimitinclusive") => Value::Bool(state.bounds.inclusive[0]),
            (Self::Numeric(state), "upperlimitinclusive") => Value::Bool(state.bounds.inclusive[1]),
            (Self::Numeric(state), "allowempty") => Value::Bool(state.allow_empty),
            (Self::Numeric(state), "roundfractionalvalues") => Value::Bool(state.round_fractional),
            (Self::Numeric(state), "valuedisplayformat") => chars(state.format()),
            _ => return Ok(None),
        };
        Ok(Some(value))
    }

    fn kind(&self) -> AppControlKind {
        match self {
            Self::Text(_) => AppControlKind::TextEditField,
            Self::Numeric(_) => AppControlKind::NumericEditField,
        }
    }

    /// The committed face. An empty field shows its Placeholder, which the
    /// frame carries separately so hosts paint it muted.
    pub(super) fn display(&self) -> BuiltinResult<String> {
        Ok(match self {
            Self::Text(state) => state.value.clone(),
            Self::Numeric(state) => state
                .value
                .map(|value| format_numeric_face(state.format(), value))
                .transpose()?
                .unwrap_or_default(),
        })
    }

    pub(super) fn placeholder(&self) -> &str {
        match self {
            Self::Text(state) => &state.placeholder,
            Self::Numeric(state) => &state.placeholder,
        }
    }

    pub(super) fn rounds_fractional(&self) -> bool {
        matches!(self, Self::Numeric(state) if state.round_fractional)
    }

    fn input_mode(&self) -> AppEditorInputMode {
        match self {
            Self::Text(state) => state.input_mode,
            Self::Numeric(_) => AppEditorInputMode::SingleLine,
        }
    }

    #[cfg(any(
        test,
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    ))]
    pub(super) fn presenter_buffer(&self) -> (String, String) {
        match self {
            Self::Text(state) => (state.value.clone(), state.placeholder.clone()),
            Self::Numeric(state) => (
                state
                    .value
                    .map(|value| value.to_string())
                    .unwrap_or_default(),
                state.placeholder.clone(),
            ),
        }
    }

    fn commit_candidate(&self, text: &str) -> BuiltinResult<Option<Self>> {
        let Some(value) = self.propose_user_commit(text)? else {
            return Ok(None);
        };
        let mut next = self.clone();
        match (&mut next, value) {
            (Self::Text(state), EditFieldValue::Text(value)) => state.value = value,
            (Self::Numeric(state), EditFieldValue::Numeric(value)) => state.value = value,
            _ => {
                return Err(failure(
                    NAME,
                    "draft type disagrees with the selected field",
                ))
            }
        }
        Ok(Some(next))
    }

    fn assign_value(mut self, value: &Value) -> BuiltinResult<Self> {
        match &mut self {
            Self::Text(state) => {
                let text = scalar_line(value)?;
                state.validate(&text)?;
                state.value = text;
            }
            Self::Numeric(state) => {
                state.value = state.validate(if is_empty_numeric(value) {
                    None
                } else {
                    if matches!(value, Value::Tensor(tensor) if tensor.validate_shape().is_err()) {
                        return Err(failure(NAME, "invalid numeric Value layout"));
                    }
                    Some(language::number(value, NAME)?)
                })?;
            }
        }
        Ok(self)
    }

    /// Resolve an edit against the final settings as one candidate. A failed
    /// write leaves the original state unchanged and has no callback effect.
    #[cfg(test)]
    pub(super) fn edited(&self, args: FunctionArgumentView<'_>) -> BuiltinResult<Self> {
        if args.len() > 64 || !args.len().is_multiple_of(2) {
            return Err(failure(
                NAME,
                "edit field properties require bounded name-value pairs",
            ));
        }
        let mut next = self.clone();
        let mut explicit_value = None;
        for pair in args.chunks_exact(2) {
            let key =
                language::text(pair.get(0).expect("property pair"), 32, NAME)?.to_ascii_lowercase();
            let value = pair.get(1).expect("property pair");
            if key == "value" {
                explicit_value = Some(value);
            } else if !next.configure(&key, value)? {
                return Err(failure(NAME, "unsupported edit field property"));
            }
        }
        next.finish_configuration(explicit_value, self.rounds_fractional())
    }

    /// Edit the typed candidate. Value must be validated against the complete
    /// proposal after all name-value pairs have been read.
    pub(super) fn configure(&mut self, key: &str, value: &Value) -> BuiltinResult<bool> {
        match (self, key) {
            (Self::Text(state), "placeholder") => state.placeholder = scalar_line(value)?,
            (Self::Numeric(state), "placeholder") => state.placeholder = scalar_line(value)?,
            (Self::Text(state), "characterlimits") => state.limits = CharacterLimits::parse(value)?,
            (Self::Text(state), "inputtype") => state.input_type = TextInputType::parse(value)?,
            (Self::Numeric(state), "limits") => state.bounds.endpoints = limit_pair(value)?,
            (Self::Numeric(state), "lowerlimitinclusive") => {
                state.bounds.inclusive[0] = language::on_off(value, NAME)?;
            }
            (Self::Numeric(state), "upperlimitinclusive") => {
                state.bounds.inclusive[1] = language::on_off(value, NAME)?;
            }
            (Self::Numeric(state), "allowempty") => {
                state.allow_empty = language::on_off(value, NAME)?;
            }
            (Self::Numeric(state), "roundfractionalvalues") => {
                state.round_fractional = language::on_off(value, NAME)?;
            }
            (Self::Numeric(state), "valuedisplayformat") => {
                let format = scalar_line(value)?;
                // Validate the grammar even while AllowEmpty is displaying
                // a placeholder. The exact populated face is checked later.
                format_numeric_face(&format, 0.0)?;
                state.display_format = Some(format);
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    pub(super) fn finish_configuration(
        mut self,
        explicit_value: Option<&Value>,
        previously_rounding: bool,
    ) -> BuiltinResult<Self> {
        if let Self::Numeric(state) = &self {
            state.bounds.validate()?;
            if state.round_fractional {
                state.bounds.integer_range()?;
            }
        }
        if let Some(value) = explicit_value {
            self = self.assign_value(value)?;
        }
        match &mut self {
            Self::Text(state) => {
                if state.limits.validate(&state.value).is_err() {
                    // CharacterLimits changes can restore the empty default
                    // even when the minimum number of characters is positive.
                    state.value.clear();
                }
                state.input_type.validate(&state.value)?;
            }
            Self::Numeric(state) => {
                state.value = match state.value {
                    Some(value) if state.round_fractional && !previously_rounding => {
                        Some(state.bounds.round_to_integer(value)?)
                    }
                    Some(value) if explicit_value.is_some() => Some(value),
                    Some(value) => Some(state.bounds.adjust_to_inclusive_endpoint(value)?),
                    None => state.validate(None)?,
                };
            }
        }
        Ok(self)
    }

    /// Validate a completed editor draft. Return a transition only when the
    /// committed value would actually change. No draft or callback is stored.
    pub(super) fn propose_user_commit(&self, draft: &str) -> BuiltinResult<Option<EditFieldValue>> {
        if !self.input_mode().accepts_text(draft) {
            return Err(failure(
                NAME,
                "draft does not fit the selected editor input mode",
            ));
        }
        match self {
            Self::Text(state) => {
                state.validate(draft)?;
                Ok((state.value != draft).then(|| EditFieldValue::Text(draft.to_owned())))
            }
            Self::Numeric(state) => {
                let draft = draft.trim();
                let parsed =
                    if draft.is_empty() {
                        None
                    } else {
                        Some(draft.parse::<f64>().map_err(|_| {
                            failure(NAME, "numeric input must be a single real number")
                        })?)
                    };
                let value = state.validate_user_value(parsed)?;
                Ok((state.value != value).then_some(EditFieldValue::Numeric(value)))
            }
        }
    }
}

/// Project an exact live editor out of a selected visible scene. Serialized
/// frames and slots without a matching queue registration grant no input.
#[cfg(any(
    test,
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
pub(crate) struct AppEditorProjection {
    pub(crate) receiver: GraphicsReceiverRef,
    pub(crate) ingress: GraphicsCallbackIngress,
    pub(crate) input_mode: AppEditorInputMode,
    #[cfg(any(
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    ))]
    pub(crate) committed: String,
    #[cfg(any(
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    ))]
    pub(crate) placeholder: String,
}

#[cfg(any(
    test,
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
pub(crate) fn project_editor(
    scene: &RuntimeGraphicsScene,
    slot: u32,
) -> Option<AppEditorProjection> {
    let guard = registry();
    let state = guard
        .figures
        .get(&FigureHandle::from(scene.scene().figure()))?;
    if !editor_scene_matches(state, scene.receiver(), scene.scene())
        || !FigureOwner::ptr_eq(&state.figure.snapshot(), &scene.snapshot.figure)
    {
        return None;
    }
    let entry = state.app_controls.get(&slot)?;
    let editor = entry.properties.edit_field.as_ref()?;
    let input_mode = editor.input_mode();
    if !scene.figure().app_control_frames().iter().any(|frame| {
        frame.slot == slot && frame.kind == editor.kind() && frame.editor_input == input_mode
    }) {
        return None;
    }
    let control = &entry.receiver;
    let ingress = editor_ingress(
        state,
        scene.scene(),
        control,
        GraphicsCallbackKind::AppEditorInput,
    )?;
    #[cfg(any(
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    ))]
    let (committed, placeholder) = editor.presenter_buffer();
    Some(AppEditorProjection {
        receiver: control.clone(),
        ingress,
        input_mode,
        #[cfg(any(
            all(feature = "gui", not(target_arch = "wasm32")),
            all(feature = "plot-web", target_arch = "wasm32")
        ))]
        committed,
        #[cfg(any(
            all(feature = "gui", not(target_arch = "wasm32")),
            all(feature = "plot-web", target_arch = "wasm32")
        ))]
        placeholder,
    })
}

/// Select the property claim at input admission. A property assignment
/// need not repaint the region. Events accepted before replacement keep
/// their old queue claim and cannot be rebound to the new callback.
#[cfg(any(
    test,
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
pub(crate) fn presented_editor_ingress(
    event: &runmat_plot::plots::app_geometry::AppEditorEvent,
) -> Option<GraphicsCallbackIngress> {
    let receipt = event.receipt();
    let guard = registry();
    let state = guard
        .figures
        .get(&FigureHandle::from(receipt.scene().figure()))?;
    if !editor_scene_matches(state, receipt.figure(), receipt.scene()) {
        return None;
    }
    let GraphicsReceiverKind::AppControl { slot, .. } = receipt.control().kind() else {
        return None;
    };
    let selected_draft = || {
        editor_ingress(
            state,
            receipt.scene(),
            receipt.control(),
            GraphicsCallbackKind::AppEditorDraft,
        )
    };
    let selected_commit = || {
        editor_ingress(
            state,
            receipt.scene(),
            receipt.control(),
            GraphicsCallbackKind::AppEditorInput,
        )
    };
    let has_draft = state.app_controls.get(&slot)?.editor_draft.is_some();
    match event.change() {
        GraphicsAppEditorChange::Draft(_) if has_draft => selected_draft(),
        GraphicsAppEditorChange::Draft(_) => selected_commit(),
        GraphicsAppEditorChange::Commit { .. } if has_draft => {
            selected_commit()?.with_editor_final_draft(&selected_draft()?)
        }
        GraphicsAppEditorChange::Commit { .. } => selected_commit(),
        GraphicsAppEditorChange::FinalDraft(_) => None,
    }
}

#[cfg(any(
    test,
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
fn editor_scene_matches(
    state: &FigureState,
    figure: &GraphicsReceiverRef,
    scene: &GraphicsSceneLease,
) -> bool {
    state.figure.visible
        && state.scene_lease.shares_lease(scene)
        && state
            .figure_receiver
            .as_ref()
            .is_some_and(|receiver| receiver.shares_lease(figure))
}

#[cfg(any(
    test,
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
fn editor_ingress(
    state: &FigureState,
    scene: &GraphicsSceneLease,
    control: &GraphicsReceiverRef,
    role: GraphicsCallbackKind,
) -> Option<GraphicsCallbackIngress> {
    let GraphicsReceiverKind::AppControl { slot, .. } = control.kind() else {
        return None;
    };
    if !action_matches(state, scene.figure(), control, role, true) {
        return None;
    }
    let entry = state.app_controls.get(&slot)?;
    let action = if role == GraphicsCallbackKind::AppEditorDraft {
        &entry.editor_draft
    } else {
        &entry.action
    };
    action.as_ref()?.editor_ingress()
}

pub(super) async fn handle_selected_input(
    runtime: &RuntimeContext,
    event: GraphicsCallbackHostEvent,
    payload: &GraphicsCallbackRolePayload,
    token: Option<callbacks::PlotCallableToken>,
    source: Option<SessionSourceEvaluation>,
) -> BuiltinResult<GraphicsCallbackResult> {
    let GraphicsCallbackRolePayload::AppEditor {
        figure,
        scene,
        control,
        change,
    } = payload
    else {
        return Err(failure(NAME, "requires selected editor input"));
    };
    if !callback_payload_valid(control, event.kind, payload) {
        return Err(failure(NAME, "editor input selected a retired scene"));
    }
    let work = CoordinateWork::admit(Some(runtime), NAME)?;
    let mut selection = GraphicsPropertySelection::capture(control.clone())
        .map_err(|error| map_figure_error(NAME, error))?;
    if !selection.scene_lease().shares_lease(scene) {
        return Err(failure(NAME, "editor input selected a replaced scene"));
    }
    let (class, field) = selected_state(runtime, &selection)?
        .ok_or_else(|| failure(NAME, "control has no selected edit-field state"))?;
    let classic = class == runmat_types::standard::UI_CONTROL;
    work.check()?;
    let final_draft = matches!(change, GraphicsAppEditorChange::FinalDraft(_));
    let text = match change {
        GraphicsAppEditorChange::Draft(text) | GraphicsAppEditorChange::FinalDraft(text) => {
            if event.kind != GraphicsCallbackKind::AppEditorDraft {
                return Ok(GraphicsCallbackResult::AppEditor(
                    GraphicsAppEditorOutcome::DraftUnobserved,
                ));
            }
            if token.is_none() {
                return Err(failure(NAME, "draft did not select a changing callback"));
            }
            // Limits govern the committed value. A partial word may be too
            // short to commit, and is still the text the user just entered.
            bounded_line(text)?;
            let changing = match &field {
                EditFieldState::Text(_) => Value::CharArray(runmat_value::CharArray::literal(text)),
                // A numeric field reports the number typed so far (a double).
                // Text that is not yet a number ('-', '1e') runs no callback.
                EditFieldState::Numeric(_) => match text.trim().parse::<f64>() {
                    Ok(number) => Value::Num(number),
                    _ => {
                        return Ok(GraphicsCallbackResult::AppEditor(
                            GraphicsAppEditorOutcome::DraftObserved,
                        ))
                    }
                },
            };
            let change = activation::Change::ValueChanging(changing);
            let draft = (!final_draft)
                .then(|| {
                    runtime
                        .service_ports()
                        .graphics_callback_queue()
                        .and_then(|queue| queue.upgrade())
                        .and_then(|queue| {
                            queue.current_editor_draft_receipt(runtime, control, scene)
                        })
                })
                .flatten();
            let callback =
                activation::run_callback(runtime, &work, control, change, token, source).await;
            if final_draft {
                // The terminal ticket will paint the final scene once.
                callback?;
            } else {
                // A caller's programmatic Value replacement starts a new
                // edit instead of retaining an older draft over that value.
                let eligible = callback.is_ok()
                    && reselect_after_changing(runtime, figure, scene, control, &field).is_ok();
                let presentation = activation::present_successor_with_editor(
                    runtime,
                    &work,
                    figure,
                    scene,
                    draft.as_ref().map(|draft| (draft, eligible)),
                )
                .await;
                callback?;
                presentation?;
            }
            return Ok(GraphicsCallbackResult::AppEditor(
                GraphicsAppEditorOutcome::DraftObserved,
            ));
        }
        GraphicsAppEditorChange::Commit { text, .. } => text,
    };
    let candidate = field.commit_candidate(text).and_then(|next| {
        next.map(|state| state.display().map(|face| (state, face)))
            .transpose()
    });
    let (next, face) = match candidate {
        Ok(Some(candidate)) => candidate,
        Ok(None) => {
            return Ok(GraphicsCallbackResult::AppEditor(
                GraphicsAppEditorOutcome::Unchanged,
            ))
        }
        Err(_) => {
            return Ok(GraphicsCallbackResult::AppEditor(
                GraphicsAppEditorOutcome::Rejected,
            ))
        }
    };
    let change = token
        .as_ref()
        .map(|_| -> BuiltinResult<_> {
            if classic {
                return Ok(activation::Change::ClassicEditCommand);
            }
            Ok(activation::Change::ValueChanged {
                previous: field.value().into_value()?,
                value: next.value().into_value()?,
            })
        })
        .transpose()?;
    {
        let queue = runtime
            .service_ports()
            .graphics_callback_queue()
            .and_then(|owner| owner.upgrade())
            .ok_or_else(|| failure(NAME, "terminal editor callback queue has retired"))?;
        let final_draft = queue.run_editor_final_draft(runtime, control, scene).await;
        let draft_completed = final_draft.is_ok();
        let selected = final_draft
            .and_then(|()| work.check())
            .and_then(|()| reselect_after_changing(runtime, figure, scene, control, &field));
        selection = match selected {
            Ok(selection) => selection,
            Err(error) => {
                // A callback can already have painted a different value or
                // deleted the field. Present its admitted effects without
                // letting this edit overwrite them or hide its failure.
                let presented = activation::present_successor(runtime, &work, figure, scene).await;
                // The changing callback deleted its own field and completed,
                // as a MATLAB callback keeps running after deleting its
                // source. The commit has no control left to change: it is
                // dropped, and the draft was observed.
                if draft_completed && work.check().is_ok() && !graphics_receiver_valid(control) {
                    presented?;
                    return Ok(GraphicsCallbackResult::AppEditor(
                        GraphicsAppEditorOutcome::DraftObserved,
                    ));
                }
                return Err(error);
            }
        };
    }
    if let Some((_, scene)) = install_state(runtime, &work, &selection, next, face, classic, true)?
    {
        notify_current(&scene);
    }
    work.check()?;
    let callback = match change {
        Some(change) => {
            activation::run_callback(runtime, &work, control, change, token, source).await
        }
        None => Ok(()),
    };
    let presentation = activation::present_successor(runtime, &work, figure, scene).await;
    // The property is already committed. Keep a callback failure primary
    // while still attempting to present the selected final scene.
    callback?;
    presentation?;
    Ok(GraphicsCallbackResult::AppEditor(
        GraphicsAppEditorOutcome::Committed,
    ))
}

fn reselect_after_changing(
    runtime: &RuntimeContext,
    figure: &GraphicsReceiverRef,
    original: &GraphicsSceneLease,
    control: &GraphicsReceiverRef,
    before: &EditFieldState,
) -> BuiltinResult<GraphicsPropertySelection> {
    let retired = || {
        failure(
            NAME,
            "changing callback retired the terminal editor selection",
        )
    };
    let successor = runtime
        .graphics_callback_mutation()
        .and_then(|scope| scope.final_scene(figure, original))
        .ok_or_else(retired)?;
    let selection = GraphicsPropertySelection::capture(control.clone())
        .map_err(|error| map_figure_error(NAME, error))?;
    if !selection.scene_lease().shares_lease(&successor) {
        return Err(retired());
    }
    let guard = registry();
    let state = selection
        .validate(&guard)
        .map_err(|error| map_figure_error(NAME, error))?;
    let slot = owned_slot(runtime, &selection, state, NAME)?;
    if !state.figure.visible
        || !action_matches(
            state,
            successor.figure(),
            control,
            GraphicsCallbackKind::AppEditorInput,
            true,
        )
    {
        return Err(retired());
    }
    let after = state
        .app_controls
        .get(&slot)
        .and_then(|entry| entry.properties.edit_field.as_ref())
        .ok_or_else(retired)?;
    if after != before {
        return Err(crate::build_runtime_error(
            "changing callback replaced the editor's committed state",
        )
        .with_identifier("RunMat:graphics:EditorCommitSuperseded")
        .build());
    }
    Ok(selection)
}

fn selected_state(
    runtime: &RuntimeContext,
    selection: &GraphicsPropertySelection,
) -> BuiltinResult<Option<(runmat_types::StaticClassIdentity, EditFieldState)>> {
    let guard = registry();
    let state = selection
        .validate(&guard)
        .map_err(|error| map_figure_error(NAME, error))?;
    let slot = owned_slot(runtime, selection, state, NAME)?;
    Ok(state
        .app_controls
        .get(&slot)
        .and_then(|entry| Some((entry.class, entry.properties.edit_field.clone()?))))
}

pub(super) async fn assign_selected_value(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    selection: &GraphicsPropertySelection,
    value: &Value,
) -> BuiltinResult<bool> {
    let Some((class, current)) = selected_state(runtime, selection)? else {
        return Ok(false);
    };
    if class == runmat_types::standard::UI_CONTROL {
        return Err(failure(
            "uicontrol",
            "classic edit text is set through String",
        ));
    }
    let next = current.clone().assign_value(value)?;
    if next != current {
        let face = next.display()?;
        let defer = runtime.graphics_callback_mutation().is_some();
        let updated = install_state(runtime, work, selection, next, face, false, defer)?;
        complete_update(runtime, work, updated, defer).await?;
    }
    work.check()?;
    Ok(true)
}

fn install_state(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    selection: &GraphicsPropertySelection,
    next: EditFieldState,
    face: String,
    classic: bool,
    defer: bool,
) -> BuiltinResult<Option<UpdatedFrame>> {
    let mut retirement = callbacks::retire_revoked_values_on_exit(Some(runtime));
    retirement.arm();
    // This same commit advances the editor state and the classic String.
    // A real changed edit produces a character row; programmatic String
    // assignments retain their validated original typed payload instead.
    let classic_text = classic.then(|| next.value().into_value()).transpose()?;
    let text = language::retain_label_value(runtime, classic_text.as_ref(), NAME)?;
    let ((), updated) = update_frame_with_properties(
        runtime,
        work,
        selection,
        NAME,
        move |frame| {
            if frame.kind != next.kind() || frame.editor_input != next.input_mode() {
                return Err(failure(NAME, "selected editor kind changed before commit"));
            }
            frame.text = face;
            frame.placeholder = next.placeholder().to_owned();
            Ok((
                (),
                ControlProperties {
                    text,
                    edit_field: Some(next),
                    ..ControlProperties::default()
                },
            ))
        },
        defer,
    )?;
    Ok(updated)
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct TextState {
    value: String,
    input_mode: AppEditorInputMode,
    input_type: TextInputType,
    limits: CharacterLimits,
    placeholder: String,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct CharacterLimits {
    minimum: usize,
    maximum: Option<usize>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum TextInputType {
    #[default]
    Text,
    Letters,
    Digits,
    Alphanumerics,
}

impl TextInputType {
    fn parse(value: &Value) -> BuiltinResult<Self> {
        match language::text(value, 13, NAME)?
            .to_ascii_lowercase()
            .as_str()
        {
            "text" => Ok(Self::Text),
            "letters" => Ok(Self::Letters),
            "digits" => Ok(Self::Digits),
            "alphanumerics" => Ok(Self::Alphanumerics),
            _ => Err(failure(
                NAME,
                "InputType must be text, letters, digits or alphanumerics",
            )),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Letters => "letters",
            Self::Digits => "digits",
            Self::Alphanumerics => "alphanumerics",
        }
    }

    fn validate(self, text: &str) -> BuiltinResult<()> {
        let accepts: fn(char) -> bool = match self {
            Self::Text => return Ok(()),
            Self::Letters => char::is_alphabetic,
            Self::Digits => is_decimal_digit,
            // A Unicode Number is not necessarily a decimal digit.
            Self::Alphanumerics => |ch| ch.is_alphabetic() || is_decimal_digit(ch),
        };
        if text.chars().all(accepts) {
            Ok(())
        } else {
            Err(failure(NAME, "text contains characters outside InputType"))
        }
    }
}

impl TextState {
    fn validate(&self, text: &str) -> BuiltinResult<()> {
        self.limits.validate(text)?;
        self.input_type.validate(text)
    }
}

impl CharacterLimits {
    fn parse(value: &Value) -> BuiltinResult<Self> {
        let [minimum, maximum] = limit_pair(value)?;
        let count = |value: f64| {
            // The value admission already has a much smaller UTF-8 cap. Keep
            // larger, exactly representable limits without truncating them.
            (value.is_finite() && value >= 0.0 && value < usize::MAX as f64 && value.fract() == 0.0)
                .then_some(value as usize)
                .ok_or_else(|| failure(NAME, "CharacterLimits must be nonnegative integers"))
        };
        let minimum = count(minimum)?;
        let maximum = if maximum == f64::INFINITY {
            None
        } else {
            Some(count(maximum)?)
        };
        if maximum.is_some_and(|maximum| maximum < minimum) {
            return Err(failure(NAME, "CharacterLimits must be in increasing order"));
        }
        Ok(Self { minimum, maximum })
    }

    fn validate(self, text: &str) -> BuiltinResult<()> {
        let count = text.encode_utf16().count();
        if count < self.minimum || self.maximum.is_some_and(|maximum| count > maximum) {
            Err(failure(NAME, "text length is outside CharacterLimits"))
        } else {
            Ok(())
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct NumericState {
    value: Option<f64>,
    bounds: NumericBounds,
    allow_empty: bool,
    round_fractional: bool,
    display_format: Option<String>,
    placeholder: String,
}

impl Default for NumericState {
    fn default() -> Self {
        Self {
            value: Some(0.0),
            bounds: NumericBounds {
                endpoints: [f64::NEG_INFINITY, f64::INFINITY],
                inclusive: [true; 2],
            },
            allow_empty: false,
            round_fractional: false,
            display_format: None,
            placeholder: String::new(),
        }
    }
}

impl NumericState {
    fn format(&self) -> &str {
        self.display_format
            .as_deref()
            .unwrap_or(DEFAULT_NUMERIC_FORMAT)
    }

    fn validate(&self, value: Option<f64>) -> BuiltinResult<Option<f64>> {
        match value {
            Some(value) if self.bounds.contains(value) => Ok(Some(value)),
            Some(_) => Err(failure(
                NAME,
                "numeric Value must be finite and within Limits",
            )),
            None if self.allow_empty => Ok(None),
            None => Err(failure(NAME, "empty numeric Value requires AllowEmpty")),
        }
    }

    fn validate_user_value(&self, value: Option<f64>) -> BuiltinResult<Option<f64>> {
        // A raw value outside Limits is rejected. Rounding a valid fraction
        // can exceed an endpoint, in which case the nearest admitted integer wins.
        match self.validate(value)? {
            Some(value) if self.round_fractional && value.fract() != 0.0 => {
                Ok(Some(self.bounds.round_to_integer(value)?))
            }
            value => Ok(value),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct NumericBounds {
    endpoints: [f64; 2],
    inclusive: [bool; 2],
}

impl NumericBounds {
    fn validate(self) -> BuiltinResult<()> {
        self.finite_range().map(|_| ())
    }

    fn finite_range(self) -> BuiltinResult<[f64; 2]> {
        let [lower, upper] = self.endpoints;
        let first = if self.inclusive[0] {
            lower.max(f64::MIN)
        } else {
            lower.next_up()
        };
        let last = if self.inclusive[1] {
            upper.min(f64::MAX)
        } else {
            upper.next_down()
        };
        if first > last || !first.is_finite() || !last.is_finite() {
            Err(failure(NAME, "Limits must admit a finite numeric value"))
        } else {
            Ok([first, last])
        }
    }

    fn integer_range(self) -> BuiltinResult<[f64; 2]> {
        let [lower, upper] = self.finite_range()?;
        let [first, last] = [lower.ceil(), upper.floor()];
        if first > last {
            Err(failure(
                NAME,
                "RoundFractionalValues requires an integer inside Limits",
            ))
        } else {
            Ok([first, last])
        }
    }

    fn round_to_integer(self, value: f64) -> BuiltinResult<f64> {
        let [first, last] = self.integer_range()?;
        Ok(value.round().clamp(first, last))
    }

    fn contains(self, value: f64) -> bool {
        let [lower, upper] = self.endpoints;
        value.is_finite()
            && (value > lower || (self.inclusive[0] && value == lower))
            && (value < upper || (self.inclusive[1] && value == upper))
    }

    fn adjust_to_inclusive_endpoint(self, value: f64) -> BuiltinResult<f64> {
        if self.contains(value) {
            return Ok(value);
        }
        let [lower, upper] = self.endpoints;
        let candidate = value.clamp(lower, upper);
        if self.contains(candidate) {
            Ok(candidate)
        } else {
            // The reference explicitly demonstrates inclusive clamping. Do
            // not guess what MATLAB chooses when the endpoint is excluded.
            Err(failure(
                NAME,
                "provide an explicit Value inside the new exclusive limits",
            ))
        }
    }
}

fn bounded_line(text: &str) -> BuiltinResult<()> {
    if !AppEditorInputMode::SingleLine.accepts_text(text) {
        Err(failure(
            NAME,
            "expected bounded, single-line edit field text",
        ))
    } else {
        Ok(())
    }
}

fn scalar_line(value: &Value) -> BuiltinResult<String> {
    let text = language::text(value, MAX_APP_CONTROL_TEXT_BYTES, NAME)?;
    bounded_line(&text)?;
    Ok(text)
}

fn format_numeric_face(format: &str, value: f64) -> BuiltinResult<String> {
    let invalid = |source: RuntimeError| {
        plotting_error_with_source(NAME, "invalid bounded ValueDisplayFormat", source)
    };
    let format = decode_escape_sequences(NAME, format).map_err(invalid)?;
    let display =
        format_bounded_scalar_f64(&format, value, MAX_APP_CONTROL_TEXT_BYTES).map_err(invalid)?;
    bounded_line(&display)?;
    Ok(display)
}

fn is_empty_numeric(value: &Value) -> bool {
    matches!(value, Value::Tensor(tensor) if tensor.shape() == [0, 0] && tensor.validate_shape().is_ok())
}

pub(super) fn limit_pair(value: &Value) -> BuiltinResult<[f64; 2]> {
    let invalid = || {
        failure(
            NAME,
            "limits must be a two-element real numeric array without NaN",
        )
    };
    let Value::Tensor(tensor) = value else {
        return Err(invalid());
    };
    if !matches!(tensor.shape(), [1, 2] | [2, 1]) || tensor.validate_shape().is_err() {
        return Err(invalid());
    }
    let at = |index| {
        tensor
            .numeric_value_at(index)
            .map(NumericScalar::materialize_f64)
            .filter(|value| !value.is_nan())
            .ok_or_else(invalid)
    };
    Ok([at(0)?, at(1)?])
}
