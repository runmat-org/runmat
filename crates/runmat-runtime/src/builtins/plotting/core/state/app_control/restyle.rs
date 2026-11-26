//! Classic uicontrol Style after creation (R2026a UIControl properties:
//! Style). A uicontrol keeps String, Value, Min, Max, SliderStep, ListboxTop
//! and Callback across styles. Each value moves to the owner the new style
//! reads: Value to the toggle kind, the choice state or the classic range;
//! SliderStep and ListboxTop to the choice state or the range; edit text to
//! the edit-field owner; the Callback to the callback queue under the new
//! style's role, or to the control itself for 'text', which has no role.

use super::activation::{self, PreparedAction};
use super::*;
use crate::call::FunctionArgumentView;
use runmat_plot::plots::app_control::{AppChoiceState, AppEditorInputMode};

pub(super) struct Restyle {
    from: AppControlKind,
    next: AppControlKind,
    /// The authored String, laid out again for the new style.
    authored: Option<Value>,
    /// The registration the new style needs when its callback role differs:
    /// the old role to clear and the prepared new one (none for a style
    /// without a value change and without a Callback).
    callback: Option<(Option<GraphicsCallbackKind>, Option<PreparedAction>)>,
    /// The Callback a 'text' control holds unregistered after the change
    /// (`None` inside: none held). Absent when the hold does not change.
    parked: Option<Option<callbacks::PlotCallableToken>>,
}

impl Restyle {
    /// Read the requested Style and prepare everything that can fail before
    /// the frame changes.
    pub(super) fn prepare(
        runtime: &RuntimeContext,
        selection: &GraphicsPropertySelection,
        args: FunctionArgumentView<'_>,
        name: &'static str,
    ) -> BuiltinResult<Option<Self>> {
        let Some(next) = classic::requested_style(args, name)? else {
            return Ok(None);
        };
        let (from, authored, token, grouped) = {
            let guard = registry();
            let state = selection
                .validate(&guard)
                .map_err(|error| map_figure_error(name, error))?;
            let slot = owned_slot(runtime, selection, state, name)?;
            let entry = &state.app_controls[&slot];
            let frames = state.figure.app_control_frames();
            let frame = frames
                .iter()
                .find(|frame| frame.slot == slot)
                .ok_or_else(|| failure(name, "control retired"))?;
            let grouped = [frame.kind, next]
                .into_iter()
                .any(|kind| radio_group::group_slot(frames, kind, frame.parent_slot).is_some());
            (
                frame.kind,
                entry.properties.text.clone(),
                entry
                    .action
                    .as_ref()
                    .and_then(|action| action.token.clone())
                    .or_else(|| entry.properties.parked_callback.clone()),
                grouped,
            )
        };
        if classic::style_name(from) == classic::style_name(next) {
            return Ok(None);
        }
        if grouped {
            return Err(failure(
                name,
                "a classic radio or toggle in a ButtonGroup keeps its Style",
            ));
        }
        let names = |property: &str| {
            args.chunks_exact(2).any(|pair| {
                language::text(&pair[0], 32, name)
                    .is_ok_and(|key| key.eq_ignore_ascii_case(property))
            })
        };
        if names("Callback") {
            return Err(failure(name, "assign a callback property separately"));
        }
        // A String in the same call replaces the authored one.
        let authored = authored
            .filter(|_| !names("String"))
            .map(|value| {
                value
                    .resolve_in_context(Some(runtime))
                    .ok_or_else(|| failure(name, "control String belongs to a retired runtime"))
            })
            .transpose()?;
        let callback = token
            .as_ref()
            .map(|token| token.resolve_in_context(runtime))
            .transpose()?;
        if let Some(callback) = &callback {
            classic::validate_callback(next, callback, name)?;
        }
        let (old_role, new_role) = (classic::callback_role(from), classic::callback_role(next));
        // 'text' holds the Callback with no role; a clickable style
        // registers it again.
        let parked = (old_role.is_none() != new_role.is_none())
            .then(|| token.filter(|_| new_role.is_none()));
        let callback = if old_role == new_role {
            None
        } else {
            let action = match new_role {
                Some(role) => activation::prepare_role(runtime, role, callback.as_ref(), name)?,
                None => None,
            };
            Some((old_role, action))
        };
        Ok(Some(Self {
            from,
            next,
            authored,
            callback,
            parked,
        }))
    }

    /// Move the language values into the owners the new style reads.
    pub(super) fn apply(
        &self,
        frame: &mut AppControlFrame,
        range: &mut classic::ControlRange,
        name: &'static str,
    ) -> BuiltinResult<()> {
        let mut selected = None;
        let value = match frame.choice.take() {
            Some(AppChoiceState::Slider { value, step, .. }) => {
                range.slider_step = step;
                value
            }
            Some(AppChoiceState::List {
                selected: indices,
                top,
                ..
            }) => {
                range.listbox_top = top;
                let first = indices.first().map(|&index| f64::from(index) + 1.0);
                selected = Some(indices);
                first.unwrap_or(range.stored_value)
            }
            None => match frame.kind.value() {
                Some(checked) => range.value(checked),
                None => range.stored_value,
            },
        };
        range.stored_value = value;
        frame.kind = match self.next.value() {
            Some(_) => self
                .next
                .with_value(value == range.max)
                .expect("toggle style"),
            None => self.next,
        };
        frame.choice = AppChoiceState::defaults(self.next);
        // An alignment still at the old style's default takes the new one's,
        // as a control created with the new style has.
        if frame.alignment == AppControlFrame::defaults(0, self.from).alignment {
            frame.alignment = AppControlFrame::defaults(0, self.next).alignment;
        }
        choice::set_slider_step(frame, range.slider_step);
        choice::set_listbox_top(frame, range.listbox_top);
        match frame.choice.as_mut() {
            Some(AppChoiceState::Slider { value: current, .. }) => *current = value,
            Some(AppChoiceState::List {
                selected: current, ..
            }) => {
                *current = selected.unwrap_or_else(|| {
                    if value >= 1.0 && value.fract() == 0.0 && value <= f64::from(u32::MAX) {
                        vec![value as u32 - 1]
                    } else {
                        Vec::new()
                    }
                })
            }
            None => {}
        }
        frame.editor_input = if self.next == AppControlKind::TextEditField {
            classic::editor_mode(range)
        } else {
            AppEditorInputMode::SingleLine
        };
        frame.placeholder.clear();
        match &self.authored {
            Some(value) => {
                if !choice::set_items(frame, value, name)? {
                    frame.text = classic::display_string(self.next, value, name)?;
                }
            }
            None => frame.text.clear(),
        }
        if self.next == AppControlKind::TextEditField {
            frame.text =
                edit_field::EditFieldState::classic_text(&frame.text, frame.editor_input, name)?
                    .display()?;
        }
        choice::sync_range(frame, *range);
        Ok(())
    }

    /// The edit-field owner holds an edit control's text: create its state
    /// when the control becomes an edit control, retire it when it stops
    /// being one.
    pub(super) fn edit_field(
        &self,
        frame: &mut AppControlFrame,
        edited: Option<edit_field::EditFieldState>,
        name: &'static str,
    ) -> BuiltinResult<(Option<edit_field::EditFieldState>, bool)> {
        if self.next == AppControlKind::TextEditField {
            let state = match edited {
                Some(state) => state,
                None => {
                    edit_field::EditFieldState::classic_text(&frame.text, frame.editor_input, name)?
                }
            };
            return Ok((Some(state), false));
        }
        Ok((edited, self.from == AppControlKind::TextEditField))
    }

    /// Register the Callback under the new style's role after the frame
    /// changed, and clear the old role's registration. Returns whether the
    /// registration changed.
    pub(super) fn register(
        self,
        runtime: &RuntimeContext,
        selection: &GraphicsPropertySelection,
        name: &'static str,
    ) -> BuiltinResult<bool> {
        if let Some(parked) = self.parked {
            activation::park(runtime, selection, parked, name)?;
        }
        let Some((old_role, action)) = self.callback else {
            return Ok(false);
        };
        match (action, old_role) {
            (Some(action), old_role) => {
                activation::install(runtime, selection.receiver().clone(), action, name)?;
                let queue = runtime
                    .service_ports()
                    .graphics_callback_queue()
                    .and_then(|queue| queue.upgrade());
                if let (Some(old_role), Some(queue)) = (old_role, queue) {
                    queue.clear_graphics_property_response(selection.receiver(), old_role);
                }
                Ok(true)
            }
            (None, Some(old_role)) => {
                activation::clear_action(runtime, selection, old_role, name).map(|()| true)
            }
            (None, None) => Ok(false),
        }
    }
}
