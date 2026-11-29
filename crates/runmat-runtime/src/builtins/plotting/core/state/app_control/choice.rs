//! Classic uicontrol slider, list box and pop-up menu state (R2026a
//! uicontrol properties page: Style, Value, String, Min, Max, SliderStep,
//! ListboxTop). The selected frame's [`AppChoiceState`] is the single owner;
//! language reads and writes, and every host gesture, go through here.

use super::Tensor;
use super::{classic::ControlRange, failure, label_text, AppControlFrame, BuiltinResult, Value};
use runmat_plot::plots::app_control::{AppChoiceState, MAX_APP_CHOICE_ITEMS};
use runmat_value::GraphicsAppControlChoice;

fn list_parts(
    frame: &mut AppControlFrame,
) -> Option<(&mut Vec<String>, &mut Vec<u32>, &mut u32, bool)> {
    match frame.choice.as_mut()? {
        AppChoiceState::List {
            items,
            selected,
            top,
            multiselect,
        } => Some((items, selected, top, *multiselect)),
        AppChoiceState::Slider { .. } => None,
    }
}

/// String: replace the items. The language property keeps the authored value.
pub(super) fn set_items(
    frame: &mut AppControlFrame,
    value: &Value,
    name: &'static str,
) -> BuiltinResult<bool> {
    let Some((items, ..)) = list_parts(frame) else {
        return Ok(false);
    };
    let next = label_text::items(value, name)?;
    if next.len() > MAX_APP_CHOICE_ITEMS {
        return Err(failure(name, "too many list items"));
    }
    *items = next;
    frame.text = match &frame.choice {
        Some(AppChoiceState::List { items, .. }) => items.join("\n"),
        _ => unreachable!("list state checked above"),
    };
    Ok(true)
}

fn finite_scalar(value: &Value, property: &str, name: &'static str) -> BuiltinResult<f64> {
    let number = super::language::number(value, name)?;
    if !number.is_finite() {
        return Err(failure(name, format!("{property} must be a finite scalar")));
    }
    Ok(number)
}

fn numeric_vector(value: &Value, name: &'static str) -> BuiltinResult<Vec<f64>> {
    match value {
        Value::Tensor(tensor) => {
            let shape = tensor.shape();
            let vector =
                shape.len() <= 2 && shape.iter().filter(|&&extent| extent > 1).count() <= 1;
            if !vector || tensor.validate_shape().is_err() || tensor.len() > MAX_APP_CHOICE_ITEMS {
                return Err(failure(name, "Value must be a vector of indices"));
            }
            (0..tensor.len())
                .map(|index| {
                    tensor
                        .numeric_value_at(index)
                        .map(runmat_value::NumericScalar::materialize_f64)
                        .ok_or_else(|| failure(name, "Value must be numeric"))
                })
                .collect()
        }
        Value::Bool(value) => Ok(vec![f64::from(u8::from(*value))]),
        value => Ok(vec![super::language::number(value, name)?]),
    }
}

/// Value: a slider value, or one-based item indices of a list box or
/// pop-up menu. Values that make the control unrenderable are kept; the
/// control is not drawn until its properties are consistent again.
pub(super) fn set_value(
    frame: &mut AppControlFrame,
    value: &Value,
    name: &'static str,
) -> BuiltinResult<()> {
    match frame.choice.as_mut() {
        Some(AppChoiceState::Slider { value: current, .. }) => {
            *current = finite_scalar(value, "Value", name)?;
            Ok(())
        }
        Some(AppChoiceState::List { selected, .. }) => {
            let indices = numeric_vector(value, name)?;
            if indices.len() > MAX_APP_CHOICE_ITEMS {
                return Err(failure(name, "too many selected items"));
            }
            let mut next = Vec::with_capacity(indices.len());
            for index in indices {
                if !(index.is_finite() && index >= 1.0 && index.fract() == 0.0)
                    || index > f64::from(u32::MAX)
                {
                    return Err(failure(name, "Value must contain positive integer indices"));
                }
                next.push(index as u32 - 1);
            }
            *selected = next;
            Ok(())
        }
        None => Err(failure(name, "this control has no choice Value")),
    }
}

pub(super) fn value(frame: &AppControlFrame) -> Option<Value> {
    Some(match frame.choice.as_ref()? {
        AppChoiceState::Slider { value, .. } => Value::Num(*value),
        AppChoiceState::List { selected, .. } if selected.is_empty() => {
            Value::Tensor(Tensor::zeros(vec![0, 0]))
        }
        AppChoiceState::List { selected, .. } => Value::Tensor(
            Tensor::new(
                selected
                    .iter()
                    .map(|&index| f64::from(index) + 1.0)
                    .collect(),
                vec![1, selected.len()],
            )
            .expect("bounded index row"),
        ),
    })
}

/// Min and Max: a slider's range and a list box's selection mode.
pub(super) fn sync_range(frame: &mut AppControlFrame, range: ControlRange) {
    match frame.choice.as_mut() {
        Some(AppChoiceState::Slider { min, max, .. }) => {
            *min = range.min;
            *max = range.max;
        }
        Some(AppChoiceState::List { multiselect, .. }) => {
            *multiselect = range.max - range.min > 1.0;
        }
        None => {}
    }
}

/// SliderStep `[minor major]`: fractions of the slider range, each greater
/// than 1e-6, with minor <= major.
pub(super) fn parse_slider_step(value: &Value, name: &'static str) -> BuiltinResult<[f64; 2]> {
    let parts = numeric_vector(value, name)?;
    let [minor, major] = parts[..] else {
        return Err(failure(
            name,
            "SliderStep must be a two-element vector [minor major]",
        ));
    };
    if !(minor.is_finite() && major.is_finite() && minor > 1e-6 && major > 1e-6 && minor <= major) {
        return Err(failure(
            name,
            "SliderStep steps must be greater than 1e-6 with minor <= major",
        ));
    }
    Ok([minor, major])
}

/// A slider's SliderStep lives in its choice state. Other styles keep the
/// language value in their classic properties; this returns false for them.
pub(super) fn set_slider_step(frame: &mut AppControlFrame, step: [f64; 2]) -> bool {
    let Some(AppChoiceState::Slider { step: current, .. }) = frame.choice.as_mut() else {
        return false;
    };
    *current = step;
    true
}

pub(super) fn slider_step(frame: &AppControlFrame) -> Option<Value> {
    match frame.choice.as_ref()? {
        AppChoiceState::Slider { step, .. } => Some(Value::Tensor(
            Tensor::new(step.to_vec(), vec![1, 2]).expect("two-element row"),
        )),
        AppChoiceState::List { .. } => None,
    }
}

/// ListboxTop: one-based; noninteger values are fixed to the next lowest
/// integer. Returns the zero-based first row.
pub(super) fn parse_listbox_top(value: &Value, name: &'static str) -> BuiltinResult<u32> {
    let next = finite_scalar(value, "ListboxTop", name)?.floor();
    if !(1.0..=f64::from(u32::MAX)).contains(&next) {
        return Err(failure(name, "ListboxTop must be at least 1"));
    }
    Ok(next as u32 - 1)
}

/// A list box or pop-up menu keeps ListboxTop in its choice state, where the
/// wheel also writes it. Other styles keep the language value in their
/// classic properties; this returns false for them.
pub(super) fn set_listbox_top(frame: &mut AppControlFrame, first: u32) -> bool {
    let Some((_, _, top, _)) = list_parts(frame) else {
        return false;
    };
    *top = first;
    true
}

pub(super) fn listbox_top(frame: &AppControlFrame) -> Option<Value> {
    match frame.choice.as_ref()? {
        AppChoiceState::List { top, .. } => Some(Value::Num(f64::from(*top) + 1.0)),
        AppChoiceState::Slider { .. } => None,
    }
}

/// Apply a painted gesture to the current state. The host computed the
/// choice from the frame it presented; the current state decides the result.
/// Returns whether the gesture runs the Callback (a wheel scroll only moves
/// ListboxTop), or `None` when the program changed the control after that
/// frame so the gesture no longer applies (the control is no longer drawn,
/// the item is gone, or the style changed). Stale input is dropped with no
/// change and no Callback, as it is for a control deleted after the gesture.
pub(super) fn apply_gesture(
    frame: &mut AppControlFrame,
    choice: GraphicsAppControlChoice,
) -> Option<bool> {
    let kind = frame.kind;
    let state = frame
        .choice
        .as_mut()
        .filter(|state| state.renderable(kind))?;
    match (state, choice) {
        (
            AppChoiceState::Slider {
                value, min, max, ..
            },
            GraphicsAppControlChoice::SliderFraction(fraction),
        ) if fraction.is_finite() => {
            *value = (*min + fraction.clamp(0.0, 1.0) * (*max - *min)).clamp(*min, *max);
        }
        (
            AppChoiceState::Slider {
                value,
                min,
                max,
                step,
            },
            GraphicsAppControlChoice::SliderStep { increase, major },
        ) => {
            let delta = step[usize::from(major)] * (*max - *min);
            let next = if increase {
                *value + delta
            } else {
                *value - delta
            };
            *value = next.clamp(*min, *max);
        }
        (
            AppChoiceState::List {
                items,
                selected,
                multiselect,
                ..
            },
            GraphicsAppControlChoice::Item {
                index,
                toggle,
                extend,
            },
        ) if (index as usize) < items.len() => {
            if kind == runmat_plot::plots::app_control::AppControlKind::ListBox && *multiselect {
                if toggle {
                    if let Some(at) = selected.iter().position(|&item| item == index) {
                        selected.remove(at);
                    } else {
                        selected.push(index);
                        selected.sort_unstable();
                    }
                    return Some(true);
                }
                if extend {
                    let anchor = selected.first().copied().unwrap_or(index);
                    *selected = (anchor.min(index)..=anchor.max(index)).collect();
                    return Some(true);
                }
            }
            *selected = vec![index];
        }
        (AppChoiceState::List { items, top, .. }, GraphicsAppControlChoice::ListTop(first))
            if kind == runmat_plot::plots::app_control::AppControlKind::ListBox
                && (first as usize) < items.len() =>
        {
            *top = first;
            return Some(false);
        }
        _ => return None,
    }
    Some(true)
}
