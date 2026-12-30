use crate::builtins::plotting::state::FigureHandle;
use crate::BuiltinResult;

use super::handles::{handle_from_string, handles_from_value, parse_string};

#[derive(Debug)]
pub(crate) enum CloseTarget {
    Number(FigureHandle),
    Receiver(crate::builtins::plotting::state::GraphicsPropertySelection),
}

impl CloseTarget {
    pub(crate) fn handle(&self) -> FigureHandle {
        match self {
            Self::Number(handle) => *handle,
            Self::Receiver(selection) => selection.figure_handle(),
        }
    }
}

#[derive(Debug)]
pub(crate) enum CloseAction {
    Current,
    Handles(Vec<CloseTarget>),
    All,
}

#[derive(Debug)]
pub enum FigureAction {
    Current,
    Handles(Vec<FigureHandle>),
    All,
}

pub fn parse_clf_action(
    args: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<(FigureAction, bool)> {
    if args.is_empty() {
        return Ok((FigureAction::Current, false));
    }
    let mut handles = Vec::new();
    let mut clear_all = false;
    let mut reset = false;
    for value in args {
        if let Some(text) = crate::builtins::common::validation::value_text_scalar_string(value) {
            let normalized = text.trim().to_ascii_lowercase();
            if normalized.is_empty() {
                continue;
            }
            match normalized.as_str() {
                "all" => {
                    clear_all = true;
                    continue;
                }
                "reset" => {
                    reset = true;
                    continue;
                }
                _ => {
                    handles.push(handle_from_string(&normalized, "clf")?);
                    continue;
                }
            }
        }
        handles.extend(handles_from_value(value, "clf")?);
    }
    if clear_all {
        Ok((FigureAction::All, reset))
    } else if handles.is_empty() {
        Ok((FigureAction::Current, reset))
    } else {
        Ok((FigureAction::Handles(handles), reset))
    }
}

#[cfg(test)]
pub(crate) fn parse_close_action(args: &[runmat_value::Value]) -> BuiltinResult<CloseAction> {
    parse_close_action_view(crate::call::FunctionArgumentView::from_slice(args))
}

pub(crate) fn parse_close_action_view(
    args: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<CloseAction> {
    if args.is_empty() {
        return Ok(CloseAction::Current);
    }
    let mut handles = Vec::new();
    let mut close_all = false;
    let mut explicit_figures = false;
    for value in args {
        if matches!(
            value,
            runmat_value::Value::HandleObject(_) | runmat_value::Value::ObjectArray(_)
        ) {
            let figures = match value {
                runmat_value::Value::ObjectArray(array)
                    if array.class_name().is(runmat_types::standard::FIGURE) =>
                {
                    array.data()
                }
                _ => std::slice::from_ref(value),
            };
            explicit_figures = true;
            for figure in figures {
                let invalid = || {
                    crate::builtins::plotting::plotting_error("close", "target must be a Figure")
                };
                let selection = crate::builtins::plotting::properties::select_graphics_property(
                    figure, "close",
                )?
                .ok_or_else(invalid)?;
                if !matches!(
                    selection.receiver().kind(),
                    runmat_value::GraphicsReceiverKind::Figure { .. }
                ) {
                    return Err(invalid());
                }
                handles.push(CloseTarget::Receiver(selection));
            }
            continue;
        }
        if let Some(text) = parse_string(value).map_err(|source| {
            crate::builtins::plotting::plotting_error_with_source(
                "close",
                source.to_string(),
                source,
            )
        })? {
            let normalized = text.trim().to_ascii_lowercase();
            if normalized.is_empty() {
                continue;
            }
            if matches!(normalized.as_str(), "all" | "force" | "force all") {
                close_all = true;
                continue;
            }
            if normalized == "current" {
                continue;
            }
            handles.push(CloseTarget::Number(handle_from_string(
                &normalized,
                "close",
            )?));
            continue;
        }
        handles.extend(
            handles_from_value(value, "close")?
                .into_iter()
                .map(CloseTarget::Number),
        );
    }
    if close_all {
        Ok(CloseAction::All)
    } else if handles.is_empty() && !explicit_figures {
        Ok(CloseAction::Current)
    } else {
        Ok(CloseAction::Handles(handles))
    }
}
