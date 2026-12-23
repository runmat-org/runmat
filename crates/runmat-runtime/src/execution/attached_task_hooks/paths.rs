//! Shared project-path arguments for selected native attachments.

use super::{MAX_GRAPH_ATTACHMENT_PATHS, MAX_GRAPH_ATTACHMENT_PATH_BYTES};
use crate::{context::RuntimeContext, RuntimeError};
use runmat_value::Value;
use std::path::PathBuf;

#[derive(Clone, Copy)]
pub enum AttachmentCaller {
    Batch,
    Pool,
}

pub fn pinned_attachment_paths(
    value: &Value,
    runtime: &RuntimeContext,
    caller: AttachmentCaller,
) -> Result<Vec<PathBuf>, RuntimeError> {
    paths(value, caller, || {
        crate::context::host_allocation::require_unbounded_workspace(
            Some(runtime),
            caller.builtin(),
            "AttachedFiles path capture needs unrestricted workspace",
        )
    })
}

fn paths(
    value: &Value,
    caller: AttachmentCaller,
    admit: impl FnOnce() -> Result<(), RuntimeError>,
) -> Result<Vec<PathBuf>, RuntimeError> {
    let invalid = || caller.invalid();
    match value {
        Value::Cell(cell) => {
            cell.validate_layout().map_err(|_| invalid())?;
            bounded_vector(cell.shape(), cell.data().len(), caller)?;
            if cell.data().is_empty() {
                return Ok(Vec::new());
            }
            admit()?;
            cell.data()
                .iter()
                .map(|value| scalar_path(value, caller))
                .collect()
        }
        Value::StringArray(array) => {
            array.validate_layout().map_err(|_| invalid())?;
            bounded_vector(array.shape(), array.data().len(), caller)?;
            if array.data().is_empty() {
                return Ok(Vec::new());
            }
            admit()?;
            array
                .data()
                .iter()
                .map(|value| text_path(value.as_str(), caller))
                .collect()
        }
        Value::String(_) | Value::CharArray(_) => {
            admit()?;
            scalar_path(value, caller).map(|path| vec![path])
        }
        _ => Err(invalid()),
    }
}

fn bounded_vector(
    shape: &[usize],
    len: usize,
    caller: AttachmentCaller,
) -> Result<(), RuntimeError> {
    if len <= MAX_GRAPH_ATTACHMENT_PATHS
        && shape.iter().skip(2).all(|&extent| extent == 1)
        && (len == 0 || shape.iter().take(2).filter(|&&extent| extent > 1).count() <= 1)
    {
        Ok(())
    } else {
        Err(caller.invalid())
    }
}

fn scalar_path(value: &Value, caller: AttachmentCaller) -> Result<PathBuf, RuntimeError> {
    let invalid = || caller.invalid();
    match value {
        Value::String(text) => text_path(text.as_str(), caller),
        Value::StringArray(array) if array.validate_layout().is_ok() => match array.data() {
            [text] => text_path(text.as_str(), caller),
            _ => Err(invalid()),
        },
        Value::CharArray(chars)
            if chars.rows == 1
                && chars.validate_layout().is_ok()
                && chars.shape.iter().skip(2).all(|&extent| extent == 1)
                && chars.data().len() <= MAX_GRAPH_ATTACHMENT_PATH_BYTES =>
        {
            let text = std::char::decode_utf16(chars.data().iter().map(|unit| unit.raw()))
                .collect::<Result<String, _>>()
                .map_err(|_| invalid())?;
            checked_text(Some(&text), caller)?;
            Ok(PathBuf::from(text))
        }
        _ => Err(invalid()),
    }
}

fn text_path(text: Option<&str>, caller: AttachmentCaller) -> Result<PathBuf, RuntimeError> {
    checked_text(text, caller).map(PathBuf::from)
}

fn checked_text(text: Option<&str>, caller: AttachmentCaller) -> Result<&str, RuntimeError> {
    text.filter(|path| {
        !path.is_empty() && path.len() <= MAX_GRAPH_ATTACHMENT_PATH_BYTES && !path.contains('\0')
    })
    .ok_or_else(|| caller.invalid())
}

impl AttachmentCaller {
    const fn builtin(self) -> &'static str {
        match self {
            Self::Batch => "batch",
            Self::Pool => "parpool",
        }
    }

    fn invalid(self) -> RuntimeError {
        let identifier = match self {
            Self::Batch => "RunMat:batch:InvalidAttachedFiles",
            Self::Pool => "RunMat:parpool:InvalidAttachedFiles",
        };
        crate::runtime_error::semantic_error(
            identifier,
            format!("{} AttachedFiles accepts scalar text or a vector of up to 64 nonmissing project paths", self.builtin()),
        )
    }
}

#[cfg(test)]
mod tests;
