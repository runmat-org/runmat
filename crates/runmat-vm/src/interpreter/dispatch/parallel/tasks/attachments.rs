//! Project-path arguments for selected native Graph attachments.

use runmat_runtime::{
    context::RuntimeContext,
    execution::{MAX_GRAPH_ATTACHMENT_PATHS, MAX_GRAPH_ATTACHMENT_PATH_BYTES},
    RuntimeError,
};
use runmat_value::Value;
use std::path::PathBuf;

pub(super) fn pinned_paths(
    value: &Value,
    runtime: &RuntimeContext,
) -> Result<Vec<PathBuf>, RuntimeError> {
    paths(value, || {
        runmat_runtime::context::host_allocation::require_unbounded_workspace(
            Some(runtime),
            "batch",
            "AttachedFiles path capture needs unrestricted workspace",
        )
    })
}

fn paths(
    value: &Value,
    admit: impl FnOnce() -> Result<(), RuntimeError>,
) -> Result<Vec<PathBuf>, RuntimeError> {
    match value {
        Value::Cell(cell) => {
            cell.validate_layout().map_err(|_| invalid())?;
            bounded_vector(cell.shape(), cell.data().len())?;
            if cell.data().is_empty() {
                return Ok(Vec::new());
            }
            admit()?;
            cell.data().iter().map(scalar_path).collect()
        }
        Value::StringArray(array) => {
            array.validate_layout().map_err(|_| invalid())?;
            bounded_vector(array.shape(), array.data().len())?;
            if array.data().is_empty() {
                return Ok(Vec::new());
            }
            admit()?;
            array
                .data()
                .iter()
                .map(|value| text_path(value.as_str()))
                .collect()
        }
        Value::String(_) | Value::CharArray(_) => {
            admit()?;
            scalar_path(value).map(|path| vec![path])
        }
        _ => Err(invalid()),
    }
}

fn bounded_vector(shape: &[usize], len: usize) -> Result<(), RuntimeError> {
    if len <= MAX_GRAPH_ATTACHMENT_PATHS
        && shape.iter().skip(2).all(|&extent| extent == 1)
        && (len == 0 || shape.iter().take(2).filter(|&&extent| extent > 1).count() <= 1)
    {
        Ok(())
    } else {
        Err(invalid())
    }
}

fn scalar_path(value: &Value) -> Result<PathBuf, RuntimeError> {
    match value {
        Value::String(text) => text_path(text.as_str()),
        Value::StringArray(array) if array.validate_layout().is_ok() => match array.data() {
            [text] => text_path(text.as_str()),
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
            checked_text(Some(&text))?;
            Ok(PathBuf::from(text))
        }
        _ => Err(invalid()),
    }
}

fn text_path(text: Option<&str>) -> Result<PathBuf, RuntimeError> {
    checked_text(text).map(PathBuf::from)
}

fn checked_text(text: Option<&str>) -> Result<&str, RuntimeError> {
    text.filter(|path| {
        !path.is_empty() && path.len() <= MAX_GRAPH_ATTACHMENT_PATH_BYTES && !path.contains('\0')
    })
    .ok_or_else(invalid)
}

fn invalid() -> RuntimeError {
    crate::interpreter::errors::mex(
        "RunMat:batch:InvalidAttachedFiles",
        "batch AttachedFiles accepts scalar text or a vector of up to 64 nonmissing project paths",
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_value::{CellArray, CharArray, StringArray};

    #[test]
    fn task_hook_inputs_keep_text_paths_and_reject_invalid_collections() {
        let startup = Value::CharArray(CharArray::new_row("workers/taskStartup.m"));
        let finish = Value::StringArray(
            StringArray::new(vec!["workers/taskFinish.m".into()], vec![1, 1]).unwrap(),
        );
        let expected = [
            PathBuf::from("workers/taskStartup.m"),
            PathBuf::from("workers/taskFinish.m"),
        ];
        let row = Value::Cell(CellArray::new(vec![startup.clone(), finish.clone()], 1, 2).unwrap());
        let column = Value::StringArray(
            StringArray::new(
                vec![
                    "workers/taskStartup.m".into(),
                    "workers/taskFinish.m".into(),
                ],
                vec![2, 1],
            )
            .unwrap(),
        );
        let project = |value: &Value| paths(value, || Ok(()));
        assert_eq!(project(&row).unwrap(), expected);
        assert_eq!(project(&column).unwrap(), expected);
        assert_eq!(project(&startup).unwrap(), expected[..1]);
        let empty = Value::Cell(CellArray::new(vec![], 0, 0).unwrap());
        assert!(paths(&empty, || panic!(
            "empty attachments must not require allocation"
        ))
        .unwrap()
        .is_empty());
        let denied = paths(&row, || Err(invalid()));
        assert_eq!(
            denied.unwrap_err().identifier(),
            Some("RunMat:batch:InvalidAttachedFiles")
        );

        let count = MAX_GRAPH_ATTACHMENT_PATHS + 1;
        let too_many = Value::Cell(CellArray::new(vec![startup; count], 1, count).unwrap());
        let malformed =
            Value::CharArray(CharArray::from_code_units(vec![0xd800.into()], 1, 1).unwrap());
        for value in [
            too_many,
            malformed,
            Value::Num(42.),
            Value::string("bad\0path"),
            Value::string(""),
        ] {
            assert_eq!(
                project(&value).unwrap_err().identifier(),
                Some("RunMat:batch:InvalidAttachedFiles")
            );
        }
    }
}
