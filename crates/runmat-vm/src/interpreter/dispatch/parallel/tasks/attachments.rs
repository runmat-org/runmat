//! Project-path arguments for the selected native task-hook capture service.

use runmat_runtime::{
    context::RuntimeContext, execution::MAX_EXPLICIT_TASK_HOOK_PATH_BYTES, RuntimeError,
};
use runmat_value::Value;
use std::path::PathBuf;

const MAX_HOOKS: usize = 2;

pub(super) fn pinned_hook_paths(
    value: &Value,
    runtime: &RuntimeContext,
) -> Result<Vec<PathBuf>, RuntimeError> {
    runmat_runtime::context::host_allocation::require_unbounded_workspace(
        Some(runtime),
        "batch",
        "AttachedFiles path capture needs unrestricted workspace",
    )?;
    paths(value)
}

fn paths(value: &Value) -> Result<Vec<PathBuf>, RuntimeError> {
    match value {
        Value::Cell(cell) => {
            cell.validate_layout().map_err(|_| invalid())?;
            bounded_vector(cell.shape(), cell.data().len())?;
            cell.data().iter().map(scalar_path).collect()
        }
        Value::StringArray(array) => {
            array.validate_layout().map_err(|_| invalid())?;
            bounded_vector(array.shape(), array.data().len())?;
            array
                .data()
                .iter()
                .map(|value| text_path(value.as_str()))
                .collect()
        }
        value => scalar_path(value).map(|path| vec![path]),
    }
}

fn bounded_vector(shape: &[usize], len: usize) -> Result<(), RuntimeError> {
    if len <= MAX_HOOKS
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
        Value::CharArray(chars)
            if chars.rows == 1
                && chars.validate_layout().is_ok()
                && chars.shape.iter().skip(2).all(|&extent| extent == 1)
                && chars.data().len() <= MAX_EXPLICIT_TASK_HOOK_PATH_BYTES =>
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
        !path.is_empty() && path.len() <= MAX_EXPLICIT_TASK_HOOK_PATH_BYTES && !path.contains('\0')
    })
    .ok_or_else(invalid)
}

fn invalid() -> RuntimeError {
    crate::interpreter::errors::mex(
        "RunMat:batch:InvalidAttachedFiles",
        "batch AttachedFiles accepts up to two nonmissing text paths for explicit task hooks",
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_value::{CellArray, CharArray, StringArray};

    #[test]
    fn task_hook_inputs_keep_text_paths_and_reject_invalid_collections() {
        let startup = Value::CharArray(CharArray::new_row("workers/taskStartup.m"));
        let finish = Value::string("workers/taskFinish.m");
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
        assert_eq!(paths(&row).unwrap(), expected);
        assert_eq!(paths(&column).unwrap(), expected);
        assert_eq!(paths(&startup).unwrap(), expected[..1]);
        let empty = Value::Cell(CellArray::new(vec![], 0, 0).unwrap());
        assert!(paths(&empty).unwrap().is_empty());

        let too_many =
            Value::Cell(CellArray::new(vec![startup, finish.clone(), finish], 1, 3).unwrap());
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
                paths(&value).unwrap_err().identifier(),
                Some("RunMat:batch:InvalidAttachedFiles")
            );
        }
    }
}
