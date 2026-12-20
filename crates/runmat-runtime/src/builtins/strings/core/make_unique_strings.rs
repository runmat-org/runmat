//! Assign distinct names in column-major order while reserving unedited names.
use crate::{build_runtime_error, BuiltinResult, RuntimeError};
use runmat_builtins::{
    BuiltinErrorDescriptor, MAKE_UNIQUE_STRINGS_DESCRIPTOR,
    MAKE_UNIQUE_STRINGS_ERROR_INTERNAL as INTERNAL,
    MAKE_UNIQUE_STRINGS_ERROR_INVALID_INPUT as INPUT,
    MAKE_UNIQUE_STRINGS_ERROR_INVALID_OPTION as OPTION, MAKE_UNIQUE_STRINGS_ERROR_TOO_MANY_OUTPUTS,
};
use runmat_value::{CellArray, CharArray, LogicalArray, StringArray, Value};
use std::collections::{HashMap, HashSet};
const NAME: &str = "matlab.lang.makeUniqueStrings";
fn error(d: &'static BuiltinErrorDescriptor) -> RuntimeError {
    let mut e = build_runtime_error(d.message).with_builtin(NAME);
    if let Some(id) = d.identifier {
        e = e.with_identifier(id);
    }
    e.build()
}
fn texts(v: &Value) -> BuiltinResult<(Vec<String>, Vec<usize>)> {
    let row = |v: &Value| match v {
        Value::CharArray(c) if c.is_text_row() || c.data().is_empty() => {
            runmat_value::decode_utf16_code_units(c.data()).map_err(|_| error(&INPUT))
        }
        _ => Err(error(&INPUT)),
    };
    let text = |s: &runmat_value::StringElement| {
        s.as_str().map(str::to_owned).ok_or_else(|| error(&INPUT))
    };
    Ok(match v {
        Value::Cell(a) => (
            a.iter_column_major()
                .map(row)
                .collect::<BuiltinResult<_>>()?,
            a.shape().to_vec(),
        ),
        Value::StringArray(a) => (
            a.data().iter().map(text).collect::<BuiltinResult<_>>()?,
            a.shape.to_vec(),
        ),
        Value::String(s) => (vec![text(s)?], vec![1, 1]),
        _ => (vec![row(v)?], vec![1, 1]),
    })
}
fn indices(v: &Value) -> BuiltinResult<Vec<usize>> {
    let positive = |x: f64| {
        if x > 0.0 && x.fract() == 0.0 && x < usize::MAX as f64 {
            Some(x as usize)
        } else {
            None
        }
    };
    let invalid = || error(&OPTION);
    match v {
        Value::Num(x) => Ok(vec![positive(*x).ok_or_else(invalid)?]),
        Value::Int(x) => Ok(vec![x
            .try_to_usize()
            .filter(|i| *i > 0)
            .ok_or_else(invalid)?]),
        Value::Tensor(a) => (0..a.len())
            .map(|i| {
                let x = a.numeric_value_at(i).ok_or_else(invalid)?;
                if let Some(n) = x.into_int_value() {
                    n.try_to_usize().filter(|j| *j > 0)
                } else {
                    positive(x.materialize_f64())
                }
                .ok_or_else(invalid)
            })
            .collect(),
        _ => Err(invalid()),
    }
}
fn prefix(s: &str, limit: usize) -> &str {
    let mut width = 0;
    for (pos, ch) in s.char_indices() {
        width += ch.len_utf16();
        if width > limit {
            return &s[..pos];
        }
    }
    s
}
fn unique(
    names: &mut [String],
    select: &[bool],
    mut used: HashSet<String>,
    limit: usize,
) -> BuiltinResult<Vec<u8>> {
    let mut changed = vec![0; names.len()];
    let mut suffixes = HashMap::new();
    // Reserve every distinct original before assigning suffixes. This keeps
    // later names such as x_1 intact when an earlier x occurs twice.
    for (name, edit) in names.iter().zip(select) {
        if !edit {
            used.insert(name.clone());
        }
    }
    let mut duplicates = Vec::new();
    for (i, name) in names.iter_mut().enumerate() {
        if !select[i] {
            continue;
        }
        let end = prefix(name, limit).len();
        if name.len() != end {
            changed[i] = 1;
            name.truncate(end)
        }
        if !used.insert(name.clone()) {
            duplicates.push(i);
        }
    }
    for i in duplicates {
        let next = suffixes.entry(names[i].clone()).or_insert(1usize);
        loop {
            let suffix = format!("_{next}");
            *next += 1;
            let keep = limit
                .checked_sub(suffix.len())
                .ok_or_else(|| error(&OPTION))?;
            let candidate = format!("{}{suffix}", prefix(&names[i], keep));
            if used.insert(candidate.clone()) {
                names[i] = candidate;
                changed[i] = 1;
                break;
            }
        }
    }
    Ok(changed)
}
#[runmat_macros::runtime_builtin(
    name = "matlab.lang.makeUniqueStrings",
    binding_variant = "default",
    builtin_path = "crate::builtins::strings::core::make_unique_strings"
)]
async fn make_unique_strings_builtin(
    input: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    crate::output_count::validate_bounded_outputs(
        &MAKE_UNIQUE_STRINGS_DESCRIPTOR,
        &MAKE_UNIQUE_STRINGS_ERROR_TOO_MANY_OUTPUTS,
        NAME,
    )?;
    if rest.len() > 2 {
        return Err(error(&OPTION));
    }
    let (mut names, shape) = texts(&input)?;
    let mut selected = vec![true; names.len()];
    let mut used = HashSet::new();
    if let Some(v) = rest.first() {
        match v {
            Value::CharArray(_) | Value::Cell(_) | Value::String(_) | Value::StringArray(_) => {
                used.extend(texts(v)?.0)
            }
            Value::Bool(x) if shape == [1, 1] => selected[0] = *x,
            Value::LogicalArray(a) if a.shape.to_vec() == shape => {
                for (dst, &src) in selected.iter_mut().zip(a.data.iter()) {
                    *dst = src != 0;
                }
            }
            _ => {
                selected.fill(false);
                for i in indices(v)? {
                    *selected.get_mut(i - 1).ok_or_else(|| error(&OPTION))? = true;
                }
            }
        }
    }
    let limit = if let Some(v) = rest.get(1) {
        let idx = indices(v)?;
        if idx.len() != 1 {
            return Err(error(&OPTION));
        }
        idx[0]
    } else {
        usize::MAX
    };
    let changed = unique(&mut names, &selected, used, limit)?;
    let internal = |_: String| error(&INTERNAL);
    let result = match input {
        Value::Cell(_) => Value::Cell(
            CellArray::from_column_major(
                names
                    .iter()
                    .map(|s| Value::CharArray(CharArray::new_row(s)))
                    .collect(),
                shape.clone(),
            )
            .map_err(|_| error(&INTERNAL))?,
        ),
        Value::StringArray(_) => {
            Value::StringArray(StringArray::new(names, shape.clone()).map_err(internal)?)
        }
        Value::String(_) => Value::string(names.remove(0)),
        _ => Value::CharArray(CharArray::new_row(&names[0])),
    };
    if let Some(count) = crate::output_count::current_output_count() {
        let flags = Value::LogicalArray(LogicalArray::new(changed, shape).map_err(internal)?);
        Ok(crate::output_count::output_list_with_padding(
            count,
            vec![result, flags],
        ))
    } else {
        Ok(result)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn preserves_reserved_names_and_checks_suffix_space() {
        let mut names = ["aa", "aa", "aa", "aa_1"].map(String::from);
        assert_eq!(
            unique(&mut names, &[true, true, false, true], HashSet::new(), 4).unwrap(),
            [1, 1, 0, 0]
        );
        assert_eq!(names, ["aa_2", "aa_3", "aa", "aa_1"]);
        assert!(unique(&mut names, &[true; 4], HashSet::new(), 1).is_err());
    }
}
