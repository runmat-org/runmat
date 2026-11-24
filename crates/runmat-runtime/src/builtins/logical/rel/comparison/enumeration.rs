//! Equality of enumeration members.
//!
//! MATLAB defines `==` and `~=` for enumeration members: two members are equal
//! when they are the same member of the same class, and a member equals a
//! character vector, string or cell array of character vectors that names it.
//! Arrays compare element by element with implicit expansion.
use runmat_types::ClassIdentity;
use runmat_value::{LogicalArray, Value};

use super::{runtime_error, ComparisonError, RelationalOperator};
use crate::builtins::common::broadcast::BroadcastPlan;

struct Operand<'a> {
    class: Option<&'a ClassIdentity>,
    names: Vec<Option<String>>,
    shape: Vec<usize>,
}

pub(super) fn compare(
    lhs: &Value,
    rhs: &Value,
    operator: RelationalOperator,
) -> Option<crate::BuiltinResult<Value>> {
    if !operator.is_equality() {
        return None;
    }
    let (lhs, rhs) = match (members(lhs), members(rhs)) {
        (None, None) => return None,
        (Some(lhs), Some(rhs)) => (lhs, rhs),
        (Some(lhs), None) => (lhs, texts(rhs)?),
        (None, Some(rhs)) => (texts(lhs)?, rhs),
    };
    let plan = match BroadcastPlan::new(&lhs.shape, &rhs.shape) {
        Ok(plan) => plan,
        Err(_) => return Some(Err(runtime_error(operator, ComparisonError::SizeMismatch))),
    };
    let same_class = match (lhs.class, rhs.class) {
        (Some(left), Some(right)) => left == right,
        _ => true,
    };
    let mut data = vec![0u8; plan.len()];
    for (out, left, right) in plan.iter() {
        let equal = same_class
            && matches!((&lhs.names[left], &rhs.names[right]), (Some(a), Some(b)) if a == b);
        data[out] = u8::from(match operator {
            RelationalOperator::Equal => equal,
            _ => !equal,
        });
    }
    if data.len() == 1 && plan.output_shape().iter().all(|&extent| extent == 1) {
        return Some(Ok(Value::Bool(data[0] != 0)));
    }
    Some(
        LogicalArray::new(data, plan.output_shape().to_vec())
            .map(Value::LogicalArray)
            .map_err(|_| runtime_error(operator, ComparisonError::InvalidInput)),
    )
}

fn member_name(value: &Value) -> Option<(&ClassIdentity, String)> {
    match value {
        Value::Object(object) => crate::object::resolve::enumeration_member_name(object)
            .map(|name| (object.class_name(), name.to_string())),
        _ => None,
    }
}

fn members(value: &Value) -> Option<Operand<'_>> {
    match value {
        Value::Object(_) => {
            let (class, name) = member_name(value)?;
            Some(Operand {
                class: Some(class),
                names: vec![Some(name)],
                shape: vec![1, 1],
            })
        }
        Value::ObjectArray(array) => {
            let names = array
                .data()
                .iter()
                .map(|element| {
                    member_name(element)
                        .filter(|(class, _)| *class == array.class_name())
                        .map(|(_, name)| Some(name))
                })
                .collect::<Option<Vec<_>>>()?;
            if names.is_empty() && !is_enumeration_class(array.class_name()) {
                return None;
            }
            Some(Operand {
                class: Some(array.class_name()),
                names,
                shape: array.shape().to_vec(),
            })
        }
        _ => None,
    }
}

fn is_enumeration_class(class: &ClassIdentity) -> bool {
    crate::class_registry::class_enumeration_members(class).is_some()
}

fn character_vector(chars: &runmat_value::CharArray) -> Option<String> {
    if chars.data().is_empty() {
        return Some(String::new());
    }
    chars.row_string()
}

fn texts(value: &Value) -> Option<Operand<'static>> {
    let (names, shape) = match value {
        Value::CharArray(chars) => (vec![Some(character_vector(chars)?)], vec![1, 1]),
        Value::String(text) => (vec![text.as_str().map(str::to_string)], vec![1, 1]),
        Value::StringArray(strings) => (
            strings
                .data()
                .iter()
                .map(|text| text.as_str().map(str::to_string))
                .collect(),
            strings.shape().to_vec(),
        ),
        Value::Cell(cells) => (
            cells
                .iter_column_major()
                .map(|element| match element {
                    Value::CharArray(chars) => character_vector(chars).map(Some),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()?,
            cells.shape().to_vec(),
        ),
        _ => return None,
    };
    Some(Operand {
        class: None,
        names,
        shape,
    })
}
