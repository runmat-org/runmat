use crate::object::handle_validity::graphics_handle_lease;
use runmat_builtins::RelationalOperator;
use runmat_value::Value;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RuntimeIdentity {
    Handle { address: usize, epoch: usize },
    Listener(u64),
}

pub(super) fn compare(lhs: &Value, rhs: &Value, operator: RelationalOperator) -> Option<Value> {
    if !operator.is_equality() {
        return None;
    }
    if let Some(equal) = graphics_equal(lhs, rhs) {
        return Some(Value::Bool(apply(operator, equal)));
    }
    match (identity(lhs), identity(rhs)) {
        (Some(lhs), Some(rhs)) => Some(Value::Bool(apply(operator, lhs == rhs))),
        (Some(_), None) | (None, Some(_)) => Some(Value::Bool(apply(operator, false))),
        (None, None) => None,
    }
}

pub(in crate::builtins::logical::rel) fn graphics_equal(lhs: &Value, rhs: &Value) -> Option<bool> {
    let read = |value: &Value| match value {
        Value::HandleObject(handle) => graphics_handle_lease(handle),
        _ => None,
    };
    match (read(lhs), read(rhs)) {
        (Some(left), Some(right)) => Some(left.shares_lease(&right)),
        (Some(_), None) | (None, Some(_)) => Some(false),
        (None, None) => None,
    }
}

/// Compare issued graphics objects elementwise, including mixed chart and
/// decoration arrays. Numerical aliases never participate in lease equality.
pub(super) fn compare_arrays(
    lhs: &Value,
    rhs: &Value,
    operator: RelationalOperator,
) -> Option<crate::BuiltinResult<Value>> {
    use super::{runtime_error, ComparisonError};
    use crate::builtins::common::broadcast::BroadcastPlan;
    use runmat_value::LogicalArray;
    if !operator.is_equality()
        || !(matches!(lhs, Value::ObjectArray(_)) || matches!(rhs, Value::ObjectArray(_)))
    {
        return None;
    }
    fn parts(v: &Value) -> Option<(&[Value], &[usize])> {
        let graphics =
            |v: &Value| matches!(v,Value::HandleObject(h) if graphics_handle_lease(h).is_some());
        match v {
            Value::ObjectArray(a) if !a.data().is_empty() && a.data().iter().all(graphics) => {
                Some((a.data(), a.shape()))
            }
            _ if graphics(v) => Some((std::slice::from_ref(v), &[1, 1])),
            _ => None,
        }
    }
    let (left, ls) = parts(lhs)?;
    let (right, rs) = parts(rhs)?;
    let Ok(plan) = BroadcastPlan::new(ls, rs) else {
        return Some(Err(runtime_error(operator, ComparisonError::SizeMismatch)));
    };
    let mut data = vec![0u8; plan.len()];
    for (out, i, j) in plan.iter() {
        data[out] = u8::from(apply(operator, graphics_equal(&left[i], &right[j])?));
    }
    Some(
        LogicalArray::new(data, plan.output_shape().to_vec())
            .map(Value::LogicalArray)
            .map_err(|_| runtime_error(operator, ComparisonError::InvalidInput)),
    )
}

fn identity(value: &Value) -> Option<RuntimeIdentity> {
    match value {
        Value::HandleObject(handle) => Some(RuntimeIdentity::Handle {
            address: handle.target.addr(),
            epoch: handle.target.epoch(),
        }),
        Value::Listener(listener) => Some(RuntimeIdentity::Listener(listener.id)),
        _ => None,
    }
}

fn apply(operator: RelationalOperator, equal: bool) -> bool {
    match operator {
        RelationalOperator::Equal => equal,
        RelationalOperator::NotEqual => !equal,
        _ => unreachable!("identity comparison only supports equality operators"),
    }
}
