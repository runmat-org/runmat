//! Enumeration summaries count each member in declaration order (R2026a).
use super::*;
use runmat_types::ClassIdentity;

fn member(value: &Value) -> Option<(&ClassIdentity, &str)> {
    match value {
        Value::Object(object) => crate::object::resolve::enumeration_member_name(object)
            .map(|name| (object.class_name(), name)),
        _ => None,
    }
}

fn class(value: &Value) -> Option<&ClassIdentity> {
    match value {
        Value::Object(_) => member(value).map(|(class, _)| class),
        Value::ObjectArray(array) => Some(array.class_name()),
        _ => None,
    }
}

pub(super) fn is_enumeration(value: &Value) -> bool {
    let Some(class) = class(value) else {
        return false;
    };
    let declared = crate::class_registry::class_enumeration_members(class).is_some();
    match value {
        Value::Object(_) => declared,
        Value::ObjectArray(array) => {
            declared && array.data().iter().all(|item| member(item).is_some())
        }
        _ => false,
    }
}

/// `Members` is a column of the class's members and `Counts` holds how many
/// elements equal each member along the operating dimension.
pub(super) async fn counts(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    axis: &Value,
    display: bool,
) -> BuiltinResult<Vec<SummaryField>> {
    workspace(runtime)?;
    let class = class(value).expect("enumeration admission").clone();
    let members = crate::class_registry::class_enumeration_members(&class)
        .ok_or_else(|| invalid("enumeration class has no declared members"))?;
    let (elements, shape): (Vec<&Value>, Vec<usize>) = match value {
        Value::ObjectArray(array) => (array.data().iter().collect(), array.shape().to_vec()),
        value => (vec![value], vec![1, 1]),
    };
    let mut rows = Vec::with_capacity(members.len());
    let mut labels = Vec::with_capacity(members.len());
    for name in &members {
        workspace(runtime)?;
        let mask = elements
            .iter()
            .map(|element| u8::from(member(element).is_some_and(|(_, item)| item == name)))
            .collect();
        let mask = Value::LogicalArray(
            runmat_value::LogicalArray::new(mask, shape.clone()).map_err(invalid)?,
        );
        let count = call(runtime, "sum", &[mask, axis.clone()]).await?;
        let instance = crate::object::resolve::enumeration_value_in(runtime, &class, name)?;
        rows.push((Value::string(name.clone()), count));
        labels.push(instance.value().clone());
    }
    let placeholders = vec![Value::Num(0.0); rows.len()];
    let mut fields =
        categorical::publish_counts(runtime, "Members", placeholders, rows, axis, display).await?;
    if !display {
        // Members is an enumeration column, not a cell array of names.
        let column = runmat_value::ObjectArray::new(class, labels, vec![members.len(), 1])
            .map_err(invalid)?;
        fields[0].1 = RootedValue::in_optional_context(Value::ObjectArray(column), runtime)?;
    }
    Ok(fields)
}
