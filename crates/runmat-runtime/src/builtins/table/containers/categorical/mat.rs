//! Reconstruct typed categorical and nominal storage after MAT decoding.
use super::*;
use crate::{context::RuntimeContext, execution::RootedValue};

pub(crate) fn restore_categorical_mat(
    runtime: Option<&RuntimeContext>,
    fields: &StructValue,
    class: runmat_types::StaticClassIdentity,
) -> BuiltinResult<RootedValue> {
    crate::context::host_allocation::require_unbounded_workspace(
        runtime,
        "load",
        "category dictionary restoration has no finite workspace bound",
    )?;
    let property = |name| {
        fields
            .fields
            .get(name)
            .ok_or_else(|| invalid_variable(format!("categorical: saved values require {name}")))
    };
    let categories = property("Categories")?;
    let vector_shape = |shape: &[usize]| shape.iter().filter(|&&extent| extent > 1).count() <= 1;
    match categories {
        Value::CharArray(value) if value.rows > 1 => {
            return Err(invalid_variable(
                "categorical: saved category text must be a row",
            ));
        }
        Value::Cell(value) if !vector_shape(&value.shape) => {
            return Err(invalid_variable(
                "categorical: saved dictionary must be a vector",
            ));
        }
        Value::StringArray(value) if !vector_shape(value.shape()) => {
            return Err(invalid_variable(
                "categorical: saved dictionary must be a vector",
            ));
        }
        _ => {}
    }
    let categories = categorical_category_names(categories)?;
    let mut unique = std::collections::HashSet::with_capacity(categories.len());
    if !categories.iter().all(|name| unique.insert(name)) {
        return Err(invalid_variable(
            "categorical: saved category names must be distinct",
        ));
    }
    let codes = match property("Codes")? {
        Value::Tensor(value) => value.clone(),
        Value::Num(value) => Tensor::new(vec![*value], vec![1, 1]).map_err(invalid_variable)?,
        Value::Int(value) => Tensor::new_integer(
            runmat_value::IntegerStorage::from_scalar(value.clone()),
            vec![1, 1],
        )
        .map_err(invalid_variable)?,
        _ => {
            return Err(invalid_variable(
                "categorical: saved codes must be real numbers",
            ))
        }
    };
    for index in 0..codes.len() {
        let code = codes
            .numeric_value_at(index)
            .ok_or_else(|| invalid_variable("categorical: saved code storage is invalid"))?;
        if !code.materialize_f64().is_nan()
            && category_label_ref_for_numeric_code(code, &categories).is_none()
        {
            return Err(invalid_variable(
                "categorical: saved category code is out of range",
            ));
        }
    }
    let flag = |name, default| {
        fields
            .fields
            .get(name)
            .map(|value| categorical_bool_scalar(value, name))
            .transpose()
            .map(|value| value.unwrap_or(default))
    };
    let ordinal = flag("Ordinal", false)?;
    let protected = flag("Protected", ordinal)?;
    if class == NOMINAL_CLASS && (ordinal || protected) {
        return Err(invalid_variable(
            "nominal: saved levels cannot be ordinal or protected",
        ));
    }
    if ordinal && !protected {
        return Err(invalid_variable(
            "categorical: an ordinal dictionary must be protected",
        ));
    }
    let width = categories.len();
    let canonical = [
        ("Codes", Value::Tensor(codes)),
        (
            "Categories",
            Value::StringArray(
                StringArray::new(categories, vec![1, width]).map_err(invalid_variable)?,
            ),
        ),
        ("Ordinal", Value::Bool(ordinal)),
        ("Protected", Value::Bool(protected)),
    ];
    let retained = fields
        .fields
        .iter()
        .filter(|(name, _)| !canonical.iter().any(|(key, _)| name == key));
    // A file may introduce the first category array in this session.
    let _entry = runtime.map(crate::context::RuntimeContext::enter);
    crate::builtins::table::ensure_table_class_registered();
    crate::execution::object::construct_object_from_borrowed_fields(
        runtime,
        class.display_name(),
        canonical
            .iter()
            .map(|(name, value)| (*name, value))
            .chain(retained),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn categorical_mat_restore_preserves_undefined_and_rejects_out_of_range_code() {
        let restore = |number, class| {
            let mut fields = runmat_value::UnboundedStructValueBuilder::new();
            fields.insert("Codes", Value::Num(number));
            fields.insert("Categories", Value::CharArray(CharArray::new_row("sample")));
            fields.insert("Ordinal", Value::Bool(true));
            restore_categorical_mat(None, &fields.finish(), class)
        };
        let restored = restore(f64::NAN, CATEGORICAL_CLASS).unwrap();
        let Value::Object(object) = restored.value() else {
            panic!("restored categorical")
        };
        assert_eq!(categorical_categories(object).unwrap(), ["sample"]);
        assert_eq!(categorical_observation_labels(object).unwrap(), [None]);
        assert_eq!(object.property("Protected"), Some(&Value::Bool(true)));
        assert!(restore(2.0, CATEGORICAL_CLASS).is_err());
        let Err(error) = restore(f64::NAN, NOMINAL_CLASS) else {
            panic!("nominal must reject an ordinal dictionary");
        };
        assert!(error.message().contains("saved levels cannot be ordinal"));
    }
}
