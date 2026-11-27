//! Concatenation of categorical and nominal arrays (`[a b]`, `[a; b]`, `cat`).
//!
//! Follows www.mathworks.com/help/matlab/matlab_prog/combine-categorical-arrays.html
//! and categorical.html: the result has the class of the categorical
//! operands; unordered categories are the union in order of first appearance;
//! ordinal operands must share the same categories in the same order; text
//! operands (string, char, cellstr) are labels; and protected operands admit
//! no new categories. The codes are concatenated by the numeric `cat` owner,
//! so shape checks and finite-workspace admission stay in one place.
use super::*;

/// Whether `value` uses categorical code storage (categorical, ordinal or nominal).
pub(crate) fn is_categorical_operand(value: &Value) -> bool {
    matches!(value, Value::Object(object) if has_category_storage(object))
}

/// The categories and flags of a categorical concatenation result.
pub(crate) struct CategoricalConcat {
    class: runmat_types::StaticClassIdentity,
    ordinal: bool,
    protected: bool,
    categories: Vec<String>,
}

enum Operand<'a> {
    Categorical(CategoricalLabelView<'a>),
    Labels(Vec<StringElement>, Vec<usize>),
    Empty,
}

fn concat_error(message: impl Into<String>) -> crate::RuntimeError {
    invalid_argument(message.into())
}

fn operand(value: &Value) -> BuiltinResult<Operand<'_>> {
    match value {
        Value::Object(object) if has_category_storage(object) => {
            categorical_label_view(object).map(Operand::Categorical)
        }
        Value::Tensor(tensor) if tensor.is_empty() => Ok(Operand::Empty),
        Value::String(_) | Value::StringArray(_) | Value::CharArray(_) => Ok(Operand::Labels(
            categorical_labels(value)?,
            value_shape_or_column(value)?,
        )),
        Value::Cell(cell)
            if cell
                .iter_column_major()
                .all(|item| matches!(item, Value::CharArray(_) | Value::String(_))) =>
        {
            Ok(Operand::Labels(
                categorical_labels(value)?,
                cell.shape().to_vec(),
            ))
        }
        other => Err(concat_error(format!(
            "cat: cannot concatenate a categorical array with a value of class '{}'",
            crate::builtins::introspection::class_identity::class_name_for_value(other)
        ))),
    }
}

fn defined_label(label: &StringElement) -> Option<&str> {
    label
        .as_str()
        .filter(|text| !text.is_empty() && *text != "<undefined>")
}

/// Plan the result categories and map every operand to codes in them. The
/// returned values are numeric code arrays (NaN for undefined) with each
/// operand's shape, ready for the numeric concatenation owner.
pub(crate) fn categorical_concat_codes(
    inputs: &[Value],
) -> BuiltinResult<(CategoricalConcat, Vec<Value>)> {
    let operands = inputs
        .iter()
        .map(operand)
        .collect::<BuiltinResult<Vec<_>>>()?;
    let mut prototype: Option<(&ObjectInstance, bool)> = None;
    let mut protected = false;
    let mut categories: Vec<String> = Vec::new();
    let mut protected_set: Option<Vec<String>> = None;
    for (value, operand) in inputs.iter().zip(&operands) {
        let Operand::Categorical(view) = operand else {
            continue;
        };
        let Value::Object(object) = value else {
            unreachable!("categorical operand is an object")
        };
        let own = categorical_categories(object)?;
        let own_protected = matches!(
            object.properties().get("Protected"),
            Some(Value::Bool(true))
        );
        match prototype {
            None => {
                prototype = Some((object, view.is_ordinal()));
            }
            Some((first, ordinal)) => {
                if first.is_class(NOMINAL_CLASS) != object.is_class(NOMINAL_CLASS) {
                    return Err(concat_error(
                        "cat: cannot concatenate nominal arrays with other categorical arrays",
                    ));
                }
                if ordinal != view.is_ordinal() {
                    return Err(concat_error(
                        "cat: cannot concatenate ordinal and unordered categorical arrays",
                    ));
                }
                if ordinal && own != categories {
                    return Err(concat_error(
                        "cat: ordinal categorical arrays must have the same categories in the same order",
                    ));
                }
            }
        }
        if own_protected {
            protected = true;
            let mut sorted = own.clone();
            sorted.sort();
            match &protected_set {
                Some(existing) if *existing != sorted => {
                    return Err(concat_error(
                        "cat: protected categorical arrays must have the same categories",
                    ));
                }
                _ => protected_set = Some(sorted),
            }
        }
        for category in own {
            if !categories.contains(&category) {
                categories.push(category);
            }
        }
    }
    let (first, ordinal) = prototype.ok_or_else(|| {
        concat_error("cat: categorical concatenation requires a categorical operand")
    })?;
    for operand in &operands {
        if let Operand::Labels(labels, _) = operand {
            for label in labels.iter().filter_map(defined_label) {
                if !categories.iter().any(|category| category == label) {
                    if protected {
                        return Err(concat_error(format!(
                            "cat: '{label}' is not a category of the protected categorical array"
                        )));
                    }
                    categories.push(label.to_owned());
                }
            }
        }
    }
    if let Some(set) = &protected_set {
        let mut all = categories.clone();
        all.sort();
        if &all != set {
            return Err(concat_error(
                "cat: an unprotected operand adds categories to a protected categorical array",
            ));
        }
    }
    let code_of = |label: Option<&str>| -> f64 {
        label
            .and_then(|label| categories.iter().position(|category| category == label))
            .map_or(f64::NAN, |index| (index + 1) as f64)
    };
    let mut codes = Vec::with_capacity(operands.len());
    for (value, operand) in inputs.iter().zip(&operands) {
        let tensor = match operand {
            Operand::Empty => {
                codes.push(value.clone());
                continue;
            }
            Operand::Categorical(view) => {
                let data = (0..view.len())
                    .map(|index| view.observation_label_at(index).map(code_of))
                    .collect::<BuiltinResult<Vec<_>>>()?;
                Tensor::new(data, view.shape().to_vec())
            }
            Operand::Labels(labels, shape) => Tensor::new(
                labels
                    .iter()
                    .map(|label| code_of(defined_label(label)))
                    .collect(),
                shape.clone(),
            ),
        };
        codes.push(Value::Tensor(tensor.map_err(invalid_variable)?));
    }
    let class = if first.is_class(NOMINAL_CLASS) {
        NOMINAL_CLASS
    } else {
        CATEGORICAL_CLASS
    };
    Ok((
        CategoricalConcat {
            class,
            ordinal,
            protected,
            categories,
        },
        codes,
    ))
}

/// Build the result from the concatenated code array.
pub(crate) fn categorical_concat_finish(
    plan: CategoricalConcat,
    codes: Value,
) -> BuiltinResult<Value> {
    let codes = match codes {
        Value::Tensor(tensor) => tensor,
        Value::Num(code) => Tensor::new(vec![code], vec![1, 1]).map_err(invalid_variable)?,
        other => {
            return Err(invalid_variable(format!(
                "cat: categorical codes concatenated to an unexpected value {other:?}"
            )))
        }
    };
    categorical_object_from_code_tensor(
        codes,
        plan.categories,
        plan.class,
        plan.ordinal,
        plan.protected,
    )
}
