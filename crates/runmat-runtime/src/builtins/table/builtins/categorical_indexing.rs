//! Parenthesis indexing and assignment for categorical and nominal arrays,
//! and the `categories` query (www.mathworks.com/help/matlab/ref/categorical.html,
//! .../ref/categorical.categories.html, www.mathworks.com/help/stats/nominal.html).
use super::*;
use crate::builtins::table::containers::{categorical_paren_assign, categorical_paren_read};
use crate::execution::RootedValue;
use crate::object::indexing::{ObjectIndexKind, ObjectSubscript};
use runmat_macros::runtime_builtin;

fn category_receiver(
    value: Value,
    class: runmat_types::StaticClassIdentity,
    context: &str,
) -> BuiltinResult<ObjectInstance> {
    match value {
        Value::Object(object) if object.is_class(class) => Ok(object),
        _ => Err(invalid_argument(format!(
            "{context} requires a {class} array"
        ))),
    }
}

fn paren_only(
    step: &ObjectSubscript,
    class: runmat_types::StaticClassIdentity,
) -> BuiltinResult<()> {
    if step.kind() == ObjectIndexKind::Paren {
        Ok(())
    } else {
        Err(invalid_index(format!(
            "{class} arrays support parenthesis indexing only"
        )))
    }
}

async fn category_subsasgn(
    runtime: Option<crate::context::RuntimeContext>,
    obj: Value,
    subscript: Value,
    rhs: Value,
    class: runmat_types::StaticClassIdentity,
    context: &'static str,
) -> BuiltinResult<RootedValue> {
    let path = crate::object::indexing::parse_standard_substruct_with_context(
        runtime.as_ref(),
        &subscript,
    )?;
    let runtime_ref = runtime.as_ref();
    crate::object::protocol::execute_owned_subsasgn_with_context(
        runtime_ref,
        obj,
        path,
        vec![rhs],
        |obj, step| async move {
            paren_only(&step, class)?;
            let object = category_receiver(obj, class, context)?;
            let selected = categorical_paren_read(runtime_ref, object, &step, context).await?;
            RootedValue::in_optional_context(selected, runtime_ref)
        },
        |obj, step, mut values| async move {
            paren_only(&step, class)?;
            let rhs = values.pop().ok_or_else(|| {
                invalid_argument(format!("{context}: assignment value is missing"))
            })?;
            let object = category_receiver(obj, class, context)?;
            let assigned =
                categorical_paren_assign(runtime_ref, object, &step, rhs, context).await?;
            RootedValue::in_optional_context(assigned, runtime_ref)
        },
        None,
    )
    .await
}

#[runtime_builtin(
    name = "categorical.subsref",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn categorical_subsref(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
    subscript: Value,
) -> BuiltinResult<RootedValue> {
    let path = crate::object::indexing::parse_standard_substruct_with_context(
        runtime.as_ref(),
        &subscript,
    )?;
    let runtime_ref = runtime.as_ref();
    crate::object::protocol::execute_owned_subsref_with_context(
        runtime_ref,
        value,
        path,
        |value, step| async move {
            paren_only(&step, CATEGORICAL_CLASS)?;
            let object = category_receiver(value, CATEGORICAL_CLASS, "categorical.subsref")?;
            let selected =
                categorical_paren_read(runtime_ref, object, &step, "categorical.subsref").await?;
            RootedValue::in_optional_context(selected, runtime_ref)
        },
        None,
    )
    .await
}

#[runtime_builtin(
    name = "categorical.subsasgn",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn categorical_subsasgn(
    runtime: Option<crate::context::RuntimeContext>,
    obj: Value,
    subscript: Value,
    rhs: Value,
) -> BuiltinResult<RootedValue> {
    category_subsasgn(
        runtime,
        obj,
        subscript,
        rhs,
        CATEGORICAL_CLASS,
        "categorical.subsasgn",
    )
    .await
}

#[runtime_builtin(
    name = "nominal.subsasgn",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn nominal_subsasgn(
    runtime: Option<crate::context::RuntimeContext>,
    obj: Value,
    subscript: Value,
    rhs: Value,
) -> BuiltinResult<RootedValue> {
    category_subsasgn(
        runtime,
        obj,
        subscript,
        rhs,
        NOMINAL_CLASS,
        "nominal.subsasgn",
    )
    .await
}

/// `C = categories(A)`: the categories of `A` as a column cell array of
/// character vectors, including unused categories (categorical.categories.html).
#[runtime_builtin(
    name = "categories",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn categories_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
) -> BuiltinResult<RootedValue> {
    let source = RootedValue::in_optional_context(value, runtime.as_ref())?;
    let Value::Object(object) = source.value() else {
        return Err(invalid_argument(
            "categories: A must be a categorical array",
        ));
    };
    if !object.is_class(CATEGORICAL_CLASS) {
        return Err(invalid_argument(
            "categories: A must be a categorical array",
        ));
    }
    super::indexing::category_label_cell(runtime.as_ref(), object, true)
}

/// `TF = isundefined(A)`: true where an element of a categorical array is
/// undefined (www.mathworks.com/help/matlab/ref/categorical.isundefined.html).
#[runtime_builtin(
    name = "categorical.isundefined",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn categorical_isundefined(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
) -> BuiltinResult<RootedValue> {
    let source = RootedValue::in_optional_context(value, runtime.as_ref())?;
    let Value::Object(object) = source.value() else {
        return Err(invalid_argument("isundefined requires a categorical array"));
    };
    if !object.is_class(CATEGORICAL_CLASS) {
        return Err(invalid_argument("isundefined requires a categorical array"));
    }
    crate::builtins::table::containers::categorical_label_view(object)?
        .observation_mask(runtime.as_ref(), None)
        .await
}
