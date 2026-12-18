use runmat_value::Value;

use crate::BuiltinResult;

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.constraints.IsEqualTo",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::constraints"
)]
fn is_equal_to(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    let runtime = runtime.as_ref();
    if args.len() != 1 {
        return Err(
            crate::build_runtime_error("IsEqualTo: expected exactly one input")
                .with_identifier("RunMat:Testing:InvalidConstraint")
                .with_builtin("IsEqualTo")
                .build(),
        );
    }
    constraint(
        runtime,
        runmat_types::standard::UNIT_TEST_IS_EQUAL_TO,
        args.first().cloned(),
    )
}

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.constraints.IsTrue",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::constraints"
)]
fn is_true(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    let runtime = runtime.as_ref();
    no_args("IsTrue", args)?;
    constraint(runtime, runmat_types::standard::UNIT_TEST_IS_TRUE, None)
}

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.constraints.IsFalse",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::constraints"
)]
fn is_false(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    let runtime = runtime.as_ref();
    no_args("IsFalse", args)?;
    constraint(runtime, runmat_types::standard::UNIT_TEST_IS_FALSE, None)
}

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.constraints.IsFinite",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::constraints"
)]
fn is_finite(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    no_args("IsFinite", args)?;
    constraint(
        runtime.as_ref(),
        runmat_types::standard::UNIT_TEST_IS_FINITE,
        None,
    )
}

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.constraints.IsOfClass",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::constraints"
)]
fn is_of_class(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    named_constraint(
        runtime.as_ref(),
        args,
        runmat_types::standard::UNIT_TEST_IS_OF_CLASS,
        "Class",
    )
}

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.constraints.HasField",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::constraints"
)]
fn has_field(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    named_constraint(
        runtime.as_ref(),
        args,
        runmat_types::standard::UNIT_TEST_HAS_FIELD,
        "Field",
    )
}

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.constraints.Eventually",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::constraints"
)]
fn eventually(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    use runmat_types::standard::{UNIT_TEST_CONSTRAINT, UNIT_TEST_EVENTUALLY};
    let invalid = || {
        crate::build_runtime_error("Eventually requires a constraint and an optional WithTimeoutOf value in nonnegative seconds").with_identifier("RunMat:Testing:InvalidConstraint").build()
    };
    crate::testing::ensure_testing_classes();
    let expected = args.first().ok_or_else(invalid)?;
    if !matches!(expected,Value::Object(obj) if crate::class_registry::is_class_or_subclass(obj.class_name(),&UNIT_TEST_CONSTRAINT.owned()))
    {
        return Err(invalid());
    }
    let seconds = match args.len() {
        1 => 20.0,
        3 if args
            .get(1)
            .and_then(crate::builtins::common::validation::value_text_scalar_string)
            .is_some_and(|key| key.eq_ignore_ascii_case("WithTimeoutOf")) =>
        {
            let seconds = match args.get(2) {
                Some(Value::Num(v)) => *v,
                Some(Value::Int(v)) => v.to_f64(),
                Some(Value::Tensor(t)) if t.len() == 1 => {
                    t.numeric_value_at(0).ok_or_else(invalid)?.materialize_f64()
                }
                _ => return Err(invalid()),
            };
            std::time::Duration::try_from_secs_f64(seconds).map_err(|_| invalid())?;
            seconds
        }
        _ => return Err(invalid()),
    };
    let timeout = Value::Num(seconds);
    let empty =
        Value::Tensor(runmat_value::Tensor::new(vec![], vec![0, 0]).map_err(|_| invalid())?);
    let obj = crate::execution::object::construct_object_from_borrowed_fields(
        runtime.as_ref(),
        UNIT_TEST_EVENTUALLY.display_name(),
        [
            ("Constraint", expected),
            ("Timeout", &timeout),
            ("FinalReturnValue", &empty),
        ]
        .into_iter(),
    )?;
    let root = runmat_gc::gc_allocate_rooted(obj.value().clone()).map_err(|source| {
        crate::build_runtime_error("Could not allocate Eventually")
            .with_source(source)
            .build()
    })?;
    crate::execution::RootedValue::in_optional_context(
        Value::HandleObject(runmat_value::HandleRef {
            class_name: UNIT_TEST_EVENTUALLY.into(),
            target: root.handle(),
            valid: true,
        }),
        runtime.as_ref(),
    )
}

fn named_constraint(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
    class: runmat_types::StaticClassIdentity,
    field: &str,
) -> BuiltinResult<crate::execution::RootedValue> {
    let text = args
        .first()
        .filter(|_| args.len() == 1)
        .and_then(|value| match value {
            Value::ClassRef(reference)
                if class == runmat_types::standard::UNIT_TEST_IS_OF_CLASS =>
            {
                Some(reference.as_identity().display_name().to_string())
            }
            _ => crate::builtins::common::validation::value_text_scalar_string(value),
        })
        .ok_or_else(|| {
            crate::build_runtime_error(format!(
                "{} requires one {field} name",
                class.display_name()
            ))
            .with_identifier("RunMat:Testing:InvalidConstraint")
            .build()
        })?;
    crate::testing::ensure_testing_classes();
    let name = Value::CharArray(runmat_value::CharArray::new_row(&text));
    crate::execution::object::construct_object_from_borrowed_fields(
        runtime,
        class.display_name(),
        std::iter::once((field, &name)),
    )
}

fn constraint(
    runtime: Option<&crate::context::RuntimeContext>,
    class_name: runmat_types::StaticClassIdentity,
    expected: Option<Value>,
) -> BuiltinResult<crate::execution::RootedValue> {
    crate::testing::ensure_testing_classes();
    crate::execution::object::construct_object_from_borrowed_fields(
        runtime,
        class_name.display_name(),
        expected
            .as_ref()
            .map(|value| ("Expected", value))
            .into_iter(),
    )
}

fn no_args(name: &'static str, args: crate::call::BuiltinArguments) -> BuiltinResult<()> {
    if args.is_empty() {
        Ok(())
    } else {
        Err(
            crate::build_runtime_error(format!("{name}: too many input arguments"))
                .with_identifier("RunMat:Testing:InvalidConstraint")
                .with_builtin(name)
                .build(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn is_equal_to(
        runtime: Option<crate::context::RuntimeContext>,
        args: Vec<Value>,
    ) -> BuiltinResult<crate::execution::RootedValue> {
        super::is_equal_to(
            runtime,
            crate::execution::RootedValues::new(args)
                .map_err(|error| error.into_runtime_error())?
                .into(),
        )
    }

    fn is_true(
        runtime: Option<crate::context::RuntimeContext>,
        args: Vec<Value>,
    ) -> BuiltinResult<crate::execution::RootedValue> {
        super::is_true(
            runtime,
            crate::execution::RootedValues::new(args)
                .map_err(|error| error.into_runtime_error())?
                .into(),
        )
    }

    fn is_false(
        runtime: Option<crate::context::RuntimeContext>,
        args: Vec<Value>,
    ) -> BuiltinResult<crate::execution::RootedValue> {
        super::is_false(
            runtime,
            crate::execution::RootedValues::new(args)
                .map_err(|error| error.into_runtime_error())?
                .into(),
        )
    }

    #[test]
    fn expected_value_is_retained_as_the_public_property() {
        let expected = Value::Int(runmat_value::IntValue::U64(u64::MAX));
        let result = is_equal_to(None, vec![expected.clone()]).unwrap();
        let Value::Object(object) = result.value() else {
            panic!("IsEqualTo must construct an object");
        };
        assert!(object
            .class_name()
            .is(runmat_types::standard::UNIT_TEST_IS_EQUAL_TO));
        assert_eq!(object.property("Expected"), Some(&expected));
        assert_eq!(object.property_count(), 1);
    }

    #[test]
    fn boolean_constraints_reject_inputs_before_constructing_an_object() {
        for constructor in [is_true, is_false] {
            assert!(constructor(None, vec![]).is_ok());
            let error = constructor(None, vec![Value::Bool(true)]).unwrap_err();
            assert_eq!(error.identifier(), Some("RunMat:Testing:InvalidConstraint"));
        }
    }

    #[test]
    fn equality_constraint_rejects_missing_and_extra_inputs() {
        for args in [
            vec![],
            vec![Value::Bool(true), Value::Bool(false)],
            vec![
                Value::String("A".into()),
                Value::String("IgnoringCase".into()),
                Value::Bool(true),
            ],
        ] {
            let error = is_equal_to(None, args).unwrap_err();
            assert_eq!(error.identifier(), Some("RunMat:Testing:InvalidConstraint"));
        }
    }
}
