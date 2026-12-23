use runmat_value::Value;

use crate::{build_runtime_error, BuiltinResult};

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.TestCase.addTeardown",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::fixtures::teardown"
)]
fn add_teardown(
    runtime: Option<crate::context::RuntimeContext>,
    receiver: Value,
    callback: Value,
    arguments: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    validate_test_case(&receiver)?;
    crate::testing::record_runtime_teardown(runtime.as_ref(), callback, arguments).map_err(
        |source| {
            build_runtime_error(source.message())
                .with_identifier("RunMat:Testing:AddTeardown")
                .with_builtin("addTeardown")
                .with_source(source)
                .build()
        },
    )?;
    empty_value()
}

fn validate_test_case(receiver: &Value) -> BuiltinResult<()> {
    crate::testing::ensure_testing_classes();
    let class_name = match receiver {
        Value::Object(object) => Some(object.class_name()),
        Value::HandleObject(handle) => Some(&*handle.class_name),
        _ => None,
    };
    if class_name.is_some_and(|identity| {
        crate::class_registry::is_class_or_subclass(
            identity,
            &crate::testing::TEST_CASE_CLASS.owned(),
        )
    }) {
        Ok(())
    } else {
        Err(
            build_runtime_error("addTeardown: first argument must be a TestCase")
                .with_identifier("RunMat:Testing:InvalidTestCase")
                .with_builtin("addTeardown")
                .build(),
        )
    }
}

fn empty_value() -> BuiltinResult<Value> {
    runmat_value::Tensor::new(Vec::new(), vec![0, 0])
        .map(Value::Tensor)
        .map_err(|error| build_runtime_error(error).build())
}

#[cfg(test)]
mod tests;
