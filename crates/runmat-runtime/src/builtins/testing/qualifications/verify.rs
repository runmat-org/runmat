use runmat_test::lifecycle::QualificationKind;
use runmat_value::Value;

use super::shared::{self, BinaryPredicate};
use crate::BuiltinResult;

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.TestCase.verifyEqual",
    binding_variant = "default",
    builtin_path = "crate::builtins::testing::qualifications::verify"
)]
async fn verify_equal(
    receiver: Value,
    actual: Value,
    expected: Value,
    diagnostics: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    shared::qualify_binary(
        "verifyEqual",
        QualificationKind::VerificationFailed,
        BinaryPredicate::Equal,
        receiver,
        actual,
        expected,
        diagnostics,
    )
    .await
}

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.TestCase.verifyNotEqual",
    binding_variant = "default",
    builtin_path = "crate::builtins::testing::qualifications::verify"
)]
async fn verify_not_equal(
    receiver: Value,
    actual: Value,
    expected: Value,
    diagnostics: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    shared::qualify_binary(
        "verifyNotEqual",
        QualificationKind::VerificationFailed,
        BinaryPredicate::NotEqual,
        receiver,
        actual,
        expected,
        diagnostics,
    )
    .await
}

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.TestCase.verifyTrue",
    binding_variant = "default",
    builtin_path = "crate::builtins::testing::qualifications::verify"
)]
async fn verify_true(
    receiver: Value,
    actual: Value,
    diagnostics: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    shared::qualify_logical(
        "verifyTrue",
        QualificationKind::VerificationFailed,
        true,
        receiver,
        actual,
        diagnostics,
    )
    .await
}

/// `verifyFail(testCase, diagnostic)`: an unconditional verification
/// failure; the test continues to run.
#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.TestCase.verifyFail",
    binding_variant = "default",
    builtin_path = "crate::builtins::testing::qualifications::verify"
)]
async fn verify_fail(
    receiver: Value,
    diagnostics: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    shared::qualify_logical(
        "verifyFail",
        QualificationKind::VerificationFailed,
        true,
        receiver,
        Value::Bool(false),
        diagnostics,
    )
    .await
}

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.TestCase.verifyFalse",
    binding_variant = "default",
    builtin_path = "crate::builtins::testing::qualifications::verify"
)]
async fn verify_false(
    receiver: Value,
    actual: Value,
    diagnostics: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    shared::qualify_logical(
        "verifyFalse",
        QualificationKind::VerificationFailed,
        false,
        receiver,
        actual,
        diagnostics,
    )
    .await
}

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.TestCase.verifyGreaterThan",
    binding_variant = "default",
    builtin_path = "crate::builtins::testing::qualifications::verify"
)]
async fn verify_greater_than(
    receiver: Value,
    actual: Value,
    expected: Value,
    diagnostics: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    shared::qualify_binary(
        "verifyGreaterThan",
        QualificationKind::VerificationFailed,
        BinaryPredicate::GreaterThan,
        receiver,
        actual,
        expected,
        diagnostics,
    )
    .await
}

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.TestCase.verifyLessThan",
    binding_variant = "default",
    builtin_path = "crate::builtins::testing::qualifications::verify"
)]
async fn verify_less_than(
    receiver: Value,
    actual: Value,
    expected: Value,
    diagnostics: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    shared::qualify_binary(
        "verifyLessThan",
        QualificationKind::VerificationFailed,
        BinaryPredicate::LessThan,
        receiver,
        actual,
        expected,
        diagnostics,
    )
    .await
}

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.TestCase.verifyEmpty",
    binding_variant = "default",
    builtin_path = "crate::builtins::testing::qualifications::verify"
)]
async fn verify_empty(
    receiver: Value,
    actual: Value,
    diagnostics: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    shared::qualify_empty(
        "verifyEmpty",
        QualificationKind::VerificationFailed,
        true,
        receiver,
        actual,
        diagnostics,
    )
    .await
}

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.TestCase.verifyNotEmpty",
    binding_variant = "default",
    builtin_path = "crate::builtins::testing::qualifications::verify"
)]
async fn verify_not_empty(
    receiver: Value,
    actual: Value,
    diagnostics: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    shared::qualify_empty(
        "verifyNotEmpty",
        QualificationKind::VerificationFailed,
        false,
        receiver,
        actual,
        diagnostics,
    )
    .await
}

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.TestCase.verifyThat",
    binding_variant = "default",
    builtin_path = "crate::builtins::testing::qualifications::verify"
)]
async fn verify_that(
    receiver: Value,
    actual: Value,
    constraint: Value,
    diagnostics: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    shared::qualify_that(
        "verifyThat",
        QualificationKind::VerificationFailed,
        receiver,
        actual,
        constraint,
        diagnostics,
    )
    .await
}

macro_rules! binary_verification {
    ($function:ident, $name:literal, $predicate:ident) => {
        #[runmat_macros::runtime_builtin(name = $name, binding_variant = "default", builtin_path = "crate::builtins::testing::qualifications::verify")]
        async fn $function(receiver: Value, actual: Value, expected: Value, diagnostics: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
            shared::qualify_binary(
                $name.trim_start_matches("matlab.unittest.TestCase."),
                QualificationKind::VerificationFailed,
                BinaryPredicate::$predicate,
                receiver, actual, expected, diagnostics,
            ).await
        }
    }
}
binary_verification!(verify_size, "matlab.unittest.TestCase.verifySize", Size);
binary_verification!(verify_class, "matlab.unittest.TestCase.verifyClass", Class);
binary_verification!(verify_error, "matlab.unittest.TestCase.verifyError", Error);
binary_verification!(
    verify_warning,
    "matlab.unittest.TestCase.verifyWarning",
    Warning
);
binary_verification!(
    verify_num_elements,
    "matlab.unittest.TestCase.verifyNumElements",
    NumElements
);
binary_verification!(
    verify_length,
    "matlab.unittest.TestCase.verifyLength",
    Length
);
binary_verification!(
    verify_instance_of,
    "matlab.unittest.TestCase.verifyInstanceOf",
    InstanceOf
);
binary_verification!(
    verify_substring,
    "matlab.unittest.TestCase.verifySubstring",
    Substring
);
binary_verification!(
    verify_matches,
    "matlab.unittest.TestCase.verifyMatches",
    Matches
);
binary_verification!(
    verify_greater_than_or_equal,
    "matlab.unittest.TestCase.verifyGreaterThanOrEqual",
    GreaterThanOrEqual
);
binary_verification!(
    verify_less_than_or_equal,
    "matlab.unittest.TestCase.verifyLessThanOrEqual",
    LessThanOrEqual
);

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.TestCase.verifyWarningFree",
    binding_variant = "default",
    builtin_path = "crate::builtins::testing::qualifications::verify"
)]
async fn verify_warning_free(
    receiver: Value,
    actual: Value,
    diagnostics: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    shared::qualify_binary(
        "verifyWarningFree",
        QualificationKind::VerificationFailed,
        BinaryPredicate::WarningFree,
        receiver,
        actual,
        Value::Bool(true),
        diagnostics,
    )
    .await
}

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.TestCase.verifyReturnsTrue",
    binding_variant = "default",
    builtin_path = "crate::builtins::testing::qualifications::verify"
)]
async fn verify_returns_true(
    receiver: Value,
    actual: Value,
    diagnostics: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    shared::qualify_binary(
        "verifyReturnsTrue",
        QualificationKind::VerificationFailed,
        BinaryPredicate::ReturnsTrue,
        receiver,
        actual,
        Value::Bool(true),
        diagnostics,
    )
    .await
}
