//! The 1-by-1 character array for a line feed.

use crate::builtins::common::character_output::{self, CharacterBuildErrors};
use crate::context::host_allocation::{
    host_allocation_runtime_error, HostAllocationError, HostAllocationReceipt,
};
use crate::context::RuntimeContext;
use crate::{BuiltinResult, RuntimeError};
use runmat_builtins::{
    NEWLINE_DESCRIPTOR, NEWLINE_ERROR_CHARACTER_OUTPUT, NEWLINE_ERROR_TOO_MANY_OUTPUTS,
};
use runmat_macros::runtime_builtin;
use runmat_value::{CharArray, Utf16CodeUnit, Value};

#[runtime_builtin(
    name = "newline",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::strings::core::newline"
)]
pub(crate) fn newline_builtin(runtime: Option<RuntimeContext>) -> BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &NEWLINE_DESCRIPTOR,
        &NEWLINE_ERROR_TOO_MANY_OUTPUTS,
        "newline",
    )?;
    let runtime = match runtime.as_ref() {
        Some(runtime)
            if HostAllocationReceipt::capture_owner(Some(runtime))
                .map_err(|cause| allocation_error(runtime, cause))?
                .is_some() =>
        {
            runtime
        }
        _ => return Ok(Value::CharArray(CharArray::new_row("\n"))),
    };
    character_output::build(
        runtime,
        2,
        1,
        0,
        |_| Ok(1),
        |data, _, _| {
            data[0] = Utf16CodeUnit::from_raw(10);
            Ok(())
        },
        CharacterBuildErrors {
            admission: allocation_error,
            invalid: |detail| {
                crate::runtime_descriptor_error_with_detail(
                    "newline",
                    &NEWLINE_ERROR_CHARACTER_OUTPUT,
                    detail,
                )
            },
        },
    )
    .map(Value::CharArray)
}

fn allocation_error(runtime: &RuntimeContext, cause: HostAllocationError) -> RuntimeError {
    host_allocation_runtime_error(
        Some(runtime),
        NEWLINE_ERROR_CHARACTER_OUTPUT
            .identifier
            .expect("newline error identifier"),
        NEWLINE_ERROR_CHARACTER_OUTPUT.message,
        cause,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn returns_one_character_and_rejects_excess_outputs() {
        let Value::CharArray(value) = newline_builtin(None).expect("newline") else {
            panic!("newline must return a character array");
        };
        assert_eq!(value.shape(), &[1, 1]);
        assert_eq!(value.data(), &[Utf16CodeUnit::from_raw(10)]);
        let _outputs = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
        let error = newline_builtin(None).expect_err("fixed output bound");
        assert_eq!(
            error.identifier(),
            NEWLINE_ERROR_TOO_MANY_OUTPUTS.identifier
        );
    }
}
