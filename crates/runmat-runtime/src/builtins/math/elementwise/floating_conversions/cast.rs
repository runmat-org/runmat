//! `cast(A, newtype)` and `cast(A, "like", p)`.
//!
//! `cast` selects a target representation and delegates every element
//! conversion to the class owners (`double`, `single`, `half`, the integer
//! conversions, `logical` and `char`). Sparsity, complexity, device residency
//! and distribution follow the prototype through the `sparse`/`full`,
//! `complex`, `gpuArray`/`gather` and distributed owners. No conversion table
//! lives here.

use runmat_types::{NumericClass, NumericDomain, ResidencyFact, StorageFact, ValueKindFact};
use runmat_value::Value;

use crate::context::RuntimeContext;
use crate::execution::RootedValue;
use crate::BuiltinResult;

const NAME: &str = "cast";

pub(crate) fn error(identifier: &'static str, message: impl Into<String>) -> crate::RuntimeError {
    crate::build_runtime_error(message)
        .with_builtin(NAME)
        .with_identifier(identifier)
        .build()
}

#[runmat_macros::runtime_builtin(
    name = "cast",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::elementwise::floating_conversions::cast",
    context = true
)]
async fn cast_builtin(
    runtime: Option<RuntimeContext>,
    value: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    let runtime = runtime.ok_or_else(|| {
        error(
            "RunMat:cast:RuntimeContextUnavailable",
            "cast requires a selected runtime context",
        )
    })?;
    validate_source(&value)?;
    let rest: Vec<&Value> = rest.iter().collect();
    match rest.as_slice() {
        [newtype] => {
            let class = target_class(newtype)?;
            convert_to_class(&runtime, value, class).await
        }
        [keyword, prototype] if is_like_keyword(keyword) => {
            convert_like(&runtime, value, (*prototype).clone()).await
        }
        [_, _] => Err(error(
            "RunMat:cast:InvalidArgument",
            "cast: the three-input form is cast(A, \"like\", p)",
        )),
        _ => Err(error(
            "RunMat:cast:InvalidArgument",
            "cast: expected cast(A, newtype) or cast(A, \"like\", p)",
        )),
    }
}

async fn call(runtime: &RuntimeContext, name: &str, args: &[Value]) -> BuiltinResult<RootedValue> {
    crate::call_builtin_async_in_context(runtime, name, args).await
}

async fn convert_to_class(
    runtime: &RuntimeContext,
    value: Value,
    class: &str,
) -> BuiltinResult<RootedValue> {
    let source_complex = !is_real(runtime, &value).await?;
    let converted = call(runtime, class, std::slice::from_ref(&value)).await?;
    // R2026a: cast(A, newtype) keeps complex storage for complex A, even when
    // the converted imaginary part is zero.
    if source_complex && is_real(runtime, converted.value()).await? {
        return call(runtime, "complex", &[converted.value().clone()]).await;
    }
    Ok(converted)
}

mod arguments;
mod like;
use arguments::{is_like_keyword, target_class, validate_source};
use like::{convert_like, is_real};
