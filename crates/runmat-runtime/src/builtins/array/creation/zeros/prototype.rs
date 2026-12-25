//! Array-creation methods use the prototype's original class product. A
//! selected method's error is final; only declaration absence permits fallback.
use crate::{call::BuiltinArguments, context::RuntimeContext, execution::RootedValueSequence};
use runmat_types::StaticMethodName;

const ZEROS_LIKE: StaticMethodName = StaticMethodName::new("zerosLike");
const ZEROS: StaticMethodName = StaticMethodName::new("zeros");

pub(super) fn like_prototype(args: &BuiltinArguments) -> crate::BuiltinResult<Option<usize>> {
    // The class ABI is a trailing control pair. Numeric construction keeps
    // its existing validation for other forms, including malformed controls.
    let Some(index) = args.len().checked_sub(2) else {
        return Ok(None);
    };
    if crate::builtins::common::arg_tokens::scalar_keyword_of(&args[index], "zeros")?.as_deref()
        != Some("like")
    {
        return Ok(None);
    }
    let prototype = &args[index + 1];
    // Intrinsic half carries owned binary16 data, not a user class method
    // table. Other objects must still use their original class product.
    if crate::execution::half::prototype(prototype).is_some() {
        return Ok(None);
    }
    Ok(crate::object::indexing::class_name_from_base(prototype).map(|_| index))
}

pub(super) async fn invoke(
    runtime: Option<&RuntimeContext>,
    args: BuiltinArguments,
    like_index: usize,
) -> crate::BuiltinResult<RootedValueSequence> {
    use crate::object::protocol::{
        invoke_resolved_object_method_retained, resolve_declared_object_method,
        resolve_declared_object_static_method, ObjectAccessContext,
    };
    let prototype = &args[like_index + 1];
    let access = ObjectAccessContext::default();
    let (method, arguments) = if let Some(method) =
        resolve_declared_object_method(prototype, &ZEROS_LIKE.owned(), &access)?
    {
        let count = like_index + 1;
        let arguments = args.try_map_preserving_roots(count, runtime, |slot, source| {
            Ok(source[if slot == 0 { like_index + 1 } else { slot - 1 }].clone())
        })?;
        (method, arguments)
    } else if let Some(method) =
        resolve_declared_object_static_method(prototype, &ZEROS.owned(), &access)?
    {
        (method, args.into_range(..like_index)?)
    } else {
        return Err(super::builtin_error(
            "zeros: prototype class does not define zerosLike or static zeros",
        ));
    };
    invoke_resolved_object_method_retained(runtime, &method, arguments, 1).await
}

#[cfg(test)]
#[path = "prototype_tests.rs"]
mod tests;
