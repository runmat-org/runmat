//! `?ClassName`: the meta.class value of a named class.
//!
//! MATLAB answers an empty 0x0 meta.class array when no class of that name
//! exists. `classref` cannot decide that, because class lowering also emits it
//! for static access to a class whose definition loads later, so `?ClassName`
//! lowers to this helper instead.

pub use runmat_builtins::METACLASS_LITERAL_DESCRIPTOR;
use runmat_macros::runtime_builtin;
use runmat_value::Value;

/// MATLAB's fundamental classes, which have meta.class values but no
/// registry entry or classdef file.
const FUNDAMENTAL_CLASSES: [&str; 17] = [
    "double",
    "single",
    "char",
    "logical",
    "cell",
    "struct",
    "function_handle",
    "string",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "handle",
];

pub async fn metaclass_literal_builtin(class_name: String) -> crate::BuiltinResult<Value> {
    let reference =
        crate::builtins::introspection::classref::classref_builtin(class_name.clone()).await?;
    if class_exists(&class_name).await {
        return Ok(reference);
    }
    runmat_value::ObjectArray::empty(
        runmat_types::standard::META_CLASS.display_name(),
        vec![0, 0],
    )
    .map(Value::ObjectArray)
    .map_err(|error| {
        crate::build_runtime_error(format!("metaclass_literal: {error}"))
            .with_builtin("metaclass_literal")
            .build()
    })
}

/// A class exists when it is registered, fundamental, a builtin with a
/// constructor of that name, or defined on the path by a classdef file or an
/// @-folder. A path lookup that fails keeps the class reference, so an
/// unreadable path never turns a real class into an empty answer.
async fn class_exists(name: &str) -> bool {
    use crate::builtins::common::path_search::{
        class_file_exists, class_folder_candidates, path_is_directory, CLASS_M_FILE_EXTENSIONS,
    };
    if runmat_types::ClassIdentity::new(name)
        .ok()
        .and_then(|identity| crate::class_registry::get_class(&identity))
        .is_some()
        || FUNDAMENTAL_CLASSES.contains(&name)
        || runmat_builtins::builtin_name_is_known(name)
    {
        return true;
    }
    match class_file_exists(
        name,
        CLASS_M_FILE_EXTENSIONS,
        "classdef",
        "metaclass_literal",
    )
    .await
    {
        Ok(true) | Err(_) => return true,
        Ok(false) => {}
    }
    let Ok(folders) = class_folder_candidates(name, "metaclass_literal") else {
        return true;
    };
    for folder in folders {
        if !matches!(path_is_directory(&folder).await, Ok(false)) {
            return true;
        }
    }
    false
}

#[runtime_builtin(
    name = "metaclass_literal",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::introspection::metaclass_literal"
)]
pub async fn metaclass_literal_builtin_registered(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &METACLASS_LITERAL_DESCRIPTOR,
        &runmat_builtins::METACLASS_LITERAL_ERROR_OUTPUTS,
        "metaclass_literal",
    )?;
    if args.len() != 1 {
        return Err(crate::runtime_descriptor_error(
            "metaclass_literal",
            &runmat_builtins::METACLASS_LITERAL_ERROR_ARITY,
        ));
    }
    let future = async {
        let first: String = (&args[0]).try_into()?;
        let result = metaclass_literal_builtin(first).await;
        drop(args);
        result
    };
    match runtime.as_ref() {
        Some(context) => context.scope(future).await,
        None => future.await,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unknown_class_is_an_empty_meta_class_array() {
        let value = futures::executor::block_on(metaclass_literal_builtin(
            "NoSuchClassForMetaclassLiteral".into(),
        ))
        .expect("empty meta.class");
        let Value::ObjectArray(array) = value else {
            panic!("expected an empty meta.class array, got {value:?}");
        };
        assert_eq!(array.class_name().display_name(), "meta.class");
        assert_eq!(array.shape(), &[0, 0]);
    }

    #[test]
    fn fundamental_class_is_a_class_reference() {
        for name in ["double", "handle", "cell"] {
            let value = futures::executor::block_on(metaclass_literal_builtin(name.into()))
                .expect("meta.class");
            assert!(matches!(value, Value::ClassRef(_)), "{name}: {value:?}");
        }
    }
}
