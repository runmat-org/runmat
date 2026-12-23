//! MATLAB-compatible scalar `syms` builtin for declaring symbolic variables.
//! Runtime-owned effect boundary: accepted declarations contain only text, so
//! there are no resident data operands to gather or invalidate. Invalid resident
//! inputs are rejected by declaration admission before provider/workspace access.

use runmat_builtins::{
    BuiltinErrorDescriptor, SYMS_DESCRIPTOR, SYMS_ERRORS, SYMS_ERROR_TOO_MANY_OUTPUTS,
};

use runmat_builtins::{
    parse_symbolic_declaration, symbolic_declaration_tokens, SymbolicDeclaration,
};
use runmat_value::{SymbolicExpr, Value};

use crate::{build_runtime_error, workspace, BuiltinResult, RuntimeError};

use super::{empty_return_value, text_scalar};

const BUILTIN_NAME: &str = "syms";

#[runmat_macros::runtime_builtin(
    name = "syms",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::symbolic::syms"
)]
async fn syms_builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &SYMS_DESCRIPTOR,
        &SYMS_ERROR_TOO_MANY_OUTPUTS,
        "syms",
    )?;
    let declarations = declared_symbols(args.view())?;
    if declarations.is_empty() {
        return Err(syms_error(&SYMS_ERRORS[0]));
    }
    for declaration in declarations {
        for parameter in &declaration.parameters {
            assign_symbolic_value(parameter, SymbolicExpr::variable(parameter))?;
        }

        let value = if declaration.parameters.is_empty() {
            SymbolicExpr::variable(&declaration.name)
        } else {
            SymbolicExpr::function_reference(&declaration.name, declaration.parameters.clone())
        };
        assign_symbolic_value(&declaration.name, value)?;
    }
    Ok(empty_return_value())
}

fn declared_symbols(
    args: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<Vec<SymbolicDeclaration>> {
    let mut declarations = Vec::new();
    for arg in args {
        if matches!(arg, Value::CharArray(chars) if chars.shape.iter().skip(2).any(|dimension| *dimension != 1))
        {
            return Err(syms_error(&SYMS_ERRORS[1]));
        }
        let Some(text) = text_scalar(arg).map_err(|source| {
            let mut error = syms_error(&SYMS_ERRORS[1]);
            error.source = Some(Box::new(source));
            error
        })?
        else {
            return Err(syms_error(&SYMS_ERRORS[1]));
        };
        for token in symbolic_declaration_tokens(&text) {
            if declarations.is_empty() || !is_assumption_keyword(token) {
                let declaration = parse_symbolic_declaration(token).map_err(|err| {
                    syms_error_with_message(
                        &SYMS_ERRORS[1],
                        format!("{}: '{token}' ({err})", SYMS_ERRORS[1].message),
                    )
                })?;
                declarations.push(declaration);
            }
        }
    }
    Ok(declarations)
}

fn assign_symbolic_value(name: &str, expr: SymbolicExpr) -> BuiltinResult<()> {
    workspace::try_assign(name, Value::Symbolic(expr)).map_err(syms_workspace_flow)
}

fn syms_workspace_flow(mut error: RuntimeError) -> RuntimeError {
    error.context = error.context.with_builtin(BUILTIN_NAME);
    error
}

fn is_assumption_keyword(token: &str) -> bool {
    matches!(
        token.to_ascii_lowercase().as_str(),
        "real"
            | "positive"
            | "negative"
            | "integer"
            | "rational"
            | "clear"
            | "finite"
            | "nonzero"
            | "nonnegative"
            | "nonpositive"
            | "complex"
    )
}

fn syms_error(error: &'static BuiltinErrorDescriptor) -> RuntimeError {
    syms_error_with_message(error, error.message)
}

fn syms_error_with_message(
    error: &'static BuiltinErrorDescriptor,
    message: impl std::fmt::Display,
) -> RuntimeError {
    let mut builder = build_runtime_error(message.to_string()).with_builtin(BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[cfg(test)]
pub(crate) async fn syms_builtin_source(args: Vec<Value>) -> BuiltinResult<Value> {
    syms_builtin(crate::call::BuiltinArguments::from_borrowed(&args, None)?).await
}

#[cfg(test)]
mod tests;
