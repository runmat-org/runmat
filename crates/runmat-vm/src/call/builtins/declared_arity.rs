//! `nargin(fun)` and `nargout(fun)`: the number of inputs or outputs that a
//! function declares. A function that ends its inputs with `varargin` (or its
//! outputs with `varargout`) reports the negative of its count, with
//! `varargin` counted: `function f(a, b, varargin)` gives -3.

use runmat_hir::FunctionId;
use runmat_runtime::RuntimeError;
use runmat_value::Value;

use crate::bytecode::{FunctionBytecode, FunctionRegistry};
use crate::interpreter::errors::mex;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum DeclaredSide {
    Inputs,
    Outputs,
}

impl DeclaredSide {
    fn builtin(self) -> &'static str {
        match self {
            Self::Inputs => "nargin",
            Self::Outputs => "nargout",
        }
    }
}

fn signed(fixed: usize, variadic: bool) -> f64 {
    if variadic {
        -((fixed + 1) as f64)
    } else {
        fixed as f64
    }
}

fn body_count(body: &FunctionBytecode, side: DeclaredSide) -> f64 {
    match side {
        DeclaredSide::Inputs => match &body.ordered_inputs {
            Some(inputs) => signed(
                inputs.targets().fixed().len(),
                inputs.targets().varargin().is_some(),
            ),
            None => signed(body.input_slots.len(), body.varargin_slot.is_some()),
        },
        // MATLAB's nargout(fun) returns -1 for an anonymous function such as
        // `@(x) x`, because its body expression may return any number of
        // outputs (nargout reference page, `nargout(fun)` form:
        // https://www.mathworks.com/help/matlab/ref/nargout.html).
        // Only anonymous bodies carry normalized source text.
        DeclaredSide::Outputs if body.source_text.is_some() => -1.0,
        DeclaredSide::Outputs => {
            let fixed = body
                .output_slots
                .iter()
                .filter(|slot| Some(**slot) != body.varargout_slot)
                .count();
            signed(fixed, body.varargout_slot.is_some())
        }
    }
}

fn builtin_count(name: &str, side: DeclaredSide) -> Option<f64> {
    let descriptor = runmat_builtins::builtin_descriptor_by_name(name)?;
    let mut best: Option<(usize, bool)> = None;
    for signature in descriptor.signatures {
        let params = match side {
            DeclaredSide::Inputs => signature.inputs,
            DeclaredSide::Outputs => signature.outputs,
        };
        let variadic = params
            .iter()
            .any(|param| param.arity == runmat_builtins::BuiltinParamArity::Variadic);
        let fixed = params
            .iter()
            .filter(|param| param.arity != runmat_builtins::BuiltinParamArity::Variadic)
            .count();
        best = Some(match best {
            None => (fixed, variadic),
            Some((other_fixed, other_variadic)) => (
                if variadic == other_variadic {
                    fixed.max(other_fixed)
                } else if variadic {
                    fixed
                } else {
                    other_fixed
                },
                variadic || other_variadic,
            ),
        });
    }
    best.map(|(fixed, variadic)| signed(fixed, variadic))
}

fn text_name(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => text.as_str().map(str::to_owned),
        Value::StringArray(array) if array.data().len() == 1 => {
            array.data()[0].as_str().map(str::to_owned)
        }
        Value::CharArray(chars) if chars.rows == 1 => chars.try_row_string().ok().flatten(),
        _ => None,
    }
}

fn not_found(side: DeclaredSide, name: &str) -> RuntimeError {
    mex(
        "UndefinedFunction",
        &format!("{}: function '{name}' does not exist", side.builtin()),
    )
}

/// `nargin(fun)` / `nargout(fun)` for a function handle, a function name, or
/// an anonymous function.
pub(super) fn declared_count(
    registry: &FunctionRegistry,
    side: DeclaredSide,
    value: &Value,
) -> Result<f64, RuntimeError> {
    let by_id = |function: usize| {
        registry
            .get(FunctionId(function))
            .map(|body| body_count(body, side))
    };
    let by_name = |name: &str| -> Result<f64, RuntimeError> {
        let name = name.trim();
        let name = name.strip_prefix('@').unwrap_or(name).trim();
        if let Some(function) = registry.resolve_name(name) {
            if let Some(count) = by_id(function.0) {
                return Ok(count);
            }
        }
        if let Some(count) =
            runmat_runtime::user_functions::resolve_semantic_function_by_name(name).and_then(by_id)
        {
            return Ok(count);
        }
        builtin_count(name, side).ok_or_else(|| not_found(side, name))
    };
    match value {
        Value::Closure(closure) => match closure.bound_function().and_then(by_id) {
            Some(count) => Ok(count),
            None => by_name(&closure.function_name),
        },
        Value::BoundFunctionHandle(handle) => match by_id(handle.function) {
            Some(count) => Ok(count),
            None => by_name(&handle.name),
        },
        Value::FunctionHandle(name)
        | Value::ExternalFunctionHandle(name)
        | Value::MethodFunctionHandle(name) => by_name(name),
        other => match text_name(other) {
            Some(name) => by_name(&name),
            None => Err(mex(
                "InvalidInput",
                &format!(
                    "{}: input must be a function handle, character vector, or string scalar",
                    side.builtin()
                ),
            )),
        },
    }
}
