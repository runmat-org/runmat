//! Half precision through the double owners: one compute-in-double path.
//!
//! A half operand is widened exactly to binary64 (every binary16 value is a
//! binary64 value), the selected double builtin runs unchanged, and each
//! floating result is rounded once to binary16. Logical results (relations,
//! predicates) and index outputs stay as the double owner returns them.

use crate::{
    builtins::math::elementwise::floating_conversions::half::{widen, Target},
    call::BuiltinArguments,
    context::RuntimeContext,
    execution::{RootedValue, RootedValueSequence},
    BuiltinResult, RuntimeError,
};
use runmat_value::{HalfArray, NumericDType, Value};

/// How a builtin's operands and outputs relate to the half precision rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HalfEmulation {
    /// Binary arithmetic: a single or double operand is first rounded to
    /// half, as in `half + double`; logical, integer and text operands are
    /// rejected. Every floating output is rounded to half.
    Arithmetic,
    /// One data operand; every floating output is rounded to half. Size,
    /// dimension and option operands pass through unchanged.
    Elementwise,
    /// Concatenation (`horzcat`, `vertcat`, `cat`, matrix brackets): half
    /// operands widen exactly, the other operands keep their class, and the
    /// double owner's class rule decides the result. A floating result is
    /// rounded to half (`[half(1) 0.1]` holds `half(0.1)`); a char, integer,
    /// cell or string result keeps the owner's class.
    Concatenation,
    /// Data operands that combine with the half operand (`conv`, `conv2`,
    /// `colon`): each single or double operand is rounded to half first, text
    /// options pass through, logical and integer operands are rejected.
    Combining,
    /// Lookup tables whose inputs must all share one class
    /// (`fixed.interp1`, `fixed.interp2`, `fixed.interp3`, `fixed.interpn`):
    /// every numeric operand must be half, text options pass through, and
    /// the floating result is rounded to half.
    SameClass,
    /// Reductions: as `Elementwise`, except that the `"double"` output-type
    /// option keeps the double result.
    Reduction,
    /// `min`, `max`, `sort` and `chol`: the first output is rounded to half
    /// and the index (or failure-index) outputs stay double.
    Indexed,
    /// Relations and logical operators: the double owner's logical result.
    Logical,
    /// Plotting: the graphics owner receives the exactly widened double data
    /// and its result (a handle or nothing) is returned unchanged.
    Widening,
}

impl HalfEmulation {
    /// The builtins whose half form is the double owner plus one rounding.
    pub(crate) fn for_builtin(name: &str) -> Option<Self> {
        Some(match name {
            "mtimes" | "mrdivide" | "mldivide" | "power" | "mpower" | "atan2" | "hypot" | "mod"
            | "rem" => Self::Arithmetic,
            "exp" | "expm1" | "log" | "log1p" | "log2" | "log10" | "pow2" | "sin" | "cos"
            | "tan" | "asin" | "acos" | "atan" | "sinh" | "cosh" | "tanh" | "asinh" | "acosh"
            | "atanh" | "sinpi" | "cospi" | "abs" | "sign" | "round" | "floor" | "ceil" | "fix"
            | "transpose" | "ctranspose" | "flip" | "fliplr" | "flipud" | "circshift"
            | "permute" | "reshape" | "squeeze" | "repmat" | "repelem" | "fft" | "ifft"
            | "fft2" | "ifft2" | "fftn" | "ifftn" | "lu" => Self::Elementwise,
            "horzcat" | "vertcat" | "cat" => Self::Concatenation,
            "conv" | "conv2" | "colon" | "fma" => Self::Combining,
            "fixed.interp1" | "fixed.interp2" | "fixed.interp3" | "fixed.interpn" => {
                Self::SameClass
            }
            "sum" | "prod" | "mean" | "cumsum" | "dot" => Self::Reduction,
            "min" | "max" | "sort" | "chol" => Self::Indexed,
            "eq" | "ne" | "lt" | "le" | "gt" | "ge" | "and" | "or" | "not" | "xor" | "any"
            | "all" | "issorted" | "allfinite" | "anynan" | "isequal" | "isequaln" => Self::Logical,
            _ if runmat_builtins::builtin_catalog_entry_by_name(name)
                .is_some_and(|entry| entry.category == "plotting") =>
            {
                Self::Widening
            }
            _ => return None,
        })
    }

    /// Run `invoke` (the selected double owner) on the widened operands and
    /// round its floating outputs once to half.
    pub(crate) async fn execute<F, Fut>(
        self,
        name: &str,
        args: BuiltinArguments,
        context: Option<RuntimeContext>,
        invoke: F,
    ) -> Result<RootedValueSequence, RuntimeError>
    where
        F: FnOnce(BuiltinArguments, Option<RuntimeContext>) -> Fut,
        Fut: std::future::Future<Output = Result<RootedValueSequence, RuntimeError>>,
    {
        let runtime = context.as_ref();
        if matches!(self, Self::Arithmetic | Self::Combining) {
            for value in args.iter() {
                let passes_text = self == Self::Combining && text(value);
                if super::prototype(value).is_none() && !floating(value) && !passes_text {
                    return Err(crate::build_runtime_error(format!(
                        "{name}: half precision combines only with half, single or double operands"
                    ))
                    .with_builtin(name)
                    .with_identifier(format!("RunMat:{name}:InvalidInput"))
                    .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
                    .build());
                }
            }
        }
        if self == Self::SameClass {
            for value in args.iter() {
                if super::prototype(value).is_none() && !text(value) {
                    return Err(crate::build_runtime_error(format!(
                        "{name}: the sample points, sample values, query points and extrapval must all be the same data type"
                    ))
                    .with_builtin(name)
                    .with_identifier(format!("RunMat:{name}:ClassMismatch"))
                    .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
                    .build());
                }
            }
        }
        let keep_double = self == Self::Reduction
            && args.iter().any(|value| {
                crate::builtins::common::arg_tokens::scalar_keyword_of(value, "half")
                    .ok()
                    .flatten()
                    .is_some_and(|text| text.eq_ignore_ascii_case("double"))
            });
        let operands = args.len();
        let widened = args
            .try_map_preserving_roots_async(operands, runtime, async |index| {
                let value = &args[index];
                if let Some(half) = super::prototype(value) {
                    widen(runtime, half, Target::Double).await
                } else if self == Self::Arithmetic || (self == Self::Combining && !text(value)) {
                    // Round the other operand to half first (half + 0.1 adds
                    // half(0.1)), then widen the rounded value exactly.
                    let rounded = narrow(runtime, value).await?;
                    let half = super::prototype(rounded.value()).ok_or_else(rounding_failed)?;
                    widen(runtime, half, Target::Double).await
                } else {
                    Ok(value.clone())
                }
            })
            .await?;
        drop(args);
        let result = invoke(widened, context.clone()).await?;
        if matches!(self, Self::Logical | Self::Widening) || keep_double {
            return Ok(result);
        }
        let outputs: Vec<Value> = result.value().iter().cloned().collect();
        let mut rounded = Vec::with_capacity(outputs.len());
        let mut roots = Vec::with_capacity(outputs.len());
        for (index, value) in outputs.into_iter().enumerate() {
            if floating(&value) && (index == 0 || self != Self::Indexed) {
                let half = narrow(runtime, &value).await?;
                rounded.push(half.value().clone());
                roots.push(half);
            } else {
                rounded.push(value);
            }
        }
        let value = match rounded.len() {
            1 => rounded.pop().expect("one output"),
            _ => Value::output_list(rounded),
        };
        let sequence = crate::call::arguments::adapt_legacy_builtin_result(value)?;
        let published =
            RootedValueSequence::new(sequence).map_err(|error| error.into_runtime_error());
        drop(roots);
        drop(result);
        published
    }
}

/// Dense host single or double data (real or complex).
fn floating(value: &Value) -> bool {
    match value {
        Value::Num(_) | Value::Complex(_, _) => true,
        Value::Tensor(tensor) => matches!(
            tensor.numeric_dtype(),
            NumericDType::F64 | NumericDType::F32
        ),
        Value::ComplexTensor(tensor) => matches!(
            tensor.numeric_dtype(),
            NumericDType::F64 | NumericDType::F32
        ),
        _ => false,
    }
}

/// A character vector or string scalar option (`'same'`, `"valid"`).
fn text(value: &Value) -> bool {
    matches!(
        value,
        Value::String(_) | Value::CharArray(_) | Value::StringArray(_)
    )
}

/// Round a single or double value once to half through the half constructor.
async fn narrow(runtime: Option<&RuntimeContext>, value: &Value) -> BuiltinResult<RootedValue> {
    match runtime {
        Some(runtime) => {
            super::ingress::construct_with_budget(runtime, value, runtime.cpu_cooperation()).await
        }
        None => {
            let array = HalfArray::from_value_unbounded(value)
                .map_err(|cause| super::allocation(None, cause.into()))?;
            RootedValue::in_optional_context(super::issue(None, array)?, None)
        }
    }
}

fn rounding_failed() -> RuntimeError {
    crate::runtime_error::semantic_error(
        "RunMat:half:InvalidInput",
        "half rounding did not produce a half value",
    )
}
