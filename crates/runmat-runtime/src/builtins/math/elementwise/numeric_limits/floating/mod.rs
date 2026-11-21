mod host;
mod provider;

use runmat_builtins::FloatingLimitKind;
use runmat_value::{NumericDType, Value};

use crate::context::RuntimeContext;
use crate::BuiltinResult;

pub(super) fn execute(
    arguments: crate::call::BuiltinArguments,
    kind: FloatingLimitKind,
    builtin: &'static str,
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<Value> {
    match (arguments.len(), arguments.get(0), arguments.get(1)) {
        (0, _, _) => host::value(
            runmat_types::NumericClass::Double,
            false,
            false,
            kind,
            builtin,
        ),
        (1, Some(class), _) if super::syntax::text(class, builtin)?.is_some() => {
            let text = super::syntax::text(class, builtin)?.expect("guarded text value");
            if text.trim() == "half" {
                return half_constant(runtime, kind, false);
            }
            let class = parse_class(&text, builtin)?;
            host::value(class, false, false, kind, builtin)
        }
        (1, _, _) if kind == FloatingLimitKind::SpacingAtOne => Err(super::eps::invalid_value()),
        (2, Some(keyword), Some(prototype))
            if super::syntax::text(keyword, builtin)?
                .is_some_and(|text| text.eq_ignore_ascii_case("like")) =>
        {
            like(prototype, kind, builtin, runtime)
        }
        _ => Err(super::errors::syntax(
            builtin,
            "expected no arguments, a floating-point class name, or \"like\", prototype",
        )),
    }
}

fn parse_class(text: &str, builtin: &'static str) -> BuiltinResult<runmat_types::NumericClass> {
    runmat_types::NumericClass::from_class_name(text.trim())
        .filter(|class| {
            matches!(
                class,
                runmat_types::NumericClass::Double | runmat_types::NumericClass::Single
            )
        })
        .ok_or_else(|| {
            super::errors::class(
                builtin,
                format!("unsupported floating-point class '{text}'"),
            )
        })
}

fn like(
    prototype: &Value,
    kind: FloatingLimitKind,
    builtin: &'static str,
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<Value> {
    match prototype {
        Value::Num(_) => host::value(
            runmat_types::NumericClass::Double,
            false,
            false,
            kind,
            builtin,
        ),
        Value::Tensor(tensor) => host::value(
            class(tensor.numeric_dtype(), builtin)?,
            false,
            false,
            kind,
            builtin,
        ),
        Value::Complex(_, _) => host::value(
            runmat_types::NumericClass::Double,
            true,
            false,
            kind,
            builtin,
        ),
        Value::ComplexTensor(tensor) => host::value(
            class(tensor.numeric_dtype(), builtin)?,
            true,
            false,
            kind,
            builtin,
        ),
        Value::SparseTensor(tensor) => {
            let class = class(
                tensor
                    .numeric_dtype()
                    .ok_or_else(|| super::errors::invalid_floating_prototype(builtin))?,
                builtin,
            )?;
            host::value(class, tensor.is_complex(), true, kind, builtin)
        }
        Value::GpuTensor(handle) => provider::like(handle, kind, builtin),
        Value::Object(object) => {
            let half = object
                .half_array()
                .ok_or_else(|| super::errors::invalid_floating_prototype(builtin))?;
            half_constant(runtime, kind, !half.is_real())
        }
        _ => Err(super::errors::invalid_floating_prototype(builtin)),
    }
}

fn half_constant(
    runtime: Option<&RuntimeContext>,
    kind: FloatingLimitKind,
    complex: bool,
) -> BuiltinResult<Value> {
    let value = match kind {
        FloatingLimitKind::SpacingAtOne => 2_f64.powi(-10),
        FloatingLimitKind::SmallestNormal => 2_f64.powi(-14),
        FloatingLimitKind::LargestFinite => 65_504.0,
        FloatingLimitKind::LargestConsecutiveInteger => 2_048.0,
    };
    crate::execution::half::scalar_constant(runtime, value, complex)
}

fn class(dtype: NumericDType, builtin: &'static str) -> BuiltinResult<runmat_types::NumericClass> {
    match dtype {
        NumericDType::F64 => Ok(runmat_types::NumericClass::Double),
        NumericDType::F32 => Ok(runmat_types::NumericClass::Single),
        _ => Err(super::errors::invalid_floating_prototype(builtin)),
    }
}
