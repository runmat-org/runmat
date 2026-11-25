use runmat_builtins::TYPECAST_ERROR_INVALID_ARGUMENT;
use runmat_types::{standard, ClassIdentity, NumericClass};
use runmat_value::{NumericDType, Value};

use crate::BuiltinResult;

use super::error;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Representation {
    Numeric(NumericDType),
    Logical,
}

impl Representation {
    pub(super) fn width(self) -> usize {
        match self {
            Self::Numeric(dtype) => dtype.byte_size(),
            Self::Logical => 1,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct OutputTarget {
    pub(super) representation: Representation,
    pub(super) complex: bool,
    /// The output is half: decoded as uint16 bit patterns, published as binary16.
    pub(super) half: bool,
}

impl OutputTarget {
    pub(super) fn from_selector(value: &Value) -> BuiltinResult<Self> {
        // newtype is a character vector or string scalar ('uint16' or "uint16").
        let Some(name) = crate::builtins::common::arg_tokens::scalar_keyword_of(value, "typecast")?
        else {
            return Err(error::build(
                &TYPECAST_ERROR_INVALID_ARGUMENT,
                "newtype must be a character vector or string scalar",
            ));
        };
        let identity = ClassIdentity::new(name).map_err(|_| {
            error::build(
                &TYPECAST_ERROR_INVALID_ARGUMENT,
                "newtype must name a valid class",
            )
        })?;
        if identity.is(standard::HALF) {
            return Ok(Self::half(false));
        }
        let representation = if let Some(class) = NumericClass::from_class_identity(&identity) {
            Representation::Numeric(NumericDType::from(class))
        } else if identity.is(standard::LOGICAL) {
            Representation::Logical
        } else if identity.is(standard::CHAR) {
            return Err(error::build(
                &TYPECAST_ERROR_INVALID_ARGUMENT,
                "character reinterpretation is not implemented",
            ));
        } else {
            return Err(error::build(
                &TYPECAST_ERROR_INVALID_ARGUMENT,
                "unsupported output class",
            ));
        };
        Ok(Self {
            representation,
            complex: false,
            half: false,
        })
    }

    pub(super) fn half(complex: bool) -> Self {
        Self {
            representation: Representation::Numeric(NumericDType::U16),
            complex,
            half: true,
        }
    }

    pub(super) fn from_prototype(
        source: &Value,
        selector: &Value,
        prototype: &Value,
    ) -> BuiltinResult<Self> {
        if crate::builtins::common::arg_tokens::scalar_keyword_of(selector, "typecast")?.as_deref()
            != Some("like")
        {
            return Err(error::build(
                &TYPECAST_ERROR_INVALID_ARGUMENT,
                "three-input syntax requires the literal string \"like\"",
            ));
        }
        if matches!(source, Value::GpuTensor(_)) || matches!(prototype, Value::GpuTensor(_)) {
            return Err(error::terminal_gpu(
                "gpuArray input does not support the like syntax",
            ));
        }
        from_value(prototype)
    }
}

fn from_value(value: &Value) -> BuiltinResult<OutputTarget> {
    let (representation, complex) = match value {
        Value::Num(_) => (Representation::Numeric(NumericDType::F64), false),
        Value::Complex(_, _) => (Representation::Numeric(NumericDType::F64), true),
        Value::Int(value) => (Representation::Numeric(value.numeric_dtype()), false),
        Value::Bool(_) | Value::LogicalArray(_) => (Representation::Logical, false),
        Value::Tensor(tensor) => (Representation::Numeric(tensor.numeric_dtype()), false),
        Value::ComplexTensor(tensor) => (Representation::Numeric(tensor.numeric_dtype()), true),
        Value::Object(object) if object.half_array().is_some() => {
            let complex = object.half_array().is_some_and(|half| !half.is_real());
            return Ok(OutputTarget::half(complex));
        }
        _ => {
            return Err(error::build(
                &TYPECAST_ERROR_INVALID_ARGUMENT,
                "unsupported like prototype",
            ));
        }
    };
    Ok(OutputTarget {
        representation,
        complex,
        half: false,
    })
}
