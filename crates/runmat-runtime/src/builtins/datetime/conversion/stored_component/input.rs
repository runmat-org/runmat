use super::super::super::{capabilities::DATETIME_CLASS, datetime_error};
use crate::BuiltinResult;
use runmat_value::{Tensor, Value};

/// Borrow the existing object generation; never manufacture scalar storage or
/// materialize a native numeric payload merely to enter the calendar domain.
/// A zoned array owns the wall-clock serials of its instants in its TimeZone.
pub(in crate::builtins::datetime) enum SerialView<'a> {
    Scalar(f64),
    Tensor(std::borrow::Cow<'a, Tensor>),
}

impl<'a> SerialView<'a> {
    pub(in crate::builtins::datetime) fn borrow(value: &'a Value) -> BuiltinResult<Self> {
        let Value::Object(object) = value else {
            return Err(datetime_error("datetime: expected a datetime value"));
        };
        if !object.is_class(DATETIME_CLASS) {
            return Err(datetime_error("datetime: expected a datetime value"));
        }
        if runmat_value::zoned_datetime::ZonedArray::from_object(object)
            .map_err(datetime_error)?
            .is_some()
        {
            let local = super::super::super::local_serial_tensor_for_object(object)?;
            return Ok(if local.len() == 1 {
                Self::Scalar(crate::builtins::common::tensor::tensor_value_f64(&local, 0))
            } else {
                Self::Tensor(std::borrow::Cow::Owned(local))
            });
        }
        match runmat_value::zoned_datetime::civil_serial(object).map_err(datetime_error)? {
            Some(Value::Num(value)) => Ok(Self::Scalar(*value)),
            Some(Value::Tensor(tensor)) => Ok(Self::Tensor(std::borrow::Cow::Borrowed(tensor))),
            Some(other) => Err(datetime_error(format!(
                "datetime: invalid internal serial storage {__vt_other}",
                __vt_other = crate::value_text!(other)
            ))),
            None => Err(datetime_error("datetime: missing internal serial storage")),
        }
    }

    pub(in crate::builtins::datetime) fn len(&self) -> usize {
        match self {
            Self::Scalar(_) => 1,
            Self::Tensor(tensor) => tensor.len(),
        }
    }

    pub(in crate::builtins::datetime) fn shape(&self) -> &[usize] {
        const SCALAR: &[usize] = &[1, 1];
        match self {
            Self::Scalar(_) => SCALAR,
            Self::Tensor(tensor) => tensor.shape(),
        }
    }

    pub(in crate::builtins::datetime) fn at(&self, index: usize) -> f64 {
        match self {
            Self::Scalar(value) => *value,
            // Exactly the existing per-native-element conversion, without the
            // Cow materialization used by the older component helper.
            Self::Tensor(tensor) => {
                crate::builtins::common::tensor::tensor_value_f64(tensor, index)
            }
        }
    }
}
