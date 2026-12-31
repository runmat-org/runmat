use runmat_value::{ComplexElement, NumericDType, Value};

pub(super) enum Order<'a> {
    Scalar(f64),
    Double(&'a [f64], &'a [usize]),
    Single(&'a [f32], &'a [usize]),
}

pub(super) enum Argument<'a> {
    RealScalar(f64),
    ComplexScalar(f64, f64),
    Double(&'a [f64], &'a [usize]),
    Single(&'a [f32], &'a [usize]),
    ComplexDouble(&'a [ComplexElement<f64>], &'a [usize]),
    ComplexSingle(&'a [ComplexElement<f32>], &'a [usize]),
}

impl<'a> Order<'a> {
    pub(super) fn parse(value: &'a Value) -> Result<Self, &'static str> {
        match value {
            Value::Num(number) => Ok(Self::Scalar(*number)),
            Value::Tensor(tensor) => match tensor.numeric_dtype() {
                NumericDType::F64 => Ok(Self::Double(
                    tensor.as_f64_slice().expect("double storage"),
                    tensor.shape(),
                )),
                NumericDType::F32 => Ok(Self::Single(
                    tensor.as_f32_slice().expect("single storage"),
                    tensor.shape(),
                )),
                _ => Err("nu must be real single or double"),
            },
            _ => Err("nu must be real single or double"),
        }
    }

    pub(super) fn len(&self) -> usize {
        match self {
            Self::Scalar(_) => 1,
            Self::Double(values, _) => values.len(),
            Self::Single(values, _) => values.len(),
        }
    }

    pub(super) fn shape(&self) -> Option<&'a [usize]> {
        match self {
            Self::Scalar(_) => None,
            Self::Double(_, shape) | Self::Single(_, shape) => Some(shape),
        }
    }

    pub(super) fn is_single(&self) -> bool {
        matches!(self, Self::Single(..))
    }

    pub(super) fn get(&self, index: usize) -> f64 {
        let index = if self.len() == 1 { 0 } else { index };
        match self {
            Self::Scalar(number) => *number,
            Self::Double(values, _) => values[index],
            Self::Single(values, _) => f64::from(values[index]),
        }
    }
}

impl<'a> Argument<'a> {
    pub(super) fn parse(value: &'a Value) -> Result<Self, &'static str> {
        match value {
            Value::Num(number) => Ok(Self::RealScalar(*number)),
            Value::Complex(real, imaginary) => Ok(Self::ComplexScalar(*real, *imaginary)),
            Value::Tensor(tensor) => match tensor.numeric_dtype() {
                NumericDType::F64 => Ok(Self::Double(
                    tensor.as_f64_slice().expect("double storage"),
                    tensor.shape(),
                )),
                NumericDType::F32 => Ok(Self::Single(
                    tensor.as_f32_slice().expect("single storage"),
                    tensor.shape(),
                )),
                _ => Err("Z must be real or complex single/double"),
            },
            Value::ComplexTensor(tensor) => match tensor.numeric_dtype() {
                NumericDType::F64 => Ok(Self::ComplexDouble(
                    tensor.as_f64_slice().expect("complex double storage"),
                    tensor.shape(),
                )),
                NumericDType::F32 => Ok(Self::ComplexSingle(
                    tensor.as_f32_slice().expect("complex single storage"),
                    tensor.shape(),
                )),
                _ => Err("Z must be real or complex single/double"),
            },
            _ => Err("Z must be real or complex single/double"),
        }
    }

    pub(super) fn len(&self) -> usize {
        match self {
            Self::RealScalar(..) | Self::ComplexScalar(..) => 1,
            Self::Double(values, _) => values.len(),
            Self::Single(values, _) => values.len(),
            Self::ComplexDouble(values, _) => values.len(),
            Self::ComplexSingle(values, _) => values.len(),
        }
    }

    pub(super) fn shape(&self) -> Option<&'a [usize]> {
        match self {
            Self::RealScalar(..) | Self::ComplexScalar(..) => None,
            Self::Double(_, shape)
            | Self::Single(_, shape)
            | Self::ComplexDouble(_, shape)
            | Self::ComplexSingle(_, shape) => Some(shape),
        }
    }

    pub(super) fn is_single(&self) -> bool {
        matches!(self, Self::Single(..) | Self::ComplexSingle(..))
    }

    pub(super) fn is_complex(&self) -> bool {
        matches!(
            self,
            Self::ComplexScalar(..) | Self::ComplexDouble(..) | Self::ComplexSingle(..)
        )
    }

    pub(super) fn get(&self, index: usize) -> (f64, f64) {
        let index = if self.len() == 1 { 0 } else { index };
        match self {
            Self::RealScalar(real) => (*real, 0.0),
            Self::ComplexScalar(real, imag) => (*real, *imag),
            Self::Double(values, _) => (values[index], 0.0),
            Self::Single(values, _) => (f64::from(values[index]), 0.0),
            Self::ComplexDouble(values, _) => (values[index].0, values[index].1),
            Self::ComplexSingle(values, _) => {
                (f64::from(values[index].0), f64::from(values[index].1))
            }
        }
    }
}

pub(super) fn shape<'a>(order: &Order<'a>, argument: &Argument<'a>) -> Option<&'a [usize]> {
    let order_shape = order.shape();
    let argument_shape = argument.shape();
    if order.len() == 1 && argument.len() == 1 {
        return Some(argument_shape.or(order_shape).unwrap_or(&[1, 1]));
    }
    if order.len() == 1 {
        return argument_shape;
    }
    if argument.len() == 1 {
        return order_shape;
    }
    let order_shape = order_shape?;
    let argument_shape = argument_shape?;
    let rank = order_shape.len().max(argument_shape.len());
    (0..rank)
        .all(|axis| order_shape.get(axis).unwrap_or(&1) == argument_shape.get(axis).unwrap_or(&1))
        .then_some(order_shape)
}

pub(super) fn scalar(value: &Value) -> Option<f64> {
    match value {
        Value::Num(number) => Some(*number),
        Value::Tensor(tensor) if tensor.len() == 1 => match tensor.numeric_dtype() {
            NumericDType::F64 => Some(tensor.as_f64_slice()?[0]),
            NumericDType::F32 => Some(f64::from(tensor.as_f32_slice()?[0])),
            _ => None,
        },
        _ => None,
    }
}
