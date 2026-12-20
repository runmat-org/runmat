//! Exact MATLAB integer arithmetic shared by elementwise binary builtins.

use num_bigint::BigInt;
use num_traits::{Signed, ToPrimitive};
use runmat_value::{IntValue, IntegerStorage, Tensor, Value};

use crate::builtins::common::broadcast::BroadcastPlan;
use crate::builtins::common::integer_conversion::{IntegerClass, IntegerClassExt};
use crate::builtins::math::elementwise::extended_precision::Extended;
mod admission;
pub(crate) use admission::validate_integer_binary_inputs;

#[derive(Clone, Copy)]
pub(crate) enum IntegerBinaryOp {
    Add,
    Subtract,
    Multiply,
    Divide,
    Power,
}

#[derive(Clone, Copy)]
pub(crate) enum IntegerRemainderOp {
    Rem,
    Mod,
}

/// Reject MATLAB integer/logical arithmetic before device dispatch can route
/// the operands through floating-point provider hooks.
pub(crate) fn reject_integer_logical_operands(
    lhs: &Value,
    rhs: &Value,
    builtin: &str,
) -> Result<(), String> {
    let lhs_integer = value_is_integer(lhs);
    let rhs_integer = value_is_integer(rhs);
    let lhs_logical = value_is_logical(lhs);
    let rhs_logical = value_is_logical(rhs);
    if (lhs_integer && rhs_logical) || (lhs_logical && rhs_integer) {
        return Err(format!(
            "{builtin}: integer arrays can only be combined with scalar double values"
        ));
    }
    Ok(())
}

fn value_is_integer(value: &Value) -> bool {
    match value {
        Value::Int(_) => true,
        Value::Tensor(tensor) => tensor.integer_storage().is_some(),
        Value::SparseTensor(tensor) => tensor.integer_storage().is_some(),
        Value::GpuTensor(handle) => {
            !runmat_accelerate_api::handle_is_logical(handle)
                && runmat_accelerate_api::handle_integer_type(handle).is_some()
        }
        _ => false,
    }
}

fn value_is_logical(value: &Value) -> bool {
    match value {
        Value::Bool(_) | Value::LogicalArray(_) => true,
        Value::GpuTensor(handle) => runmat_accelerate_api::handle_is_logical(handle),
        _ => false,
    }
}

/// Applies MATLAB integer `rem`/`mod` semantics when either operand has native
/// integer storage. Same-class integer operands stay exact; scalar doubles use
/// the integer class's arithmetic rules.
pub(crate) fn try_integer_remainder(
    lhs: &Value,
    rhs: &Value,
    operation: IntegerRemainderOp,
    builtin: &str,
) -> Result<Option<Value>, String> {
    let left = integer_operand(lhs);
    let right = integer_operand(rhs);
    match (left, right) {
        (None, None) => Ok(None),
        (Some(integer), None) => {
            apply_integer_remainder_scalar(integer, rhs, true, operation, builtin)
        }
        (None, Some(integer)) => {
            apply_integer_remainder_scalar(integer, lhs, false, operation, builtin)
        }
        (Some(left), Some(right)) => {
            if left.target != right.target {
                return Err(format!(
                    "{builtin}: integer operands must have the same integer class"
                ));
            }
            let plan = BroadcastPlan::new(&left.shape, &right.shape)?;
            let mut values = Vec::with_capacity(plan.len());
            for (_, left_index, right_index) in plan.iter() {
                values.push(exact_integer_remainder(
                    left.storage.value_at(left_index),
                    right.storage.value_at(right_index),
                    operation,
                ));
            }
            integer_values_into_value(left.target, values, plan.output_shape().to_vec()).map(Some)
        }
    }
}

fn apply_integer_remainder_scalar(
    integer: IntegerOperand<'_>,
    other: &Value,
    integer_is_left: bool,
    operation: IntegerRemainderOp,
    builtin: &str,
) -> Result<Option<Value>, String> {
    let Some(scalar) = real_scalar(other) else {
        return Err(format!(
            "{builtin}: integer arrays can only be combined with scalar double values"
        ));
    };
    let exact_scalar = exact_integer_scalar(integer.target, scalar);
    let mut values = Vec::with_capacity(integer.storage.len());
    for index in 0..integer.storage.len() {
        let value = integer.storage.value_at(index);
        values.push(if let Some(scalar) = exact_scalar.clone() {
            if integer_is_left {
                exact_integer_remainder(value, scalar, operation)
            } else {
                exact_integer_remainder(scalar, value, operation)
            }
        } else if integer.target.uses_extended_scalar_precision() {
            extended_integer_remainder(value, scalar, integer_is_left, operation)?
        } else if integer_is_left {
            integer
                .target
                .cast_scalar(float_remainder(value.to_f64(), scalar, operation))
        } else {
            integer
                .target
                .cast_scalar(float_remainder(scalar, value.to_f64(), operation))
        });
    }
    integer_values_into_value(integer.target, values, integer.shape).map(Some)
}

fn extended_integer_remainder(
    integer: IntValue,
    scalar: f64,
    integer_is_left: bool,
    operation: IntegerRemainderOp,
) -> Result<IntValue, String> {
    let Some(scalar) = Extended::from_f64(scalar) else {
        return Ok(nonfinite_integer_remainder(
            integer,
            scalar,
            integer_is_left,
            operation,
        ));
    };
    let integer_extended = extended_from_int_value(&integer);
    let (dividend, divisor) = if integer_is_left {
        (integer_extended, scalar)
    } else {
        (scalar, integer_extended)
    };
    if divisor.is_zero() {
        return Ok(match operation {
            IntegerRemainderOp::Rem => integer_target_zero(&integer),
            IntegerRemainderOp::Mod => integer,
        });
    }
    let quotient = dividend.divide(&divisor).expect("nonzero extended divisor");
    let mut quotient_integer = quotient.trunc_to_bigint();
    let mut remainder =
        dividend.subtract(&divisor.multiply(&extended_from_bigint(&quotient_integer)));
    if matches!(operation, IntegerRemainderOp::Mod)
        && !remainder.is_zero()
        && remainder.is_negative() != divisor.is_negative()
    {
        quotient_integer -= 1;
        remainder = dividend.subtract(&divisor.multiply(&extended_from_bigint(&quotient_integer)));
    }
    extended_to_integer_like(remainder, &integer)
}

fn nonfinite_integer_remainder(
    integer: IntValue,
    scalar: f64,
    integer_is_left: bool,
    operation: IntegerRemainderOp,
) -> IntValue {
    let target = IntegerClass::from_int_value(&integer);
    if scalar.is_nan() || !integer_is_left {
        return target.cast_scalar(f64::NAN);
    }

    match operation {
        IntegerRemainderOp::Rem => integer,
        IntegerRemainderOp::Mod
            if integer_is_zero(&integer)
                || integer_is_negative(&integer) == scalar.is_sign_negative() =>
        {
            integer
        }
        IntegerRemainderOp::Mod => target.cast_scalar(scalar),
    }
}

fn integer_is_zero(value: &IntValue) -> bool {
    match value {
        IntValue::I8(value) => *value == 0,
        IntValue::I16(value) => *value == 0,
        IntValue::I32(value) => *value == 0,
        IntValue::I64(value) => *value == 0,
        IntValue::U8(value) => *value == 0,
        IntValue::U16(value) => *value == 0,
        IntValue::U32(value) => *value == 0,
        IntValue::U64(value) => *value == 0,
    }
}

fn integer_is_negative(value: &IntValue) -> bool {
    match value {
        IntValue::I8(value) => *value < 0,
        IntValue::I16(value) => *value < 0,
        IntValue::I32(value) => *value < 0,
        IntValue::I64(value) => *value < 0,
        IntValue::U8(_) | IntValue::U16(_) | IntValue::U32(_) | IntValue::U64(_) => false,
    }
}

fn extended_from_int_value(value: &IntValue) -> Extended {
    match value {
        IntValue::I64(value) => Extended::from_i128(i128::from(*value)),
        IntValue::U64(value) => Extended::from_u64(*value),
        _ => unreachable!("extended arithmetic only handles 64-bit integer values"),
    }
}

fn extended_from_bigint(value: &BigInt) -> Extended {
    Extended::from_bigint(value.clone())
}

fn integer_target_zero(prototype: &IntValue) -> IntValue {
    match prototype {
        IntValue::I64(_) => IntValue::I64(0),
        IntValue::U64(_) => IntValue::U64(0),
        _ => unreachable!("extended arithmetic only handles 64-bit integer values"),
    }
}

fn extended_to_integer_like(value: Extended, prototype: &IntValue) -> Result<IntValue, String> {
    let rounded = value.round_away_to_bigint();
    Ok(match prototype {
        IntValue::I64(_) => IntValue::I64(rounded.to_i64().unwrap_or_else(|| {
            if rounded.is_negative() {
                i64::MIN
            } else {
                i64::MAX
            }
        })),
        IntValue::U64(_) => IntValue::U64(rounded.to_u64().unwrap_or_else(|| {
            if rounded.is_negative() {
                0
            } else {
                u64::MAX
            }
        })),
        _ => return Err("extended arithmetic only handles 64-bit integer values".into()),
    })
}

/// Applies a MATLAB integer binary operation when either operand is integer
/// storage. `Ok(None)` means neither operand is an integer and the caller
/// should retain its normal floating/complex path.
pub(crate) fn try_integer_binary(
    lhs: &Value,
    rhs: &Value,
    operation: IntegerBinaryOp,
    builtin: &str,
) -> Result<Option<Value>, String> {
    let left = integer_operand(lhs);
    let right = integer_operand(rhs);
    if left.is_none() && right.is_none() {
        return Ok(None);
    }
    validate_integer_binary_inputs(
        lhs,
        rhs,
        real_scalar(lhs).is_some(),
        real_scalar(rhs).is_some(),
        builtin,
    )?;

    let (integer, other, integer_is_left) = match (left, right) {
        (Some(left), Some(right)) => {
            if matches!(operation, IntegerBinaryOp::Power) {
                validate_integer_exponent_storage(&right.storage, builtin)?;
            }
            return apply_exact_integer_pair(&left, &right, operation)
                .map(Some)
                .map_err(|error| format!("{builtin}: {error}"));
        }
        (Some(integer), None) => (integer, rhs, true),
        (None, Some(integer)) => (integer, lhs, false),
        (None, None) => unreachable!("integer presence checked above"),
    };

    let scalar = real_scalar(other).expect("integer admission validated the scalar double operand");
    if matches!(operation, IntegerBinaryOp::Power) {
        if integer_is_left {
            if !nonnegative_integer_exponent(scalar) {
                return Err(invalid_integer_exponent_error(builtin));
            }
        } else {
            validate_integer_exponent_storage(&integer.storage, builtin)?;
        }
    }
    apply_integer_scalar(&integer, scalar, integer_is_left, operation)
        .map(Some)
        .map_err(|error| format!("{builtin}: {error}"))
}

/// Applies an integer binary operation to scalar inputs and returns the exact
/// integer result. Structural callers such as `kron` use this to share the
/// elementwise integer class, scalar-double, rounding, and saturation rules
/// without inheriting elementwise broadcast semantics.
pub(crate) fn integer_binary_scalar(
    lhs: &Value,
    rhs: &Value,
    operation: IntegerBinaryOp,
    builtin: &str,
) -> Result<IntValue, String> {
    match try_integer_binary(lhs, rhs, operation, builtin)? {
        Some(Value::Int(value)) => Ok(value),
        Some(_) => Err(format!(
            "{builtin}: internal integer scalar operation returned a non-scalar result"
        )),
        None => Err(format!(
            "{builtin}: internal integer scalar operation requires an integer operand"
        )),
    }
}

struct IntegerOperand<'a> {
    storage: IntegerStorageRef<'a>,
    shape: Vec<usize>,
    target: IntegerClass,
}

enum IntegerStorageRef<'a> {
    Scalar(&'a IntValue),
    Array(&'a IntegerStorage),
}

impl IntegerStorageRef<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Scalar(_) => 1,
            Self::Array(storage) => storage.len(),
        }
    }

    fn value_at(&self, index: usize) -> IntValue {
        match self {
            Self::Scalar(value) => (*value).clone(),
            Self::Array(storage) => storage_value(storage, index),
        }
    }
}

fn integer_operand(value: &Value) -> Option<IntegerOperand<'_>> {
    match value {
        Value::Int(value) => Some(IntegerOperand {
            storage: IntegerStorageRef::Scalar(value),
            shape: vec![1, 1],
            target: IntegerClass::from_int_value(value),
        }),
        Value::Tensor(tensor) => tensor.integer_storage().map(|storage| IntegerOperand {
            storage: IntegerStorageRef::Array(storage),
            shape: tensor.shape().to_vec(),
            target: IntegerClass::from_storage(storage),
        }),
        _ => None,
    }
}

fn real_scalar(value: &Value) -> Option<f64> {
    match value {
        Value::Num(value) => Some(*value),
        Value::Tensor(tensor) if tensor.len() == 1 => tensor.as_f64_slice()?.first().copied(),
        _ => None,
    }
}

fn apply_exact_integer_pair(
    lhs: &IntegerOperand<'_>,
    rhs: &IntegerOperand<'_>,
    operation: IntegerBinaryOp,
) -> Result<Value, String> {
    let plan = BroadcastPlan::new(&lhs.shape, &rhs.shape)?;
    let mut values = Vec::with_capacity(plan.len());
    for (_, left_index, right_index) in plan.iter() {
        values.push(apply_exact(
            lhs.storage.value_at(left_index),
            rhs.storage.value_at(right_index),
            operation,
        ));
    }
    integer_values_into_value(lhs.target, values, plan.output_shape().to_vec())
}

fn apply_integer_scalar(
    integer: &IntegerOperand<'_>,
    scalar: f64,
    integer_is_left: bool,
    operation: IntegerBinaryOp,
) -> Result<Value, String> {
    let mut values = Vec::with_capacity(integer.storage.len());
    let exact_scalar = exact_integer_scalar(integer.target, scalar);
    for index in 0..integer.storage.len() {
        let integer_value = integer.storage.value_at(index);
        if matches!(operation, IntegerBinaryOp::Power) && integer_is_left {
            values.push(exact_integer_power_from_f64(integer_value, scalar));
            continue;
        }
        if let Some(scalar_value) = exact_scalar.clone() {
            values.push(if integer_is_left {
                apply_exact(integer_value, scalar_value, operation)
            } else {
                apply_exact(scalar_value, integer_value, operation)
            });
            continue;
        }
        if integer.target.uses_extended_scalar_precision()
            && scalar.is_finite()
            && scalar != 0.0
            && !matches!(operation, IntegerBinaryOp::Power)
        {
            values.push(extended_integer_binary(
                integer_value,
                scalar,
                integer_is_left,
                operation,
            )?);
            continue;
        }
        let integer_value = integer_value.to_f64();
        let result = if integer_is_left {
            apply_float(integer_value, scalar, operation)
        } else {
            apply_float(scalar, integer_value, operation)
        };
        values.push(integer.target.cast_scalar(result));
    }
    integer_values_into_value(integer.target, values, integer.shape.clone())
}

fn extended_integer_binary(
    integer: IntValue,
    scalar: f64,
    integer_is_left: bool,
    operation: IntegerBinaryOp,
) -> Result<IntValue, String> {
    let scalar = Extended::from_f64(scalar).expect("finite scalar is checked by caller");
    let integer_extended = extended_from_int_value(&integer);
    let (lhs, rhs) = if integer_is_left {
        (integer_extended, scalar)
    } else {
        (scalar, integer_extended)
    };
    let result = match operation {
        IntegerBinaryOp::Add => lhs.add(&rhs),
        IntegerBinaryOp::Subtract => lhs.subtract(&rhs),
        IntegerBinaryOp::Multiply => lhs.multiply(&rhs),
        IntegerBinaryOp::Divide => lhs
            .divide(&rhs)
            .expect("nonzero scalar is checked by caller"),
        IntegerBinaryOp::Power => unreachable!("power retains its dedicated scalar path"),
    };
    extended_to_integer_like(result, &integer)
}

fn exact_integer_scalar(target: IntegerClass, value: f64) -> Option<IntValue> {
    if !value.is_finite() || value.fract() != 0.0 {
        return None;
    }
    let in_range = match target {
        IntegerClass::Int8 => value >= i8::MIN as f64 && value < i8::MAX as f64 + 1.0,
        IntegerClass::Int16 => value >= i16::MIN as f64 && value < i16::MAX as f64 + 1.0,
        IntegerClass::Int32 => value >= i32::MIN as f64 && value < i32::MAX as f64 + 1.0,
        IntegerClass::Int64 => value >= i64::MIN as f64 && value < 9_223_372_036_854_775_808.0,
        IntegerClass::UInt8 => value >= 0.0 && value < u8::MAX as f64 + 1.0,
        IntegerClass::UInt16 => value >= 0.0 && value < u16::MAX as f64 + 1.0,
        IntegerClass::UInt32 => value >= 0.0 && value < u32::MAX as f64 + 1.0,
        IntegerClass::UInt64 => (0.0..18_446_744_073_709_551_616.0).contains(&value),
    };
    in_range.then(|| target.cast_scalar(value))
}

fn float_remainder(lhs: f64, rhs: f64, operation: IntegerRemainderOp) -> f64 {
    if lhs.is_nan() || rhs.is_nan() {
        return f64::NAN;
    }
    if rhs == 0.0 {
        return match operation {
            IntegerRemainderOp::Rem => f64::NAN,
            IntegerRemainderOp::Mod => lhs,
        };
    }
    if !lhs.is_finite() && rhs.is_finite() {
        return f64::NAN;
    }
    if rhs.is_infinite() && lhs.is_finite() {
        return match operation {
            IntegerRemainderOp::Rem => lhs,
            IntegerRemainderOp::Mod if lhs == 0.0 || lhs.signum() == rhs.signum() => lhs,
            IntegerRemainderOp::Mod => rhs,
        };
    }
    let quotient = match operation {
        IntegerRemainderOp::Rem => (lhs / rhs).trunc(),
        IntegerRemainderOp::Mod => (lhs / rhs).floor(),
    };
    lhs - rhs * quotient
}

fn apply_float(lhs: f64, rhs: f64, operation: IntegerBinaryOp) -> f64 {
    match operation {
        IntegerBinaryOp::Add => lhs + rhs,
        IntegerBinaryOp::Subtract => lhs - rhs,
        IntegerBinaryOp::Multiply => lhs * rhs,
        IntegerBinaryOp::Divide => lhs / rhs,
        IntegerBinaryOp::Power => lhs.powf(rhs),
    }
}

fn apply_exact(lhs: IntValue, rhs: IntValue, operation: IntegerBinaryOp) -> IntValue {
    if matches!(operation, IntegerBinaryOp::Divide) {
        return exact_integer_divide(lhs, rhs);
    }
    if matches!(operation, IntegerBinaryOp::Power) {
        return exact_integer_power_pair(lhs, rhs);
    }
    macro_rules! apply {
        ($lhs:expr, $rhs:expr, $variant:ident) => {
            IntValue::$variant(match operation {
                IntegerBinaryOp::Add => $lhs.saturating_add($rhs),
                IntegerBinaryOp::Subtract => $lhs.saturating_sub($rhs),
                IntegerBinaryOp::Multiply => $lhs.saturating_mul($rhs),
                IntegerBinaryOp::Divide => unreachable!("division returns before this dispatch"),
                IntegerBinaryOp::Power => unreachable!("power returns before this dispatch"),
            })
        };
    }
    match (lhs, rhs) {
        (IntValue::I8(lhs), IntValue::I8(rhs)) => apply!(lhs, rhs, I8),
        (IntValue::I16(lhs), IntValue::I16(rhs)) => apply!(lhs, rhs, I16),
        (IntValue::I32(lhs), IntValue::I32(rhs)) => apply!(lhs, rhs, I32),
        (IntValue::I64(lhs), IntValue::I64(rhs)) => apply!(lhs, rhs, I64),
        (IntValue::U8(lhs), IntValue::U8(rhs)) => apply!(lhs, rhs, U8),
        (IntValue::U16(lhs), IntValue::U16(rhs)) => apply!(lhs, rhs, U16),
        (IntValue::U32(lhs), IntValue::U32(rhs)) => apply!(lhs, rhs, U32),
        (IntValue::U64(lhs), IntValue::U64(rhs)) => apply!(lhs, rhs, U64),
        _ => unreachable!("integer class compatibility was checked before applying"),
    }
}

/// Subtracts two values from the same MATLAB integer class with the
/// saturating semantics used by integer array arithmetic.
pub(crate) fn same_class_saturating_subtract(lhs: IntValue, rhs: IntValue) -> IntValue {
    apply_exact(lhs, rhs, IntegerBinaryOp::Subtract)
}

fn nonnegative_integer_exponent(value: f64) -> bool {
    value.is_finite() && value >= 0.0 && value.fract() == 0.0
}

fn validate_integer_exponent_storage(
    storage: &IntegerStorageRef<'_>,
    builtin: &str,
) -> Result<(), String> {
    for index in 0..storage.len() {
        if integer_is_negative(&storage.value_at(index)) {
            return Err(invalid_integer_exponent_error(builtin));
        }
    }
    Ok(())
}

fn invalid_integer_exponent_error(builtin: &str) -> String {
    format!("{builtin}: integer exponents must be finite, nonnegative integer values")
}

fn exact_integer_power_pair(base: IntValue, exponent: IntValue) -> IntValue {
    macro_rules! signed {
        ($base:expr, $exponent:expr, $variant:ident, $min:expr, $max:expr) => {
            IntValue::$variant(signed_integer_power(
                $base as i128,
                $exponent as i128,
                $min as i128,
                $max as i128,
            ) as _)
        };
    }
    macro_rules! unsigned {
        ($base:expr, $exponent:expr, $variant:ident, $max:expr) => {
            IntValue::$variant(
                unsigned_integer_power($base as u128, $exponent as u64, $max as u128) as _,
            )
        };
    }
    match (base, exponent) {
        (IntValue::I8(base), IntValue::I8(exponent)) => {
            signed!(base, exponent, I8, i8::MIN, i8::MAX)
        }
        (IntValue::I16(base), IntValue::I16(exponent)) => {
            signed!(base, exponent, I16, i16::MIN, i16::MAX)
        }
        (IntValue::I32(base), IntValue::I32(exponent)) => {
            signed!(base, exponent, I32, i32::MIN, i32::MAX)
        }
        (IntValue::I64(base), IntValue::I64(exponent)) => {
            signed!(base, exponent, I64, i64::MIN, i64::MAX)
        }
        (IntValue::U8(base), IntValue::U8(exponent)) => unsigned!(base, exponent, U8, u8::MAX),
        (IntValue::U16(base), IntValue::U16(exponent)) => {
            unsigned!(base, exponent, U16, u16::MAX)
        }
        (IntValue::U32(base), IntValue::U32(exponent)) => {
            unsigned!(base, exponent, U32, u32::MAX)
        }
        (IntValue::U64(base), IntValue::U64(exponent)) => {
            unsigned!(base, exponent, U64, u64::MAX)
        }
        _ => unreachable!("integer class compatibility was checked before applying"),
    }
}

fn exact_integer_power(base: IntValue, exponent: u64) -> IntValue {
    macro_rules! signed {
        ($base:expr, $variant:ident, $min:expr, $max:expr) => {
            IntValue::$variant(signed_integer_power(
                $base as i128,
                exponent as i128,
                $min as i128,
                $max as i128,
            ) as _)
        };
    }
    macro_rules! unsigned {
        ($base:expr, $variant:ident, $max:expr) => {
            IntValue::$variant(unsigned_integer_power($base as u128, exponent, $max as u128) as _)
        };
    }
    match base {
        IntValue::I8(base) => signed!(base, I8, i8::MIN, i8::MAX),
        IntValue::I16(base) => signed!(base, I16, i16::MIN, i16::MAX),
        IntValue::I32(base) => signed!(base, I32, i32::MIN, i32::MAX),
        IntValue::I64(base) => signed!(base, I64, i64::MIN, i64::MAX),
        IntValue::U8(base) => unsigned!(base, U8, u8::MAX),
        IntValue::U16(base) => unsigned!(base, U16, u16::MAX),
        IntValue::U32(base) => unsigned!(base, U32, u32::MAX),
        IntValue::U64(base) => unsigned!(base, U64, u64::MAX),
    }
}

fn exact_integer_power_from_f64(base: IntValue, exponent: f64) -> IntValue {
    if exponent < 18_446_744_073_709_551_616.0 {
        return exact_integer_power(base, exponent as u64);
    }
    let even = exponent.rem_euclid(2.0) == 0.0;
    match base {
        IntValue::I8(base) => IntValue::I8(large_signed_integer_power(
            i128::from(base),
            even,
            i128::from(i8::MIN),
            i128::from(i8::MAX),
        ) as i8),
        IntValue::I16(base) => IntValue::I16(large_signed_integer_power(
            i128::from(base),
            even,
            i128::from(i16::MIN),
            i128::from(i16::MAX),
        ) as i16),
        IntValue::I32(base) => IntValue::I32(large_signed_integer_power(
            i128::from(base),
            even,
            i128::from(i32::MIN),
            i128::from(i32::MAX),
        ) as i32),
        IntValue::I64(base) => IntValue::I64(large_signed_integer_power(
            i128::from(base),
            even,
            i128::from(i64::MIN),
            i128::from(i64::MAX),
        ) as i64),
        IntValue::U8(base) => {
            IntValue::U8(large_unsigned_integer_power(u128::from(base), u128::from(u8::MAX)) as u8)
        }
        IntValue::U16(base) => IntValue::U16(large_unsigned_integer_power(
            u128::from(base),
            u128::from(u16::MAX),
        ) as u16),
        IntValue::U32(base) => IntValue::U32(large_unsigned_integer_power(
            u128::from(base),
            u128::from(u32::MAX),
        ) as u32),
        IntValue::U64(base) => IntValue::U64(large_unsigned_integer_power(
            u128::from(base),
            u128::from(u64::MAX),
        ) as u64),
    }
}

fn large_signed_integer_power(base: i128, even: bool, min: i128, max: i128) -> i128 {
    match base {
        0 => 0,
        1 => 1,
        -1 if even => 1,
        -1 => -1,
        value if value < 0 && !even => min,
        _ => max,
    }
}

fn large_unsigned_integer_power(base: u128, max: u128) -> u128 {
    match base {
        0 => 0,
        1 => 1,
        _ => max,
    }
}

fn signed_integer_power(base: i128, exponent: i128, min: i128, max: i128) -> i128 {
    debug_assert!(
        exponent >= 0,
        "integer exponent validated before evaluation"
    );
    saturated_signed_power(base, exponent as u128, min, max)
}

fn saturated_signed_power(mut base: i128, mut exponent: u128, min: i128, max: i128) -> i128 {
    let mut result = 1_i128;
    while exponent != 0 {
        if exponent & 1 != 0 {
            result = result.saturating_mul(base).clamp(min, max);
        }
        exponent >>= 1;
        if exponent != 0 {
            base = base.saturating_mul(base).clamp(min, max);
        }
    }
    result
}

fn unsigned_integer_power(mut base: u128, mut exponent: u64, max: u128) -> u128 {
    let mut result = 1_u128;
    while exponent != 0 {
        if exponent & 1 != 0 {
            result = result.saturating_mul(base).min(max);
        }
        exponent >>= 1;
        if exponent != 0 {
            base = base.saturating_mul(base).min(max);
        }
    }
    result
}

fn exact_integer_divide(lhs: IntValue, rhs: IntValue) -> IntValue {
    macro_rules! signed {
        ($lhs:expr, $rhs:expr, $variant:ident, $min:expr, $max:expr) => {
            IntValue::$variant(rounded_signed_divide(
                $lhs as i128,
                $rhs as i128,
                $min as i128,
                $max as i128,
            ) as _)
        };
    }
    macro_rules! unsigned {
        ($lhs:expr, $rhs:expr, $variant:ident, $max:expr) => {
            IntValue::$variant(
                rounded_unsigned_divide($lhs as u128, $rhs as u128, $max as u128) as _,
            )
        };
    }
    match (lhs, rhs) {
        (IntValue::I8(lhs), IntValue::I8(rhs)) => signed!(lhs, rhs, I8, i8::MIN, i8::MAX),
        (IntValue::I16(lhs), IntValue::I16(rhs)) => signed!(lhs, rhs, I16, i16::MIN, i16::MAX),
        (IntValue::I32(lhs), IntValue::I32(rhs)) => signed!(lhs, rhs, I32, i32::MIN, i32::MAX),
        (IntValue::I64(lhs), IntValue::I64(rhs)) => signed!(lhs, rhs, I64, i64::MIN, i64::MAX),
        (IntValue::U8(lhs), IntValue::U8(rhs)) => unsigned!(lhs, rhs, U8, u8::MAX),
        (IntValue::U16(lhs), IntValue::U16(rhs)) => unsigned!(lhs, rhs, U16, u16::MAX),
        (IntValue::U32(lhs), IntValue::U32(rhs)) => unsigned!(lhs, rhs, U32, u32::MAX),
        (IntValue::U64(lhs), IntValue::U64(rhs)) => unsigned!(lhs, rhs, U64, u64::MAX),
        _ => unreachable!("integer class compatibility was checked before applying"),
    }
}

fn exact_integer_remainder(
    lhs: IntValue,
    rhs: IntValue,
    operation: IntegerRemainderOp,
) -> IntValue {
    macro_rules! signed {
        ($lhs:expr, $rhs:expr, $variant:ident) => {
            IntValue::$variant(signed_integer_remainder($lhs as i128, $rhs as i128, operation) as _)
        };
    }
    macro_rules! unsigned {
        ($lhs:expr, $rhs:expr, $variant:ident) => {
            IntValue::$variant(
                unsigned_integer_remainder($lhs as u128, $rhs as u128, operation) as _,
            )
        };
    }
    match (lhs, rhs) {
        (IntValue::I8(lhs), IntValue::I8(rhs)) => signed!(lhs, rhs, I8),
        (IntValue::I16(lhs), IntValue::I16(rhs)) => signed!(lhs, rhs, I16),
        (IntValue::I32(lhs), IntValue::I32(rhs)) => signed!(lhs, rhs, I32),
        (IntValue::I64(lhs), IntValue::I64(rhs)) => signed!(lhs, rhs, I64),
        (IntValue::U8(lhs), IntValue::U8(rhs)) => unsigned!(lhs, rhs, U8),
        (IntValue::U16(lhs), IntValue::U16(rhs)) => unsigned!(lhs, rhs, U16),
        (IntValue::U32(lhs), IntValue::U32(rhs)) => unsigned!(lhs, rhs, U32),
        (IntValue::U64(lhs), IntValue::U64(rhs)) => unsigned!(lhs, rhs, U64),
        _ => unreachable!("integer class compatibility was checked before applying"),
    }
}

fn signed_integer_remainder(lhs: i128, rhs: i128, operation: IntegerRemainderOp) -> i128 {
    if rhs == 0 {
        return match operation {
            IntegerRemainderOp::Rem => 0,
            IntegerRemainderOp::Mod => lhs,
        };
    }
    let remainder = lhs % rhs;
    match operation {
        IntegerRemainderOp::Rem => remainder,
        IntegerRemainderOp::Mod if remainder != 0 && remainder.signum() != rhs.signum() => {
            remainder + rhs
        }
        IntegerRemainderOp::Mod => remainder,
    }
}

fn unsigned_integer_remainder(lhs: u128, rhs: u128, operation: IntegerRemainderOp) -> u128 {
    if rhs == 0 {
        return match operation {
            IntegerRemainderOp::Rem => 0,
            IntegerRemainderOp::Mod => lhs,
        };
    }
    lhs % rhs
}

fn rounded_signed_divide(lhs: i128, rhs: i128, min: i128, max: i128) -> i128 {
    if rhs == 0 {
        return if lhs < 0 {
            min
        } else if lhs > 0 {
            max
        } else {
            0
        };
    }
    let quotient = lhs / rhs;
    let remainder = lhs % rhs;
    let rounded = if remainder.unsigned_abs() * 2 >= rhs.unsigned_abs() {
        quotient + (lhs.signum() * rhs.signum())
    } else {
        quotient
    };
    rounded.clamp(min, max)
}

fn rounded_unsigned_divide(lhs: u128, rhs: u128, max: u128) -> u128 {
    if rhs == 0 {
        return if lhs == 0 { 0 } else { max };
    }
    let quotient = lhs / rhs;
    let remainder = lhs % rhs;
    (if remainder * 2 >= rhs {
        quotient + 1
    } else {
        quotient
    })
    .min(max)
}

fn storage_value(storage: &IntegerStorage, index: usize) -> IntValue {
    match storage {
        IntegerStorage::I8(values) => IntValue::I8(values[index]),
        IntegerStorage::I16(values) => IntValue::I16(values[index]),
        IntegerStorage::I32(values) => IntValue::I32(values[index]),
        IntegerStorage::I64(values) => IntValue::I64(values[index]),
        IntegerStorage::U8(values) => IntValue::U8(values[index]),
        IntegerStorage::U16(values) => IntValue::U16(values[index]),
        IntegerStorage::U32(values) => IntValue::U32(values[index]),
        IntegerStorage::U64(values) => IntValue::U64(values[index]),
    }
}

fn integer_values_into_value(
    target: IntegerClass,
    values: Vec<IntValue>,
    shape: Vec<usize>,
) -> Result<Value, String> {
    if values.len() == 1 {
        return Ok(Value::Int(values.into_iter().next().expect("one value")));
    }
    Ok(Value::Tensor(Tensor::new_integer(
        target.storage(values),
        shape,
    )?))
}

#[cfg(test)]
mod tests;
