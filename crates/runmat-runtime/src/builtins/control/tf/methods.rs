//! SISO transfer-function operator bindings. Model parsing and arithmetic live in `tf_model`.

use runmat_builtins::INTEGER_COEFFICIENT_EXTENSION;
use runmat_macros::runtime_builtin;
use runmat_value::Value;

use crate::builtins::control::tf_model::{
    control_error, preflight_model_operand, scalar_f64, two_models_ordered, TfModel,
};
use crate::{dispatcher, BuiltinResult};

async fn binary(
    lhs: Value,
    rhs: Value,
    operation: fn(&TfModel, &TfModel) -> BuiltinResult<TfModel>,
) -> BuiltinResult<Value> {
    if !matches!(lhs, Value::Object(_)) && !matches!(rhs, Value::Object(_)) {
        return Err(control_error(
            "tf",
            "RunMat:tf:InvalidArgument",
            "tf: an operator method requires a tf model operand",
        ));
    }
    for operand in [&lhs, &rhs] {
        if !matches!(operand, Value::Object(_))
            && crate::builtins::common::validation::value_has_native_integer_class(operand)
        {
            crate::compatibility::ensure_builtin_extension_enabled(
                &INTEGER_COEFFICIENT_EXTENSION,
                "tf",
            )?;
        }
    }
    let (lhs, rhs) = two_models_ordered(lhs, rhs, "tf").await?;
    operation(&lhs, &rhs)?.to_value("tf")
}

pub(super) fn integer_exponent(value: &Value) -> BuiltinResult<i64> {
    if let Some(integer) = crate::builtins::common::tensor::scalar_integer_value(value) {
        return integer.try_to_i64().ok_or_else(|| {
            control_error(
                "tf",
                "RunMat:tf:InvalidExponent",
                "tf: exponent exceeds integer range",
            )
        });
    }
    let exponent = scalar_f64(value, "exponent", "tf")?;
    if !exponent.is_finite() || exponent.fract() != 0.0 {
        return Err(control_error(
            "tf",
            "RunMat:tf:InvalidExponent",
            "tf: transfer-function powers require an integer scalar exponent",
        ));
    }
    // i64::MAX rounds to 2^63 in f64. The upper bound is exclusive; the
    // representable lower bound -2^63 is valid; powi uses unsigned magnitude.
    if exponent < i64::MIN as f64 || exponent >= i64::MAX as f64 {
        return Err(control_error(
            "tf",
            "RunMat:tf:InvalidExponent",
            "tf: exponent exceeds integer range",
        ));
    }
    Ok(exponent as i64)
}

async fn power(lhs: Value, rhs: Value) -> BuiltinResult<Value> {
    preflight_model_operand(&lhs, "tf")?;
    let host_exponent = match &rhs {
        Value::GpuTensor(handle) => {
            let scalar = handle
                .shape()
                .iter()
                .try_fold(1usize, |count, &dim| count.checked_mul(dim))
                == Some(1);
            if !scalar
                || handle.physical().storage() != runmat_accelerate_api::GpuTensorStorage::Real
            {
                return Err(control_error(
                    "tf",
                    "RunMat:tf:InvalidExponent",
                    "tf: exponent must be a real numeric scalar",
                ));
            }
            crate::builtins::common::validation::validate_resident_metadata(&rhs)?;
            None
        }
        _ => Some(integer_exponent(&rhs)?),
    };
    let sys = TfModel::from_value_async(lhs, "tf").await?;
    let exponent = match host_exponent {
        Some(exponent) => exponent,
        None => integer_exponent(&dispatcher::gather_if_needed_async(&rhs).await?)?,
    };
    sys.powi(exponent)?.to_value("tf")
}

#[runtime_builtin(
    name = "tf.plus",
    binding_variant = "default",
    builtin_path = "crate::builtins::control::tf::methods"
)]
pub(super) async fn tf_plus(lhs: Value, rhs: Value) -> BuiltinResult<Value> {
    binary(lhs, rhs, TfModel::add).await
}

#[runtime_builtin(
    name = "tf.minus",
    binding_variant = "default",
    builtin_path = "crate::builtins::control::tf::methods"
)]
pub(super) async fn tf_minus(lhs: Value, rhs: Value) -> BuiltinResult<Value> {
    binary(lhs, rhs, TfModel::sub).await
}

#[runtime_builtin(
    name = "tf.uplus",
    binding_variant = "default",
    builtin_path = "crate::builtins::control::tf::methods"
)]
pub(super) async fn tf_uplus(sys: Value) -> BuiltinResult<Value> {
    TfModel::from_value_async(sys, "tf").await?.to_value("tf")
}

#[runtime_builtin(
    name = "tf.uminus",
    binding_variant = "default",
    builtin_path = "crate::builtins::control::tf::methods"
)]
pub(super) async fn tf_uminus(sys: Value) -> BuiltinResult<Value> {
    TfModel::from_value_async(sys, "tf")
        .await?
        .neg()?
        .to_value("tf")
}

#[runtime_builtin(
    name = "tf.times",
    binding_variant = "default",
    builtin_path = "crate::builtins::control::tf::methods"
)]
pub(super) async fn tf_times(lhs: Value, rhs: Value) -> BuiltinResult<Value> {
    binary(lhs, rhs, TfModel::mul).await
}

#[runtime_builtin(
    name = "tf.mtimes",
    binding_variant = "default",
    builtin_path = "crate::builtins::control::tf::methods"
)]
pub(super) async fn tf_mtimes(lhs: Value, rhs: Value) -> BuiltinResult<Value> {
    binary(lhs, rhs, TfModel::mul).await
}

#[runtime_builtin(
    name = "tf.rdivide",
    binding_variant = "default",
    builtin_path = "crate::builtins::control::tf::methods"
)]
pub(super) async fn tf_rdivide(lhs: Value, rhs: Value) -> BuiltinResult<Value> {
    binary(lhs, rhs, TfModel::div).await
}

#[runtime_builtin(
    name = "tf.mrdivide",
    binding_variant = "default",
    builtin_path = "crate::builtins::control::tf::methods"
)]
pub(super) async fn tf_mrdivide(lhs: Value, rhs: Value) -> BuiltinResult<Value> {
    binary(lhs, rhs, TfModel::div).await
}

#[runtime_builtin(
    name = "tf.ldivide",
    binding_variant = "default",
    builtin_path = "crate::builtins::control::tf::methods"
)]
pub(super) async fn tf_ldivide(lhs: Value, rhs: Value) -> BuiltinResult<Value> {
    binary(rhs, lhs, TfModel::div).await
}

#[runtime_builtin(
    name = "tf.mldivide",
    binding_variant = "default",
    builtin_path = "crate::builtins::control::tf::methods"
)]
pub(super) async fn tf_mldivide(lhs: Value, rhs: Value) -> BuiltinResult<Value> {
    binary(rhs, lhs, TfModel::div).await
}

#[runtime_builtin(
    name = "tf.power",
    binding_variant = "default",
    builtin_path = "crate::builtins::control::tf::methods"
)]
pub(super) async fn tf_power(lhs: Value, rhs: Value) -> BuiltinResult<Value> {
    power(lhs, rhs).await
}

#[runtime_builtin(
    name = "tf.mpower",
    binding_variant = "default",
    builtin_path = "crate::builtins::control::tf::methods"
)]
pub(super) async fn tf_mpower(lhs: Value, rhs: Value) -> BuiltinResult<Value> {
    power(lhs, rhs).await
}

#[cfg(test)]
mod tests;
