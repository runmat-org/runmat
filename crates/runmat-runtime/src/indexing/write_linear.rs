use crate::builtins::common::tensor::{is_scalar_tensor, tensor_element_len};
use crate::indexing::integer_assignment::{
    self, ComplexIntegerAssignmentValue, IntegerAssignmentValue,
};
use crate::indexing::write_slice::{
    delete_complex_at_index_in_context, delete_tensor_at_index_in_context,
    download_integer_tensor_in_context,
};
use crate::runtime_error::semantic_error as mex;
use crate::RuntimeError;
use runmat_value::{
    ComplexTensor, IntValue, IntegerStorage, NumericDType, NumericScalar, SparseTensor, Tensor,
    Value,
};

mod dense_scalar;
mod sparse_scalar;
use dense_scalar::ScalarShape;

fn map_assignment_shape_error(err: impl std::fmt::Display) -> RuntimeError {
    mex("ShapeMismatch", format!("assignment: {err}"))
}

fn dense_linear_dimensions(shape: &[usize]) -> (usize, usize) {
    match shape {
        [] => (0, 0),
        [cols] => (1, *cols),
        [rows, cols, ..] => (*rows, *cols),
    }
}

fn is_empty_tensor(value: &Value) -> bool {
    matches!(value, Value::Tensor(t) if {
        let (rows, cols) = dense_linear_dimensions(t.shape());
        tensor_element_len(t) == 0 || rows == 0 || cols == 0
    }) || matches!(value, Value::ComplexTensor(t) if t.is_empty() || t.rows() == 0 || t.cols() == 0)
}

fn integer_storage_scalar(storage: &IntegerStorage) -> IntValue {
    match storage {
        IntegerStorage::I8(values) => IntValue::I8(values[0]),
        IntegerStorage::I16(values) => IntValue::I16(values[0]),
        IntegerStorage::I32(values) => IntValue::I32(values[0]),
        IntegerStorage::I64(values) => IntValue::I64(values[0]),
        IntegerStorage::U8(values) => IntValue::U8(values[0]),
        IntegerStorage::U16(values) => IntValue::U16(values[0]),
        IntegerStorage::U32(values) => IntValue::U32(values[0]),
        IntegerStorage::U64(values) => IntValue::U64(values[0]),
    }
}

async fn rhs_to_integer_assignment_scalar(
    context: Option<&crate::context::RuntimeContext>,
    rhs: &Value,
) -> Result<IntegerAssignmentValue, RuntimeError> {
    match rhs {
        Value::Int(value) => Ok(IntegerAssignmentValue::Exact(value.clone())),
        Value::Num(value) => Ok(IntegerAssignmentValue::Float(*value)),
        Value::Bool(value) => Ok(IntegerAssignmentValue::Float(if *value {
            1.0
        } else {
            0.0
        })),
        Value::Tensor(tensor) if is_scalar_tensor(tensor) => {
            let value = tensor
                .numeric_value_at(0)
                .expect("scalar tensor must contain one numeric value");
            Ok(match value.into_int_value() {
                Some(value) => IntegerAssignmentValue::Exact(value),
                None => IntegerAssignmentValue::Float(value.materialize_f64()),
            })
        }
        Value::LogicalArray(array) if array.data.len() == 1 => {
            Ok(IntegerAssignmentValue::Float(if array.data[0] == 0 {
                0.0
            } else {
                1.0
            }))
        }
        Value::GpuTensor(handle)
            if runmat_accelerate_api::handle_integer_type(handle).is_some() =>
        {
            let tensor = download_integer_tensor_in_context(context, handle).await?;
            let storage = tensor
                .integer_storage()
                .expect("exact integer GPU gather must retain integer storage");
            if storage.len() != 1 {
                return Err(mex(
                    "InvalidAssignmentRhs",
                    "integer gpuArray assignment rhs must be scalar",
                ));
            }
            Ok(IntegerAssignmentValue::Exact(integer_storage_scalar(
                storage,
            )))
        }
        _ => rhs_to_real_numeric_scalar(context, rhs)
            .await
            .map(|value| IntegerAssignmentValue::Float(value.materialize_f64())),
    }
}

async fn rhs_to_complex_integer_assignment_scalar(
    context: Option<&crate::context::RuntimeContext>,
    rhs: &Value,
) -> Result<ComplexIntegerAssignmentValue, RuntimeError> {
    let scalar = |real, imag| ComplexIntegerAssignmentValue {
        real: IntegerAssignmentValue::Float(real),
        imag: IntegerAssignmentValue::Float(imag),
    };
    match rhs {
        Value::Complex(real, imag) => Ok(scalar(*real, *imag)),
        Value::ComplexTensor(tensor) if tensor.len() == 1 => {
            if let Some(storage) = &tensor.integer_storage() {
                return Ok(ComplexIntegerAssignmentValue {
                    real: IntegerAssignmentValue::Exact(
                        storage.real().value_at(0).expect("scalar component"),
                    ),
                    imag: IntegerAssignmentValue::Exact(
                        storage.imag().value_at(0).expect("scalar component"),
                    ),
                });
            }
            let (real, imag) = tensor
                .numeric_value_at(0)
                .expect("validated scalar complex storage");
            Ok(scalar(real.materialize_f64(), imag.materialize_f64()))
        }
        _ => Ok(ComplexIntegerAssignmentValue {
            real: rhs_to_integer_assignment_scalar(context, rhs).await?,
            imag: IntegerAssignmentValue::Float(0.0),
        }),
    }
}

fn delete_tensor_linear(
    context: Option<&crate::context::RuntimeContext>,
    t: Tensor,
    idx: usize,
) -> Result<Value, RuntimeError> {
    let total = t.len();
    if idx == 0 || idx > total {
        return Err(mex("IndexOutOfBounds", "Index out of bounds"));
    }
    delete_tensor_at_index_in_context(context, t, idx - 1)
}

fn delete_complex_linear(
    context: Option<&crate::context::RuntimeContext>,
    t: ComplexTensor,
    idx: usize,
) -> Result<Value, RuntimeError> {
    let total = t.len();
    if idx == 0 || idx > total {
        return Err(mex("IndexOutOfBounds", "Index out of bounds"));
    }
    delete_complex_at_index_in_context(context, t, idx - 1)
}

pub async fn rhs_to_real_scalar(rhs: &Value) -> Result<f64, RuntimeError> {
    let context = crate::context::legacy::active();
    rhs_to_real_numeric_scalar(context.as_ref(), rhs)
        .await
        .map(|value| value.materialize_f64())
}

async fn rhs_to_real_numeric_scalar(
    context: Option<&crate::context::RuntimeContext>,
    rhs: &Value,
) -> Result<NumericScalar, RuntimeError> {
    if let Value::GpuTensor(handle) = rhs {
        if !handle.shape().iter().all(|&extent| extent == 1) {
            return Err(mex("ScalarRequired", "RHS must be scalar"));
        }
        let owner = super::plan::admission::Owner::new(context)?;
        let host = owner
            .await_stage(super::resident::gather_in_context(context, handle))
            .await??;
        return rhs_to_real_numeric_scalar_host(&host);
    }
    rhs_to_real_numeric_scalar_host(rhs)
}

fn rhs_to_real_numeric_scalar_host(rhs: &Value) -> Result<NumericScalar, RuntimeError> {
    match rhs {
        Value::Num(x) => Ok(NumericScalar::F64(*x)),
        Value::Int(value) => Ok(NumericScalar::from(value.clone())),
        Value::Tensor(t2) => {
            if is_scalar_tensor(t2) {
                Ok(t2.numeric_value_at(0).expect("validated scalar storage"))
            } else {
                Err(mex("ScalarRequired", "RHS must be scalar"))
            }
        }
        _ => <f64>::try_from(rhs)
            .map(NumericScalar::F64)
            .map_err(|_| mex("NumericRequired", "RHS must be numeric")),
    }
}

pub async fn rhs_to_complex_scalar(rhs: &Value) -> Result<(f64, f64), RuntimeError> {
    let context = crate::context::legacy::active();
    rhs_to_complex_numeric_scalar(context.as_ref(), rhs)
        .await
        .map(|(real, imag)| (real.materialize_f64(), imag.materialize_f64()))
}

async fn rhs_to_complex_numeric_scalar(
    context: Option<&crate::context::RuntimeContext>,
    rhs: &Value,
) -> Result<(NumericScalar, NumericScalar), RuntimeError> {
    if let Value::GpuTensor(handle) = rhs {
        if !handle.shape().iter().all(|&extent| extent == 1) {
            return Err(mex("ScalarRequired", "RHS must be scalar"));
        }
        let owner = super::plan::admission::Owner::new(context)?;
        let host = owner
            .await_stage(super::resident::gather_in_context(context, handle))
            .await??;
        return rhs_to_complex_numeric_scalar_host(&host);
    }
    rhs_to_complex_numeric_scalar_host(rhs)
}

fn rhs_to_complex_numeric_scalar_host(
    rhs: &Value,
) -> Result<(NumericScalar, NumericScalar), RuntimeError> {
    let zero = NumericScalar::F64(0.0);
    match rhs {
        Value::Complex(re, im) => Ok((NumericScalar::F64(*re), NumericScalar::F64(*im))),
        Value::Num(n) => Ok((NumericScalar::F64(*n), zero)),
        Value::Int(i) => Ok((NumericScalar::from(i.clone()), zero)),
        Value::Bool(b) => Ok((NumericScalar::F64(if *b { 1.0 } else { 0.0 }), zero)),
        Value::Tensor(t) if is_scalar_tensor(t) => Ok((
            t.numeric_value_at(0).expect("validated scalar storage"),
            zero,
        )),
        Value::ComplexTensor(t) if t.len() == 1 => Ok(t
            .numeric_value_at(0)
            .expect("validated scalar complex storage")),
        Value::LogicalArray(array) if array.data.len() == 1 => Ok((
            NumericScalar::F64(if array.data[0] != 0 { 1.0 } else { 0.0 }),
            zero,
        )),
        _ => Err(mex("NumericRequired", "RHS must be numeric")),
    }
}

pub async fn assign_tensor_scalar(
    t: Tensor,
    indices: &[usize],
    rhs: &Value,
    delete: bool,
) -> Result<Value, RuntimeError> {
    let context = crate::context::legacy::active();
    assign_tensor_scalar_in_context(context.as_ref(), t, indices, rhs, delete).await
}

pub async fn assign_tensor_scalar_in_context(
    context: Option<&crate::context::RuntimeContext>,
    t: Tensor,
    indices: &[usize],
    rhs: &Value,
    delete: bool,
) -> Result<Value, RuntimeError> {
    if indices.len() == 1 {
        let total = t.len();
        let idx = indices[0];
        if idx == 0 {
            return Err(mex("IndexOutOfBounds", "Index out of bounds"));
        }
        if delete {
            if idx > total {
                return Err(mex("IndexOutOfBounds", "Index out of bounds"));
            }
            if !is_empty_tensor(rhs) {
                return Err(mex(
                    "DeletionRequiresEmptyRhs",
                    "Indexed deletion requires empty RHS",
                ));
            }
            return delete_tensor_linear(context, t, idx);
        }
        if matches!(rhs, Value::Complex(_, _) | Value::ComplexTensor(_)) {
            return dense_scalar::assign_complex(
                context,
                dense_scalar::ComplexSource::Real(t),
                indices,
                rhs,
                false,
            )
            .await;
        }
        let (rows, cols) = dense_linear_dimensions(t.shape());
        let shape = if idx > total {
            if !(rows == 1 || cols == 1) {
                return Err(mex("IndexOutOfBounds", "Index out of bounds"));
            }
            if rows == 1 {
                ScalarShape::Growth([1, idx])
            } else {
                ScalarShape::Growth([idx, 1])
            }
        } else {
            ScalarShape::Retained(t.shared_shape())
        };
        dense_scalar::assign_real(context, t, idx - 1, shape, rhs).await
    } else if indices.len() == 2 {
        let i = indices[0];
        let mut j = indices[1];
        let (rows, cols) = dense_linear_dimensions(t.shape());
        if j == 0 {
            j = 1;
        }
        if j > cols {
            j = cols;
        }
        if i == 0 || i > rows || j == 0 {
            return Err(mex("SubscriptOutOfBounds", "Subscript out of bounds"));
        }
        if delete {
            if !is_empty_tensor(rhs) {
                return Err(mex(
                    "DeletionRequiresEmptyRhs",
                    "Indexed deletion requires empty RHS",
                ));
            }
            let selectors = [
                crate::indexing::selectors::SliceSelector::Scalar(i),
                crate::indexing::selectors::SliceSelector::Scalar(indices[1]),
            ];
            let plan = match context {
                Some(context) => crate::indexing::plan::build_index_plan_in_context(
                    context,
                    &selectors,
                    2,
                    t.shape(),
                )?,
                None => crate::indexing::plan::build_index_plan(&selectors, 2, t.shape())?,
            };
            return crate::indexing::write_slice::delete_tensor_with_plan_in_context(
                context, t, &plan, rhs,
            );
        }
        if matches!(rhs, Value::Complex(_, _) | Value::ComplexTensor(_)) {
            return dense_scalar::assign_complex(
                context,
                dense_scalar::ComplexSource::Real(t),
                indices,
                rhs,
                false,
            )
            .await;
        }
        let idx = (j - 1)
            .checked_mul(rows)
            .and_then(|column| column.checked_add(i - 1))
            .ok_or_else(|| mex("SubscriptOutOfBounds", "Subscript out of bounds"))?;
        let shape = ScalarShape::Retained(t.shared_shape());
        dense_scalar::assign_real(context, t, idx, shape, rhs).await
    } else {
        Err(mex(
            "UnsupportedAssignmentRank",
            "Only 1D/2D scalar assignment supported",
        ))
    }
}

/// Assigns one sparse matrix element, growing scalar-indexed vectors and
/// matrices without densifying its CSC representation. Selector assignment
/// deliberately remains in the slice-assignment implementation.
pub async fn assign_sparse_scalar(
    source: SparseTensor,
    indices: &[usize],
    rhs: &Value,
    delete: bool,
) -> Result<Value, RuntimeError> {
    let context = crate::context::legacy::active();
    assign_sparse_scalar_in_context(context.as_ref(), source, indices, rhs, delete).await
}
pub async fn assign_sparse_scalar_in_context(
    context: Option<&crate::context::RuntimeContext>,
    source: SparseTensor,
    indices: &[usize],
    rhs: &Value,
    delete: bool,
) -> Result<Value, RuntimeError> {
    sparse_scalar::assign(context, source, indices, rhs, delete).await
}

pub async fn assign_complex_scalar(
    t: ComplexTensor,
    indices: &[usize],
    rhs: &Value,
    delete: bool,
) -> Result<Value, RuntimeError> {
    let context = crate::context::legacy::active();
    assign_complex_scalar_in_context(context.as_ref(), t, indices, rhs, delete).await
}

pub async fn assign_complex_scalar_in_context(
    context: Option<&crate::context::RuntimeContext>,
    t: ComplexTensor,
    indices: &[usize],
    rhs: &Value,
    delete: bool,
) -> Result<Value, RuntimeError> {
    dense_scalar::assign_complex(
        context,
        dense_scalar::ComplexSource::Complex(t),
        indices,
        rhs,
        delete,
    )
    .await
}

pub async fn assign_gpu_scalar(
    handle: &runmat_accelerate_api::GpuTensorHandle,
    indices: &[usize],
    rhs: &Value,
    delete: bool,
) -> Result<Value, RuntimeError> {
    let context = crate::context::legacy::active();
    assign_gpu_scalar_in_context(context.as_ref(), handle, indices, rhs, delete).await
}

pub async fn assign_gpu_scalar_in_context(
    context: Option<&crate::context::RuntimeContext>,
    handle: &runmat_accelerate_api::GpuTensorHandle,
    indices: &[usize],
    rhs: &Value,
    delete: bool,
) -> Result<Value, RuntimeError> {
    let owner = super::plan::admission::Owner::new(context)?;
    let host = owner
        .await_stage(super::resident::gather_numeric_in_context(context, handle))
        .await??;
    let updated = match host {
        Value::Tensor(tensor) => {
            owner
                .await_stage(assign_tensor_scalar_in_context(
                    context, tensor, indices, rhs, delete,
                ))
                .await??
        }
        Value::ComplexTensor(tensor) => {
            owner
                .await_stage(assign_complex_scalar_in_context(
                    context, tensor, indices, rhs, delete,
                ))
                .await??
        }
        _ => {
            return Err(mex(
                "AccelerationOperationFailed",
                "Invalid resident assignment carrier",
            ))
        }
    };
    let protected = match rhs {
        Value::GpuTensor(rhs) => Some(rhs),
        _ => None,
    };
    owner.check()?;
    super::resident::restore_in_context(context, handle, updated, protected.as_slice())
}

#[cfg(test)]
mod tests;
