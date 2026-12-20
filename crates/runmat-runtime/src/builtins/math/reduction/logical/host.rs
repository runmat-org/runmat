use crate::builtins::common::{
    shape::{canonical_scalar_shape, is_scalar_shape, normalize_scalar_shape},
    spec::ReductionNaN,
    tensor,
};
use crate::BuiltinResult;
use runmat_builtins::LogicalReductionKind;
use runmat_value::{CharArray, ComplexTensor, LogicalArray, NumericScalar, Tensor, Value};

use super::{arguments::ReductionSpec, shape, LogicalReductionConfig};

#[derive(Clone)]
struct TruthTensor {
    shape: Vec<usize>,
    data: Vec<TruthValue>,
}

#[derive(Clone, Copy)]
struct TruthValue {
    truthy: bool,
    has_nan: bool,
}

impl TruthValue {
    fn from_bool(truthy: bool) -> Self {
        Self {
            truthy,
            has_nan: false,
        }
    }

    fn from_numeric(value: NumericScalar) -> Self {
        Self {
            truthy: !value.is_zero(),
            has_nan: value.is_nan(),
        }
    }
}

pub(in crate::builtins::math::reduction) async fn reduce(
    config: &LogicalReductionConfig,
    value: Value,
    spec: ReductionSpec,
    nan_mode: ReductionNaN,
) -> BuiltinResult<Value> {
    let truth = TruthTensor::from_value(config, value).await?;
    apply(config, truth, spec, nan_mode)?.into_value(config)
}

impl TruthTensor {
    async fn from_value(config: &LogicalReductionConfig, value: Value) -> BuiltinResult<Self> {
        match value {
            Value::Tensor(tensor) => Ok(Self::from_tensor(tensor)),
            Value::LogicalArray(array) => Ok(Self::from_logical(array)),
            Value::Num(value) => Ok(Self {
                shape: canonical_scalar_shape(),
                data: vec![TruthValue::from_numeric(NumericScalar::F64(value))],
            }),
            Value::Int(value) => Ok(Self {
                shape: canonical_scalar_shape(),
                data: vec![TruthValue::from_bool(!value.is_zero())],
            }),
            Value::Bool(value) => Ok(Self {
                shape: canonical_scalar_shape(),
                data: vec![TruthValue::from_bool(value)],
            }),
            Value::Complex(real, imaginary) => Ok(Self {
                shape: canonical_scalar_shape(),
                data: vec![complex_truth(real, imaginary)],
            }),
            Value::ComplexTensor(tensor) => Ok(Self::from_complex(tensor)),
            Value::CharArray(array) => Ok(Self::from_char(array)),
            Value::GpuTensor(handle) => {
                let tensor = crate::builtins::common::gpu_helpers::gather_tensor_async(&handle)
                    .await?;
                Ok(Self::from_tensor(tensor))
            }
            other => Err(config.error(
                config.invalid_input,
                format!(
                    "unsupported input type {__vt_other}; expected numeric, logical, complex, or character data", __vt_other = crate::value_text!(other)
                ),
            )),
        }
    }

    fn from_tensor(tensor: Tensor) -> Self {
        let data = (0..tensor.len())
            .map(|index| {
                TruthValue::from_numeric(
                    tensor
                        .numeric_value_at(index)
                        .expect("tensor storage length is authoritative"),
                )
            })
            .collect();
        Self {
            shape: normalized_shape(tensor.shape(), tensor.len()),
            data,
        }
    }

    fn from_logical(array: LogicalArray) -> Self {
        Self {
            shape: array.shape.to_vec(),
            data: array
                .data
                .iter()
                .map(|value| TruthValue::from_bool(*value != 0))
                .collect(),
        }
    }

    fn from_complex(tensor: ComplexTensor) -> Self {
        let data = if let Some(storage) = tensor.integer_storage() {
            (0..storage.len())
                .map(|index| {
                    TruthValue::from_bool(
                        storage
                            .is_nonzero_at(index)
                            .expect("complex integer storage length is authoritative"),
                    )
                })
                .collect()
        } else {
            tensor
                .materialize_f64()
                .iter()
                .map(|(real, imaginary)| complex_truth(*real, *imaginary))
                .collect()
        };
        Self {
            shape: tensor.shape().to_vec(),
            data,
        }
    }

    fn from_char(array: CharArray) -> Self {
        Self {
            shape: vec![array.rows, array.cols],
            data: array
                .data()
                .iter()
                .map(|character| TruthValue::from_bool(u32::from(*character) != 0))
                .collect(),
        }
    }

    fn reduce_dimension(
        &self,
        config: &LogicalReductionConfig,
        dimension: usize,
        nan_mode: ReductionNaN,
    ) -> BuiltinResult<Self> {
        if dimension == 0 {
            return Err(config.error(config.invalid_argument, "dimensions must be positive"));
        }
        if is_scalar_shape(&self.shape) {
            let value = self.data.first().copied();
            return Ok(Self {
                shape: canonical_scalar_shape(),
                data: vec![TruthValue::from_bool(reduce_values(
                    config.kind,
                    value.into_iter(),
                    nan_mode,
                ))],
            });
        }
        if dimension > self.shape.len() {
            return Ok(self.clone());
        }

        let axis = dimension - 1;
        let reduce_len = self.shape[axis];
        let stride_before = shape::product(&self.shape[..axis]);
        let stride_after = shape::product(&self.shape[axis + 1..]);
        let mut output_shape = self.shape.clone();
        output_shape[axis] = 1;
        let mut output = Vec::with_capacity(stride_before.saturating_mul(stride_after));
        if stride_before == 0 || stride_after == 0 {
            return Ok(Self {
                shape: output_shape,
                data: output,
            });
        }

        for after in 0..stride_after {
            for before in 0..stride_before {
                let values = (0..reduce_len).filter_map(|offset| {
                    let index =
                        before + offset * stride_before + after * stride_before * reduce_len;
                    self.data.get(index).copied()
                });
                output.push(TruthValue::from_bool(reduce_values(
                    config.kind,
                    values,
                    nan_mode,
                )));
            }
        }
        Ok(Self {
            shape: output_shape,
            data: output,
        })
    }

    fn into_value(self, config: &LogicalReductionConfig) -> BuiltinResult<Value> {
        if self.data.len() == 1 {
            return Ok(Value::Bool(self.data[0].truthy));
        }
        let shape = normalized_shape(&self.shape, self.data.len());
        let data = self
            .data
            .into_iter()
            .map(|value| u8::from(value.truthy))
            .collect();
        LogicalArray::new(data, shape)
            .map(Value::LogicalArray)
            .map_err(|error| config.error(config.internal, error))
    }
}

fn apply(
    config: &LogicalReductionConfig,
    tensor: TruthTensor,
    spec: ReductionSpec,
    nan_mode: ReductionNaN,
) -> BuiltinResult<TruthTensor> {
    let dimensions = shape::dimensions(&spec, &tensor.shape);
    let mut current = tensor;
    for dimension in dimensions {
        current = current.reduce_dimension(config, dimension, nan_mode)?;
    }
    Ok(current)
}

fn reduce_values(
    kind: LogicalReductionKind,
    values: impl IntoIterator<Item = TruthValue>,
    nan_mode: ReductionNaN,
) -> bool {
    let mut result = matches!(kind, LogicalReductionKind::All);
    for value in values {
        if value.has_nan && matches!(nan_mode, ReductionNaN::Omit) {
            continue;
        }
        match kind {
            LogicalReductionKind::All => {
                result &= value.truthy;
                if !result {
                    break;
                }
            }
            LogicalReductionKind::Any => {
                result |= value.truthy;
                if result {
                    break;
                }
            }
        }
    }
    result
}

fn complex_truth(real: f64, imaginary: f64) -> TruthValue {
    TruthValue {
        truthy: real != 0.0 || imaginary != 0.0 || real.is_nan() || imaginary.is_nan(),
        has_nan: real.is_nan() || imaginary.is_nan(),
    }
}

fn normalized_shape(shape: &[usize], data_len: usize) -> Vec<usize> {
    if tensor::element_count(shape) == data_len {
        normalize_scalar_shape(shape)
    } else if is_scalar_shape(shape) {
        if data_len == 0 {
            Vec::new()
        } else {
            vec![data_len]
        }
    } else {
        shape.to_vec()
    }
}

// Count qualifying stored values per output position. Every implicit zero
// defeats all and leaves any unchanged. An omitted NaN is neutral for both.
pub(super) fn reduce_sparse(
    config: &LogicalReductionConfig,
    matrix: &runmat_value::SparseTensor,
    spec: ReductionSpec,
    nan_mode: ReductionNaN,
) -> BuiltinResult<Value> {
    use runmat_value::SparseTensor;
    let dims = shape::dimensions(&spec, &matrix.shape());
    let by_row = dims.contains(&1);
    let by_col = dims.contains(&2);
    let rows = if by_row { 1 } else { matrix.rows };
    let cols = if by_col { 1 } else { matrix.cols };
    let width = if by_row { matrix.rows } else { 1 };
    let height = if by_col { matrix.cols } else { 1 };
    let group = width
        .checked_mul(height)
        .ok_or_else(|| config.error(config.invalid_input, "sparse reduction extent overflow"))?;
    let all = matches!(config.kind, LogicalReductionKind::All);
    let mut ptrs = vec![0];
    let mut indices = Vec::new();
    let mut counts = std::collections::BTreeMap::<usize, usize>::new();
    for out_col in 0..cols {
        let start = if by_col { 0 } else { out_col };
        for i in matrix.col_ptrs[start]..matrix.col_ptrs[start + height] {
            let value = if let Some(x) = matrix.numeric_value_at(i) {
                TruthValue::from_numeric(x)
            } else if let Some(z) = matrix.complex_value_at(i) {
                complex_truth(z.0, z.1)
            } else {
                return Err(config.error(config.invalid_input, "invalid sparse value storage"));
            };
            let qualifies = if value.has_nan && matches!(nan_mode, ReductionNaN::Omit) {
                all
            } else {
                value.truthy
            };
            if qualifies {
                let row = if by_row { 0 } else { matrix.row_indices[i] };
                *counts.entry(row).or_default() += 1;
            }
        }
        if all && group == 0 {
            indices
                .try_reserve(rows)
                .map_err(|_| config.error(config.invalid_input, "logical result too large"))?;
            indices.extend(0..rows);
        } else {
            indices.extend(
                counts
                    .iter()
                    .filter_map(|(&row, &count)| (!all || count == group).then_some(row)),
            );
            counts.clear();
        }
        ptrs.push(indices.len());
    }
    SparseTensor::new_logical(rows, cols, ptrs, indices)
        .map(Value::SparseTensor)
        .map_err(|e| config.error(config.invalid_input, e))
}
