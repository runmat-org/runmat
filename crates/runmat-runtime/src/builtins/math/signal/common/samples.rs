//! Host sample conversion shared by correlation and transfer functions.
use super::{complex_vector_to_value_with_dtype, signal_error};
use crate::{BuiltinResult, RuntimeError};
use num_complex::Complex64 as C;
use runmat_value::{NumericDType, Value};
pub(in crate::builtins::math::signal) fn invalid(name: &'static str, msg: &str) -> RuntimeError {
    signal_error(
        name,
        Some("RunMat:signal:InvalidInput"),
        format!("{name}: {msg}"),
    )
}

pub(in crate::builtins::math::signal) struct Samples {
    pub(in crate::builtins::math::signal) data: Vec<C>,
    pub(in crate::builtins::math::signal) len: usize,
    pub(in crate::builtins::math::signal) channels: usize,
    pub(in crate::builtins::math::signal) row: bool,
    pub(in crate::builtins::math::signal) complex: bool,
    pub(in crate::builtins::math::signal) single: bool,
}
impl Samples {
    pub(in crate::builtins::math::signal) async fn read(
        name: &'static str,
        v: &Value,
    ) -> BuiltinResult<Self> {
        Self::decode(name, v, false).await
    }
    pub(in crate::builtins::math::signal) async fn read_matrix(
        name: &'static str,
        v: &Value,
    ) -> BuiltinResult<Self> {
        Self::decode(name, v, true).await
    }
    async fn decode(name: &'static str, v: &Value, matrix: bool) -> BuiltinResult<Self> {
        let (data, shape, single, complex) = sample_data(name, v).await?;
        if (!matrix && data.is_empty()) || shape.iter().skip(2).any(|&n| n != 1) {
            return Err(invalid(
                name,
                "expected nonempty samples with at most two dimensions",
            ));
        }
        let row = shape.first() == Some(&1);
        let len = if row && !matrix {
            data.len()
        } else {
            shape.first().copied().unwrap_or(1)
        };
        Ok(Self {
            channels: if matrix {
                shape.get(1).copied().unwrap_or(1)
            } else {
                data.len() / len
            },
            len,
            row,
            data,
            complex,
            single,
        })
    }
    pub(in crate::builtins::math::signal) fn columns(&self) -> std::slice::ChunksExact<'_, C> {
        self.data.chunks_exact(self.len)
    }
    pub(in crate::builtins::math::signal) fn output(
        &self,
        y: &Self,
        mut result: Vec<C>,
        shape: Vec<usize>,
    ) -> BuiltinResult<Value> {
        let complex = self.complex || y.complex;
        if !complex {
            for z in &mut result {
                z.im = 0.;
            }
        }
        complex_vector_to_value_with_dtype(
            result,
            shape,
            complex,
            if self.single || y.single {
                NumericDType::F32
            } else {
                NumericDType::F64
            },
        )
    }
}

pub(in crate::builtins::math::signal) fn zeros(
    name: &'static str,
    n: usize,
) -> BuiltinResult<Vec<C>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| invalid(name, "requested result is too large"))?;
    v.resize(n, C::default());
    Ok(v)
}

pub(in crate::builtins::math::signal) async fn sample_data(
    name: &'static str,
    v: &Value,
) -> BuiltinResult<(Vec<C>, Vec<usize>, bool, bool)> {
    let x = crate::gather_if_needed_async(v).await?;
    let complex = matches!(x, Value::Complex(..) | Value::ComplexTensor(_));
    let (data, shape, single): (Vec<C>, _, _) = match x {
        Value::Num(a) => (vec![a.into()], vec![1, 1], false),
        Value::Complex(a, b) => (vec![C::new(a, b)], vec![1, 1], false),
        Value::Tensor(t) if t.integer_storage().is_none() => (
            t.materialize_f64().into_iter().map(C::from).collect(),
            t.shape().to_vec(),
            t.as_f32_slice().is_some(),
        ),
        Value::ComplexTensor(t) if t.integer_storage().is_none() => (
            t.materialize_f64()
                .into_iter()
                .map(|(a, b)| C::new(a, b))
                .collect(),
            t.shape().to_vec(),
            t.as_f32_slice().is_some(),
        ),
        _ => return Err(invalid(name, "expected single or double samples")),
    };
    Ok((data, shape, single, complex))
}
