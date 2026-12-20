use super::*;

pub(super) async fn reduction_max(
    runtime: Option<&crate::context::RuntimeContext>,
    value: Value,
    args: ReductionArgs,
    demand: super::extrema_provider::ExtremaDemand,
) -> BuiltinResult<super::extrema_provider::ExtremaResult> {
    match value {
        ref input if crate::builtins::array::shape::temporal::supported(input) => {
            let (values, metadata) = crate::builtins::array::shape::temporal::project(input, true)?;
            let eval = reduction_max_host(Value::Tensor(values), &args)?;
            let tensor = crate::builtins::common::tensor::value_into_tensor(eval.values)
                .map_err(max_internal_error)?;
            let result = metadata.restore(tensor).await?;
            Ok(super::extrema_provider::ExtremaResult::from_pair(
                demand,
                result,
                eval.indices,
            ))
        }
        Value::SparseTensor(matrix) => {
            let dims =
                geometry::resolve_reduction_dims(&[matrix.rows, matrix.cols], &args.selection)?;
            crate::builtins::math::reduction::sparse_extrema::reduce(
                &matrix,
                &dims.reduced_dims,
                args.linear_index || dims.reduce_all,
                matches!(args.nan_mode, ReductionNaN::Omit),
                demand,
                |a, b| {
                    if matrix.is_complex() {
                        should_replace_complex(a, b, args.comparison)
                    } else {
                        should_replace_real(a.0, b.0, args.comparison)
                    }
                },
            )
            .map_err(max_internal_error)
        }

        Value::GpuTensor(handle) => {
            if let Some(eval) = reduction_max_gpu(runtime, handle.clone(), &args, demand).await? {
                return Ok(eval);
            }
            // Fall back to host if GPU path is unavailable.
            let value = super::extrema_provider::ExtremaKind::Max
                .gather(&handle)
                .await?;
            reduction_max_host(value, &args).map(|eval| {
                super::extrema_provider::ExtremaResult::from_pair(demand, eval.values, eval.indices)
            })
        }
        other => reduction_max_host(other, &args).map(|eval| {
            super::extrema_provider::ExtremaResult::from_pair(demand, eval.values, eval.indices)
        }),
    }
}

mod provider;
use provider::reduction_max_gpu;

mod host;
use host::reduction_max_host;
pub(super) use host::{materialize_for_max, InputData};

mod selection;
pub(super) use selection::{should_replace_complex, should_replace_real};

pub(super) mod geometry;
