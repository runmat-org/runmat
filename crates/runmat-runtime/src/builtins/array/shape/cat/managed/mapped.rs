//! A mapped real destination over the canonical cat traversal.
use super::*;
use crate::context::host_allocation::HostControlVec;

/// Publish canonical F64 categorical codes in one output tensor. The caller
/// owns the immutable column operands and the mapping over their observations.
pub(crate) async fn mapped_column_codes(
    context: &RuntimeContext,
    captured: &CapturedHostAllocation,
    values: FunctionArgumentView<'_>,
    mut read: impl FnMut(usize, usize) -> BuiltinResult<f64>,
) -> BuiltinResult<Tensor> {
    let error = |cause| admission_error(context, cause);
    let check = || captured.check(context).map_err(error);
    check()?;
    let empty = values.is_empty();
    let geometry = if empty {
        CatGeometry {
            rank: 2,
            output_rank: 2,
            len: 0,
            has_nonempty: false,
        }
    } else {
        inspect_geometry(0, values)?
    };
    let mut shape = HostControlVec::with_capacity(geometry.rank, captured.control_owner().as_ref())
        .map_err(error)?;
    for axis in 0..geometry.rank {
        check()?;
        let extent = if empty {
            0
        } else {
            output_extent(values, axis, 0, geometry.has_nonempty)?
        };
        shape
            .try_push(extent)
            .map_err(|_| cat_err("cat: mapped geometry changed"))?;
    }
    let output_shape = &shape[..geometry.output_rank];
    let receipt = if captured.is_managed() {
        let retained = HostAllocationPlan::retained_tensor_bytes(NumericDType::F64, output_shape)
            .map_err(error)?;
        Some(admit_captured(
            context,
            captured,
            HostAllocationPlan::new(0, retained).map_err(error)?,
        )?)
    } else {
        None
    };
    let mut exact = receipt
        .as_ref()
        .map(|receipt| receipt.exact_output_tensor(context, NumericDType::F64, output_shape))
        .transpose()
        .map_err(error)?;
    let mut ordinary = if exact.is_none() {
        runmat_value::exact_capacity_vec(geometry.len).map_err(|cause| error(cause.into()))?
    } else {
        Vec::new()
    };
    let mut position = 0usize;
    let mut cooperation = crate::execution::CpuCooperationBudget::new(
        context.execution().clone(),
        captured.cancellation_token(),
    );
    if geometry.len != 0 {
        for chunk in source_chunks(0, values, &shape, &geometry)? {
            let (ordinal, _, indices) = chunk?;
            for index in indices {
                if position.is_multiple_of(CHECKPOINT_CHUNK) {
                    check()?;
                    if position != 0 {
                        cooperation
                            .checkpoint(CHECKPOINT_CHUNK as u64)
                            .await
                            .map_err(|cause| cause.into_runtime_error_in_context(Some(context)))?;
                        check()?;
                    }
                    if let Some(receipt) = &receipt {
                        receipt.checkpoint(context).map_err(error)?;
                    }
                }
                if position >= geometry.len {
                    return Err(cat_err("cat: mapped assembly exceeded its admitted output"));
                }
                let code = read(ordinal, index)?;
                if let Some(exact) = &mut exact {
                    exact
                        .set_value(position, NumericScalar::F64(code))
                        .map_err(cat_err)?;
                } else {
                    ordinary.push(code);
                }
                position += 1;
            }
        }
    }
    if position != geometry.len {
        return Err(cat_err(
            "cat: mapped assembly did not fill its admitted output",
        ));
    }
    check()?;
    let output = match exact {
        Some(exact) => exact.into_tensor().map_err(|cause| error(cause.into()))?,
        None => Tensor::new(ordinary, output_shape.to_vec()).map_err(cat_err)?,
    };
    check()?;
    Ok(output)
}
