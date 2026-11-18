//! Deterministic, typed reference implementation of resident selection.
use super::*;
use runmat_accelerate_api::{
    ResidentMaskCapability, ResidentMaskOperation, ResidentMaskPlan, ResidentMaskResources,
    ResidentSelectPlan,
};

impl InProcessProvider {
    pub(super) fn mask_capability(plan: &ResidentMaskPlan) -> ResidentMaskCapability {
        let bytes = plan.output_lanes() * plan.element_type().element_size();
        if bytes > isize::MAX as usize {
            return ResidentMaskCapability::ResourceLimit;
        }
        ResidentMaskCapability::Ready(ResidentMaskResources {
            output_buffer_bytes: bytes as u64,
            uniform_buffer_bytes: 0,
            dispatches: 0,
            queue_submissions: 0,
        })
    }

    pub(super) fn mask_impl(
        &self,
        plan: &ResidentMaskPlan,
        input: &GpuTensorHandle,
        keep: Option<&GpuTensorHandle>,
    ) -> Result<GpuTensorHandle> {
        plan.validate_operands(input, keep)?;
        ensure!(
            matches!(
                Self::mask_capability(plan),
                ResidentMaskCapability::Ready(_)
            ),
            "resident mask exceeds the in-process allocation limit"
        );
        let output = {
            let guard = numeric_registry()
                .lock_for(self.device_id)
                .map_err(|_| anyhow!("mask allocation owner is poisoned"))?;
            let payload = guard
                .get(input)
                .ok_or_else(|| anyhow!("mask input is not a live owned allocation"))?;
            ensure!(
                payload.len() == plan.output_lanes(),
                "resident mask input extent changed"
            );
            let keep = keep
                .map(|keep| {
                    let data = guard
                        .get(keep)
                        .ok_or_else(|| anyhow!("keep mask is not a live owned allocation"))?;
                    ensure!(
                        guard.producer_is_logical(keep) == Some(true)
                            && data.len() == plan.elements(),
                        "keep mask is not a logical producer in the admitted geometry"
                    );
                    Ok(data)
                })
                .transpose()?;
            let lanes = if plan.storage() == GpuTensorStorage::ComplexInterleaved {
                2
            } else {
                1
            };
            macro_rules! execute {
                ($values:expr, $float:ty) => {{
                    let mut result = Vec::new();
                    result.try_reserve_exact(plan.output_lanes())?;
                    match plan.operation() {
                        ResidentMaskOperation::UniformKeep { threshold } => {
                            result.extend($values.iter().map(|&value| {
                                if value >= (threshold as $float) {
                                    1.0
                                } else {
                                    0.0
                                }
                            }));
                        }
                        ResidentMaskOperation::PositiveScale { scale } => {
                            let keep = keep.expect("validated logical mask");
                            for (index, element) in $values.chunks_exact(lanes).enumerate() {
                                if nonzero_mask(keep, index)? {
                                    result.extend(element.iter().map(|&value| {
                                        if value == 0.0 || !value.is_finite() {
                                            value
                                        } else {
                                            value * (scale as $float)
                                        }
                                    }));
                                } else {
                                    result.extend(std::iter::repeat_n(0.0, lanes));
                                }
                            }
                        }
                    }
                    result
                }};
            }
            match payload {
                InProcessNumericData::F32(values) => {
                    InProcessNumericData::F32(execute!(values, f32))
                }
                InProcessNumericData::F64(values) => {
                    InProcessNumericData::F64(execute!(values, f64))
                }
                InProcessNumericData::Integer(_) => {
                    unreachable!("resident mask authenticates floating storage")
                }
            }
        };
        self.allocate_produced(
            output,
            plan.shape().to_vec(),
            plan.storage(),
            plan.logical_output(),
        )
    }

    pub(super) fn select_impl(
        &self,
        mask: &GpuTensorHandle,
        then_value: &GpuTensorHandle,
        else_value: &GpuTensorHandle,
    ) -> Result<GpuTensorHandle> {
        let plan = ResidentSelectPlan::matching_float(mask, then_value, else_value)?;
        let lanes = if plan.storage() == GpuTensorStorage::ComplexInterleaved {
            2
        } else {
            1
        };
        let output = {
            let guard = numeric_registry()
                .lock_for(self.device_id)
                .map_err(|_| anyhow!("select allocation owner is poisoned"))?;
            let mask_data = guard
                .get(mask)
                .ok_or_else(|| anyhow!("select mask is not a live owned allocation"))?;
            let then_data = guard
                .get(then_value)
                .ok_or_else(|| anyhow!("select then branch is not a live owned allocation"))?;
            let else_data = guard
                .get(else_value)
                .ok_or_else(|| anyhow!("select else branch is not a live owned allocation"))?;
            ensure!(
                guard.producer_is_logical(mask) == Some(true),
                "select mask is not a logical producer"
            );
            for (handle, data) in [
                (mask, mask_data),
                (then_value, then_data),
                (else_value, else_data),
            ] {
                let count = usize::try_from(handle.view().checked_element_count()?)?;
                let input_lanes =
                    if handle.physical().storage() == GpuTensorStorage::ComplexInterleaved {
                        2
                    } else {
                        1
                    };
                ensure!(
                    count.checked_mul(input_lanes) == Some(data.len()),
                    "select input payload size mismatch"
                );
            }
            let inputs = [mask, then_value, else_value];
            match (then_data, else_data) {
                (InProcessNumericData::F32(then_data), InProcessNumericData::F32(else_data)) => {
                    InProcessNumericData::F32(select_data(
                        &plan, inputs, mask_data, then_data, else_data, lanes,
                    )?)
                }
                (InProcessNumericData::F64(then_data), InProcessNumericData::F64(else_data)) => {
                    InProcessNumericData::F64(select_data(
                        &plan, inputs, mask_data, then_data, else_data, lanes,
                    )?)
                }
                _ => {
                    return Err(runmat_accelerate_api::unsupported_provider_operation(
                        "select requires matching native floating branches",
                    ))
                }
            }
        };
        let storage = plan.storage();
        let result = self.allocate_numeric_data(output, plan.into_shape(), storage)?;
        ensure!(
            ![mask, then_value, else_value]
                .iter()
                .any(|input| result.shares_allocation_with(input)),
            "select returned an aliased allocation"
        );
        Ok(result)
    }
}

fn select_data<T: Copy>(
    plan: &ResidentSelectPlan,
    inputs: [&GpuTensorHandle; 3],
    mask: &InProcessNumericData,
    then_value: &[T],
    else_value: &[T],
    lanes: usize,
) -> Result<Vec<T>> {
    let mut result = Vec::new();
    result.try_reserve_exact(plan.output_lanes())?;
    if plan.is_empty() {
        return Ok(result);
    }
    let strides = inputs.map(|handle| {
        if let Some(info) = runmat_accelerate_api::handle_transpose_info(handle) {
            vec![info.base_rows, 1]
        } else {
            runtime_compute_strides(handle.shape())
        }
    });
    for index in 0..plan.len() {
        let offset = |operand: usize| {
            runtime_broadcast_index(
                index,
                plan.shape(),
                inputs[operand].shape(),
                &strides[operand],
            )
        };
        let (data, start) = if nonzero_mask(mask, offset(0))? {
            (then_value, offset(1) * lanes)
        } else {
            (else_value, offset(2) * lanes)
        };
        result.extend_from_slice(&data[start..start + lanes]);
    }
    Ok(result)
}

fn nonzero_mask(data: &InProcessNumericData, index: usize) -> Result<bool> {
    match data {
        InProcessNumericData::F32(values) => Ok(values[index] != 0.0),
        InProcessNumericData::F64(values) => Ok(values[index] != 0.0),
        InProcessNumericData::Integer(_) => {
            Err(runmat_accelerate_api::unsupported_provider_operation(
                "select logical mask requires floating physical storage",
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::executor::block_on;
    use runmat_accelerate_api::HostLogicalTensorView;

    #[test]
    fn selects_exact_real_bits_with_three_way_broadcast_and_distinct_owner() {
        let provider = InProcessProvider::new();
        let mask = provider
            .upload_logical(&HostLogicalTensorView {
                data: &[1, 0],
                shape: &[2, 1],
            })
            .unwrap();
        let then_value = provider
            .upload_numeric(&HostNumericTensorView {
                data: HostNumericDataView::F32(&[f32::NAN, f32::INFINITY, -0.0]),
                shape: &[1, 3],
                storage: GpuTensorStorage::Real,
            })
            .unwrap();
        let else_value = provider
            .upload_numeric(&HostNumericTensorView {
                data: HostNumericDataView::F32(&[-f32::INFINITY, 7.0, 0.0]),
                shape: &[1, 3],
                storage: GpuTensorStorage::Real,
            })
            .unwrap();
        let output = block_on(provider.select(&mask, &then_value, &else_value)).unwrap();
        assert_eq!(output.shape(), &[2, 3]);
        assert_eq!(output.physical().element_type(), NumericElementType::F32);
        assert!(!output.view().is_logical());
        assert!(!output.shares_allocation_with(&mask));
        assert!(!output.shares_allocation_with(&then_value));
        assert!(!output.shares_allocation_with(&else_value));
        let HostNumericDataOwned::F32(actual) =
            block_on(provider.download_numeric(&output)).unwrap().data
        else {
            panic!("select changed the output class");
        };
        assert!(actual[0].is_nan());
        assert_eq!(actual[1], f32::NEG_INFINITY);
        assert_eq!(actual[2], f32::INFINITY);
        assert_eq!(actual[3], 7.0);
        assert_eq!(actual[4].to_bits(), (-0.0f32).to_bits());
        assert_eq!(actual[5].to_bits(), 0.0f32.to_bits());
        drop((mask, then_value, else_value));
        assert_eq!(
            block_on(provider.download_numeric(&output)).unwrap().shape,
            vec![2, 3]
        );
    }

    #[test]
    fn rejects_nonlogical_mixed_class_foreign_and_incompatible_shape() {
        let provider = InProcessProvider::new();
        let mask = provider
            .upload_logical(&HostLogicalTensorView {
                data: &[1, 0],
                shape: &[2, 1],
            })
            .unwrap();
        let f64_values = provider
            .upload(&HostTensorView {
                data: &[1.0, 2.0],
                shape: &[2, 1],
            })
            .unwrap();
        let f32_values = provider
            .upload_numeric(&HostNumericTensorView {
                data: HostNumericDataView::F32(&[1.0, 2.0]),
                shape: &[2, 1],
                storage: GpuTensorStorage::Real,
            })
            .unwrap();
        assert!(block_on(provider.select(&f64_values, &f64_values, &f64_values)).is_err());
        assert!(block_on(provider.select(&mask, &f64_values, &f32_values)).is_err());
        let mismatch = provider
            .upload(&HostTensorView {
                data: &[1.0, 2.0, 3.0],
                shape: &[3, 1],
            })
            .unwrap();
        assert!(block_on(provider.select(&mask, &f64_values, &mismatch)).is_err());
        let foreign = InProcessProvider::new()
            .upload(&HostTensorView {
                data: &[1.0],
                shape: &[1, 1],
            })
            .unwrap();
        assert!(block_on(provider.select(&mask, &f64_values, &foreign)).is_err());
    }

    #[test]
    fn selects_complex_pairs_bit_exactly_without_operand_transfer() {
        let provider = InProcessProvider::new();
        let complex = |shape: &[usize], data: &[f32]| {
            provider
                .upload_numeric(&HostNumericTensorView {
                    data: HostNumericDataView::F32(data),
                    shape,
                    storage: GpuTensorStorage::ComplexInterleaved,
                })
                .unwrap()
        };
        let mask = provider
            .upload_logical(&HostLogicalTensorView {
                data: &[1, 0],
                shape: &[2, 1],
            })
            .unwrap();
        let payload = f32::from_bits(0x7fc0_0021);
        let then_value = complex(&[1, 2], &[payload, -0.0, f32::INFINITY, -f32::INFINITY]);
        let zero = complex(&[1, 1], &[0.0, 0.0]);
        let real = provider
            .upload_numeric(&HostNumericTensorView {
                data: HostNumericDataView::F32(&[0.0]),
                shape: &[1, 1],
                storage: GpuTensorStorage::Real,
            })
            .unwrap();
        assert!(ResidentSelectPlan::new(&mask, &then_value, &zero).is_err());
        let plan = ResidentSelectPlan::matching_float(&mask, &then_value, &zero).unwrap();
        assert!(provider.resident_select_supported(&plan));
        assert!(ResidentSelectPlan::matching_float(&mask, &then_value, &mask).is_err());
        assert!(ResidentSelectPlan::matching_float(&mask, &then_value, &real).is_err());
        provider.reset_telemetry();
        let output = block_on(provider.select(&mask, &then_value, &zero)).unwrap();
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
        assert_eq!(provider.telemetry_snapshot().upload_bytes, 0);
        assert_eq!(output.shape(), &[2, 2]);
        assert_eq!(
            output.physical().storage(),
            GpuTensorStorage::ComplexInterleaved
        );
        assert_eq!(output.physical().element_type(), NumericElementType::F32);
        assert!(!output.shares_allocation_with(&then_value));
        let HostNumericDataOwned::F32(result) =
            block_on(provider.download_numeric(&output)).unwrap().data
        else {
            panic!("complex select changed the floating class");
        };
        assert_eq!(
            result.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            [
                payload,
                -0.0,
                0.0,
                0.0,
                f32::INFINITY,
                -f32::INFINITY,
                0.0,
                0.0
            ]
            .map(f32::to_bits)
        );
    }

    #[test]
    fn resident_mask_classifies_once_and_scales_complex_components_exactly() {
        let provider = InProcessProvider::new();
        let shape = &[2, 2];
        let upload = |storage, values| {
            provider
                .upload_numeric(&HostNumericTensorView {
                    shape,
                    data: HostNumericDataView::F32(values),
                    storage,
                })
                .unwrap()
        };
        let draws = upload(GpuTensorStorage::Real, &[0.5, 0.75, 0.25, 0.875]);
        let payload = f32::from_bits(0x7fc0_0081);
        let input = upload(
            GpuTensorStorage::ComplexInterleaved,
            &[
                f32::NAN,
                f32::INFINITY,
                payload,
                -0.0,
                42.0,
                -f32::INFINITY,
                1.5,
                -2.0,
            ],
        );
        let classify = ResidentMaskPlan::uniform_keep(
            shape,
            ProviderPrecision::F32,
            f64::from_bits(0.5_f64.to_bits() + 1),
        )
        .unwrap();
        let scale = ResidentMaskPlan::positive_scale(
            shape,
            ProviderPrecision::F32,
            GpuTensorStorage::ComplexInterleaved,
            2.0,
        )
        .unwrap();
        let ResidentMaskCapability::Ready(resources) = provider.resident_mask_capability(&scale)
        else {
            panic!("native mask capability");
        };
        assert_eq!(resources.output_buffer_bytes, 32);
        provider.reset_telemetry();
        let keep = block_on(provider.resident_mask(&classify, &draws, None)).unwrap();
        assert!(keep.view().is_logical());
        assert!(!keep.shares_allocation_with(&draws));
        assert!(block_on(provider.resident_mask(&scale, &input, Some(&draws))).is_err());
        let output = block_on(provider.resident_mask(&scale, &input, Some(&keep))).unwrap();
        assert!(!output.shares_allocation_with(&input));
        assert_eq!(
            output.physical().requested_bytes(),
            resources.output_buffer_bytes
        );
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
        assert_eq!(provider.telemetry_snapshot().upload_bytes, 0);
        let HostNumericDataOwned::F32(actual) =
            block_on(provider.download_numeric(&output)).unwrap().data
        else {
            panic!("native complex output");
        };
        assert_eq!(
            actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            [0.0, 0.0, payload, -0.0, 0.0, 0.0, 3.0, -4.0].map(f32::to_bits),
        );
    }

    #[test]
    fn empty_output_keeps_shape_and_native_class() {
        let provider = InProcessProvider::new();
        let mask = provider
            .upload_logical(&HostLogicalTensorView {
                data: &[],
                shape: &[0, 2],
            })
            .unwrap();
        let branch = provider
            .upload(&HostTensorView {
                data: &[3.0, 4.0],
                shape: &[1, 2],
            })
            .unwrap();
        let output = block_on(provider.select(&mask, &branch, &branch)).unwrap();
        assert_eq!(output.shape(), &[0, 2]);
        assert_eq!(
            block_on(provider.download(&output)).unwrap().data,
            Vec::<f64>::new()
        );
    }
}
