//! Resident selection using the shared fused broadcast dispatch.
use super::*;
use runmat_accelerate_api::{
    NumericElementType, ResidentMaskCapability, ResidentMaskPlan, ResidentMaskResources,
    ResidentSelectPlan,
};

impl WgpuProvider {
    pub(in crate::backend::wgpu::provider) fn resident_mask_geometry(
        &self,
        plan: &ResidentMaskPlan,
    ) -> ResidentMaskCapability {
        let precision = match self.precision {
            NumericPrecision::F32 => runmat_accelerate_api::ProviderPrecision::F32,
            NumericPrecision::F64 => runmat_accelerate_api::ProviderPrecision::F64,
        };
        if plan.precision() != precision || !self.ieee_words_available(self.precision) {
            return ResidentMaskCapability::UnsupportedOperation;
        }
        let element_size = plan.element_type().element_size();
        let Some(output_bytes) = crate::backend::wgpu::residency::BufferResidency::requested_bytes(
            plan.output_lanes(),
            element_size,
        ) else {
            return ResidentMaskCapability::ResourceLimit;
        };
        let max_storage = u64::from(self.adapter_limits.max_storage_buffer_binding_size);
        let uniform_bytes =
            std::mem::size_of::<crate::backend::wgpu::params::FusionParams>() as u64;
        let storage_bindings = if plan.logical_output() { 2 } else { 3 };
        let bounds_fit = plan
            .output_lanes()
            .checked_mul(element_size / 4)
            .is_some_and(|words| u32::try_from(words).is_ok())
            && output_bytes <= self.adapter_limits.max_buffer_size
            && output_bytes <= max_storage
            && self.adapter_limits.max_uniform_buffers_per_shader_stage >= 1
            && uniform_bytes <= u64::from(self.adapter_limits.max_uniform_buffer_binding_size)
            && uniform_bytes <= self.adapter_limits.max_buffer_size
            && self.linear_launch.workgroup() <= self.adapter_limits.max_compute_workgroup_size_x
            && self.linear_launch.workgroup()
                <= self.adapter_limits.max_compute_invocations_per_workgroup
            && super::backend_shared::validate_compute_binding_counts(
                "resident mask",
                storage_bindings,
                storage_bindings + 1,
                &self.adapter_limits,
            )
            .is_ok();
        if !bounds_fit {
            return ResidentMaskCapability::ResourceLimit;
        }
        let Some(capacity) = self
            .linear_launch
            .chunk_capacity()
            .filter(|&capacity| capacity != 0)
        else {
            return ResidentMaskCapability::ResourceLimit;
        };
        let Ok(dispatches) = u32::try_from(plan.elements().div_ceil(capacity)) else {
            return ResidentMaskCapability::ResourceLimit;
        };
        let Some(queue_submissions) = dispatches.checked_add(1) else {
            return ResidentMaskCapability::ResourceLimit;
        };
        ResidentMaskCapability::Ready(ResidentMaskResources {
            output_buffer_bytes: output_bytes,
            uniform_buffer_bytes: uniform_bytes,
            dispatches,
            queue_submissions,
        })
    }

    pub(in crate::backend::wgpu::provider) fn resident_mask_exec(
        &self,
        plan: &ResidentMaskPlan,
        input: &GpuTensorHandle,
        keep: Option<&GpuTensorHandle>,
    ) -> runmat_accelerate_api::ProviderExecutionResult<GpuTensorHandle> {
        use runmat_accelerate_api::ProviderExecutionError;
        plan.validate_operands(input, keep)?;
        for (operand, extent) in std::iter::once((input, plan.output_lanes()))
            .chain(keep.map(|mask| (mask, plan.elements())))
        {
            let entry = self.get_entry_raw(operand)?;
            if !(entry.len == extent
                && entry.element_type == plan.element_type()
                && entry.storage == operand.physical().storage()
                && entry.logical == operand.view().is_logical()
                && entry.buffer.size()
                    <= u64::from(self.adapter_limits.max_storage_buffer_binding_size))
            {
                return Err(
                    anyhow!("resident mask backing buffer differs from its admitted view").into(),
                );
            }
        }
        let resources = match self.resident_mask_geometry(plan) {
            ResidentMaskCapability::Ready(resources) => resources,
            ResidentMaskCapability::UnsupportedOperation => {
                return Err(ProviderExecutionError::from(
                    runmat_accelerate_api::unsupported_provider_operation(
                        "resident mask precision is unavailable",
                    ),
                ))
            }
            ResidentMaskCapability::ResourceLimit => {
                return Err(anyhow!("resident mask exceeds device resources").into())
            }
        };
        let inputs = std::iter::once(input.clone())
            .chain(keep.cloned())
            .collect::<Vec<_>>();
        let result = self
            .fused_resident_mask_exec(
                &crate::backend::wgpu::shaders::select::mask_shader(
                    self.precision,
                    plan.storage(),
                    plan.logical_output(),
                ),
                &inputs,
                plan,
            )
            .map_err(|source| ProviderExecutionError::from(source).with_unproven_effects())?;
        if result.physical().requested_bytes() != resources.output_buffer_bytes
            || inputs
                .iter()
                .any(|input| result.shares_allocation_with(input))
        {
            return Err(ProviderExecutionError::from(anyhow!(
                "resident mask output differs from its physical quote"
            ))
            .after_effect());
        }
        Ok(result)
    }

    pub(in crate::backend::wgpu::provider) fn select_geometry_supported(
        &self,
        plan: &ResidentSelectPlan,
    ) -> bool {
        let expected = match self.precision {
            NumericPrecision::F32 => NumericElementType::F32,
            NumericPrecision::F64 => NumericElementType::F64,
        };
        let Some(uniform_bytes) = crate::backend::wgpu_geometry::fusion_broadcast_uniform_bytes(
            3,
            crate::backend::wgpu::params::BCAST_MAX_RANK,
        ) else {
            return false;
        };
        let Some(output_bytes) = u64::try_from(plan.output_lanes().max(1))
            .ok()
            .and_then(|len| len.checked_mul(expected.element_size() as u64))
        else {
            return false;
        };
        plan.element_type() == expected
            && plan.shape().len() <= crate::backend::wgpu::params::BCAST_MAX_RANK
            && plan
                .shape()
                .iter()
                .all(|&extent| u32::try_from(extent).is_ok())
            && plan
                .output_lanes()
                .checked_mul(expected.element_size() / 4)
                .is_some_and(|words| u32::try_from(words).is_ok())
            && self
                .linear_launch
                .chunk_capacity()
                .is_some_and(|capacity| capacity != 0)
            && uniform_bytes <= u64::from(self.adapter_limits.max_uniform_buffer_binding_size)
            && output_bytes <= self.adapter_limits.max_buffer_size
            && output_bytes <= u64::from(self.adapter_limits.max_storage_buffer_binding_size)
            && super::backend_shared::validate_compute_binding_counts(
                "select",
                4,
                5,
                &self.adapter_limits,
            )
            .is_ok()
    }

    pub(crate) fn select_exec(
        &self,
        mask: &GpuTensorHandle,
        then_value: &GpuTensorHandle,
        else_value: &GpuTensorHandle,
    ) -> Result<GpuTensorHandle> {
        let plan = ResidentSelectPlan::matching_float(mask, then_value, else_value)?;
        // Authenticate before reporting a capability decline. A foreign or
        // released allocation is an ownership failure, not a fallback signal.
        let entries = [
            self.get_entry_raw(mask)?,
            self.get_entry_raw(then_value)?,
            self.get_entry_raw(else_value)?,
        ];
        if !self.select_geometry_supported(&plan) {
            return Err(runmat_accelerate_api::unsupported_provider_operation(
                "select precision or broadcast extent exceeds GPU limits",
            ));
        }
        // Authenticate all three physical records before allocation or submission.
        // The fused dispatcher performs the same check when it binds the records.
        for (index, (handle, entry)) in [mask, then_value, else_value]
            .into_iter()
            .zip(&entries)
            .enumerate()
        {
            let storage = if index == 0 {
                GpuTensorStorage::Real
            } else {
                plan.storage()
            };
            let lanes = if storage == GpuTensorStorage::ComplexInterleaved {
                2
            } else {
                1
            };
            let count = usize::try_from(handle.view().checked_element_count()?)?;
            ensure!(
                entry.element_type == plan.element_type()
                    && entry.storage == storage
                    && (index != 0 || entry.logical)
                    && count.checked_mul(lanes) == Some(entry.len)
                    && entry.buffer.size()
                        <= u64::from(self.adapter_limits.max_storage_buffer_binding_size),
                "select input allocation and view disagree"
            );
            super::backend_shared::fusion_operand_layout(handle, entry, plan.shape())?;
        }
        let output = self.fused_resident_select_exec(
            &crate::backend::wgpu::shaders::select::shader(self.precision, plan.storage()),
            &[mask.clone(), then_value.clone(), else_value.clone()],
            &plan,
        )?;
        ensure!(
            ![mask, then_value, else_value]
                .iter()
                .any(|input| output.shares_allocation_with(input)),
            "select provider returned an aliased output"
        );
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::executor::block_on;
    use runmat_accelerate_api::{
        AccelProvider, HostLogicalTensorView, HostNumericDataOwned, HostNumericDataView,
        HostNumericTensorView,
    };

    #[test]
    #[ignore = "requires provisioned WGPU adapter; run explicitly with --ignored"]
    fn actual_wgpu_selects_selected_bits_with_broadcast_and_no_input_alias() {
        let provider = crate::backend::wgpu::provider::register_wgpu_provider(
            crate::backend::wgpu::provider::WgpuProviderOptions::default(),
        )
        .expect("resident select qualification requires a WGPU adapter");
        let mask = provider
            .upload_logical(&HostLogicalTensorView {
                data: &[1, 0],
                shape: &[2, 1],
            })
            .unwrap();
        let (then_value, else_value) = match provider.precision() {
            runmat_accelerate_api::ProviderPrecision::F32 => (
                provider
                    .upload_numeric(&HostNumericTensorView {
                        data: HostNumericDataView::F32(&[f32::NAN, f32::INFINITY, -0.0]),
                        shape: &[1, 3],
                        storage: GpuTensorStorage::Real,
                    })
                    .unwrap(),
                provider
                    .upload_numeric(&HostNumericTensorView {
                        data: HostNumericDataView::F32(&[f32::NEG_INFINITY, 7.0, 0.0]),
                        shape: &[1, 3],
                        storage: GpuTensorStorage::Real,
                    })
                    .unwrap(),
            ),
            runmat_accelerate_api::ProviderPrecision::F64 => (
                provider
                    .upload_numeric(&HostNumericTensorView {
                        data: HostNumericDataView::F64(&[f64::NAN, f64::INFINITY, -0.0]),
                        shape: &[1, 3],
                        storage: GpuTensorStorage::Real,
                    })
                    .unwrap(),
                provider
                    .upload_numeric(&HostNumericTensorView {
                        data: HostNumericDataView::F64(&[f64::NEG_INFINITY, 7.0, 0.0]),
                        shape: &[1, 3],
                        storage: GpuTensorStorage::Real,
                    })
                    .unwrap(),
            ),
        };
        let output = block_on(provider.select(&mask, &then_value, &else_value)).unwrap();
        assert_eq!(output.shape(), &[2, 3]);
        assert!(!output.shares_allocation_with(&mask));
        assert!(!output.shares_allocation_with(&then_value));
        assert!(!output.shares_allocation_with(&else_value));
        match block_on(provider.download_numeric(&output)).unwrap().data {
            HostNumericDataOwned::F32(values) => {
                assert!(values[0].is_nan());
                assert_eq!(values[1], f32::NEG_INFINITY);
                assert_eq!(values[2], f32::INFINITY);
                assert_eq!(values[3], 7.0);
                assert_eq!(values[4].to_bits(), (-0.0f32).to_bits());
                assert_eq!(values[5].to_bits(), 0.0f32.to_bits());
            }
            HostNumericDataOwned::F64(values) => {
                assert!(values[0].is_nan());
                assert_eq!(values[1], f64::NEG_INFINITY);
                assert_eq!(values[2], f64::INFINITY);
                assert_eq!(values[3], 7.0);
                assert_eq!(values[4].to_bits(), (-0.0f64).to_bits());
                assert_eq!(values[5].to_bits(), 0.0f64.to_bits());
            }
            _ => panic!("selection changed output class"),
        }
        let reshaped_then = provider.reshape(&then_value, &[1, 1, 3]).unwrap();
        let reshaped_else = provider.reshape(&else_value, &[1, 1, 3]).unwrap();
        let reshaped = block_on(provider.select(&mask, &reshaped_then, &reshaped_else)).unwrap();
        assert_eq!(reshaped.shape(), &[2, 1, 3]);
        assert!(!reshaped.shares_allocation_with(&reshaped_then));
        drop((mask, then_value, else_value, reshaped_then, reshaped_else));
        assert!(block_on(provider.download_numeric(&output)).is_ok());
        assert!(block_on(provider.download_numeric(&reshaped)).is_ok());
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    #[ignore = "requires provisioned WGPU adapter; run explicitly with --ignored"]
    fn actual_wgpu_selects_complex_pair_words_without_transfer() {
        let provider = crate::backend::wgpu::provider::register_wgpu_provider(
            crate::backend::wgpu::provider::WgpuProviderOptions::default(),
        )
        .expect("resident complex select qualification requires a WGPU adapter");
        let mask = provider
            .upload_logical(&HostLogicalTensorView {
                data: &[1, 0],
                shape: &[2, 1],
            })
            .unwrap();
        macro_rules! check {
            ($precision:ident, $ty:ty, $bits:expr) => {{
                let payload = <$ty>::from_bits($bits);
                let inf = <$ty>::INFINITY;
                let upload = |shape: &[usize], data: &[$ty]| {
                    provider
                        .upload_numeric(&HostNumericTensorView {
                            data: HostNumericDataView::$precision(data),
                            shape,
                            storage: GpuTensorStorage::ComplexInterleaved,
                        })
                        .unwrap()
                };
                let input = upload(&[1, 2], &[payload, -0.0, inf, -inf]);
                let zero = upload(&[1, 1], &[0.0, 0.0]);
                let plan = ResidentSelectPlan::matching_float(&mask, &input, &zero).unwrap();
                assert!(provider.resident_select_supported(&plan));
                provider.reset_telemetry();
                let output = block_on(provider.select(&mask, &input, &zero)).unwrap();
                assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
                assert_eq!(provider.telemetry_snapshot().upload_bytes, 0);
                assert_eq!(output.shape(), &[2, 2]);
                assert_eq!(
                    output.physical().storage(),
                    GpuTensorStorage::ComplexInterleaved
                );
                assert_eq!(output.physical().element_type(), plan.element_type());
                assert!(!output.shares_allocation_with(&input));
                let HostNumericDataOwned::$precision(values) =
                    block_on(provider.download_numeric(&output)).unwrap().data
                else {
                    panic!("complex select changed the branch representation");
                };
                assert_eq!(
                    values.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    [payload, -0.0, 0.0, 0.0, inf, -inf, 0.0, 0.0].map(<$ty>::to_bits)
                );
            }};
        }
        match provider.precision() {
            runmat_accelerate_api::ProviderPrecision::F32 => check!(F32, f32, 0x7fc0_0021),
            runmat_accelerate_api::ProviderPrecision::F64 => {
                check!(F64, f64, 0x7ff8_0000_0000_0021)
            }
        }
    }

    #[test]
    #[ignore = "requires provisioned WGPU adapter; run explicitly with --ignored"]
    fn actual_wgpu_empty_select_preserves_shape() {
        let provider = crate::backend::wgpu::provider::register_wgpu_provider(
            crate::backend::wgpu::provider::WgpuProviderOptions::default(),
        )
        .expect("resident select qualification requires a WGPU adapter");
        let mask = provider
            .upload_logical(&HostLogicalTensorView {
                data: &[],
                shape: &[0, 2],
            })
            .unwrap();
        let value = match provider.precision() {
            runmat_accelerate_api::ProviderPrecision::F32 => provider
                .upload_numeric(&HostNumericTensorView {
                    data: HostNumericDataView::F32(&[]),
                    shape: &[0, 2],
                    storage: GpuTensorStorage::Real,
                })
                .unwrap(),
            runmat_accelerate_api::ProviderPrecision::F64 => provider
                .upload_numeric(&HostNumericTensorView {
                    data: HostNumericDataView::F64(&[]),
                    shape: &[0, 2],
                    storage: GpuTensorStorage::Real,
                })
                .unwrap(),
        };
        let output = block_on(provider.select(&mask, &value, &value)).unwrap();
        assert_eq!(output.shape(), &[0, 2]);
        assert!(!output.shares_allocation_with(&value));
        assert_eq!(
            block_on(provider.download_numeric(&output)).unwrap().shape,
            vec![0, 2]
        );
    }
}
