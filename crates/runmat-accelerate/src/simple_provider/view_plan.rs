//! Pure admission of view changes the in-process owner actually executes.

use super::*;
use runmat_accelerate_api::{
    GpuTensorLayout, ProviderViewCapability, ProviderViewChain, ProviderViewPlanError,
    ProviderViewSource, ProviderViewStep,
};

impl InProcessProvider {
    pub(super) fn admit_view_chain(
        &self,
        anchor: &GpuTensorHandle,
        chain: &ProviderViewChain,
    ) -> Result<ProviderViewCapability> {
        let element_type = anchor.physical().element_type();
        {
            let guard = numeric_registry()
                .lock_for(self.device_id)
                .map_err(|_| anyhow!("physical view allocation owner is poisoned"))?;
            let payload = guard
                .get(anchor)
                .ok_or_else(|| anyhow!("physical view anchor is not a live owned allocation"))?;
            if anchor.physical().storage() != GpuTensorStorage::Real
                || anchor.view().is_logical()
                || !matches!(
                    (payload, element_type),
                    (InProcessNumericData::F32(_), NumericElementType::F32)
                        | (InProcessNumericData::F64(_), NumericElementType::F64)
                )
            {
                return Ok(ProviderViewCapability::UnsupportedOperation);
            }
        }
        let source = match &chain.source {
            ProviderViewSource::Current => anchor.view(),
            ProviderViewSource::Planned(view) => view,
        };
        ensure!(
            source.is_logical() == anchor.view().is_logical(),
            "planned physical view changes logical class"
        );
        let outcome = match chain.analyze(anchor.view(), element_type) {
            Ok(outcome) => outcome,
            Err(ProviderViewPlanError::SizeOverflow) => {
                return Ok(ProviderViewCapability::ResourceLimit)
            }
            Err(error) => return Err(anyhow!("invalid physical view transition: {error:?}")),
        };
        // This owner has no lazy transpose path. Its Permute2D performs a
        // native, materialized permutation and Reshape keeps contiguous data.
        if anchor.view().layout() != GpuTensorLayout::Contiguous
            || source.layout() != GpuTensorLayout::Contiguous
            || chain
                .steps
                .iter()
                .any(|step| *step == ProviderViewStep::Transpose2D)
            || (source == anchor.view()
                && anchor.shape().contains(&0)
                && anchor.physical().element_capacity() != 0
                && chain.steps.contains(&ProviderViewStep::Permute2D))
        {
            return Ok(ProviderViewCapability::UnsupportedOperation);
        }
        if outcome.materialization_bytes > isize::MAX as u64 {
            return Ok(ProviderViewCapability::ResourceLimit);
        }
        Ok(ProviderViewCapability::Ready(outcome))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn in_process_view_admits_owned_permutation_but_not_a_lazy_transpose() {
        let provider = InProcessProvider::new();
        let anchor = provider
            .upload_numeric(&HostNumericTensorView {
                data: HostNumericDataView::F32(&[1., 2., 3., 4., 5., 6.]),
                shape: &[2, 3],
                storage: GpuTensorStorage::Real,
            })
            .unwrap();
        let chain = |step| ProviderViewChain {
            source: ProviderViewSource::Planned(anchor.view().clone()),
            steps: vec![step],
        };
        provider.reset_telemetry();
        assert_eq!(
            provider
                .provider_view_chain_capability(&anchor, &chain(ProviderViewStep::Transpose2D))
                .unwrap(),
            ProviderViewCapability::UnsupportedOperation,
        );
        let ProviderViewCapability::Ready(admitted) = provider
            .provider_view_chain_capability(&anchor, &chain(ProviderViewStep::Permute2D))
            .unwrap()
        else {
            panic!("materialized view route expected");
        };
        assert!(provider
            .provider_view_chain_capability(&anchor, &chain(ProviderViewStep::Reshape(vec![7, 1])),)
            .is_err());
        assert_eq!(provider.telemetry_snapshot().upload_bytes, 0);
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
        let result = provider.permute(&anchor, &[1, 0]).unwrap().unwrap();
        assert_eq!(result.view(), &admitted.view);
        assert_eq!(admitted.materialization_bytes, 24);
        assert!(!result.shares_allocation_with(&anchor));
    }
}
