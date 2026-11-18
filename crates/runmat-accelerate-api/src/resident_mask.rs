//! Same-shape resident logical-mask geometry. Operands and RNG authority are
//! bound only at runtime; the plan itself is not a transferable capability.

use crate::{
    GpuTensorHandle, GpuTensorLayout, GpuTensorStorage, NumericElementType, ProviderPrecision,
};
use anyhow::{anyhow, ensure, Result};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ResidentMaskOperation {
    /// Compare real uniform draws against the threshold of their native grid.
    UniformKeep { threshold: f64 },
    /// Scale retained components independently and write +0 for dropped ones.
    PositiveScale { scale: f64 },
}

#[derive(Clone, Debug, PartialEq)]
pub struct ResidentMaskPlan {
    operation: ResidentMaskOperation,
    shape: Vec<usize>,
    precision: ProviderPrecision,
    storage: GpuTensorStorage,
    elements: usize,
    output_lanes: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ResidentMaskResources {
    pub output_buffer_bytes: u64,
    pub uniform_buffer_bytes: u64,
    pub dispatches: u32,
    pub queue_submissions: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResidentMaskCapability {
    Ready(ResidentMaskResources),
    UnsupportedOperation,
    ResourceLimit,
}

impl ResidentMaskPlan {
    pub fn uniform_keep(
        shape: &[usize],
        precision: ProviderPrecision,
        probability: f64,
    ) -> Result<Self> {
        ensure!(
            (0.0..1.0).contains(&probability),
            "mask probability must be in [0, 1)"
        );
        // The GPU child's Uniform Single values are discrete k/2^24. Upward
        // quantization is exact for u >= probability on that grid, including
        // probabilities which would round down when merely cast to Single.
        let threshold = match precision {
            ProviderPrecision::F32 => (probability * 16_777_216.0).ceil() / 16_777_216.0,
            ProviderPrecision::F64 => probability,
        };
        Self::new(
            shape,
            precision,
            GpuTensorStorage::Real,
            ResidentMaskOperation::UniformKeep { threshold },
        )
    }

    pub fn positive_scale(
        shape: &[usize],
        precision: ProviderPrecision,
        storage: GpuTensorStorage,
        scale: f64,
    ) -> Result<Self> {
        let scale = match precision {
            ProviderPrecision::F32 => f64::from(scale as f32),
            ProviderPrecision::F64 => scale,
        };
        ensure!(
            scale.is_finite() && scale > 0.0,
            "mask scaling requires a positive finite control in its native class"
        );
        Self::new(
            shape,
            precision,
            storage,
            ResidentMaskOperation::PositiveScale { scale },
        )
    }

    fn new(
        shape: &[usize],
        precision: ProviderPrecision,
        storage: GpuTensorStorage,
        operation: ResidentMaskOperation,
    ) -> Result<Self> {
        let elements = if shape.contains(&0) {
            0
        } else {
            shape
                .iter()
                .try_fold(1_usize, |count, &extent| count.checked_mul(extent))
                .ok_or_else(|| anyhow!("resident mask shape overflow"))?
        };
        let output_lanes = elements
            .checked_mul(if storage == GpuTensorStorage::ComplexInterleaved {
                2
            } else {
                1
            })
            .ok_or_else(|| anyhow!("resident mask lane count overflow"))?;
        output_lanes
            .checked_mul(numeric_element(precision).element_size())
            .ok_or_else(|| anyhow!("resident mask byte count overflow"))?;
        Ok(Self {
            operation,
            shape: shape.to_vec(),
            precision,
            storage,
            elements,
            output_lanes,
        })
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn precision(&self) -> ProviderPrecision {
        self.precision
    }
    pub fn element_type(&self) -> NumericElementType {
        numeric_element(self.precision)
    }
    pub fn storage(&self) -> GpuTensorStorage {
        self.storage
    }
    pub fn operation(&self) -> ResidentMaskOperation {
        self.operation
    }
    pub fn elements(&self) -> usize {
        self.elements
    }
    pub fn output_lanes(&self) -> usize {
        self.output_lanes
    }
    pub fn logical_output(&self) -> bool {
        matches!(self.operation, ResidentMaskOperation::UniformKeep { .. })
    }

    /// Validate borrowed shape/class/lease metadata. The provider must still
    /// verify that each handle belongs to its exact allocation namespace.
    pub fn validate_operands(
        &self,
        input: &GpuTensorHandle,
        keep: Option<&GpuTensorHandle>,
    ) -> Result<()> {
        let validate = |handle: &GpuTensorHandle, storage, logical| {
            handle.allocation_lease().validate_live()?;
            ensure!(
                handle.shape() == self.shape()
                    && handle.view().layout() == GpuTensorLayout::Contiguous
                    && handle.physical().element_type() == self.element_type()
                    && handle.physical().storage() == storage
                    && handle.view().is_logical() == logical
                    && u64::try_from(self.elements).ok()
                        == Some(handle.physical().element_capacity()),
                "resident mask operand shape, layout or class differs from its plan"
            );
            Ok(())
        };
        validate(input, self.storage, false)?;
        match (self.operation, keep) {
            (ResidentMaskOperation::UniformKeep { .. }, None) => Ok(()),
            (ResidentMaskOperation::PositiveScale { .. }, Some(keep)) => {
                ensure!(
                    keep.device_id() == input.device_id() && !keep.shares_allocation_with(input),
                    "resident keep mask must have a distinct allocation on the input device"
                );
                validate(keep, GpuTensorStorage::Real, true)
            }
            _ => Err(anyhow!(
                "resident mask operands do not match the selected operation"
            )),
        }
    }
}

fn numeric_element(precision: ProviderPrecision) -> NumericElementType {
    match precision {
        ProviderPrecision::F32 => NumericElementType::F32,
        ProviderPrecision::F64 => NumericElementType::F64,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_keep_threshold_respects_the_exact_single_rng_grid() {
        let p = f64::from_bits(0.5_f64.to_bits() + 1);
        let plan = ResidentMaskPlan::uniform_keep(&[2, 1], ProviderPrecision::F32, p).unwrap();
        assert_eq!(
            plan.operation(),
            ResidentMaskOperation::UniformKeep {
                threshold: 0.5 + 1.0 / 16_777_216.0,
            }
        );
        let plan = ResidentMaskPlan::uniform_keep(&[2, 1], ProviderPrecision::F64, p).unwrap();
        assert_eq!(
            plan.operation(),
            ResidentMaskOperation::UniformKeep { threshold: p }
        );
        assert!(ResidentMaskPlan::uniform_keep(&[1, 1], ProviderPrecision::F64, 1.0).is_err());
    }
}
