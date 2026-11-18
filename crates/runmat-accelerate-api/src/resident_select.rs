//! Provider-independent admission for a resident logical selection.
use crate::{GpuTensorHandle, GpuTensorStorage, NumericElementType};
use anyhow::{anyhow, ensure, Result};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidentSelectPlan {
    shape: Vec<usize>,
    len: usize,
    element_type: NumericElementType,
    storage: GpuTensorStorage,
    output_lanes: usize,
}

impl ResidentSelectPlan {
    /// Existing real-only admission for providers that have not opted into
    /// selection of interleaved complex payloads.
    pub fn new(
        mask: &GpuTensorHandle,
        then_value: &GpuTensorHandle,
        else_value: &GpuTensorHandle,
    ) -> Result<Self> {
        ensure!(
            then_value.physical().storage() == GpuTensorStorage::Real
                && else_value.physical().storage() == GpuTensorStorage::Real,
            "select requires real storage"
        );
        Self::matching_float(mask, then_value, else_value)
    }

    /// Admit matching real or complex floating branches. The mask is real
    /// logical and is indexed once per logical element, even for complex
    /// branches. An executing provider must still authenticate each lease.
    pub fn matching_float(
        mask: &GpuTensorHandle,
        then_value: &GpuTensorHandle,
        else_value: &GpuTensorHandle,
    ) -> Result<Self> {
        for handle in [mask, then_value, else_value] {
            handle.allocation_lease().validate_live()?;
            let len = checked_len(handle.shape())?;
            ensure!(
                u64::try_from(len).is_ok_and(|n| n <= handle.physical().element_capacity()),
                "select input shape exceeds its physical allocation"
            );
        }
        ensure!(
            mask.device_id() == then_value.device_id()
                && mask.device_id() == else_value.device_id(),
            "select inputs belong to different devices"
        );
        ensure!(
            mask.view().is_logical() && mask.physical().storage() == GpuTensorStorage::Real,
            "select mask must be real logical"
        );
        ensure!(
            !then_value.view().is_logical() && !else_value.view().is_logical(),
            "select branches must be numeric, not logical"
        );
        let element_type = then_value.physical().element_type();
        let storage = then_value.physical().storage();
        ensure!(
            else_value.physical().element_type() == element_type
                && else_value.physical().storage() == storage
                && matches!(
                    mask.physical().element_type(),
                    NumericElementType::F32 | NumericElementType::F64
                ),
            "select requires matching floating branch precision and storage"
        );
        Self::for_float_geometry(
            mask.shape(),
            then_value.shape(),
            else_value.shape(),
            element_type,
            storage,
        )
    }

    /// Describe planned shapes before the mask or either branch exists.
    /// This is geometry for a read-only capability query, never lease evidence.
    pub fn for_float_geometry(
        mask: &[usize],
        then_value: &[usize],
        else_value: &[usize],
        element_type: NumericElementType,
        storage: GpuTensorStorage,
    ) -> Result<Self> {
        ensure!(
            matches!(
                element_type,
                NumericElementType::F32 | NumericElementType::F64
            ),
            "select requires floating branch precision"
        );
        for (shape, storage) in [
            (mask, GpuTensorStorage::Real),
            (then_value, storage),
            (else_value, storage),
        ] {
            checked_len(shape)?
                .checked_mul(lanes(storage))
                .and_then(|count| count.checked_mul(element_type.element_size()))
                .ok_or_else(|| anyhow!("select input extent overflows"))?;
        }
        let shape = runmat_types::geometry::broadcast_concrete_shape(mask, then_value)?;
        let shape = runmat_types::geometry::broadcast_concrete_shape(&shape, else_value)?;
        let len = checked_len(&shape)?;
        let output_lanes = len
            .checked_mul(lanes(storage))
            .ok_or_else(|| anyhow!("select output lane extent overflows"))?;
        output_lanes
            .checked_mul(element_type.element_size())
            .ok_or_else(|| anyhow!("select output byte extent overflows"))?;
        Ok(Self {
            shape,
            len,
            element_type,
            storage,
            output_lanes,
        })
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn element_type(&self) -> NumericElementType {
        self.element_type
    }

    pub fn storage(&self) -> GpuTensorStorage {
        self.storage
    }

    pub fn output_lanes(&self) -> usize {
        self.output_lanes
    }

    pub fn into_shape(self) -> Vec<usize> {
        self.shape
    }
}

fn lanes(storage: GpuTensorStorage) -> usize {
    if storage == GpuTensorStorage::ComplexInterleaved {
        2
    } else {
        1
    }
}

fn checked_len(shape: &[usize]) -> Result<usize> {
    if shape.contains(&0) {
        return Ok(0);
    }
    shape
        .iter()
        .try_fold(1usize, |len, &extent| len.checked_mul(extent))
        .ok_or_else(|| anyhow!("select tensor size overflow"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn column_major_broadcast_and_empty_geometry_are_checked() {
        assert_eq!(
            runmat_types::geometry::broadcast_concrete_shape(&[2, 1], &[1, 3]).unwrap(),
            [2, 3]
        );
        assert!(checked_len(&[usize::MAX, 2]).is_err());
    }

    #[test]
    fn complex_selection_plans_one_mask_cell_per_pair_and_checks_double_width() {
        let plan = ResidentSelectPlan::for_float_geometry(
            &[2, 1],
            &[1, 3],
            &[1, 1],
            NumericElementType::F32,
            GpuTensorStorage::ComplexInterleaved,
        )
        .unwrap();
        assert_eq!(plan.shape(), &[2, 3]);
        assert_eq!(plan.len(), 6);
        assert_eq!(plan.output_lanes(), 12);
        assert_eq!(plan.storage(), GpuTensorStorage::ComplexInterleaved);
        assert!(ResidentSelectPlan::for_float_geometry(
            &[1, 1],
            &[usize::MAX / 4, 1],
            &[1, 1],
            NumericElementType::F32,
            GpuTensorStorage::ComplexInterleaved,
        )
        .is_err());
    }
}
