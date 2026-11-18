//! Common geometry for canonical column-major 2-D image operations.

use runmat_builtins::{DeepLearningAxisLabel as A, DeepLearningAxisLayout};
use runmat_value::{NumericStorage, Tensor};

use crate::builtins::deep_learning::model::plan::axes::{AxisGeometryError, AxisPlan};

use super::network::HostError;

#[derive(Clone, Copy)]
pub(in crate::builtins::deep_learning) struct ImageAxes {
    pub spatial: [usize; 2],
    pub channels: usize,
    pub batch: Option<usize>,
    has_channel: bool,
}

impl ImageAxes {
    pub fn from_plan(axes: &AxisPlan) -> Option<Self> {
        let (height, width, channels, batch, has_channel) =
            match (axes.layout().axes(), axes.shape()) {
                ([A::Spatial, A::Spatial], [h, w]) => (*h, *w, 1, None, false),
                ([A::Spatial, A::Spatial, A::Channel], [h, w, c]) => (*h, *w, *c, None, true),
                ([A::Spatial, A::Spatial, A::Channel, A::Batch], [h, w, c, b]) => {
                    (*h, *w, *c, Some(*b), true)
                }
                _ => return None,
            };
        Some(Self {
            spatial: [height, width],
            channels,
            batch,
            has_channel,
        })
    }

    pub fn output(
        self,
        [height, width]: [usize; 2],
        channels: usize,
        explicit_channel: bool,
    ) -> Result<AxisPlan, AxisGeometryError> {
        let mut dims = vec![height, width];
        let mut labels = vec![A::Spatial, A::Spatial];
        if self.has_channel || explicit_channel {
            dims.push(channels);
            labels.push(A::Channel);
        }
        if let Some(batch) = self.batch {
            dims.push(batch);
            labels.push(A::Batch);
        }
        AxisPlan::new(DeepLearningAxisLayout::from_axes(&labels)?, &dims)
    }
}

pub(in crate::builtins::deep_learning) fn chw_feature_count(
    [height, width]: [usize; 2],
    channels: usize,
) -> Option<usize> {
    height
        .checked_mul(width)?
        .checked_mul(channels)
        .filter(|width| *width != 0)
}

fn chw_geometry(axes: &AxisPlan) -> Result<(ImageAxes, AxisPlan), HostError> {
    let image = ImageAxes::from_plan(axes).ok_or(HostError::Invalid(
        "ONNX Flatten requires SS, SSC, or SSCB image axes",
    ))?;
    let features = chw_feature_count(image.spatial, image.channels).ok_or(HostError::Invalid(
        "ONNX Flatten requires nonempty addressable image features",
    ))?;
    let batch = image.batch.unwrap_or(1);
    if batch == 0 {
        return Err(HostError::Invalid(
            "ONNX Flatten requires nonempty observations",
        ));
    }
    let layout = DeepLearningAxisLayout::from_axes(&[A::Channel, A::Batch])
        .expect("canonical flattened feature axes");
    let output = AxisPlan::new(layout, &[features, batch])
        .map_err(|_| HostError::Invalid("ONNX Flatten output shape overflows"))?;
    Ok((image, output))
}

pub(in crate::builtins::deep_learning) fn admit_chw_flatten(
    axes: &AxisPlan,
) -> Result<AxisPlan, HostError> {
    chw_geometry(axes).map(|(_, output)| output)
}

/// ONNX axis 1 makes W vary fastest within each H row, then C. Convert
/// column-major H/W/C planes physically and retain one CB column per sample.
pub(in crate::builtins::deep_learning) fn flatten_chw(
    input: &Tensor,
    axes: &AxisPlan,
) -> Result<(Tensor, AxisPlan), HostError> {
    let (image, output) = chw_geometry(axes)?;
    if input.shape() != axes.shape() || input.len() != output.element_count() {
        return Err(HostError::Invalid(
            "ONNX Flatten input differs from admitted image axes",
        ));
    }
    fn reorder<T: Copy>(input: &[T], [height, width]: [usize; 2]) -> Result<Vec<T>, HostError> {
        let mut result = Vec::new();
        result
            .try_reserve_exact(input.len())
            .map_err(|error| HostError::Storage(error.to_string()))?;
        // Geometry proves H*W is nonzero and bounds all plane offsets.
        for plane in input.chunks_exact(height * width) {
            for row in 0..height {
                for column in 0..width {
                    result.push(plane[row + height * column]);
                }
            }
        }
        Ok(result)
    }
    let storage = if let Some(values) = input.as_f32_slice() {
        NumericStorage::F32(reorder(values, image.spatial)?)
    } else if let Some(values) = input.as_f64_slice() {
        NumericStorage::F64(reorder(values, image.spatial)?)
    } else {
        return Err(HostError::Invalid(
            "ONNX Flatten requires real single or double data",
        ));
    };
    let tensor = Tensor::from_numeric_storage(storage, output.shape().to_vec())
        .map_err(HostError::Storage)?;
    Ok((tensor, output))
}
