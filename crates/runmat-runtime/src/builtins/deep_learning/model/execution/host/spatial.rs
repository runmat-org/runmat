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

#[derive(Clone, Copy)]
pub(in crate::builtins::deep_learning) enum ImageFlattenOrder {
    Chw,
    Hwc,
    /// flattenLayer: column-major order over height, width and channel, so
    /// each observation's elements keep their stored order.
    ColumnMajor,
}

pub(in crate::builtins::deep_learning) fn image_feature_count(
    [height, width]: [usize; 2],
    channels: usize,
) -> Option<usize> {
    height
        .checked_mul(width)?
        .checked_mul(channels)
        .filter(|width| *width != 0)
}

fn flatten_geometry(axes: &AxisPlan) -> Result<(ImageAxes, AxisPlan), HostError> {
    let image = ImageAxes::from_plan(axes).ok_or(HostError::Invalid(
        "image flatten requires SS, SSC, or SSCB image axes",
    ))?;
    let features = image_feature_count(image.spatial, image.channels).ok_or(HostError::Invalid(
        "image flatten requires nonempty addressable image features",
    ))?;
    let batch = image.batch.unwrap_or(1);
    if batch == 0 {
        return Err(HostError::Invalid(
            "image flatten requires nonempty observations",
        ));
    }
    let layout = DeepLearningAxisLayout::from_axes(&[A::Channel, A::Batch])
        .expect("canonical flattened feature axes");
    let output = AxisPlan::new(layout, &[features, batch])
        .map_err(|_| HostError::Invalid("image flatten output shape overflows"))?;
    Ok((image, output))
}

pub(in crate::builtins::deep_learning) fn admit_flatten(
    axes: &AxisPlan,
) -> Result<AxisPlan, HostError> {
    flatten_geometry(axes).map(|(_, output)| output)
}

/// Convert column-major image planes to row-major CHW or HWC order within
/// each observation, preserving native element words and the sample boundary.
pub(in crate::builtins::deep_learning) fn flatten_image(
    input: &Tensor,
    axes: &AxisPlan,
    order: ImageFlattenOrder,
) -> Result<(Tensor, AxisPlan), HostError> {
    let (image, output) = flatten_geometry(axes)?;
    if input.shape() != axes.shape() || input.len() != output.element_count() {
        return Err(HostError::Invalid(
            "image flatten input differs from admitted image axes",
        ));
    }
    fn reorder<T: Copy>(
        input: &[T],
        image: ImageAxes,
        order: ImageFlattenOrder,
    ) -> Result<Vec<T>, HostError> {
        let [height, width] = image.spatial;
        let plane_size = height * width;
        let mut result = Vec::new();
        result
            .try_reserve_exact(input.len())
            .map_err(|error| HostError::Storage(error.to_string()))?;
        // Admission proves nonzero extents and addressable offsets.
        match order {
            ImageFlattenOrder::Chw => {
                for plane in input.chunks_exact(plane_size) {
                    for row in 0..height {
                        for col in 0..width {
                            result.push(plane[row + height * col]);
                        }
                    }
                }
            }
            ImageFlattenOrder::ColumnMajor => result.extend_from_slice(input),
            ImageFlattenOrder::Hwc => {
                for sample in input.chunks_exact(plane_size * image.channels) {
                    for row in 0..height {
                        for col in 0..width {
                            for channel in 0..image.channels {
                                result.push(sample[row + height * col + plane_size * channel]);
                            }
                        }
                    }
                }
            }
        }
        Ok(result)
    }
    let storage = if let Some(values) = input.as_f32_slice() {
        NumericStorage::F32(reorder(values, image, order)?)
    } else if let Some(values) = input.as_f64_slice() {
        NumericStorage::F64(reorder(values, image, order)?)
    } else {
        return Err(HostError::Invalid(
            "image flatten requires real single or double data",
        ));
    };
    let tensor = Tensor::from_numeric_storage(storage, output.shape().to_vec())
        .map_err(HostError::Storage)?;
    Ok((tensor, output))
}

/// Padding for `PaddingMode` `'same'` along one spatial axis, as documented
/// for convolution2dLayer and the 2-D pooling layers: the output has
/// `ceil(input/stride)` elements, the total padding is the least that makes
/// the last window fit, and an odd total puts the extra row or column after
/// (bottom or right). `window` is the dilated window extent. Returns
/// `(before, after)`, or `None` on overflow or a zero extent.
pub(in crate::builtins::deep_learning) fn same_padding(
    input: usize,
    window: usize,
    stride: usize,
) -> Option<(usize, usize)> {
    if input == 0 || window == 0 || stride == 0 {
        return None;
    }
    let outputs = input.div_ceil(stride);
    let needed = (outputs - 1).checked_mul(stride)?.checked_add(window)?;
    let total = needed.saturating_sub(input);
    Some((total / 2, total - total / 2))
}

#[cfg(test)]
mod same_padding_tests {
    use super::same_padding;

    #[test]
    fn same_padding_splits_odd_totals_after_and_matches_ceil_output() {
        // 3-wide filter, stride 1: one before, one after.
        assert_eq!(same_padding(5, 3, 1), Some((1, 1)));
        // Even filter: the single extra cell goes after.
        assert_eq!(same_padding(5, 2, 1), Some((0, 1)));
        // Stride 2 on 5 and 4 inputs: outputs 3 and 2.
        assert_eq!(same_padding(5, 3, 2), Some((1, 1)));
        assert_eq!(same_padding(4, 3, 2), Some((0, 1)));
        // Stride larger than the window needs no padding.
        assert_eq!(same_padding(4, 1, 3), Some((0, 0)));
        assert_eq!(same_padding(0, 3, 1), None);
    }
}
