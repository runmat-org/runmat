//! Real 2-D cross-correlation for the canonical image convolution layer.

use std::num::NonZeroUsize;

use runmat_builtins::{
    DeepLearningAxisLabel as A, DeepLearningLayerKind as K,
    DeepLearningLayerStructuralProperty as P,
};
use runmat_value::{NumericDType, ObjectInstance, Tensor, Value};

use crate::builtins::deep_learning::model::{
    execution::host::{numeric::Real, spatial::ImageAxes},
    plan::axes::AxisPlan,
};
use crate::builtins::deep_learning::{
    deep_learning_error, logical_scalar, numeric_scalar, numeric_values, numeric_vector,
    positive_usize, scalar_text,
};
use crate::BuiltinResult;

use super::ConvError;

#[derive(Clone, Copy, Eq, PartialEq)]
pub(in crate::builtins::deep_learning) enum InputChannelOrder {
    Natural,
    RgbToBgr,
}

impl InputChannelOrder {
    pub const RGB_TO_BGR: &'static str = "rgb-to-bgr";

    fn source_index(self, index: usize) -> usize {
        match self {
            Self::Natural => index,
            // Admission proves exactly three input channels.
            Self::RgbToBgr => 2 - index,
        }
    }
}

#[derive(Clone, Copy)]
pub(in crate::builtins::deep_learning) struct GroupSpec {
    pub count: NonZeroUsize,
    pub channels_per_group: NonZeroUsize,
    pub input_order: InputChannelOrder,
}

#[derive(Clone, Copy)]
pub(in crate::builtins::deep_learning) struct Spec {
    pub kernel: [usize; 2],
    pub stride: [usize; 2],
    pub dilation: [usize; 2],
    /// Top, bottom, left, right.
    pub pad: [usize; 4],
    pub filters: usize,
    pub has_bias: bool,
    /// A grouped layer retains its group axis even when its group count is one.
    pub groups: Option<GroupSpec>,
}

impl Spec {
    pub fn from_layer(layer: &ObjectInstance, function: &'static str) -> BuiltinResult<Self> {
        let err = |detail: &str| deep_learning_error(function, format!("{function}: {detail}"));
        let required = |name| {
            layer
                .property(name)
                .ok_or_else(|| err("2-D convolution is missing a geometry property"))
        };
        let pair = |name| -> BuiltinResult<[usize; 2]> {
            let values = numeric_vector(required(name)?, function, name)?;
            values
                .try_into()
                .map_err(|_| err("2-D convolution expects height and width geometry"))
        };
        if layer.property("Padding").is_some()
            || !scalar_text(required("PaddingMode")?, function)?.eq_ignore_ascii_case("manual")
            || numeric_scalar(required("PaddingValue")?, function, "PaddingValue")? != 0.0
        {
            return Err(err("2-D convolution supports only explicit zero padding"));
        }
        let extents = numeric_values(required("PaddingSize")?, function, "PaddingSize")?;
        let [top, bottom, left, right] = extents.as_slice() else {
            return Err(err(
                "PaddingSize must contain top, bottom, left and right extents",
            ));
        };
        let extent = |size: f64| -> BuiltinResult<usize> {
            if (0.0..=f64::from(u32::MAX)).contains(&size) && size.fract() == 0.0 {
                Ok(size as usize)
            } else {
                Err(err("PaddingSize must contain nonnegative integer extents"))
            }
        };
        // Old and ordinarily-constructed Convolution2D layers are biased.
        let has_bias = layer
            .property(P::ConvolutionHasBias.canonical_name())
            .map(|value| logical_scalar(value, function, P::ConvolutionHasBias.canonical_name()))
            .transpose()?
            .unwrap_or(true);
        if !has_bias
            && layer.property("Bias").is_some_and(|value| {
                !matches!(value, Value::Tensor(tensor) if tensor.shape() == [0, 0]
                    && matches!(tensor.numeric_dtype(), NumericDType::F32 | NumericDType::F64))
            })
        {
            return Err(err(
                "bias-free 2-D convolution cannot contain a Bias parameter",
            ));
        }
        let positive = |property: P| {
            let name = property.canonical_name();
            positive_usize(required(name)?, function, name)
        };
        let (filters, groups) = if layer.class_name().is(K::GroupedConvolution2D.class()) {
            if layer.property(P::NumFilters.canonical_name()).is_some()
                || layer.property("NumChannels").is_some()
            {
                return Err(err("grouped 2-D convolution requires per-group extents"));
            }
            let count = positive(P::NumGroups)?;
            let channels_per_group = positive(P::NumChannelsPerGroup)?;
            let channels = count
                .checked_mul(channels_per_group)
                .ok_or_else(|| err("grouped 2-D convolution channel count overflows"))?;
            let filters = positive(P::NumFiltersPerGroup)?
                .checked_mul(count)
                .ok_or_else(|| err("grouped 2-D convolution filter count overflows"))?;
            let input_order = match layer.property(P::GroupedConvolutionInputOrder.canonical_name())
            {
                None => InputChannelOrder::Natural,
                Some(value)
                    if channels == 3
                        && scalar_text(value, function)? == InputChannelOrder::RGB_TO_BGR =>
                {
                    InputChannelOrder::RgbToBgr
                }
                Some(_) => return Err(err("unsupported grouped convolution input channel order")),
            };
            let groups = GroupSpec {
                count: NonZeroUsize::new(count).expect("positive group count"),
                channels_per_group: NonZeroUsize::new(channels_per_group)
                    .expect("positive input channels per group"),
                input_order,
            };
            (filters, Some(groups))
        } else {
            if [
                P::NumGroups,
                P::NumFiltersPerGroup,
                P::NumChannelsPerGroup,
                P::GroupedConvolutionInputOrder,
            ]
            .into_iter()
            .any(|property| layer.property(property.canonical_name()).is_some())
            {
                return Err(err(
                    "ungrouped 2-D convolution cannot declare group extents",
                ));
            }
            (positive(P::NumFilters)?, None)
        };
        Ok(Self {
            kernel: pair("FilterSize")?,
            stride: pair("Stride")?,
            dilation: pair("DilationFactor")?,
            pad: [
                extent(*top)?,
                extent(*bottom)?,
                extent(*left)?,
                extent(*right)?,
            ],
            filters,
            has_bias,
            groups,
        })
    }

    pub fn output_spatial(self, [height, width]: [usize; 2]) -> Result<[usize; 2], ConvError> {
        let axis = |input: usize, n: usize, before: usize, after: usize| {
            if input == 0 || self.kernel[n] == 0 || self.dilation[n] == 0 || self.stride[n] == 0 {
                return Err(ConvError::Invalid(
                    "2-D convolution requires nonzero spatial extents",
                ));
            }
            let padded = input
                .checked_add(before)
                .and_then(|size| size.checked_add(after))
                .ok_or(ConvError::ShapeOverflow)?;
            let effective = (self.kernel[n] - 1)
                .checked_mul(self.dilation[n])
                .and_then(|size| size.checked_add(1))
                .ok_or(ConvError::ShapeOverflow)?;
            let delta = padded.checked_sub(effective).ok_or(ConvError::Invalid(
                "2-D convolution kernel exceeds the padded input",
            ))?;
            Ok(delta / self.stride[n] + 1)
        };
        Ok([
            axis(height, 0, self.pad[0], self.pad[1])?,
            axis(width, 1, self.pad[2], self.pad[3])?,
        ])
    }

    /// The kernel varies height first; input channel and filter are local
    /// to a group. Store group as the last axis of the grouped class.
    pub fn weight_shape(self, channels: usize) -> Result<Vec<usize>, ConvError> {
        let [height, width] = self.kernel;
        let Some(group) = self.groups else {
            return Ok(vec![height, width, channels, self.filters]);
        };
        let count = group.count.get();
        let channels_per_group = group.channels_per_group.get();
        if !self.filters.is_multiple_of(count)
            || channels_per_group.checked_mul(count) != Some(channels)
            || (group.input_order == InputChannelOrder::RgbToBgr && channels != 3)
        {
            return Err(ConvError::Invalid(
                "grouped 2-D convolution input channels and filters must match its group geometry",
            ));
        }
        Ok(vec![
            height,
            width,
            channels_per_group,
            self.filters / count,
            count,
        ])
    }

    pub fn channels_per_group(self, channels: usize) -> usize {
        self.groups
            .map_or(channels, |group| group.channels_per_group.get())
    }

    /// Index an admitted row-major OIHW source from a compact canonical
    /// (height, width, input-per-group, output-per-group, group) index.
    pub fn oihw_index(
        self,
        channels: usize,
        destination: usize,
        order: InputChannelOrder,
    ) -> usize {
        let [height, width] = self.kernel;
        let channels = self.channels_per_group(channels);
        let row = destination % height;
        let col = (destination / height) % width;
        let planes = (destination / height) / width;
        let channel = order.source_index(planes % channels);
        let filter = planes / channels;
        ((filter * channels + channel) * height + row) * width + col
    }

    pub fn bias_shape(self) -> Vec<usize> {
        match self.groups {
            Some(group) => vec![1, 1, self.filters / group.count.get(), group.count.get()],
            None => vec![1, 1, self.filters],
        }
    }
}

pub(in crate::builtins::deep_learning) fn admit(
    axes: &AxisPlan,
    weights: &[usize],
    bias: Option<&[usize]>,
    spec: Spec,
) -> Result<AxisPlan, ConvError> {
    let image = ImageAxes::from_plan(axes).ok_or(ConvError::Invalid(
        "2-D convolution requires SS, SSC or SSCB image axes",
    ))?;
    if image.channels == 0
        || spec.filters == 0
        || image.batch == Some(0)
        || weights != spec.weight_shape(image.channels)?.as_slice()
        || !match bias {
            Some(shape) => spec.has_bias && shape == spec.bias_shape().as_slice(),
            None => !spec.has_bias,
        }
    {
        return Err(ConvError::Invalid(
            "2-D convolution Weights/Bias must match the image channels and filter geometry",
        ));
    }
    image
        .output(spec.output_spatial(image.spatial)?, spec.filters, true)
        .map_err(Into::into)
}

pub(in crate::builtins::deep_learning) fn forward(
    input: &Tensor,
    weights: &Tensor,
    bias: Option<&Tensor>,
    axes: &AxisPlan,
    spec: Spec,
) -> Result<(Tensor, AxisPlan), ConvError> {
    let output = admit(axes, weights.shape(), bias.map(Tensor::shape), spec)?;
    if input.shape() != axes.shape() {
        return Err(ConvError::Invalid(
            "2-D convolution input differs from admitted geometry",
        ));
    }
    let shape = output.shape().to_vec();
    let tensor = match (input.as_f32_slice(), weights.as_f32_slice()) {
        (Some(x), Some(w)) => {
            let bias = bias
                .map(|bias| bias.as_f32_slice().ok_or(ConvError::UnsupportedPrecision))
                .transpose()?;
            Tensor::from_f32(correlate(x, w, bias, axes, &output, spec)?, shape)
        }
        _ => match (input.as_f64_slice(), weights.as_f64_slice()) {
            (Some(x), Some(w)) => {
                let bias = bias
                    .map(|bias| bias.as_f64_slice().ok_or(ConvError::UnsupportedPrecision))
                    .transpose()?;
                Tensor::new(correlate(x, w, bias, axes, &output, spec)?, shape)
            }
            _ => return Err(ConvError::UnsupportedPrecision),
        },
    }
    .map_err(ConvError::Storage)?;
    Ok((tensor, output))
}

fn correlate<T: Real>(
    input: &[T],
    weights: &[T],
    bias: Option<&[T]>,
    axes: &AxisPlan,
    output: &AxisPlan,
    spec: Spec,
) -> Result<Vec<T>, ConvError> {
    let [height, width] = [axes.shape()[0], axes.shape()[1]];
    let [out_h, out_w] = [output.shape()[0], output.shape()[1]];
    let channels = axes.axis_size(A::Channel).unwrap_or(1);
    let batches = axes.axis_size(A::Batch).unwrap_or(1);
    let channels_per_group = spec.channels_per_group(channels);
    let filters_per_group = spec
        .groups
        .map_or(spec.filters, |group| spec.filters / group.count.get());
    let input_order = spec
        .groups
        .map_or(InputChannelOrder::Natural, |group| group.input_order);
    let [kh, kw] = spec.kernel;
    let mut values = Vec::new();
    values
        .try_reserve_exact(output.element_count())
        .map_err(|error| ConvError::Storage(error.to_string()))?;
    for batch in 0..batches {
        for filter in 0..spec.filters {
            let bias = bias.map(|bias| bias[filter]);
            // Admission has proved the group extents. The global filter index
            // orders local filters before groups in the compact weight array.
            let first_channel = (filter / filters_per_group) * channels_per_group;
            for x in 0..out_w {
                for y in 0..out_h {
                    let mut total = T::zero();
                    for local_channel in 0..channels_per_group {
                        let channel = input_order.source_index(first_channel + local_channel);
                        for ky in 0..kh {
                            for kx in 0..kw {
                                // Checked padded geometry bounds the origin
                                // plus each dilated coordinate by its extent.
                                let row = (y * spec.stride[0] + ky * spec.dilation[0])
                                    .checked_sub(spec.pad[0]);
                                let col = (x * spec.stride[1] + kx * spec.dilation[1])
                                    .checked_sub(spec.pad[2]);
                                let sample = match (row, col) {
                                    (Some(row), Some(col)) if row < height && col < width => {
                                        input[row
                                            + height * (col + width * (channel + channels * batch))]
                                    }
                                    _ => T::zero(),
                                };
                                let weight = weights[ky
                                    + kh * (kx
                                        + kw * (local_channel + channels_per_group * filter))];
                                total += sample * weight;
                            }
                        }
                    }
                    values.push(bias.map_or(total, |bias| total + bias));
                }
            }
        }
    }
    Ok(values)
}
