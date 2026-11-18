//! Real 2-D cross-correlation for the canonical image convolution layer.

use runmat_builtins::{DeepLearningAxisLabel as A, DeepLearningLayerStructuralProperty as P};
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

#[derive(Clone, Copy)]
pub(in crate::builtins::deep_learning) struct Spec {
    pub kernel: [usize; 2],
    pub stride: [usize; 2],
    pub dilation: [usize; 2],
    /// Top, bottom, left, right.
    pub pad: [usize; 4],
    pub filters: usize,
    pub has_bias: bool,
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
            filters: positive_usize(required("NumFilters")?, function, "NumFilters")?,
            has_bias,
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

    pub fn weight_shape(self, channels: usize) -> [usize; 4] {
        [self.kernel[0], self.kernel[1], channels, self.filters]
    }

    pub fn bias_shape(self) -> [usize; 3] {
        [1, 1, self.filters]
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
        || weights != spec.weight_shape(image.channels)
        || !match bias {
            Some(shape) => spec.has_bias && shape == spec.bias_shape(),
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
    let [kh, kw] = spec.kernel;
    let mut values = Vec::new();
    values
        .try_reserve_exact(output.element_count())
        .map_err(|error| ConvError::Storage(error.to_string()))?;
    for batch in 0..batches {
        for filter in 0..spec.filters {
            let bias = bias.map(|bias| bias[filter]);
            for x in 0..out_w {
                for y in 0..out_h {
                    let mut total = T::zero();
                    for channel in 0..channels {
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
                                let weight =
                                    weights[ky + kh * (kx + kw * (channel + channels * filter))];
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
