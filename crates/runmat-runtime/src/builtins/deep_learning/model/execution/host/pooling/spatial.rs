//! Canonical real image pooling. A window policy selects the border rules;
//! geometry, storage, and numerical execution are shared across policies.

use runmat_builtins::{DeepLearningLayerOption as O, DeepLearningLayerStructuralProperty as P};
use runmat_value::{ObjectInstance, Tensor};

use crate::builtins::deep_learning::model::plan::axes::AxisPlan;
use crate::builtins::deep_learning::{
    arguments::DeepLearningObjectEdit as _, deep_learning_error,
    layer_helpers::options::AveragePaddingValue, logical_scalar, numeric_values, numeric_vector,
    scalar_text,
};
use crate::BuiltinResult;

use super::super::{
    numeric::Real,
    spatial::{same_padding, ImageAxes},
};

const CAFFE_WINDOW: &str = "ceil-clipped";
const LEGACY_EXCLUDE_PADDING: &str = "full-exclude-padding";

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::builtins::deep_learning) enum WindowPolicy {
    Full,
    FullExcludePadding,
    CeilClipped,
}

impl WindowPolicy {
    pub fn persisted_name(self) -> Option<&'static str> {
        match self {
            Self::Full | Self::FullExcludePadding => None,
            Self::CeilClipped => Some(CAFFE_WINDOW),
        }
    }

    pub fn average_padding_value(self) -> AveragePaddingValue {
        match self {
            Self::Full | Self::CeilClipped => AveragePaddingValue::Zero,
            Self::FullExcludePadding => AveragePaddingValue::Mean,
        }
    }
}

fn padding_value(
    layer: &ObjectInstance,
    function: &'static str,
) -> BuiltinResult<AveragePaddingValue> {
    layer
        .property(O::PaddingValue.canonical_name())
        .map(|value| AveragePaddingValue::decode(value, function))
        .transpose()
        .map(|value| value.unwrap_or(AveragePaddingValue::Zero))
}

fn private_window_policy(
    layer: &ObjectInstance,
    function: &'static str,
) -> BuiltinResult<Option<String>> {
    layer
        .property(P::WindowPolicy.canonical_name())
        .map(|value| scalar_text(value, function))
        .transpose()
}

/// Upgrade the old MAT envelope, which recorded exclusion under a private
/// window marker beside a public zero. New values use only PaddingValue.
pub(in crate::builtins::deep_learning) fn reconcile_average_padding(
    layer: &mut ObjectInstance,
    function: &'static str,
) -> BuiltinResult<()> {
    let mut value = padding_value(layer, function)?;
    if private_window_policy(layer, function)?.as_deref() == Some(LEGACY_EXCLUDE_PADDING) {
        if value != AveragePaddingValue::Zero {
            return Err(deep_learning_error(
                function,
                format!(
                    "{function}: legacy average pooling window policy conflicts with PaddingValue"
                ),
            ));
        }
        layer.remove_dl_property(P::WindowPolicy.canonical_name())?;
        value = AveragePaddingValue::Mean;
    }
    let property = O::PaddingValue.canonical_name();
    let value = value.into_value();
    if layer.property(property) != Some(&value) {
        layer.replace_dl_property(property, value)?;
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::builtins::deep_learning) enum Reduction {
    Maximum,
    Average,
}

#[derive(Clone, Copy)]
pub(in crate::builtins::deep_learning) struct Spec {
    pub kernel: [usize; 2],
    pub stride: [usize; 2],
    /// Top, bottom, left, right. Ignored while `same` is set.
    pub pad: [usize; 4],
    /// `PaddingMode` `'same'`: `resolve` computes `pad` from the input size.
    pub same: bool,
    pub reduction: Reduction,
    pub policy: WindowPolicy,
}

#[derive(Debug)]
pub(in crate::builtins::deep_learning) enum Error {
    Invalid(&'static str),
    Unsupported(&'static str),
    Storage(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(message) | Self::Unsupported(message) => f.write_str(message),
            Self::Storage(message) => f.write_str(message),
        }
    }
}
impl std::error::Error for Error {}

impl Spec {
    pub fn ceil_clipped(
        kernel: [usize; 2],
        stride: [usize; 2],
        [h, w]: [usize; 2],
        average: bool,
    ) -> Self {
        Self {
            kernel,
            stride,
            pad: [h, h, w, w],
            same: false,
            reduction: if average {
                Reduction::Average
            } else {
                Reduction::Maximum
            },
            policy: WindowPolicy::CeilClipped,
        }
    }

    pub fn from_layer(
        layer: &ObjectInstance,
        reduction: Reduction,
        function: &'static str,
    ) -> BuiltinResult<Self> {
        let err = |message: &str| deep_learning_error(function, format!("{function}: {message}"));
        let required = |name| {
            layer
                .property(name)
                .ok_or_else(|| err("2-D pooling is missing a geometry property"))
        };
        let pair = |name| -> BuiltinResult<[usize; 2]> {
            numeric_vector(required(name)?, function, name)?
                .try_into()
                .map_err(|_| err("2-D pooling expects height and width geometry"))
        };
        let mode = scalar_text(required("PaddingMode")?, function)?;
        let same = mode.eq_ignore_ascii_case("same");
        if layer.property("Padding").is_some() || !(same || mode.eq_ignore_ascii_case("manual")) {
            return Err(err("2-D pooling supports only 'same' or explicit padding"));
        }
        if layer
            .property("HasUnpoolingOutputs")
            .map(|value| logical_scalar(value, function, "HasUnpoolingOutputs"))
            .transpose()?
            .unwrap_or(false)
        {
            return Err(err("2-D pooling does not support unpooling outputs"));
        }
        let padding = numeric_values(required("PaddingSize")?, function, "PaddingSize")?;
        let [top, bottom, left, right] = padding.as_slice() else {
            return Err(err(
                "PaddingSize must contain top, bottom, left and right extents",
            ));
        };
        let extent = |size: f64| -> BuiltinResult<usize> {
            if (0.0..=f64::from(u32::MAX)).contains(&size) && size.fract() == 0.0 {
                Ok(size as usize)
            } else {
                Err(err("PaddingSize must contain nonnegative integers"))
            }
        };
        let policy = match (
            private_window_policy(layer, function)?.as_deref(),
            padding_value(layer, function)?,
            reduction,
        ) {
            (None, AveragePaddingValue::Zero, _) => WindowPolicy::Full,
            (None, AveragePaddingValue::Mean, Reduction::Average) => {
                WindowPolicy::FullExcludePadding
            }
            (Some(CAFFE_WINDOW), AveragePaddingValue::Zero, _) => WindowPolicy::CeilClipped,
            _ => {
                return Err(err(
                    "invalid 2-D pooling padding and window policy combination",
                ))
            }
        };
        Ok(Self {
            kernel: pair("PoolSize")?,
            stride: pair("Stride")?,
            pad: [
                extent(*top)?,
                extent(*bottom)?,
                extent(*left)?,
                extent(*right)?,
            ],
            same,
            reduction,
            policy,
        })
    }

    /// Fix `'same'` padding for an input of `input` (height, width). A
    /// manual spec is returned unchanged.
    pub fn resolve(self, input: [usize; 2]) -> Result<Self, Error> {
        if !self.same {
            return Ok(self);
        }
        let axis = |n: usize| {
            same_padding(input[n], self.kernel[n], self.stride[n])
                .ok_or(Error::Invalid("pooling kernel and stride must be positive"))
        };
        let (top, bottom) = axis(0)?;
        let (left, right) = axis(1)?;
        Ok(Self {
            pad: [top, bottom, left, right],
            same: false,
            ..self
        })
    }

    pub fn output_spatial(self, input: [usize; 2]) -> Result<[usize; 2], Error> {
        let spec = self.resolve(input)?;
        spec.output_spatial_resolved(input)
    }

    fn output_spatial_resolved(self, input: [usize; 2]) -> Result<[usize; 2], Error> {
        if self.policy == WindowPolicy::FullExcludePadding && self.reduction != Reduction::Average {
            return Err(Error::Invalid(
                "excluding padding is an average pooling policy",
            ));
        }
        let area = self.kernel[0]
            .checked_mul(self.kernel[1])
            .ok_or(Error::Invalid("pooling kernel area overflows"))?;
        if self.policy == WindowPolicy::CeilClipped
            && (i32::try_from(area).is_err()
                || self.pad[0] != self.pad[1]
                || self.pad[2] != self.pad[3])
        {
            return Err(Error::Invalid(
                "ceil-clipped pooling requires signed kernel area and symmetric padding",
            ));
        }
        let count = |axis, extent, first, last| {
            let kernel = self.kernel[axis];
            let stride = self.stride[axis];
            if extent == 0 || stride == 0 || kernel == 0 || first >= kernel || last >= kernel {
                return Err(Error::Invalid(
                    "pooling kernel and stride must be positive, padding smaller than kernel",
                ));
            }
            if self.policy == WindowPolicy::CeilClipped {
                return ceil_extent(extent, kernel, stride, first, self.pad != [0; 4]);
            }
            let virtual_extent = extent
                .checked_add(first)
                .and_then(|x| x.checked_add(last))
                .ok_or(Error::Invalid("padded pooling extent overflows"))?;
            let delta = virtual_extent
                .checked_sub(kernel)
                .ok_or(Error::Invalid("pooling has no full output windows"))?;
            Ok(delta / stride + 1)
        };
        Ok([
            count(0, input[0], self.pad[0], self.pad[1])?,
            count(1, input[1], self.pad[2], self.pad[3])?,
        ])
    }

    pub fn admit(self, axes: &AxisPlan) -> Result<AxisPlan, Error> {
        let image = ImageAxes::from_plan(axes).ok_or(Error::Unsupported(
            "2-D pooling requires SS, SSC or SSCB image axes",
        ))?;
        if image.channels == 0 || image.batch == Some(0) {
            return Err(Error::Invalid(
                "2-D pooling requires nonempty channels and observations",
            ));
        }
        image
            .output(self.output_spatial(image.spatial)?, image.channels, false)
            .map_err(|error| Error::Storage(format!("2-D pooling output axes: {error:?}")))
    }
}

fn ceil_extent(
    input: usize,
    kernel: usize,
    stride: usize,
    pad: usize,
    clipped: bool,
) -> Result<usize, Error> {
    let signed = |size| {
        i32::try_from(size)
            .map_err(|_| Error::Invalid("Caffe spatial dimensions must fit signed int32"))
    };
    let (input, kernel, stride, pad) = (
        signed(input)?,
        signed(kernel)?,
        signed(stride)?,
        signed(pad)?,
    );
    let virtual_input = pad
        .checked_mul(2)
        .and_then(|amount| input.checked_add(amount))
        .ok_or(Error::Invalid("Caffe padded spatial extent overflows"))?;
    let mut count = (((virtual_input - kernel) as f32 / stride as f32).ceil() as i32)
        .checked_add(1)
        .ok_or(Error::Invalid("Caffe pooling window count overflows"))?;
    let last_start = |count: i32| {
        (count - 1)
            .checked_mul(stride)
            .ok_or(Error::Invalid("Caffe pooling start offset overflows"))
    };
    if count <= 0 {
        return Err(Error::Invalid("Pooling has no output windows"));
    }
    if clipped && last_start(count)? >= input + pad {
        count -= 1;
    }
    if count <= 0 || last_start(count)? >= input + pad {
        return Err(Error::Unsupported("Pooling windows must overlap the image"));
    }
    (last_start(count)? - pad)
        .checked_add(kernel)
        .ok_or(Error::Invalid("Caffe pooling window end overflows"))?;
    Ok(count as usize)
}

pub(in crate::builtins::deep_learning) fn forward(
    input: &Tensor,
    axes: &AxisPlan,
    spec: Spec,
) -> Result<(Tensor, AxisPlan), Error> {
    let output = spec.admit(axes)?;
    if axes.shape() != input.shape() {
        return Err(Error::Invalid(
            "2-D pooling input differs from admitted geometry",
        ));
    }
    let image = ImageAxes::from_plan(axes).expect("admitted image geometry");
    let spec = spec.resolve(image.spatial)?;
    let shape = output.shape().to_vec();
    let tensor = if let Some(values) = input.as_f32_slice() {
        Tensor::from_f32(pool(values, image, &output, spec)?, shape)
    } else if let Some(values) = input.as_f64_slice() {
        Tensor::new(pool(values, image, &output, spec)?, shape)
    } else {
        return Err(Error::Invalid(
            "2-D pooling requires a real single or double tensor",
        ));
    }
    .map_err(Error::Storage)?;
    Ok((tensor, output))
}

fn pool<T: Real>(
    input: &[T],
    image: ImageAxes,
    output: &AxisPlan,
    spec: Spec,
) -> Result<Vec<T>, Error> {
    let [h, w] = image.spatial;
    let [out_h, out_w] = [output.shape()[0], output.shape()[1]];
    let window = |pos: usize, axis: usize| {
        let [first, last] = [spec.pad[axis * 2], spec.pad[axis * 2 + 1]];
        let real_end = first + image.spatial[axis];
        let start = pos * spec.stride[axis];
        let end = start.saturating_add(spec.kernel[axis]).min(real_end + last);
        let actual = start.saturating_sub(first)..end.min(real_end).saturating_sub(first);
        (actual, end - start)
    };
    let mut values = Vec::new();
    values
        .try_reserve_exact(output.element_count())
        .map_err(|error| Error::Storage(error.to_string()))?;
    for plane in 0..image.channels * image.batch.unwrap_or(1) {
        for x in 0..out_w {
            let (cols, virtual_width) = window(x, 1);
            for y in 0..out_h {
                let (rows, virtual_height) = window(y, 0);
                let mut value = match (spec.reduction, spec.policy) {
                    (Reduction::Average, _) => T::zero(),
                    (Reduction::Maximum, WindowPolicy::CeilClipped) => {
                        T::from_f64(-f64::from(f32::MAX))
                    }
                    (Reduction::Maximum, _) => T::from_f64(f64::NEG_INFINITY),
                };
                let average_area = if spec.policy == WindowPolicy::FullExcludePadding {
                    rows.len() * cols.len()
                } else {
                    virtual_height * virtual_width
                };
                for row in rows {
                    for col in cols.clone() {
                        let sample = input[row + h * (col + w * plane)];
                        match spec.reduction {
                            Reduction::Average => value += sample,
                            Reduction::Maximum if sample > value => value = sample,
                            Reduction::Maximum => {}
                        }
                    }
                }
                if spec.reduction == Reduction::Average {
                    value = value / T::from_f64(average_area as f64);
                }
                values.push(value);
            }
        }
    }
    Ok(values)
}
