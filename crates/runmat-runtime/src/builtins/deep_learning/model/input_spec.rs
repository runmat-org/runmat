//! Metadata shared by the constructor, parameter initialization, and the axis plan.

use runmat_builtins::{
    DeepLearningAxisLabel as A, DeepLearningAxisLayout, DeepLearningLayerKind as K,
};
use runmat_value::{ObjectInstance, Value};

use crate::builtins::deep_learning::{
    arguments::positive_usize_from_f64, deep_learning_error, scalar_text,
};
use crate::BuiltinResult;

#[derive(Debug)]
pub(in crate::builtins::deep_learning) struct InputSpec {
    pub extents: Vec<f64>,
    pub layout: Option<DeepLearningAxisLayout>,
}

/// Physical image extents in H/W/C order, independent of batch and layout.
pub(in crate::builtins::deep_learning) struct ImageInputSize {
    pub height: usize,
    pub width: usize,
    pub channels: usize,
}

impl ImageInputSize {
    /// Read exactly two or three structural values before allocating anything.
    /// Preserve the spelling of the row in the layer's public InputSize.
    pub fn parse(value: &Value, function: &'static str) -> BuiltinResult<(Self, Vec<f64>)> {
        if !matches!(value, Value::Tensor(t) if matches!(t.shape(), [1, 2 | 3])) {
            return Err(fail(
                function,
                "image InputSize must be a row vector [height width] or [height width channels]",
            ));
        }
        let extents = parse_size(value, function)?;
        let dimension = |extent| positive_usize_from_f64(extent, function, "InputSize dimension");
        let size = Self {
            height: dimension(extents[0])?,
            width: dimension(extents[1])?,
            channels: dimension(*extents.get(2).unwrap_or(&1.0))?,
        };
        Ok((size, extents))
    }

    pub fn from_layer(layer: &ObjectInstance, function: &'static str) -> BuiltinResult<Self> {
        let value = layer
            .property("InputSize")
            .ok_or_else(|| fail(function, "imageInputLayer is missing InputSize"))?;
        Self::parse(value, function).map(|(size, _)| size)
    }

    pub fn output_channels(
        &self,
        layer: &ObjectInstance,
        function: &'static str,
    ) -> BuiltinResult<usize> {
        let split = image_split_complex_inputs(layer, function)?;
        self.channels
            .checked_mul(if split { 2 } else { 1 })
            .ok_or_else(|| fail(function, "split image channel count overflows"))
    }
}

pub(in crate::builtins::deep_learning) fn image_split_complex_inputs(
    layer: &ObjectInstance,
    function: &'static str,
) -> BuiltinResult<bool> {
    layer
        .property("SplitComplexInputs")
        .map(|value| {
            crate::builtins::deep_learning::logical_scalar(value, function, "SplitComplexInputs")
        })
        .transpose()
        .map(|flag| flag.unwrap_or(false))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::builtins::deep_learning) enum ImageNormalization {
    None,
    ZeroCenter,
    Zscore,
    RescaleZeroOne,
    RescaleSymmetric,
}

impl ImageNormalization {
    pub fn from_layer(layer: &ObjectInstance, function: &'static str) -> Option<Self> {
        if !layer.class_name().is(K::ImageInput.class()) {
            return None;
        }
        let mode = scalar_text(layer.property("Normalization")?, function).ok()?;
        match mode.to_ascii_lowercase().as_str() {
            "none" => Some(Self::None),
            "zerocenter" => Some(Self::ZeroCenter),
            "zscore" => Some(Self::Zscore),
            "rescale-zero-one" => Some(Self::RescaleZeroOne),
            "rescale-symmetric" => Some(Self::RescaleSymmetric),
            _ => None,
        }
    }

    pub const fn default_statistics(self) -> &'static [(&'static str, f64)] {
        match self {
            Self::None => &[],
            Self::ZeroCenter => &[("Mean", 0.0)],
            Self::Zscore => &[("Mean", 0.0), ("StandardDeviation", 1.0)],
            Self::RescaleZeroOne => &[("Min", 0.0), ("Max", 1.0)],
            Self::RescaleSymmetric => &[("Min", -1.0), ("Max", 1.0)],
        }
    }

    pub const fn is_rescale(self) -> bool {
        matches!(self, Self::RescaleZeroOne | Self::RescaleSymmetric)
    }
}

pub(in crate::builtins::deep_learning) fn image_statistic<'a>(
    layer: &'a ObjectInstance,
    property: &'static str,
    function: &'static str,
) -> BuiltinResult<&'a Value> {
    layer
        .property(property)
        .ok_or_else(|| fail(function, format!("imageInputLayer is missing {property}")))
}

pub(in crate::builtins::deep_learning) fn empty_image_statistic(value: &Value) -> bool {
    matches!(value, Value::Tensor(tensor) if tensor.shape() == [0, 0])
}

pub(in crate::builtins::deep_learning) fn image_statistic_dimension<'a>(
    layer: &'a ObjectInstance,
    function: &'static str,
) -> BuiltinResult<&'a Value> {
    layer.property("NormalizationDimension").ok_or_else(|| {
        fail(
            function,
            "imageInputLayer is missing NormalizationDimension",
        )
    })
}

fn fail(function: &'static str, detail: impl std::fmt::Display) -> crate::RuntimeError {
    deep_learning_error(function, format!("{function}: {detail}"))
}

pub(in crate::builtins::deep_learning) fn parse_size(
    value: &Value,
    function: &'static str,
) -> BuiltinResult<Vec<f64>> {
    let sizes = match value {
        Value::Num(n) => vec![*n],
        Value::Int(n) => vec![n.to_f64()],
        Value::Tensor(t) if matches!(t.shape(), [_] | [1, _]) && !t.is_empty() => (0..t.len())
            .map(|index| crate::builtins::common::tensor::tensor_value_f64(t, index))
            .collect(),
        _ => {
            return Err(fail(
                function,
                "InputSize must be a nonempty real row vector",
            ))
        }
    };
    if !crate::builtins::common::validation::native_integer_value_is_exact_f64(value) {
        return Err(fail(
            function,
            "InputSize cannot be represented exactly in layer metadata",
        ));
    }
    for &extent in &sizes {
        if !extent.is_nan() {
            positive_usize_from_f64(extent, function, "InputSize dimension")?;
        }
    }
    Ok(sizes)
}

pub(in crate::builtins::deep_learning) fn parse_format(
    format: &str,
    sizes: &[f64],
    function: &'static str,
) -> BuiltinResult<Option<DeepLearningAxisLayout>> {
    if format.is_empty() {
        return Ok(None);
    }
    let layout = DeepLearningAxisLayout::parse(format, sizes.len())
        .map_err(|error| fail(function, error))?;
    if let Some(index) = layout
        .axes()
        .iter()
        .rposition(|axis| *axis == A::Unspecified)
    {
        if sizes.len() > 2 && sizes[index] <= 1.0 {
            return Err(fail(
                function,
                "the rightmost U dimension must exceed 1 for inputs with more than two dimensions",
            ));
        }
    }
    if layout
        .axes()
        .iter()
        .zip(sizes)
        .any(|(axis, extent)| extent.is_nan() && !matches!(axis, A::Batch | A::Time))
    {
        return Err(fail(
            function,
            "only B and T dimensions can have variable formatted sizes",
        ));
    }
    Ok(Some(layout))
}

pub(in crate::builtins::deep_learning) fn text(
    value: &Value,
    function: &'static str,
) -> BuiltinResult<String> {
    match value {
        Value::CharArray(chars) if chars.shape() == [0, 0] => Ok(String::new()),
        Value::CharArray(chars) if chars.shape().len() != 2 => Err(fail(
            function,
            "InputFormat must be a character row or string scalar",
        )),
        _ => scalar_text(value, function),
    }
}

impl InputSpec {
    pub fn from_layer(layer: &ObjectInstance, function: &'static str) -> BuiltinResult<Self> {
        let property = |name| {
            layer
                .property(name)
                .ok_or_else(|| fail(function, format!("inputLayer is missing {name}")))
        };
        let extents = parse_size(property("InputSize")?, function)?;
        let format = text(property("InputFormat")?, function)?;
        let layout = parse_format(&format, &extents, function)?;
        Ok(Self { extents, layout })
    }
}
