//! Geometry shared by image statistic fitting and the fixed-statistic transform.

use runmat_builtins::DeepLearningAxisLabel as A;
use runmat_value::{NumericDType, NumericScalar, Value};

use crate::builtins::deep_learning::{
    deep_learning_error, model::plan::axes::AxisPlan, scalar_text,
};
use crate::BuiltinResult;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum StatisticDimensions {
    Auto,
    Channel,
    Element,
    All,
}

impl StatisticDimensions {
    pub fn parse(value: &Value, function: &'static str) -> BuiltinResult<Self> {
        match scalar_text(value, function)?.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "channel" => Ok(Self::Channel),
            "element" => Ok(Self::Element),
            "all" => Ok(Self::All),
            _ => Err(deep_learning_error(
                function,
                "unsupported image NormalizationDimension",
            )),
        }
    }
}

/// Extent and physical column-major stride in H/W/C/B order. An absent
/// singleton channel or batch contributes no offset.
pub(super) fn image_axes(
    axes: &AxisPlan,
    function: &'static str,
) -> BuiltinResult<[(usize, usize); 4]> {
    let invalid = || {
        deep_learning_error(
            function,
            "expected image height/width, channel, and observation axes",
        )
    };
    let mut geometry = [(1, 1); 4];
    let mut spatial = 0;
    let mut stride = 1;
    for (&label, &extent) in axes.layout().axes().iter().zip(axes.shape()) {
        let component = match label {
            A::Spatial if spatial < 2 => {
                let index = spatial;
                spatial += 1;
                index
            }
            A::Channel => 2,
            A::Batch => 3,
            _ => return Err(invalid()),
        };
        geometry[component] = (extent, stride);
        stride *= extent; // AxisPlan already checked the physical strides.
    }
    if spatial != 2 {
        return Err(invalid());
    }
    Ok(geometry)
}

/// Only verified finite, nondegenerate ranges are supported. Check the
/// difference in the execution class; a wider temporary could hide rounding
/// to zero or overflow at the actual division boundary.
pub(super) fn valid_rescaling_range(
    min: NumericScalar,
    max: NumericScalar,
    dtype: NumericDType,
) -> bool {
    match dtype {
        NumericDType::F32 => {
            let span = max.materialize_f32() - min.materialize_f32();
            span.is_finite() && span > 0.0
        }
        NumericDType::F64 => {
            let span = max.materialize_f64() - min.materialize_f64();
            span.is_finite() && span > 0.0
        }
        _ => false,
    }
}
