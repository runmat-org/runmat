//! Shared axes position conversion for the property owner and renderers.

pub const UI_AXES_DEFAULT_POSITION: [f64; 4] = [10.0, 10.0, 400.0, 300.0];

/// Position units with a scene-independent logical-pixel basis.
/// Normalized units also need the current container extent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AxesPositionUnits {
    Normalized,
    Pixels,
    Inches,
    Centimeters,
    Points,
}

impl AxesPositionUnits {
    pub fn parse(units: &str) -> Option<Self> {
        [
            Self::Normalized,
            Self::Pixels,
            Self::Inches,
            Self::Centimeters,
            Self::Points,
        ]
        .into_iter()
        .find(|unit| units.eq_ignore_ascii_case(unit.as_str()))
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Normalized => "normalized",
            Self::Pixels => "pixels",
            Self::Inches => "inches",
            Self::Centimeters => "centimeters",
            Self::Points => "points",
        }
    }

    fn logical_pixel_scale(self, container: [f64; 2]) -> [f64; 2] {
        // RunMat treats these as screen-layout units: one logical inch is
        // 96 logical pixels, independent of display backing scale.
        match self {
            Self::Normalized => container,
            Self::Pixels => [1.0; 2],
            Self::Inches => [96.0; 2],
            Self::Centimeters => [96.0 / 2.54; 2],
            Self::Points => [96.0 / 72.0; 2],
        }
    }

    pub(crate) fn logical_pixels(self, position: [f64; 4], container: [f64; 2]) -> [f64; 4] {
        let scale = self.logical_pixel_scale(container);
        std::array::from_fn(|index| position[index] * scale[index % 2])
    }

    /// Change the representation without changing the parent's current rectangle.
    pub fn convert(
        self,
        position: [f64; 4],
        target: Self,
        container: [f64; 2],
    ) -> Option<[f64; 4]> {
        let source = self.logical_pixel_scale(container);
        let target = target.logical_pixel_scale(container);
        if source
            .iter()
            .chain(&target)
            .any(|scale| !scale.is_finite() || *scale <= 0.0)
        {
            return None;
        }
        let converted = std::array::from_fn(|index| {
            let axis = index % 2;
            position[index] * (source[axis] / target[axis])
        });
        (converted.iter().all(|value| value.is_finite())
            && converted[2] > 0.0
            && converted[3] > 0.0)
            .then_some(converted)
    }
}
