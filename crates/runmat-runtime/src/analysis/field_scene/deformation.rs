//! Display scaling respects the distinction between physical displacement and
//! arbitrarily normalized modal vectors. Neither changes the retained field.
/// The zero-based mode of a published mode shape, recognized from its declared state ordinal.
/// Its amplitude is a normalization, not a physical value.
pub(super) fn mode_index(descriptor: &crate::analysis::AnalysisFieldDescriptor) -> Option<usize> {
    match descriptor.layout.ordinal {
        runmat_analysis_core::FieldOrdinal::Mode(index) => Some(index),
        _ => None,
    }
}

/// A nodal 3-vector displacement (static, stepped or modal) that can displace the shape.
pub(super) fn displaces(descriptor: &crate::analysis::AnalysisFieldDescriptor) -> bool {
    descriptor.layout.quantity == runmat_analysis_core::ObservationQuantity::Displacement
        && descriptor.layout.location == runmat_analysis_core::FieldLocation::Node
        && descriptor.layout.value_shape == runmat_analysis_core::ObservationValueShape::Vector3
        && descriptor.layout.representation == runmat_analysis_core::ComplexRepresentation::Real
}

pub(super) fn automatic_scale(diagonal: f64, amplitude: f64, normalized: bool) -> f64 {
    if !diagonal.is_finite() || amplitude <= 0.0 || !amplitude.is_finite() {
        return 0.0;
    }
    let scale = 0.12 * diagonal / amplitude;
    if normalized {
        scale
    } else {
        // Physical displacement remains visible at true scale when it already
        // exceeds the automatic display fraction. Modal normalization has no
        // physical metre-valued amplitude and must not use that lower bound.
        scale.max(1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn modal_display_is_invariant_under_eigenvector_normalization() {
        for amplitude in [1e-100, 1e-6, 1.0, 1e6, 1e100] {
            let scale = automatic_scale(0.1, amplitude, true);
            assert!((scale * amplitude - 0.012).abs() < 1e-16);
        }
        assert_eq!(automatic_scale(0.1, 7.0, false), 1.0);
        assert!(automatic_scale(0.1, 1e-6, false) > 1.0);
        assert_eq!(automatic_scale(0.1, 0.0, true), 0.0);
    }
}

#[cfg(test)]
mod scene_tests;
