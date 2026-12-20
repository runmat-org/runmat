use super::*;
use runmat_builtins::DeepLearningAxisLayout;

#[test]
fn typed_reduction_geometry_is_shared_with_resident_request() {
    let axes = AxisPlan::new(
        DeepLearningAxisLayout::parse("SCBT", 4).unwrap(),
        &[2, 3, 2, 2],
    )
    .unwrap();
    for (operation, mask, groups, group_size) in [
        (DeepLearningNormalizationAxes::ChannelOnly, 0b0010, 8, 3),
        (DeepLearningNormalizationAxes::SpatialChannel, 0b0011, 4, 6),
        (DeepLearningNormalizationAxes::BatchExcluded, 0b1011, 2, 12),
    ] {
        let geometry = Geometry::new(
            &axes,
            NormalizationOptions {
                epsilon: 1e-5,
                operation,
            },
        )
        .unwrap();
        assert_eq!((geometry.groups, geometry.group_size), (groups, group_size));
        let request = geometry.resident_request();
        assert_eq!(request.reduce_mask, mask);
        assert_eq!(request.channel_axis, 1);
        assert_eq!(request.scale_shape, [1, 3]);
        assert_eq!(request.offset_shape, [1, 3]);
        assert_eq!(request.shape, axes.shape());
    }
}

#[test]
fn malformed_parameter_class_or_shape_fails_pure_admission() {
    let axes = AxisPlan::new(DeepLearningAxisLayout::parse("CB", 2).unwrap(), &[3, 2]).unwrap();
    let geometry = Geometry::new(
        &axes,
        NormalizationOptions {
            epsilon: 1e-5,
            operation: DeepLearningNormalizationAxes::ChannelOnly,
        },
    )
    .unwrap();
    assert_eq!(
        geometry.validate_shapes(&[3, 1], &[3, 1], NumericDType::F32),
        Ok(())
    );
    assert_eq!(
        geometry.validate_shapes(&[3, 1], &[3, 1], NumericDType::I32),
        Err(NormalizationError::UnsupportedPrecision)
    );
    assert_eq!(
        geometry.validate_shapes(&[1, 3], &[3, 1], NumericDType::F64),
        Err(NormalizationError::ShapeMismatch)
    );
}
