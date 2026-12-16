use super::*;

fn layout(format: &str) -> DeepLearningAxisLayout {
    DeepLearningAxisLayout::parse(format, format.len()).unwrap()
}

#[test]
fn nonsquare_feature_bc_and_cb_have_independent_numerical_oracles() {
    // Three observations, two channels; each physical tensor spells out
    // the same logical values but has a different column-major order.
    let bc = AxisPlan::for_input("", DeepLearningInputKind::Feature, &[3, 2]).unwrap();
    let cb = AxisPlan::for_input("CB", DeepLearningInputKind::Feature, &[2, 3]).unwrap();
    let bc_values = [1., 2., 3., 10., 20., 30.];
    let cb_values = [1., 10., 2., 20., 3., 30.];
    let bc_view = bc.lower_to(&layout("BC")).unwrap();
    let cb_view = cb.lower_to(&layout("BC")).unwrap();
    assert_eq!(bc_view.target_shape(), &[3, 2]);
    assert_eq!(cb_view.target_shape(), &[3, 2]);
    let expected = [21., 42., 63.]; // FC weights [1,2], zero bias.
    for batch in 0..3 {
        let bc_result = bc_values[bc_view.source_offset(&[batch, 0]).unwrap()]
            + 2. * bc_values[bc_view.source_offset(&[batch, 1]).unwrap()];
        let cb_result = cb_values[cb_view.source_offset(&[batch, 0]).unwrap()]
            + 2. * cb_values[cb_view.source_offset(&[batch, 1]).unwrap()];
        assert_eq!(bc_result, expected[batch]);
        assert_eq!(cb_result, expected[batch]);
    }
    assert_eq!(cb_view.permutation.inverse().target_to_source(), &[1, 0]);
    assert_eq!(cb_view.source_offset_linear(3).unwrap(), 1);
}

#[test]
fn cbt_time_and_batch_indices_do_not_collapse() {
    let cbt =
        AxisPlan::for_input("CBT", DeepLearningInputKind::VectorSequence, &[2, 3, 4]).unwrap();
    let btc = cbt.lower_to(&layout("BTC")).unwrap();
    assert_eq!(btc.target_shape(), &[3, 4, 2]);
    assert_eq!(btc.source_offset(&[2, 3, 1]).unwrap(), 23);
    assert_eq!(btc.permutation.inverse().target_to_source(), &[2, 0, 1]);
}

#[test]
fn spatial_and_unknown_axes_retain_occurrence_identity() {
    let plan = AxisPlan::new(layout("SSCBUU"), &[2, 3, 4, 5, 6, 7]).unwrap();
    let lowered = plan.lower_to(&layout("UCSUBS")).unwrap();
    assert_eq!(lowered.target_shape(), &[6, 4, 2, 7, 5, 3]);
    assert_eq!(
        lowered.source_offset(&[1, 2, 1, 3, 4, 2]).unwrap(),
        plan.offset(&[1, 2, 2, 4, 1, 3]).unwrap()
    );
}

#[test]
fn channel_and_pool_transitions_preserve_or_update_labels() {
    let bc = AxisPlan::for_input("", DeepLearningInputKind::Feature, &[3, 2]).unwrap();
    assert_eq!(bc.with_channel_extent(5).unwrap().shape(), &[3, 5]);
    let cb = AxisPlan::for_input("CB", DeepLearningInputKind::Feature, &[2, 3]).unwrap();
    assert_eq!(cb.with_channel_extent(5).unwrap().shape(), &[5, 3]);

    let cbt =
        AxisPlan::for_input("CBT", DeepLearningInputKind::VectorSequence, &[2, 3, 4]).unwrap();
    let pooled = cbt.after_global_average_pooling_1d().unwrap();
    assert_eq!(pooled.layout().labels(), "CB");
    assert_eq!(pooled.shape(), &[2, 3]);

    let ct = AxisPlan::for_input("CT", DeepLearningInputKind::VectorSequence, &[2, 4]).unwrap();
    let pooled = ct.after_global_average_pooling_1d().unwrap();
    assert_eq!(pooled.layout().labels(), "CU");
    assert_eq!(pooled.shape(), &[2, 1]);

    let bt = AxisPlan::new(layout("BT"), &[2, 4]).unwrap();
    let pooled = bt.after_global_average_pooling_1d().unwrap();
    assert_eq!(pooled.layout().labels(), "BU");
    assert_eq!(pooled.shape(), &[2, 1]);

    let sbt = AxisPlan::new(layout("SBT"), &[4, 2, 3]).unwrap();
    let pooled = sbt.after_global_average_pooling_1d().unwrap();
    assert_eq!(pooled.layout().labels(), "SBT");
    assert_eq!(pooled.shape(), &[1, 2, 3]);

    let scb = AxisPlan::for_input("SCB", DeepLearningInputKind::Spatial1d, &[4, 2, 3]).unwrap();
    let pooled = scb.after_global_average_pooling_1d().unwrap();
    assert_eq!(pooled.layout().labels(), "SCB");
    assert_eq!(pooled.shape(), &[1, 2, 3]);

    let scbt = AxisPlan::for_input(
        "SCBT",
        DeepLearningInputKind::SpatialSequence1d,
        &[4, 2, 3, 5],
    )
    .unwrap();
    let pooled = scbt.after_global_average_pooling_1d().unwrap();
    assert_eq!(pooled.layout().labels(), "SCBT");
    assert_eq!(pooled.shape(), &[1, 2, 3, 5]);
}

#[test]
fn overflow_and_invalid_coordinates_reject_without_allocation() {
    assert_eq!(
        AxisPlan::new(layout("CB"), &[usize::MAX, 2]),
        Err(AxisGeometryError::ShapeOverflow)
    );
    let plan = AxisPlan::new(layout("CB"), &[2, 3]).unwrap();
    assert!(matches!(
        plan.offset(&[2, 0]),
        Err(AxisGeometryError::CoordinateOutOfBounds { .. })
    ));
    assert!(matches!(
        plan.lower_to(&layout("BCU")),
        Err(AxisGeometryError::Labels(
            DeepLearningAxisError::IncompatiblePermutation
        ))
    ));
}
