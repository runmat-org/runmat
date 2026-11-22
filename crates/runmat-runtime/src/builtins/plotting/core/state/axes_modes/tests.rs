use super::*;
use runmat_plot::plots::LinePlot;
use runmat_value::Value;

#[test]
fn manual_three_dimensional_limits_capture_the_shared_display_box() {
    use crate::builtins::plotting::axis_tick_labels::label_cell_texts;
    use runmat_plot::core::plot_utils::{
        PreparedTickLabels, TickLabelFormatter, TickLabelPreparationError, TickLabelSequenceLimits,
    };
    let _guard = crate::builtins::plotting::tests::lock_plot_registry();
    reset_plot_state();
    let mut figure = Figure::new();
    figure.add_line3_plot(
        runmat_plot::plots::Line3Plot::new(vec![0., 0.1], vec![0., 0.1], vec![0., 0.]).unwrap(),
    );
    figure.set_axis_equal(true);
    figure.set_axes_y_direction(0, YDirection::Reverse);
    figure.set_axes_ticks(0, Some(vec![0.0, 0.05, 0.1]), None);
    let custom = "λ=%+07.2f%%";
    figure.set_axes_tick_formats(0, Some(custom.to_owned()), None);
    let expected = runmat_plot::plots::figure::display_bounds_3d(
        figure.data_bounds_for_axes(0),
        figure.axes_metadata(0),
    );
    let handle = import_figure(figure);
    let get = |property| {
        crate::builtins::plotting::properties::get_properties(
            crate::builtins::plotting::properties::PlotHandle::Axes(handle, 0),
            property,
            "get",
        )
        .unwrap()
    };
    let before = registry().figures[&handle].figure.snapshot();
    let font_size = get(Some("FontSize"));
    let x_ticks = get(Some("XTick"));
    // Explicit ticks also give labels a complete source without data bounds.
    let x_labels = get(Some("XTickLabel"));
    let after = registry().figures[&handle].figure.snapshot();
    assert!(super::super::shared_figure::FigureOwner::ptr_eq(
        &before, &after
    ));
    drop((before, after));

    let limits = TickLabelSequenceLimits {
        max_labels: 3,
        max_format_bytes: 31,
        max_precision: 16,
        max_label_bytes: 32,
        max_total_bytes: 96,
    };
    let prepared =
        TickLabelFormatter::prepare_sequence(&[0.0, 0.05, 0.1], Some(custom), limits).unwrap();
    assert_eq!(prepared.labels(), label_cell_texts(&x_labels).as_slice());
    assert_eq!(
        TickLabelFormatter::prepare_sequence(&[0.0], Some("%.10000g"), limits).unwrap_err(),
        TickLabelPreparationError::Precision,
    );
    assert_eq!(
        TickLabelFormatter::prepare_sequence(&[0.0], Some("%10000g"), limits).unwrap_err(),
        TickLabelPreparationError::LabelBytes,
    );
    let limited = TickLabelSequenceLimits {
        max_total_bytes: 3,
        ..limits
    };
    assert_eq!(
        TickLabelFormatter::prepare_sequence(&[1.0, 2.0, 12.0], None, limited).unwrap_err(),
        TickLabelPreparationError::SequenceBytes,
    );
    let manual = vec!["µ".to_owned(), String::new()];
    let allocation = manual.as_ptr();
    let manual = PreparedTickLabels::from_manual(manual, limits).unwrap();
    assert_eq!(manual.labels().as_ptr(), allocation);
    assert_eq!(manual.into_labels(), ["µ".to_owned(), String::new()]);

    let Value::Struct(all) = get(None) else {
        panic!("Axes get must return a property struct");
    };
    assert_eq!(Some(&font_size), all.fields.get("FontSize"));
    assert_eq!(Some(&x_ticks), all.fields.get("XTick"));
    assert_eq!(Some(&x_labels), all.fields.get("XTickLabel"));
    for name in ["XLim", "YLim", "ZLim", "CLim", "YTick", "YTickLabel"] {
        assert_eq!(Some(&get(Some(name))), all.fields.get(name), "{name}");
    }
    lock_axes_limits(handle, 0).unwrap();
    let metadata = axes_metadata_snapshot(handle, 0).unwrap();
    assert_eq!(
        metadata.x_limits,
        Some((expected.min.x as f64, expected.max.x as f64))
    );
    assert_eq!(
        metadata.y_limits,
        Some((expected.min.y as f64, expected.max.y as f64))
    );
    assert_eq!(
        metadata.z_limits,
        Some((expected.min.z as f64, expected.max.z as f64))
    );
    assert_eq!(metadata.y_direction, YDirection::Reverse);
}

#[test]
fn direction_property_and_axis_tokens_share_state_without_reordering_limits() {
    let _guard = crate::builtins::plotting::tests::lock_plot_registry();
    reset_plot_state();
    let axes = current_axes_state();
    set_axis_limits(Some((1., 4.)), Some((2., 8.)));
    crate::builtins::plotting::cmds::axis_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![Value::String("ij".into())]),
    )
    .unwrap();
    let meta = axes_metadata_snapshot(axes.handle, axes.active_index).unwrap();
    assert_eq!(meta.y_limits, Some((2., 8.)));
    assert_eq!(meta.y_direction, YDirection::Reverse);
    let target =
        crate::builtins::plotting::properties::PlotHandle::Axes(axes.handle, axes.active_index);
    crate::builtins::plotting::properties::set_properties(
        target,
        &[Value::String("YDir".into()), Value::String("normal".into())],
        "set",
    )
    .unwrap();
    assert_eq!(
        axes_metadata_snapshot(axes.handle, axes.active_index)
            .unwrap()
            .y_direction,
        YDirection::Normal
    );
}

#[test]
fn manual_limits_remain_frozen_when_data_is_appended() {
    let _guard = crate::builtins::plotting::tests::lock_plot_registry();
    reset_plot_state();
    let mut figure = Figure::new();
    figure.add_line_plot(LinePlot::new(vec![1., 4.], vec![2., 8.]).unwrap());
    let handle = import_figure(figure);
    lock_axes_limits(handle, 0).unwrap();
    let before = axes_metadata_snapshot(handle, 0).unwrap();
    assert_eq!(before.x_limits, Some((1., 4.)));
    assert_eq!(before.y_limits, Some((2., 8.)));
    assert_eq!(before.z_limits, None);
    set_hold(HoldMode::On);
    render_active_plot(
        "manual-test",
        PlotRenderOptions::default(),
        |figure, axes| {
            figure.add_line_plot_on_axes(
                LinePlot::new(vec![-100., 100.], vec![-200., 200.]).unwrap(),
                axes,
            );
            Ok(())
        },
    )
    .unwrap();
    let after = axes_metadata_snapshot(handle, 0).unwrap();
    assert_eq!(before.x_limits, after.x_limits);
    assert_eq!(before.y_limits, after.y_limits);
}
