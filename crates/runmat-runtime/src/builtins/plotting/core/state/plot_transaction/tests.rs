use super::*;
use runmat_plot::plots::LinePlot;
use std::cell::Cell;

fn line(y: f64) -> LinePlot {
    LinePlot::new(vec![0., 1.], vec![y, y + 1.]).unwrap()
}

fn target(handle: FigureHandle) -> PreparedPlotTarget {
    PreparedPlotTarget::prepare(
        resolve_axes_target(PropertyMutationTarget::alias(), Some((handle, 0))).unwrap(),
        false,
    )
    .unwrap()
}

#[test]
fn prepared_plot_rejection_and_capacity_failure_preserve_scene_and_children() {
    let _guard = crate::builtins::plotting::tests::lock_plot_registry();
    reset_plot_state();
    let mut figure = Figure::new();
    figure.set_visible(false);
    figure.set_subplot_grid(1, 2);
    figure.set_axes_title(0, "original");
    let plot = figure.add_line_plot_on_axes(line(10.), 0);
    let handle = import_figure(figure);
    // Import initializes Runtime selection separately from the render model.
    select_axes_for_figure(handle, 1).unwrap();
    assert_eq!(current_axes_state().active_index, 1);
    let child = register_line_handle(handle, 0, plot);
    let receiver = plot_child_graphics_receiver(child as u64).unwrap().unwrap();
    let target = target(handle);
    let before = current_figure_revision(handle);
    let applied = Cell::new(false);

    let error = target.render_prepared(
        None,
        "plot",
        PlotRenderOptions {
            title: "replacement",
            ..Default::default()
        },
        2,
        vec![line(20.), line(30.)],
        |figure, axes, prepared| {
            assert_eq!(axes, 0);
            assert_eq!(figure.len(), 1);
            assert_eq!(prepared.len(), 2);
            Err(crate::build_runtime_error("batch data rejected").build())
        },
        |_, _, _| applied.set(true),
    );
    assert!(error.is_err());
    assert!(!applied.get());
    assert_eq!(current_figure_revision(handle), before);
    assert_eq!(current_axes_state().active_index, 1);
    assert_eq!(
        clone_figure(handle)
            .unwrap()
            .axes_metadata(0)
            .unwrap()
            .title
            .as_deref(),
        Some("original")
    );
    assert!(graphics_receiver_valid(&receiver));
    assert_eq!(
        plot_child_handle_snapshot(child).unwrap().plot_index(),
        Some(plot)
    );

    let error = target.render_prepared(
        None,
        "plot",
        PlotRenderOptions::default(),
        usize::MAX,
        (),
        |_, _, _| Ok(()),
        |_, _, ()| applied.set(true),
    );
    assert!(error.is_err());
    assert!(!applied.get());
    assert_eq!(current_figure_revision(handle), before);
    assert_eq!(current_axes_state().active_index, 1);
    assert_eq!(clone_figure(handle).unwrap().len(), 1);
    assert!(graphics_receiver_valid(&receiver));
}

#[test]
fn prepared_plot_commits_one_batch_and_rejects_retired_target_before_validation() {
    let _guard = crate::builtins::plotting::tests::lock_plot_registry();
    reset_plot_state();
    let mut figure = Figure::new();
    figure.set_visible(false);
    let plot = figure.add_line_plot_on_axes(line(10.), 0);
    let handle = import_figure(figure);
    let child = register_line_handle(handle, 0, plot);
    let target = target(handle);
    let before = current_figure_revision(handle).unwrap();
    target
        .render_prepared(
            None,
            "plot",
            PlotRenderOptions::default(),
            2,
            vec![line(20.), line(30.)],
            |_, axes, _| {
                assert_eq!(axes, 0);
                Ok(())
            },
            |figure, axes, lines| {
                for line in lines {
                    figure.add_line_plot_on_axes(line, axes);
                }
            },
        )
        .unwrap();
    assert_eq!(
        current_figure_revision(handle),
        Some(before.wrapping_add(1))
    );
    assert_eq!(clone_figure(handle).unwrap().len(), 2);
    assert!(plot_child_handle_snapshot(child).is_err());

    close_figure(Some(handle)).unwrap();
    let replacement = new_figure_handle();
    let validated = Cell::new(false);
    let result = target.render_prepared(
        None,
        "plot",
        PlotRenderOptions::default(),
        1,
        line(40.),
        |_, _, _| {
            validated.set(true);
            Ok(())
        },
        |figure, axes, line| {
            figure.add_line_plot_on_axes(line, axes);
        },
    );
    assert!(result.is_err());
    assert!(!validated.get());
    assert_eq!(current_figure_handle(), replacement);
    assert_eq!(clone_figure(replacement).unwrap().len(), 0);
}
