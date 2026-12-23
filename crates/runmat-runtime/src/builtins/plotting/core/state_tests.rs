use super::*;
use crate::builtins::plotting::tests::ensure_plot_test_env;

#[test]
fn axes_property_metadata_reads_current_layout_without_replacing_local_limits() {
    let mut figure = Figure::new();
    let overlay = figure.ensure_overlay_axes(0);
    figure.set_axes_limits(overlay, Some((2., 5.)), None);
    figure
        .set_axes_grid_cell(0, runmat_plot::plots::AxesGridCell::single(1, 2, 1))
        .unwrap();
    let inherited = axes_metadata_for_read(&figure, overlay).unwrap();
    assert_eq!(inherited.position, [0.5, 0.0, 0.5, 1.0]);
    assert_eq!(inherited.units, "normalized");
    assert_eq!(inherited.x_limits, Some((2., 5.)));
    figure.set_axes_position(overlay, [10., 20., 100., 200.]);
    figure.set_axes_units(overlay, "pixels");
    figure.set_axes_position(0, [0.1, 0.2, 0.3, 0.4]);
    let explicit = axes_metadata_for_read(&figure, overlay).unwrap();
    assert_eq!(explicit.position, [10., 20., 100., 200.]);
    assert_eq!(explicit.units, "pixels");
    figure.retire_axes(overlay);
    assert!(axes_metadata_for_read(&figure, overlay).is_none());
}

#[cfg(test)]
pub(crate) fn reset_for_tests() {
    let mut reg = registry();
    reg.plot_children.clear();
    let retired = std::mem::take(&mut reg.figures);
    reg.current = FigureHandle::default();
    reg.next_handle = FigureHandle::default().next();
    drop(reg);
    drop(retired);
}

#[test]
fn closing_last_figure_leaves_no_visible_figures() {
    let _guard = lock_plot_test_registry();
    ensure_plot_test_env();
    reset_for_tests();

    let handle = new_figure_handle();
    assert_eq!(figure_handles(), vec![handle]);

    close_figure(Some(handle)).expect("close figure");

    assert!(
        figure_handles().is_empty(),
        "closing the last figure should not recreate a default visible figure"
    );
}

#[test]
fn hidden_figure_update_does_not_require_interactive_renderer() {
    let _guard = lock_plot_test_registry();
    ensure_plot_test_env();
    reset_for_tests();

    let handle = new_figure_handle();
    let mut figure = clone_figure(handle).expect("figure exists");
    figure.set_visible(false);

    let result = present_figure_update_with_options("plot", handle, figure, true, false)
        .expect("hidden figure should not try to present");
    assert_eq!(result, format!("Figure {} updated", handle.as_u32()));
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn unavailable_presentation_is_typed_after_one_successful_plot_mutation() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let guard = lock_plot_test_registry();
    let _unmanaged = guard.disable_host_managed_plot_env();
    reset_for_tests();
    let handle = new_figure_handle();
    let before = current_figure_revision(handle).unwrap();
    let applied = AtomicUsize::new(0);
    let error = render_active_plot("plot", PlotRenderOptions::default(), |figure, axes| {
        applied.fetch_add(1, Ordering::SeqCst);
        figure.set_axes_title(axes, "retained after unavailable presentation");
        Ok(())
    })
    .expect_err("disabled interactive presentation must report its cause");
    assert_eq!(applied.load(Ordering::SeqCst), 1);
    assert_eq!(
        current_figure_revision(handle),
        Some(before.wrapping_add(1))
    );
    assert_eq!(
        presentation_failure_kind(&error),
        Some(runmat_plot::PresentationFailureKind::Unavailable)
    );
    assert_eq!(error.message(), ERR_PLOTTING_UNAVAILABLE);

    let spoofed = render_active_plot("plot", PlotRenderOptions::default(), |_figure, _axes| {
        Err(crate::build_runtime_error(
            "data conversion failed: plotting is unavailable on non-main thread",
        )
        .build())
    })
    .expect_err("operational data error must not be classified as presentation");
    assert_eq!(presentation_failure_kind(&spoofed), None);
    assert_eq!(applied.load(Ordering::SeqCst), 1);
    assert_eq!(
        current_figure_revision(handle),
        Some(before.wrapping_add(1))
    );
}

#[cfg(all(feature = "gui", not(runmat_surface_host)))]
#[test]
fn hidden_figure_update_uses_native_close_path_when_rendering_available() {
    let _guard = lock_plot_test_registry();
    ensure_plot_test_env();
    reset_for_tests();

    let handle = new_figure_handle();
    let mut figure = clone_figure(handle).expect("figure exists");
    figure.set_visible(false);

    let result = present_figure_update_with_options("plot", handle, figure, false, false)
        .expect("hidden figure should request native close");
    assert_eq!(
        result,
        format!(
            "Figure {} updated: Figure {} is hidden",
            handle.as_u32(),
            handle.as_u32()
        )
    );
}

#[test]
fn hidden_figure_update_does_not_render_when_host_managed() {
    let _guard = lock_plot_test_registry();
    ensure_plot_test_env();
    reset_for_tests();

    let handle = new_figure_handle();
    let mut figure = clone_figure(handle).expect("figure exists");
    figure.set_visible(false);

    let result = present_figure_update_with_options("plot", handle, figure, false, true)
        .expect("hidden host-managed figure should not render directly");
    assert_eq!(result, format!("Figure {} updated", handle.as_u32()));
}

#[test]
fn toggle_minor_grid_uses_effective_inherited_state() {
    let _guard = lock_plot_test_registry();
    ensure_plot_test_env();
    reset_for_tests();

    let handle = new_figure_handle();
    {
        let mut reg = registry();
        let state = get_state_mut(&mut reg, handle);
        state.figure.minor_grid_enabled = true;
        assert!(state.figure.minor_grid_enabled_for_axes(state.active_axes));
        assert!(
            !state
                .figure
                .axes_metadata(state.active_axes)
                .expect("active axes metadata")
                .minor_grid_explicit
        );
    }

    assert!(!toggle_minor_grid());

    let figure = clone_figure(handle).expect("figure exists");
    assert!(!figure.minor_grid_enabled_for_axes(0));
    let meta = figure.axes_metadata(0).expect("active axes metadata");
    assert!(meta.minor_grid_explicit);
    assert!(!meta.minor_grid_enabled);
}
