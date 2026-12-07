//! Reset axes appearance without replacing their structural identity.
use super::*;

impl Figure {
    pub fn reset_axes_properties(&mut self, axes_index: usize) {
        let Some(previous) = self.axes_metadata(axes_index) else {
            return;
        };
        let mut reset = self.inherited_axes_metadata();
        reset.position = previous.position;
        reset.position_explicit = previous.position_explicit;
        reset.units = previous.units.clone();
        reset.presentation = previous.presentation;
        reset.next_plot =
            (reset.presentation == AxesPresentation::Ui).then_some(AxesNextPlot::Replace);
        reset.axes_kind = previous.axes_kind;
        reset.overlay_parent = previous.overlay_parent;
        // Layout, like Parent, is placement rather than appearance: a
        // grid-hosted UIAxes keeps its cell (R2026a newplot 'replace').
        reset.app_grid_placement = previous.app_grid_placement;
        if reset.overlay_parent.is_some() {
            reset.y_axis_location = previous.y_axis_location.clone();
        }
        // A linked colorbar is a figure child with an independent lifetime.
        reset.colorbar_enabled = previous.colorbar_enabled;
        reset.view_revision = previous.view_revision.wrapping_add(1);
        self.axes_metadata[axes_index] = reset;
        self.refresh_prepared_tick_readback(axes_index);
        if axes_index == self.active_axes_index {
            self.sync_legacy_fields_from_active_axes();
        }
        self.dirty = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plots::app_control::{AppControlFrame, AppControlKind};
    use crate::plots::app_grid::{AppGridPlacement, GridCell};

    /// `hold(ax, 'off')` then `plot(ax, ...)` resets a grid-hosted UIAxes.
    /// The reset keeps the axes in its grid cell, so the scene still lays
    /// out every grid axes, and keeps the UIAxes font sizes.
    #[test]
    fn replace_reset_keeps_a_grid_hosted_ui_axes_in_its_cell() {
        let mut figure = Figure::new_with_kind(FigureKind::Ui);
        figure
            .replace_app_control_frames(vec![AppControlFrame::defaults(
                0,
                AppControlKind::GridLayout,
            )])
            .unwrap();
        let placement = AppGridPlacement {
            parent_slot: 0,
            cell: GridCell {
                row: [2, 2],
                column: [2, 2],
            },
        };
        let axes = figure.add_ui_axes();
        figure.place_ui_axes_in_app_grid(axes, placement).unwrap();
        let before = figure.axes_metadata(axes).unwrap().clone();
        figure.reset_axes_properties(axes);
        let after = figure.axes_metadata(axes).unwrap();
        assert_eq!(after.app_grid_placement, Some(placement));
        assert_eq!(after.presentation, AxesPresentation::Ui);
        assert_eq!(after.position, before.position);
        assert_eq!(after.units, before.units);
        for (after, before) in [
            (&after.axes_style, &before.axes_style),
            (&after.title_style, &before.title_style),
            (&after.x_label_style, &before.x_label_style),
            (&after.y_label_style, &before.y_label_style),
        ] {
            assert_eq!(after.font_size, before.font_size);
        }
        assert!(figure.validates_app_grid_axes());
    }
}
