//! Legacy pan/zoom modes are exclusive at the Figure or selected Axes owner.
//!
//! Built-in drag/scroll interactions remain independent: the default mode
//! flags are both off, and enabling one legacy mode only disables the other
//! legacy mode's active flag. Motion/direction preferences are retained.

use super::{pan_mode_for_target, zoom_mode_for_target, FigureState};

pub(super) fn zoom_selected_for_figure(state: &mut FigureState, mode_command: bool) {
    // A Figure command applies to all current and future Axes. A directional
    // mode command replaces prior per-Axes motion; an Enable-property change
    // preserves it. Earlier per-Axes enabled flags never override the Figure.
    for mode in state.zoom_axes_modes.values_mut() {
        mode.enabled = state.zoom_mode.enabled;
        if mode_command && state.zoom_mode.enabled {
            mode.motion = state.zoom_mode.motion;
        }
    }
    if !state.zoom_mode.enabled {
        return;
    }
    state.pan_mode.enabled = false;
    for mode in state.pan_axes_modes.values_mut() {
        mode.enabled = false;
    }
}

pub(super) fn pan_selected_for_figure(state: &mut FigureState, mode_command: bool) {
    for mode in state.pan_axes_modes.values_mut() {
        mode.enabled = state.pan_mode.enabled;
        if mode_command && state.pan_mode.enabled {
            mode.motion = state.pan_mode.motion;
        }
    }
    if !state.pan_mode.enabled {
        return;
    }
    state.zoom_mode.enabled = false;
    for mode in state.zoom_axes_modes.values_mut() {
        mode.enabled = false;
    }
}

pub(super) fn zoom_activated_for_axes(state: &mut FigureState, index: usize) {
    let mut opposing = pan_mode_for_target(state, Some(index));
    opposing.enabled = false;
    state.pan_axes_modes.insert(index, opposing);
}

pub(super) fn pan_activated_for_axes(state: &mut FigureState, index: usize) {
    let mut opposing = zoom_mode_for_target(state, Some(index));
    opposing.enabled = false;
    state.zoom_axes_modes.insert(index, opposing);
}

#[cfg(test)]
#[path = "interaction_exclusivity_tests.rs"]
mod tests;
