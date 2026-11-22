//! A compound visibility edit under the existing Figure property transaction.

use super::super::*;
use super::transactions::with_prepared_figure_mut_for_property;

#[derive(Default)]
struct Targets {
    figure: bool,
    axes: Vec<(usize, TextStyle)>,
}

impl PropertyMutationTarget {
    pub(crate) fn set_group_visibility(
        &self,
        selections: &[GraphicsPropertySelection],
        visible: bool,
    ) -> Result<(), FigureError> {
        let root = self.selection()?.ok_or(FigureError::StalePlotSnapshot)?;
        let handle = root.figure_handle();
        let ((), figure) = with_prepared_figure_mut_for_property(
            self,
            handle,
            |registry| {
                let mut targets = Targets::default();
                if selections.is_empty() {
                    return Err(FigureError::InvalidPlotObjectHandle);
                }
                for selection in selections {
                    let state = selection.validate(registry)?;
                    if !selection
                        .figure_receiver()
                        .shares_lease(root.figure_receiver())
                        || !selection.scene_lease().shares_lease(root.scene_lease())
                    {
                        return Err(FigureError::StalePlotSnapshot);
                    }
                    match selection.receiver().kind() {
                        GraphicsReceiverKind::Figure { .. } => targets.figure = true,
                        GraphicsReceiverKind::Axes { index, .. } => {
                            let (metadata, _) = axes_read_metadata(&state.figure, index)
                                .ok_or(FigureError::InvalidAxesHandle)?;
                            let mut style = metadata.axes_style.clone();
                            style.visible = visible;
                            targets.axes.push((index, style));
                        }
                        _ => return Err(FigureError::InvalidPlotObjectHandle),
                    }
                }
                Ok(targets)
            },
            |state, targets| {
                if targets.figure {
                    state.figure.set_visible(visible);
                }
                for (index, style) in targets.axes {
                    state.figure.set_axes_style(index, style);
                }
            },
        )?;
        self.notify(handle, &figure, FigureEventKind::Updated)
    }
}
