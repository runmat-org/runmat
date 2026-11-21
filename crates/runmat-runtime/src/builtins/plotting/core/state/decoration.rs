//! Exact identities for the metadata-backed graphics children.

use super::*;
use std::sync::atomic::{AtomicU64, Ordering};

const FIRST_ALIAS: u64 = 1 << 52;
const END_ALIAS: u64 = 1 << 53;
static NEXT_ALIAS: AtomicU64 = AtomicU64::new(FIRST_ALIAS);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct DecorationLocation {
    pub(super) figure: FigureHandle,
    pub(super) axes: usize,
    pub(super) kind: PlotObjectKind,
}

#[derive(Clone, Debug)]
pub struct PlotDecoration {
    pub(crate) figure: FigureHandle,
    pub(crate) axes: usize,
    pub(crate) kind: PlotObjectKind,
    parent: GraphicsReceiverRef,
}

impl PlotDecoration {
    pub(super) fn location(&self) -> DecorationLocation {
        DecorationLocation {
            figure: self.figure,
            axes: self.axes,
            kind: self.kind,
        }
    }

    pub(super) fn is_live(&self, reg: &PlotRegistry) -> bool {
        let Some(state) = reg.figures.get(&self.figure) else {
            return false;
        };
        let owner = if self.kind == PlotObjectKind::SuperTitle {
            state.figure_receiver.as_ref()
        } else {
            state
                .axes_receivers
                .get(&self.axes)
                .map(|entry| &entry.receiver)
        };
        owner.is_some_and(|owner| owner.shares_lease(&self.parent))
            && self.location().exists_in(state)
    }
}

impl DecorationLocation {
    fn exists_in(self, state: &FigureState) -> bool {
        match self.kind {
            PlotObjectKind::SuperTitle => state.figure.sg_title.is_some(),
            PlotObjectKind::Legend => {
                state.figure.axes_is_live(self.axes)
                    && state
                        .figure
                        .axes_metadata(self.axes)
                        .is_some_and(|meta| meta.legend_enabled)
            }
            _ => state.figure.axes_is_live(self.axes),
        }
    }
}

pub(crate) fn is_decoration_alias(value: f64) -> bool {
    (FIRST_ALIAS as f64..END_ALIAS as f64).contains(&value)
}

pub(super) fn ordinary_child_id(id: u64) -> bool {
    id < FIRST_ALIAS
}

pub(crate) fn decoration_handle(
    figure: FigureHandle,
    axes: usize,
    kind: PlotObjectKind,
) -> Result<Option<f64>, FigureError> {
    let mut reg = registry();
    decoration_handle_in_registry(&mut reg, figure, axes, kind)
}

pub(crate) fn discover_axes_decorations(
    figure: FigureHandle,
    axes: usize,
) -> Result<Vec<f64>, FigureError> {
    let mut reg = registry();
    let meta = reg
        .figures
        .get(&figure)
        .and_then(|state| state.figure.axes_metadata(axes))
        .ok_or(FigureError::InvalidAxesHandle)?;
    let wanted = [
        (PlotObjectKind::Title, meta.title.is_some()),
        (PlotObjectKind::Subtitle, meta.subtitle.is_some()),
        (PlotObjectKind::XLabel, meta.x_label.is_some()),
        (PlotObjectKind::YLabel, meta.y_label.is_some()),
        (PlotObjectKind::ZLabel, meta.z_label.is_some()),
        (PlotObjectKind::XAxis, true),
        (PlotObjectKind::YAxis, true),
        (PlotObjectKind::Legend, meta.legend_enabled),
    ];
    let mut children = Vec::new();
    for (kind, include) in wanted {
        if include {
            children.extend(decoration_handle_in_registry(&mut reg, figure, axes, kind)?);
        }
    }
    Ok(children)
}

pub(super) fn decoration_handle_in_registry(
    reg: &mut PlotRegistry,
    figure: FigureHandle,
    axes: usize,
    kind: PlotObjectKind,
) -> Result<Option<f64>, FigureError> {
    Ok(prepare_decoration(reg, figure, axes, kind, false)?.map(|pending| pending.publish(reg)))
}

pub(super) enum PreparedDecoration {
    Existing(u64),
    New {
        id: u64,
        decoration: PlotDecoration,
        receiver: GraphicsReceiverRef,
    },
}

impl PreparedDecoration {
    pub(super) fn publish(self, reg: &mut PlotRegistry) -> f64 {
        let id = match self {
            Self::Existing(id) => id,
            Self::New {
                id,
                decoration,
                receiver,
            } => {
                reg.plot_children
                    .insert_decoration(id, decoration, receiver);
                id
            }
        };
        id as f64
    }
}

pub(super) fn prepare_decoration(
    reg: &mut PlotRegistry,
    figure: FigureHandle,
    axes: usize,
    kind: PlotObjectKind,
    creating: bool,
) -> Result<Option<PreparedDecoration>, FigureError> {
    let location = DecorationLocation { figure, axes, kind };
    let Some(state) = reg.figures.get(&figure) else {
        return Err(FigureError::InvalidHandle(figure.as_u32()));
    };
    if !creating && !location.exists_in(state) {
        return Ok(None);
    }
    let figure_receiver = state.figure_receiver.clone();
    if let Some(id) = reg.plot_children.decoration_id(&location) {
        if matches!(reg.plot_children.get(&id), Some(PlotChildHandleState::Decoration(dec)) if dec.is_live(reg))
        {
            return Ok(Some(PreparedDecoration::Existing(id)));
        }
        reg.plot_children.remove(id);
    }
    let parent = if kind == PlotObjectKind::SuperTitle {
        figure_receiver
    } else {
        graphics_receiver::axes_graphics_receiver_in_registry(reg, figure, axes)?
    }
    .ok_or(FigureError::InvalidPlotObjectHandle)?;
    let id = NEXT_ALIAS
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |id| {
            (id < END_ALIAS).then_some(id + 1)
        })
        .map_err(|_| GraphicsReceiverIssueError)?;
    let receiver = issue_graphics_receiver(GraphicsReceiverKind::PlotChild { id })?;
    Ok(Some(PreparedDecoration::New {
        id,
        decoration: PlotDecoration {
            figure,
            axes,
            kind,
            parent,
        },
        receiver,
    }))
}

pub(super) fn retire_decoration(
    reg: &mut PlotRegistry,
    figure: FigureHandle,
    axes: usize,
    kind: PlotObjectKind,
) {
    if let Some(id) = reg
        .plot_children
        .decoration_id(&DecorationLocation { figure, axes, kind })
    {
        reg.plot_children.remove(id);
    }
}

pub(crate) fn live_decoration_receiver(value: f64) -> Option<GraphicsReceiverRef> {
    if !is_decoration_alias(value) || value.fract() != 0.0 {
        return None;
    }
    let reg = registry();
    let entry = reg.plot_children.entries.get(&(value as u64))?;
    let PlotChildHandleState::Decoration(decoration) = entry.state.as_ref() else {
        return None;
    };
    if !decoration.is_live(&reg) {
        return None;
    }
    entry.receiver.clone()
}

#[cfg(test)]
pub fn decode_plot_object_handle(
    value: f64,
) -> Result<(FigureHandle, usize, PlotObjectKind), FigureError> {
    if !is_decoration_alias(value) || value.fract() != 0.0 {
        return Err(FigureError::InvalidPlotObjectHandle);
    }
    let reg = registry();
    match reg.plot_children.get(&(value as u64)) {
        Some(PlotChildHandleState::Decoration(dec)) if dec.is_live(&reg) => {
            Ok((dec.figure, dec.axes, dec.kind))
        }
        _ => Err(FigureError::InvalidPlotObjectHandle),
    }
}
