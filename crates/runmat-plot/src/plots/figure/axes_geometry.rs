//! Prepared geometry carried by the exact plot elements in a Figure scene.

use super::{display_bounds_2d, AxesMetadata, AxisLimitMethod, BoundingBox, Figure, PlotElement};
use crate::core::plot_utils::{resolve_major_ticks, MajorTicks};
use crate::plots::surface::ScalarColorRange;
use std::{borrow::Cow, sync::Arc};

#[derive(Clone, Copy)]
pub enum AxisTickDimension {
    X,
    Y,
}

impl AxisTickDimension {
    fn index(self) -> usize {
        match self {
            Self::X => 0,
            Self::Y => 1,
        }
    }
}

/// Shared canonical numeric tick projection. Manual ticks already belong to
/// the scene, and do not depend on data bounds or label formats.
pub fn numeric_ticks_for_readback(
    explicit: Option<&[f64]>,
    bounds: Option<(f64, f64)>,
) -> Cow<'_, [f64]> {
    match explicit {
        Some(ticks) => Cow::Borrowed(ticks),
        None => Cow::Owned(automatic_numeric_ticks(bounds).as_slice().to_vec()),
    }
}

pub type AxisTickValues = Arc<[f64]>;

fn automatic_numeric_ticks(bounds: Option<(f64, f64)>) -> MajorTicks {
    let (lo, hi) = bounds.unwrap_or((-1.0, 1.0));
    resolve_major_ticks(lo, hi)
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct TickReadbackPolicy {
    limits: [Option<(f64, f64)>; 2],
    methods: [AxisLimitMethod; 2],
    log: [bool; 2],
    aspect: Option<[f64; 3]>,
}

impl TickReadbackPolicy {
    fn capture(meta: &AxesMetadata) -> Self {
        Self {
            limits: [meta.x_limits, meta.y_limits],
            methods: [meta.x_limit_method, meta.y_limit_method],
            log: [meta.x_log, meta.y_log],
            aspect: (meta.axis_equal || meta.data_aspect_ratio_mode == "manual")
                .then_some(meta.data_aspect_ratio),
        }
    }
}

#[derive(Debug, Clone)]
pub(super) struct PreparedAxesGeometry {
    summary: AxesGeometrySummary,
    tick_policy: TickReadbackPolicy,
    automatic_ticks: [MajorTicks; 2],
}

impl PreparedAxesGeometry {
    fn new(summary: AxesGeometrySummary, meta: &AxesMetadata) -> Self {
        let display = display_bounds_2d(summary.data_bounds, Some(meta));
        let x = display.map(|(lo, hi, _, _)| (lo, hi));
        let y = display.map(|(_, _, lo, hi)| (lo, hi));
        Self {
            summary,
            tick_policy: TickReadbackPolicy::capture(meta),
            automatic_ticks: [x, y].map(automatic_numeric_ticks),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct AxesGeometrySummary {
    pub data_bounds: BoundingBox,
    pub has_3d_content: bool,
    pub scalar_color_range: ScalarColorRange,
}

impl Figure {
    /// Read a complete, prepared geometry summary from this exact scene.
    ///
    /// Empty and single-element scenes can prove the result with bounded
    /// inspection. A multi-plot scene requires a prepared aggregate. This
    /// never fills renderer caches or accesses resident resources.
    pub fn committed_axes_geometry(&self, axes: usize) -> Option<AxesGeometrySummary> {
        // A live metadata slot is already in range for the bounds owner.
        if !self.axes_is_live(axes) {
            return None;
        }
        let bounds = match (self.plots.as_slice(), self.plot_axes_indices.as_slice()) {
            ([], []) => None,
            ([_], [owner]) if *owner != axes => None,
            ([plot], [_]) => host_extent(plot)?
                .map(|b| super::dual_y::side_extent(self.axes_metadata(axes), 0, b)),
            _ => {
                return self
                    .prepared_axes_geometry
                    .get(axes)?
                    .as_ref()
                    .map(|prepared| prepared.summary)
            }
        };
        Some(host_summary(super::dual_y::default_empty_side(
            self.axes_metadata(axes),
            bounds,
        )))
    }

    /// Return the prepared automatic result only when it was projected from
    /// the geometry and current policy carried by this exact Figure.
    pub fn committed_automatic_axis_ticks(
        &self,
        axes: usize,
        axis: AxisTickDimension,
    ) -> Option<&MajorTicks> {
        let meta = self.axes_metadata(axes)?;
        let prepared = self.prepared_axes_geometry.get(axes)?.as_ref()?;
        (prepared.tick_policy == TickReadbackPolicy::capture(meta))
            .then(|| &prepared.automatic_ticks[axis.index()])
    }

    /// A scalar policy edit can prepare the new output from already-proved
    /// geometry. The bounded result stays inline even for finite edits;
    /// no plot source, renderer buffer, or heap allocation is needed.
    pub(super) fn refresh_prepared_tick_readback(&mut self, axes: usize) {
        let Some(meta) = self.axes_metadata(axes) else {
            return;
        };
        let Some(prepared) = self
            .prepared_axes_geometry
            .get(axes)
            .and_then(Option::as_ref)
        else {
            return;
        };
        if prepared.tick_policy != TickReadbackPolicy::capture(meta) {
            let next = PreparedAxesGeometry::new(prepared.summary, meta);
            self.prepared_axes_geometry[axes] = Some(next);
        }
    }

    /// A content-only Figure clear keeps its live Axes. Reuse existing
    /// slots for their exact empty summaries without admitting new storage.
    pub(super) fn prepare_geometry_for_cleared_figure(&mut self) {
        for axes in 0..self.prepared_axes_geometry.len() {
            if self.prepared_axes_geometry[axes].is_some() {
                self.refresh_prepared_axes_geometry(axes);
            }
        }
    }

    /// Publish an aggregate from already-prepared line receipts before the
    /// owning scene commit. Callers select this only for an unbounded plot
    /// invocation. Failure to reserve the optional summary leaves it unknown.
    pub fn publish_prepared_axes_geometry(&mut self, axes: usize) {
        if !self.axes_is_live(axes) {
            return;
        }
        if axes >= self.prepared_axes_geometry.len() {
            let additional = axes + 1 - self.prepared_axes_geometry.len();
            if self.prepared_axes_geometry.try_reserve(additional).is_err() {
                return;
            }
            self.prepared_axes_geometry.resize(axes + 1, None);
        }
        self.refresh_prepared_axes_geometry(axes);
    }

    pub(super) fn invalidate_prepared_axes_geometry(&mut self, axes: usize) {
        if let Some(slot) = self.prepared_axes_geometry.get_mut(axes) {
            *slot = None;
        }
    }

    pub(super) fn refresh_prepared_axes_geometry(&mut self, axes: usize) {
        if axes < self.prepared_axes_geometry.len() {
            let summary = self.aggregate_host_geometry(axes);
            if let (Some(summary), Some(meta), Some(previous)) = (
                summary,
                self.axes_metadata(axes),
                self.prepared_axes_geometry[axes].as_ref(),
            ) {
                if summary.data_bounds.min == previous.summary.data_bounds.min
                    && summary.data_bounds.max == previous.summary.data_bounds.max
                    && previous.tick_policy == TickReadbackPolicy::capture(meta)
                {
                    return;
                }
            }
            let prepared = summary
                .zip(self.axes_metadata(axes))
                .map(|(summary, meta)| PreparedAxesGeometry::new(summary, meta));
            self.prepared_axes_geometry[axes] = prepared;
        }
    }

    fn aggregate_host_geometry(&self, axes: usize) -> Option<AxesGeometrySummary> {
        if self.plots.len() != self.plot_axes_indices.len() {
            return None;
        }
        let mut bounds: Option<BoundingBox> = None;
        for (index, (plot, &owner)) in self.plots.iter().zip(&self.plot_axes_indices).enumerate() {
            if owner != axes {
                continue;
            }
            if let Some(extent) = host_extent(plot)? {
                // The same scene order and first element as data_bounds_for_axes.
                let extent = super::dual_y::side_extent(self.axes_metadata(axes), index, extent);
                bounds = Some(bounds.map_or(extent, |prior| prior.union(&extent)));
            }
        }
        Some(host_summary(super::dual_y::default_empty_side(
            self.axes_metadata(axes),
            bounds,
        )))
    }
}

fn host_extent(plot: &PlotElement) -> Option<Option<BoundingBox>> {
    match plot {
        PlotElement::ReferenceLine(_) => Some(None),
        PlotElement::Line(line) if !line.visible => Some(None),
        PlotElement::Line(line) => line.prepared_host_bounds().map(Some),
        _ => None,
    }
}

fn host_summary(bounds: Option<BoundingBox>) -> AxesGeometrySummary {
    // These proven contributors have neither 3-D geometry nor a scalar
    // range governed by the Axes' CLim.
    AxesGeometrySummary {
        data_bounds: bounds.unwrap_or_default(),
        has_3d_content: false,
        scalar_color_range: ScalarColorRange::Empty,
    }
}
