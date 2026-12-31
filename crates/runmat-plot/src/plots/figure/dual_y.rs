//! A dual-y axes retains one identity. Only renderer-owned scene copies
//! acquire an overlay, so a line on either side keeps the same parent.
use super::*;
use serde::{Deserialize, Serialize};
use std::mem::swap;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AlternateYAxis {
    // Dense scene indices, sorted. They follow the same compaction map as
    // explicit legend entries and live runtime graphics receivers.
    pub(super) right_plots: Vec<usize>,
    direction: YDirection,
    log: bool,
    limits: Option<(f64, f64)>,
    limit_method: AxisLimitMethod,
    color: Option<[f32; 3]>,
    hidden: bool,
    label: Option<String>,
    #[serde(with = "label_style")]
    label_style: TextStyle,
    #[serde(with = "ticks")]
    ticks: Option<AxisTickValues>,
    #[serde(with = "labels")]
    tick_labels: Option<AxisTickLabels>,
    tick_format: Option<String>,
    rotation: Option<f64>,
}

mod label_style {
    use super::*;
    use crate::event::SerializedTextStyle;
    pub(super) fn serialize<S: serde::Serializer>(
        style: &TextStyle,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        SerializedTextStyle::from(style.clone()).serialize(serializer)
    }
    pub(super) fn deserialize<'de, D: serde::Deserializer<'de>>(
        d: D,
    ) -> Result<TextStyle, D::Error> {
        SerializedTextStyle::deserialize(d).map(Into::into)
    }
}

mod ticks {
    use super::*;
    pub(super) fn serialize<S: serde::Serializer>(
        value: &Option<AxisTickValues>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        value.as_deref().serialize(serializer)
    }
    pub(super) fn deserialize<'de, D: serde::Deserializer<'de>>(
        d: D,
    ) -> Result<Option<AxisTickValues>, D::Error> {
        Ok(Option::<Vec<f64>>::deserialize(d)?.map(Into::into))
    }
}

mod labels {
    use super::*;
    pub(super) fn serialize<S: serde::Serializer>(
        value: &Option<AxisTickLabels>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        value.as_deref().serialize(serializer)
    }
    pub(super) fn deserialize<'de, D: serde::Deserializer<'de>>(
        d: D,
    ) -> Result<Option<AxisTickLabels>, D::Error> {
        Ok(Option::<Vec<String>>::deserialize(d)?.map(Into::into))
    }
}

impl AlternateYAxis {
    pub(super) fn retained_bytes(&self) -> Option<usize> {
        use crate::plots::clone_budget::{add, arc_slice, vec};
        let mut n = std::mem::size_of::<Self>();
        add(&mut n, vec::<usize>(self.right_plots.capacity())?)?;
        add(&mut n, self.label_style.retained_snapshot_bytes()?)?;
        for s in [self.label.as_ref(), self.tick_format.as_ref()]
            .into_iter()
            .flatten()
        {
            add(&mut n, s.capacity())?;
        }
        if let Some(ticks) = &self.ticks {
            add(&mut n, arc_slice::<f64>(ticks.len())?)?;
        }
        if let Some(labels) = &self.tick_labels {
            add(&mut n, labels.retained_bytes()?)?;
        }
        Some(n)
    }

    fn exchange(&mut self, axes: &mut AxesMetadata) {
        swap(&mut axes.y_direction, &mut self.direction);
        swap(&mut axes.y_log, &mut self.log);
        swap(&mut axes.y_limits, &mut self.limits);
        swap(&mut axes.y_limit_method, &mut self.limit_method);
        swap(&mut axes.ruler.y_color, &mut self.color);
        swap(&mut axes.ruler.hide_y_ruler, &mut self.hidden);
        swap(&mut axes.y_label, &mut self.label);
        swap(&mut axes.y_label_style, &mut self.label_style);
        swap(&mut axes.y_ticks, &mut self.ticks);
        swap(&mut axes.y_tick_labels, &mut self.tick_labels);
        swap(&mut axes.y_tick_format, &mut self.tick_format);
        swap(&mut axes.y_tick_label_rotation, &mut self.rotation);
    }

    pub(super) fn remap(&mut self, map: impl Fn(usize) -> Option<usize>) {
        self.right_plots.retain_mut(|i| {
            if let Some(next) = map(*i) {
                *i = next;
                true
            } else {
                false
            }
        });
    }
}

impl AxesMetadata {
    pub fn dual_y_right(&self) -> Option<bool> {
        self.alternate_y
            .as_ref()
            .map(|_| self.y_axis_location == "right")
    }
    pub fn plot_on_active_side(&self, index: usize) -> bool {
        self.alternate_y.as_ref().is_none_or(|other| {
            other.right_plots.binary_search(&index).is_ok() == (self.y_axis_location == "right")
        })
    }
    pub(super) fn assign_side(&mut self, index: usize) {
        if let Some(other) = &mut self.alternate_y {
            if self.y_axis_location == "right" {
                if let Err(slot) = other.right_plots.binary_search(&index) {
                    other.right_plots.insert(slot, index);
                }
            }
        }
    }
}

impl Figure {
    pub(crate) fn restore_alternate_y(
        &mut self,
        index: usize,
        side: Box<AlternateYAxis>,
    ) -> Result<(), String> {
        let Some(meta) = self.axes_metadata.get_mut(index) else {
            return Err("unknown dual-y axes".into());
        };
        if meta.retired
            || meta.axes_kind != AxesKind::Cartesian
            || meta.overlay_parent.is_some()
            || !matches!(meta.y_axis_location.as_str(), "left" | "right")
            || side.right_plots.windows(2).any(|pair| pair[0] >= pair[1])
            || side
                .right_plots
                .iter()
                .any(|&plot| self.plot_axes_indices.get(plot) != Some(&index))
        {
            return Err("invalid dual-y axes membership".into());
        }
        meta.alternate_y = Some(side);
        self.refresh_prepared_axes_geometry(index);
        Ok(())
    }
    pub fn select_y_side(&mut self, index: usize, right: bool) -> bool {
        if self
            .axes_metadata
            .iter()
            .any(|meta| !meta.retired && meta.overlay_parent == Some(index))
        {
            return false;
        }
        let Some(meta) = self.axes_metadata.get_mut(index) else {
            return false;
        };
        if meta.retired || meta.axes_kind != AxesKind::Cartesian || meta.overlay_parent.is_some() {
            return false;
        }
        let was_right = meta.dual_y_right().unwrap_or(false);
        let mut other = meta.alternate_y.take().unwrap_or_default();
        if was_right != right {
            other.exchange(meta);
        }
        meta.y_axis_location = if right { "right" } else { "left" }.into();
        meta.alternate_y = Some(other);
        self.refresh_prepared_axes_geometry(index);
        if index == self.active_axes_index {
            self.sync_legacy_fields_from_active_axes();
        }
        self.dirty = true;
        true
    }

    /// Both renderer paths use the same x interval. Resolve it before
    /// moving series so automatic bounds see the union of both sides.
    pub(crate) fn project_y_overlays(&mut self) {
        for index in 0..self.axes_metadata.len() {
            if self.axes_metadata[index].alternate_y.is_none() {
                continue;
            }
            let bounds = self.data_bounds_for_axes(index);
            let meta = &mut self.axes_metadata[index];
            let Some(mut other) = meta.alternate_y.take() else {
                continue;
            };
            if meta.retired {
                continue;
            }
            if meta.y_axis_location == "right" {
                other.exchange(meta);
            }
            meta.y_axis_location = "left".into();
            if meta.x_limits.is_none() && bounds.min.x.is_finite() && bounds.max.x.is_finite() {
                meta.x_limits = Some(resolve_axis_bounds(
                    bounds.min.x.into(),
                    bounds.max.x.into(),
                    None,
                    meta.x_limit_method,
                ));
            }
            let overlay = self.ensure_overlay_axes(index);
            let meta = &mut self.axes_metadata[overlay];
            other.exchange(meta);
            meta.ruler.hide_x_ruler = true;
            meta.title = None;
            meta.subtitle = None;
            meta.x_label = None;
            meta.world_text_annotations.clear();
            meta.colorbar_enabled = false;
            for &i in &other.right_plots {
                if let Some(owner) = self.plot_axes_indices.get_mut(i) {
                    if *owner == index {
                        *owner = overlay;
                    }
                }
            }
            self.invalidate_prepared_axes_geometry(index);
            self.invalidate_prepared_axes_geometry(overlay);
        }
    }
}

// An inactive trace still contributes to automatic x limits. Empty sides
// have an independent default vertical interval, even with a populated peer.
pub(super) fn side_extent(
    meta: Option<&AxesMetadata>,
    index: usize,
    mut extent: BoundingBox,
) -> BoundingBox {
    if meta.is_some_and(|m| !m.plot_on_active_side(index)) {
        extent.min.y = f32::INFINITY;
        extent.max.y = f32::NEG_INFINITY;
    }
    extent
}

pub(super) fn default_empty_side(
    meta: Option<&AxesMetadata>,
    bounds: Option<BoundingBox>,
) -> Option<BoundingBox> {
    let mut b = bounds?;
    if meta.is_some_and(|m| m.alternate_y.is_some()) && b.min.y > b.max.y {
        b.min.y = 0.;
        b.max.y = 1.;
    }
    Some(b)
}
