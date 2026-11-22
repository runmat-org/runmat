//! Bounded grid layout for the retained app Figure. Geometry uses logical
//! pixels from the current container, with rows numbered from the top.

use super::app_control::MAX_APP_GRID_CHILDREN;
use serde::{Deserialize, Serialize};

pub const MAX_GRID_TRACKS: usize = 64;
const MAX_GRID_PIXELS: f64 = 65_536.0;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum GridTrack {
    Fit,
    Fixed(f64),
    Weighted(f64),
}

impl GridTrack {
    fn is_valid(self) -> bool {
        match self {
            Self::Fit => true,
            Self::Fixed(length) => pixels(length),
            Self::Weighted(weight) => weight > 0.0 && weight <= MAX_GRID_PIXELS,
        }
    }

    fn weight(self) -> f64 {
        match self {
            Self::Weighted(weight) => weight,
            Self::Fit | Self::Fixed(_) => 0.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GridSpec {
    pub rows: Vec<GridTrack>,
    pub columns: Vec<GridTrack>,
    pub row_spacing: f64,
    pub column_spacing: f64,
    pub padding: [f64; 4],
}

impl Default for GridSpec {
    fn default() -> Self {
        Self {
            rows: vec![GridTrack::Weighted(1.0); 2],
            columns: vec![GridTrack::Weighted(1.0); 2],
            row_spacing: 10.0,
            column_spacing: 10.0,
            padding: [10.0; 4],
        }
    }
}

impl GridSpec {
    pub fn is_valid(&self) -> bool {
        [&self.rows, &self.columns].into_iter().all(|axis| {
            !axis.is_empty()
                && axis.len() <= MAX_GRID_TRACKS
                && axis.iter().copied().all(GridTrack::is_valid)
        }) && self.padding.into_iter().all(pixels)
            && pixels(self.row_spacing)
            && pixels(self.column_spacing)
    }

    pub fn retained_bytes(&self) -> Option<usize> {
        self.rows
            .capacity()
            .checked_add(self.columns.capacity())?
            .checked_mul(std::mem::size_of::<GridTrack>())
    }

    pub fn contains(&self, cell: GridCell) -> bool {
        cell.is_valid()
            && usize::from(cell.row[1]) <= self.rows.len()
            && usize::from(cell.column[1]) <= self.columns.len()
    }

    /// Choose a free cell in row-major order, accounting for existing spans.
    /// A full grid grows by one row without moving already placed children.
    pub fn auto_place(&mut self, cells: impl Iterator<Item = GridCell>) -> Option<GridCell> {
        if !self.is_valid() {
            return None;
        }
        let mut taken = [0_u64; MAX_GRID_TRACKS];
        for cell in cells {
            if !self.contains(cell) {
                return None;
            }
            for row in cell.row[0]..=cell.row[1] {
                for column in cell.column[0]..=cell.column[1] {
                    taken[usize::from(row - 1)] |= 1_u64 << (column - 1);
                }
            }
        }
        for (row, &mask) in taken[..self.rows.len()].iter().enumerate() {
            if let Some(column) =
                (0..self.columns.len()).find(|column| mask & (1_u64 << *column) == 0)
            {
                return Some(GridCell::single(row + 1, column + 1));
            }
        }
        if self.rows.len() == MAX_GRID_TRACKS {
            return None;
        }
        self.rows.push(GridTrack::Weighted(1.0));
        Some(GridCell::single(self.rows.len(), 1))
    }

    /// Resolve columns from natural content widths, then rows from content at
    /// that allocation. The paint owner supplies its actual glyph/layout
    /// metrics; the model never guesses from characters or a font size.
    pub fn resolve<T>(
        &self,
        width: f64,
        height: f64,
        children: impl Iterator<Item = (GridCell, T)> + Clone,
        mut measure: impl FnMut(&T, GridMeasure) -> Option<f64>,
    ) -> Option<GridGeometry> {
        if !self.is_valid()
            || !width.is_finite()
            || !height.is_finite()
            || width < 0.0
            || height < 0.0
            || !self.valid_children(children.clone())
        {
            return None;
        }
        let [left, bottom, _, top] = self.padding;
        let columns = self.columns_at_width(width, children.clone(), &mut measure)?;
        let mut fit = requirements(&self.rows, children, Some(&columns), false, &mut measure)?;
        Some(GridGeometry {
            rows: Axis::resolve(
                &self.rows,
                self.row_spacing,
                height - top - bottom,
                &mut fit,
            ),
            columns,
            left,
            top: height - top,
        })
    }

    /// Minimum natural width for an embedded grid. Fixed tracks stay fixed.
    /// Variable tracks need enough total space for their weighted shares to
    /// meet the demands of the spanning children.
    pub fn preferred_width<T>(
        &self,
        children: impl Iterator<Item = (GridCell, T)> + Clone,
        mut measure: impl FnMut(&T, GridMeasure) -> Option<f64>,
    ) -> Option<f64> {
        if !self.is_valid() || !self.valid_children(children.clone()) {
            return None;
        }
        let mut needs = requirements(&self.columns, children, None, true, &mut measure)?;
        let extent = Axis::preferred_extent(&self.columns, self.column_spacing, &mut needs)?;
        finite_extent(extent + self.padding[0] + self.padding[2])
    }

    /// Minimum natural height at the width actually allocated by the parent.
    /// Wrapped descendants receive the column widths this same solver paints.
    pub fn preferred_height<T>(
        &self,
        width: f64,
        children: impl Iterator<Item = (GridCell, T)> + Clone,
        mut measure: impl FnMut(&T, GridMeasure) -> Option<f64>,
    ) -> Option<f64> {
        if !self.is_valid()
            || !width.is_finite()
            || width < 0.0
            || !self.valid_children(children.clone())
        {
            return None;
        }
        let columns = self.columns_at_width(width, children.clone(), &mut measure)?;
        let mut needs = requirements(&self.rows, children, Some(&columns), true, &mut measure)?;
        let extent = Axis::preferred_extent(&self.rows, self.row_spacing, &mut needs)?;
        finite_extent(extent + self.padding[1] + self.padding[3])
    }

    fn valid_children<T>(&self, children: impl Iterator<Item = (GridCell, T)>) -> bool {
        let mut count = 0;
        for (cell, _) in children {
            count += 1;
            if count > MAX_APP_GRID_CHILDREN || !self.contains(cell) {
                return false;
            }
        }
        true
    }

    fn columns_at_width<T>(
        &self,
        width: f64,
        children: impl Iterator<Item = (GridCell, T)>,
        measure: &mut impl FnMut(&T, GridMeasure) -> Option<f64>,
    ) -> Option<Axis> {
        let mut needs = requirements(&self.columns, children, None, false, measure)?;
        Some(Axis::resolve(
            &self.columns,
            self.column_spacing,
            width - self.padding[0] - self.padding[2],
            &mut needs,
        ))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GridMeasure {
    NaturalWidth,
    HeightAtWidth(f64),
}

fn requirements<T>(
    tracks: &[GridTrack],
    children: impl Iterator<Item = (GridCell, T)>,
    columns: Option<&Axis>,
    include_weighted: bool,
    measure: &mut impl FnMut(&T, GridMeasure) -> Option<f64>,
) -> Option<Vec<FitNeed>> {
    let mut needs = Vec::new();
    let uses_measurement = |track| match track {
        GridTrack::Fit => true,
        GridTrack::Weighted(_) => include_weighted,
        GridTrack::Fixed(_) => false,
    };
    if tracks.iter().copied().any(uses_measurement) {
        for (cell, child) in children {
            let span = if columns.is_some() {
                cell.row
            } else {
                cell.column
            };
            if span_tracks(tracks, span)
                .iter()
                .copied()
                .any(uses_measurement)
            {
                let query = match columns {
                    Some(columns) => {
                        let (start, end) = columns.span(cell.column)?;
                        GridMeasure::HeightAtWidth(end - start)
                    }
                    None => GridMeasure::NaturalWidth,
                };
                needs.push(FitNeed::new(span, measure(&child, query)?)?);
            }
        }
    }
    Some(needs)
}

fn finite_extent(length: f64) -> Option<f64> {
    (length.is_finite() && length >= 0.0).then_some(length)
}

fn span_tracks(tracks: &[GridTrack], [first, last]: [u8; 2]) -> &[GridTrack] {
    &tracks[usize::from(first - 1)..usize::from(last)]
}

struct FitNeed {
    span: [u8; 2],
    length: f64,
}

impl FitNeed {
    fn new(span: [u8; 2], length: f64) -> Option<Self> {
        (length.is_finite() && length >= 0.0).then_some(Self { span, length })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GridCell {
    /// One-based inclusive row and column spans.
    pub row: [u8; 2],
    pub column: [u8; 2],
}

/// A real Figure child and its retained layout refer to these same tracks.
/// The numeric slot identifies the grid within the presented scene only.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AppGridPlacement {
    pub parent_slot: u32,
    pub cell: GridCell,
}

impl GridCell {
    pub fn intersects(self, other: Self) -> bool {
        self.row[0] <= other.row[1]
            && other.row[0] <= self.row[1]
            && self.column[0] <= other.column[1]
            && other.column[0] <= self.column[1]
    }

    fn single(row: usize, column: usize) -> Self {
        Self {
            row: [row as u8; 2],
            column: [column as u8; 2],
        }
    }

    pub fn is_valid(self) -> bool {
        [self.row, self.column].into_iter().all(|[first, last]| {
            first != 0 && first <= last && usize::from(last) <= MAX_GRID_TRACKS
        })
    }
}

pub struct GridGeometry {
    rows: Axis,
    columns: Axis,
    left: f64,
    top: f64,
}

impl GridGeometry {
    /// Convert a cell span into lower-left geometry within this container.
    pub fn rect(&self, cell: GridCell) -> Option<[f64; 4]> {
        if !cell.is_valid() {
            return None;
        }
        let (y_start, y_end) = self.rows.span(cell.row)?;
        let (x_start, x_end) = self.columns.span(cell.column)?;
        Some([
            self.left + x_start,
            self.top - y_end,
            x_end - x_start,
            y_end - y_start,
        ])
    }
}

struct Axis {
    starts: [f64; MAX_GRID_TRACKS],
    ends: [f64; MAX_GRID_TRACKS],
    count: usize,
}

impl Axis {
    fn resolve(tracks: &[GridTrack], spacing: f64, available: f64, fit: &mut [FitNeed]) -> Self {
        let lengths = Self::intrinsic_lengths(tracks, spacing, fit);
        let fixed: f64 = lengths[..tracks.len()].iter().sum();
        let weights: f64 = tracks.iter().map(|track| track.weight()).sum();
        let flexible = (available - fixed - spacing * (tracks.len() - 1) as f64).max(0.0);
        let mut axis = Self {
            starts: [0.0; MAX_GRID_TRACKS],
            ends: [0.0; MAX_GRID_TRACKS],
            count: tracks.len(),
        };
        let mut at = 0.0;
        for (index, track) in tracks.iter().enumerate() {
            let length = match track {
                GridTrack::Fit | GridTrack::Fixed(_) => lengths[index],
                GridTrack::Weighted(weight) => flexible * (*weight / weights),
            };
            axis.starts[index] = at;
            at += length;
            axis.ends[index] = at;
            at += spacing;
        }
        axis
    }

    fn preferred_extent(tracks: &[GridTrack], spacing: f64, needs: &mut [FitNeed]) -> Option<f64> {
        let lengths = Self::intrinsic_lengths(tracks, spacing, needs);
        let weights: f64 = tracks.iter().map(|track| track.weight()).sum();
        let fixed: f64 = lengths[..tracks.len()].iter().sum();
        let mut flexible = 0.0_f64;
        for need in needs {
            let [first, last] = need.span.map(|index| usize::from(index - 1));
            let share: f64 = tracks[first..=last]
                .iter()
                .map(|track| track.weight())
                .sum();
            if share > 0.0 {
                let spent =
                    lengths[first..=last].iter().sum::<f64>() + spacing * (last - first) as f64;
                let missing = (need.length - spent).max(0.0);
                if missing > 0.0 {
                    // All flexible tracks use the same budget. The largest
                    // required budget satisfies each span's weighted share.
                    flexible = flexible.max(finite_extent(missing / (share / weights))?);
                }
            }
        }
        finite_extent(fixed + flexible + spacing * (tracks.len() - 1) as f64)
    }

    fn intrinsic_lengths(
        tracks: &[GridTrack],
        spacing: f64,
        fit: &mut [FitNeed],
    ) -> [f64; MAX_GRID_TRACKS] {
        let mut lengths = [0.0_f64; MAX_GRID_TRACKS];
        for (index, track) in tracks.iter().enumerate() {
            if let GridTrack::Fixed(length) = track {
                lengths[index] = *length;
            }
        }
        // Give single-cell measurements priority. A spanning child contributes
        // only its remaining intrinsic need after fixed lengths, spacing and
        // existing intrinsic sizes; distribute that deficit among its fit
        // tracks. Weighted tracks share the remaining space afterwards.
        // Order equal-length spans by track, not the children's paint order.
        // For identical spans the largest demand covers all smaller ones.
        let span_order = |need: &FitNeed| (need.span[1] - need.span[0], need.span[0]);
        fit.sort_unstable_by(|left, right| {
            span_order(left)
                .cmp(&span_order(right))
                .then_with(|| right.length.total_cmp(&left.length))
        });
        for need in fit {
            let [first, last] = need.span.map(|index| usize::from(index - 1));
            let assigned =
                lengths[first..=last].iter().sum::<f64>() + spacing * (last - first) as f64;
            let count = tracks[first..=last]
                .iter()
                .filter(|track| **track == GridTrack::Fit)
                .count();
            if count > 0 && need.length > assigned {
                let extra = (need.length - assigned) / count as f64;
                for index in first..=last {
                    if tracks[index] == GridTrack::Fit {
                        lengths[index] += extra;
                    }
                }
            }
        }
        lengths
    }

    fn span(&self, [first, last]: [u8; 2]) -> Option<(f64, f64)> {
        (usize::from(last) <= self.count).then(|| {
            (
                self.starts[usize::from(first - 1)],
                self.ends[usize::from(last - 1)],
            )
        })
    }
}

fn pixels(value: f64) -> bool {
    (0.0..=MAX_GRID_PIXELS).contains(&value)
}
