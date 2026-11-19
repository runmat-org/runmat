//! Bounded grid layout for the retained app Figure. Geometry uses logical
//! pixels from the current container, with rows numbered from the top.

use super::app_control::MAX_APP_CONTROLS_PER_FIGURE;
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

    /// Whether this cell contributes an intrinsic width or height.
    pub fn measures(&self, cell: GridCell) -> bool {
        self.contains(cell)
            && (span_tracks(&self.rows, cell.row).contains(&GridTrack::Fit)
                || span_tracks(&self.columns, cell.column).contains(&GridTrack::Fit))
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
        mut measure: impl FnMut(&T, Option<f64>) -> Option<[f64; 2]>,
    ) -> Option<GridGeometry> {
        if !self.is_valid()
            || !width.is_finite()
            || !height.is_finite()
            || width < 0.0
            || height < 0.0
            || children
                .clone()
                .take(MAX_APP_CONTROLS_PER_FIGURE + 1)
                .count()
                > MAX_APP_CONTROLS_PER_FIGURE
            || !children.clone().all(|(cell, _)| self.contains(cell))
        {
            return None;
        }
        let [left, bottom, right, top] = self.padding;
        let mut fit = Vec::new();
        if self.columns.contains(&GridTrack::Fit) {
            for (cell, child) in children.clone() {
                if span_tracks(&self.columns, cell.column).contains(&GridTrack::Fit) {
                    let [natural_width, _] = measure(&child, None)?;
                    fit.push(FitNeed::new(cell.column, natural_width)?);
                }
            }
        }
        let columns = Axis::resolve(
            &self.columns,
            self.column_spacing,
            width - left - right,
            &mut fit,
        );
        fit.clear();
        if self.rows.contains(&GridTrack::Fit) {
            for (cell, child) in children {
                if span_tracks(&self.rows, cell.row).contains(&GridTrack::Fit) {
                    let (start, end) = columns.span(cell.column)?;
                    let [_, measured_height] = measure(&child, Some(end - start))?;
                    fit.push(FitNeed::new(cell.row, measured_height)?);
                }
            }
        }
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

impl GridCell {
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
        let mut content = [0.0_f64; MAX_GRID_TRACKS];
        // Give single-cell measurements priority. A spanning child contributes
        // only its remaining intrinsic need after fixed lengths, spacing and
        // existing intrinsic sizes; distribute that deficit among its fit
        // tracks. Weighted tracks share the remaining space afterwards.
        fit.sort_by_key(|need| need.span[1] - need.span[0]);
        for need in fit {
            let [first, last] = need.span.map(|index| usize::from(index - 1));
            let mut assigned = spacing * (last - first) as f64;
            let mut count = 0_u32;
            for index in first..=last {
                match tracks[index] {
                    GridTrack::Fit => {
                        count += 1;
                        assigned += content[index];
                    }
                    GridTrack::Fixed(length) => assigned += length,
                    GridTrack::Weighted(_) => {}
                }
            }
            if count > 0 && need.length > assigned {
                let extra = (need.length - assigned) / f64::from(count);
                for index in first..=last {
                    if tracks[index] == GridTrack::Fit {
                        content[index] += extra;
                    }
                }
            }
        }
        let (fixed, weights) =
            tracks
                .iter()
                .enumerate()
                .fold((0.0, 0.0), |(fixed, weights), (index, track)| match track {
                    GridTrack::Fit => (fixed + content[index], weights),
                    GridTrack::Fixed(length) => (fixed + length, weights),
                    GridTrack::Weighted(weight) => (fixed, weights + weight),
                });
        let flexible = (available - fixed - spacing * (tracks.len() - 1) as f64).max(0.0);
        let mut axis = Self {
            starts: [0.0; MAX_GRID_TRACKS],
            ends: [0.0; MAX_GRID_TRACKS],
            count: tracks.len(),
        };
        let mut at = 0.0;
        for (index, track) in tracks.iter().enumerate() {
            let length = match track {
                GridTrack::Fit => content[index],
                GridTrack::Fixed(length) => *length,
                GridTrack::Weighted(weight) => flexible * (*weight / weights),
            };
            axis.starts[index] = at;
            at += length;
            axis.ends[index] = at;
            at += spacing;
        }
        axis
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
