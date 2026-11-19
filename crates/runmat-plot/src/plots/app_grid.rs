//! Bounded grid layout for the retained app Figure. Geometry uses logical
//! pixels from the current container, with rows numbered from the top.

use serde::{Deserialize, Serialize};

pub const MAX_GRID_TRACKS: usize = 64;
const MAX_GRID_PIXELS: f64 = 65_536.0;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum GridTrack {
    Fixed(f64),
    Weighted(f64),
}

impl GridTrack {
    fn is_valid(self) -> bool {
        match self {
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

    pub fn resolve(&self, width: f64, height: f64) -> Option<GridGeometry> {
        if !self.is_valid()
            || !width.is_finite()
            || !height.is_finite()
            || width < 0.0
            || height < 0.0
        {
            return None;
        }
        let [left, bottom, right, top] = self.padding;
        Some(GridGeometry {
            rows: Axis::resolve(&self.rows, self.row_spacing, height - top - bottom),
            columns: Axis::resolve(&self.columns, self.column_spacing, width - left - right),
            left,
            top: height - top,
        })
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
    fn resolve(tracks: &[GridTrack], spacing: f64, available: f64) -> Self {
        let (fixed, weights) =
            tracks
                .iter()
                .fold((0.0, 0.0), |(fixed, weights), track| match track {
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
