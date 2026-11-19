//! Bounded display projection for an app table. The runtime owns the data
//! and handle; this frame carries literal text for the renderer and replay.

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UiTablePresentation {
    id: u32,
    position: [f64; 4],
    total_rows: usize,
    total_columns: usize,
    columns: Vec<String>,
    rows: Vec<Vec<String>>,
}

impl UiTablePresentation {
    pub const MAX_COMPONENTS: usize = 4;
    pub const MAX_ROWS: usize = 16;
    pub const MAX_COLUMNS: usize = 8;
    pub const MAX_TEXT_BYTES: usize = 256;

    pub fn new(
        id: u32,
        position: [f64; 4],
        total_rows: usize,
        total_columns: usize,
        columns: Vec<String>,
        rows: Vec<Vec<String>>,
    ) -> Result<Self, &'static str> {
        let frame = Self {
            id,
            position,
            total_rows,
            total_columns,
            columns,
            rows,
        };
        if !frame.is_valid() {
            return Err("table projection exceeds its admitted geometry or text bounds");
        }
        Ok(frame)
    }

    pub(super) fn is_valid(&self) -> bool {
        self.position
            .iter()
            .all(|value| value.is_finite() && value.abs() <= 65_536.0)
            && self.position[2] > 0.0
            && self.position[3] > 0.0
            && self.columns.len() <= self.total_columns.min(Self::MAX_COLUMNS)
            && self.rows.len() <= self.total_rows.min(Self::MAX_ROWS)
            && self.rows.iter().all(|row| row.len() == self.columns.len())
            && self
                .columns
                .iter()
                .chain(self.rows.iter().flatten())
                .all(|text| text.len() <= Self::MAX_TEXT_BYTES)
    }

    pub fn id(&self) -> u32 {
        self.id
    }

    pub fn position(&self) -> [f64; 4] {
        self.position
    }

    pub fn total_rows(&self) -> usize {
        self.total_rows
    }

    pub fn total_columns(&self) -> usize {
        self.total_columns
    }

    pub fn columns(&self) -> &[String] {
        &self.columns
    }

    pub fn rows(&self) -> &[Vec<String>] {
        &self.rows
    }

    pub(super) fn retained_snapshot_bytes(&self) -> Option<usize> {
        use crate::plots::clone_budget::{add, vec};
        let mut total = vec::<String>(self.columns.capacity())?;
        add(&mut total, vec::<Vec<String>>(self.rows.capacity())?)?;
        for row in &self.rows {
            add(&mut total, vec::<String>(row.capacity())?)?;
        }
        for cell in self.columns.iter().chain(self.rows.iter().flatten()) {
            add(&mut total, cell.capacity())?;
        }
        Some(total)
    }
}
