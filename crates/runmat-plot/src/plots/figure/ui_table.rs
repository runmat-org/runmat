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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    styles: Vec<UiTableStyleLayer>,
}

/// A zero-based selector within the admitted preview. The renderer still
/// clips to the component rectangle. Selectors carry no object authority.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum UiTableStyleTarget {
    Table,
    Row { row: usize },
    Column { column: usize },
    Cell { row: usize, column: usize },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum UiTableTextAlignment {
    Left,
    Center,
    Right,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum UiTableFontWeight {
    Normal,
    Bold,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum UiTableFontAngle {
    Normal,
    Italic,
}

/// Fields implemented by the shared renderer. Missing fields leave the
/// current cell style unchanged.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UiTableCellStyle {
    pub background: Option<[f64; 3]>,
    pub foreground: Option<[f64; 3]>,
    pub alignment: Option<UiTableTextAlignment>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub font_weight: Option<UiTableFontWeight>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub font_angle: Option<UiTableFontAngle>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UiTableStyleLayer {
    pub target: UiTableStyleTarget,
    pub style: UiTableCellStyle,
}

impl UiTablePresentation {
    pub const MAX_COMPONENTS: usize = 4;
    pub const MAX_ROWS: usize = 16;
    pub const MAX_COLUMNS: usize = 8;
    pub const MAX_TEXT_BYTES: usize = 256;
    pub const MAX_STYLE_LAYERS: usize = 32;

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
            styles: Vec::new(),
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
            && self.styles_valid(&self.styles)
    }

    fn styles_valid(&self, styles: &[UiTableStyleLayer]) -> bool {
        styles.len() <= Self::MAX_STYLE_LAYERS
            && styles.iter().all(|layer| {
                let visible = match layer.target {
                    UiTableStyleTarget::Table => !self.rows.is_empty() && !self.columns.is_empty(),
                    UiTableStyleTarget::Row { row } => {
                        row < self.rows.len() && !self.columns.is_empty()
                    }
                    UiTableStyleTarget::Column { column } => {
                        column < self.columns.len() && !self.rows.is_empty()
                    }
                    UiTableStyleTarget::Cell { row, column } => {
                        row < self.rows.len() && column < self.columns.len()
                    }
                };
                visible
                    && [layer.style.background, layer.style.foreground]
                        .iter()
                        .flatten()
                        .flatten()
                        .all(|component| (0.0..=1.0).contains(component))
            })
    }

    /// Replace the complete admitted paint list. Validate every target and
    /// value before changing the retained scene.
    pub(super) fn replace_styles(
        &mut self,
        styles: Vec<UiTableStyleLayer>,
    ) -> Result<(), &'static str> {
        if !self.styles_valid(&styles) {
            return Err("table style target or value is outside the admitted preview");
        }
        self.styles = styles;
        Ok(())
    }

    pub fn cell_style(&self, row: usize, column: usize) -> UiTableCellStyle {
        let mut result = UiTableCellStyle::default();
        for layer in &self.styles {
            let selected = match layer.target {
                UiTableStyleTarget::Table => true,
                UiTableStyleTarget::Row { row: target } => row == target,
                UiTableStyleTarget::Column { column: target } => column == target,
                UiTableStyleTarget::Cell {
                    row: target_row,
                    column: target_column,
                } => row == target_row && column == target_column,
            };
            if selected {
                result.background = layer.style.background.or(result.background);
                result.foreground = layer.style.foreground.or(result.foreground);
                result.alignment = layer.style.alignment.or(result.alignment);
                result.font_weight = layer.style.font_weight.or(result.font_weight);
                result.font_angle = layer.style.font_angle.or(result.font_angle);
            }
        }
        result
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

    pub(crate) fn has_font_weight(&self) -> bool {
        self.styles
            .iter()
            .any(|layer| layer.style.font_weight.is_some())
    }

    pub(crate) fn has_font_angle(&self) -> bool {
        self.styles
            .iter()
            .any(|layer| layer.style.font_angle.is_some())
    }

    pub(super) fn retained_snapshot_bytes(&self) -> Option<usize> {
        use crate::plots::clone_budget::{add, vec};
        let mut total = vec::<String>(self.columns.capacity())?;
        add(
            &mut total,
            vec::<UiTableStyleLayer>(self.styles.capacity())?,
        )?;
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
