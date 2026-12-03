//! Bounded display projection for an app table. The runtime owns the data
//! and handle; this frame carries literal text for the renderer and replay.

use super::UiTableRasterIcon;
pub use crate::plots::app_grid::AppGridPlacement as UiTableGridPlacement;
use serde::{Deserialize, Deserializer, Serialize};
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UiTablePresentation {
    id: u32,
    position: [f64; 4],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    grid_placement: Option<UiTableGridPlacement>,
    total_rows: usize,
    total_columns: usize,
    columns: Vec<String>,
    rows: Vec<Vec<String>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    text_tails: Vec<UiTableTextTail>,
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "bounded_table_styles"
    )]
    styles: Vec<UiTableStyleLayer>,
}

pub(crate) fn bounded_table_presentations<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<UiTablePresentation>, D::Error> {
    super::ui_table_raster::bounded_sequence::<_, _, { UiTablePresentation::MAX_COMPONENTS }>(
        deserializer,
    )
}

fn bounded_table_styles<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<UiTableStyleLayer>, D::Error> {
    super::ui_table_raster::bounded_sequence::<_, _, { UiTablePresentation::MAX_STYLE_LAYERS }>(
        deserializer,
    )
}

/// Two bounded windows of an oversized literal, or the complete small cell.
/// The logical Data value itself remains with the runtime.
pub struct UiTablePreviewText {
    head: String,
    tail: Option<String>,
}

impl UiTablePreviewText {
    pub fn from_literal(text: &str) -> Self {
        Self::from_windows(text, text, text.len() > UiTablePresentation::MAX_TEXT_BYTES)
    }

    pub fn from_utf16(
        units: &[runmat_value::Utf16CodeUnit],
    ) -> Result<Self, std::char::DecodeUtf16Error> {
        const EDGE: usize = UiTablePresentation::MAX_TEXT_BYTES + 1;
        let mut head = String::new();
        let mut overflowed = false;
        for scalar in char::decode_utf16(units.iter().map(|unit| unit.raw())) {
            let scalar = scalar?;
            if head.len() + scalar.len_utf8() >= EDGE {
                overflowed = true;
                break;
            }
            head.push(scalar);
        }
        if !overflowed {
            return Ok(Self { head, tail: None });
        }
        // Include one adjacent unit when the suffix window would bisect a
        // surrogate pair. Undisplayed malformed units do not prevent the
        // original prefix from being painted.
        let start = units.len().saturating_sub(EDGE);
        let start = if start > 0
            && (0xd800..=0xdbff).contains(&units[start - 1].raw())
            && (0xdc00..=0xdfff).contains(&units[start].raw())
        {
            start - 1
        } else {
            start
        };
        let tail = char::decode_utf16(units[start..].iter().map(|unit| unit.raw()))
            .map(|scalar| scalar.unwrap_or(char::REPLACEMENT_CHARACTER))
            .collect::<String>();
        Ok(Self::from_windows(&head, &tail, true))
    }

    fn from_windows(head: &str, tail: &str, overflowed: bool) -> Self {
        let cap = UiTablePresentation::MAX_TEXT_BYTES;
        let mut end = head.len().min(cap);
        while !head.is_char_boundary(end) {
            end -= 1;
        }
        let tail = overflowed.then(|| {
            let mut start = tail.len().saturating_sub(cap);
            while !tail.is_char_boundary(start) {
                start += 1;
            }
            tail[start..].to_owned()
        });
        Self {
            head: head[..end].to_owned(),
            tail,
        }
    }
}

impl From<String> for UiTablePreviewText {
    fn from(text: String) -> Self {
        if text.len() <= UiTablePresentation::MAX_TEXT_BYTES {
            Self {
                head: text,
                tail: None,
            }
        } else {
            Self::from_literal(&text)
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct UiTableTextTail {
    row: usize,
    column: usize,
    text: String,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum UiTableHorizontalClipping {
    Left,
    Right,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum UiTableIcon {
    Question,
    Info,
    Success,
    Warning,
    Error,
    /// Explicitly remove an earlier layer's icon.
    #[serde(rename = "none")]
    Hidden,
    /// Prepared pixels only. The scene cannot resolve paths or fetch images.
    Raster(Arc<UiTableRasterIcon>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum UiTableIconAlignment {
    Left,
    Right,
    Center,
    LeftMargin,
    RightMargin,
}

/// Fields implemented by the shared renderer. Missing fields leave the
/// current cell style unchanged.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UiTableCellStyle {
    pub background: Option<[f64; 3]>,
    pub foreground: Option<[f64; 3]>,
    pub alignment: Option<UiTableTextAlignment>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub font_weight: Option<UiTableFontWeight>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub font_angle: Option<UiTableFontAngle>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub horizontal_clipping: Option<UiTableHorizontalClipping>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub font_name: Option<Arc<str>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub icon: Option<UiTableIcon>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub icon_alignment: Option<UiTableIconAlignment>,
    /// The Style `Interpreter` ('none' is an explicit override of a lower
    /// layer's markup). Cells lay out tex, latex and html text with the
    /// shared markup layout that `uilabel` uses.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interpreter: Option<crate::plots::text_markup::TextInterpreter>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UiTableStyleLayer {
    pub target: UiTableStyleTarget,
    pub style: UiTableCellStyle,
}

impl UiTablePresentation {
    pub const MAX_COMPONENTS: usize = 4;
    /// Rows a table in a 'fit' grid row measures to.
    pub const MAX_ROWS: usize = 16;
    /// Rows painted at once when the table is taller than `MAX_ROWS` rows;
    /// the table scrolls through the carried rows.
    pub const MAX_PAINTED_ROWS: usize = 96;
    /// Data rows carried by the presentation. The retained scene budget still
    /// bounds the bytes; this bounds the row count.
    pub const MAX_DATA_ROWS: usize = 4096;
    pub const MAX_COLUMNS: usize = 8;
    pub const MAX_TEXT_BYTES: usize = 256;
    pub const MAX_FONT_NAME_BYTES: usize = 1024;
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
            grid_placement: None,
            total_rows,
            total_columns,
            columns,
            rows,
            text_tails: Vec::new(),
            styles: Vec::new(),
        };
        if !frame.is_valid() {
            return Err("table projection exceeds its admitted geometry or text bounds");
        }
        Ok(frame)
    }

    pub fn from_cell_previews(
        id: u32,
        position: [f64; 4],
        total_rows: usize,
        total_columns: usize,
        columns: Vec<String>,
        previews: Vec<Vec<UiTablePreviewText>>,
    ) -> Result<Self, &'static str> {
        if previews.len() > total_rows.min(Self::MAX_DATA_ROWS)
            || columns.len() > total_columns.min(Self::MAX_COLUMNS)
            || previews.iter().any(|row| row.len() != columns.len())
        {
            return Err("table projection exceeds its admitted geometry or text bounds");
        }
        let mut tails = Vec::new();
        let rows = previews
            .into_iter()
            .enumerate()
            .map(|(row, values)| {
                values
                    .into_iter()
                    .enumerate()
                    .map(|(column, value)| {
                        if let Some(text) = value.tail {
                            tails.push(UiTableTextTail { row, column, text });
                        }
                        value.head
                    })
                    .collect()
            })
            .collect();
        let mut frame = Self::new(id, position, total_rows, total_columns, columns, rows)?;
        frame.text_tails = tails;
        Ok(frame)
    }

    pub fn grid_placement(&self) -> Option<UiTableGridPlacement> {
        self.grid_placement
    }

    /// Take the position and grid placement of the table this one replaces.
    pub(super) fn adopt_placement(&mut self, previous: &Self) {
        self.position = previous.position;
        self.grid_placement = previous.grid_placement;
    }

    pub fn place_in_grid(&mut self, placement: UiTableGridPlacement) {
        self.grid_placement = Some(placement);
    }

    pub(super) fn is_valid(&self) -> bool {
        self.grid_placement
            .is_none_or(|placement| placement.cell.is_valid())
            && self
                .position
                .iter()
                .all(|value| value.is_finite() && value.abs() <= 65_536.0)
            && self.position[2] > 0.0
            && self.position[3] > 0.0
            && self.columns.len() <= self.total_columns.min(Self::MAX_COLUMNS)
            && self.rows.len() <= self.total_rows.min(Self::MAX_DATA_ROWS)
            && self.rows.iter().all(|row| row.len() == self.columns.len())
            && self
                .columns
                .iter()
                .chain(self.rows.iter().flatten())
                .all(|text| text.len() <= Self::MAX_TEXT_BYTES)
            && self.text_tails.len() <= self.rows.len() * self.columns.len()
            && self.text_tails.iter().all(|tail| {
                tail.row < self.rows.len()
                    && tail.column < self.columns.len()
                    && !tail.text.is_empty()
                    && tail.text.len() <= Self::MAX_TEXT_BYTES
            })
            && self
                .text_tails
                .windows(2)
                .all(|pair| (pair[0].row, pair[0].column) < (pair[1].row, pair[1].column))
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
                    && layer.style.font_name.as_deref().is_none_or(|name| {
                        !name.is_empty() && name.len() <= Self::MAX_FONT_NAME_BYTES
                    })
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
                result.horizontal_clipping = layer
                    .style
                    .horizontal_clipping
                    .or(result.horizontal_clipping);
                if let Some(name) = &layer.style.font_name {
                    result.font_name = Some(Arc::clone(name));
                }
                if let Some(icon) = &layer.style.icon {
                    result.icon = Some(icon.clone());
                }
                result.icon_alignment = layer.style.icon_alignment.or(result.icon_alignment);
                result.interpreter = layer.style.interpreter.or(result.interpreter);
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

    pub fn cell_text_tail(&self, row: usize, column: usize) -> Option<&str> {
        let index = self
            .text_tails
            .binary_search_by_key(&(row, column), |tail| (tail.row, tail.column))
            .ok()?;
        Some(self.text_tails[index].text.as_str())
    }

    pub(crate) fn has_horizontal_clipping(&self) -> bool {
        self.styles
            .iter()
            .any(|layer| layer.style.horizontal_clipping.is_some())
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

    pub(crate) fn has_font_name(&self) -> bool {
        self.styles
            .iter()
            .any(|layer| layer.style.font_name.is_some())
    }

    pub(crate) fn has_icons(&self) -> bool {
        self.styles
            .iter()
            .any(|layer| layer.style.icon.is_some() || layer.style.icon_alignment.is_some())
    }

    pub(crate) fn raster_icons(&self) -> impl Iterator<Item = &Arc<UiTableRasterIcon>> {
        self.styles
            .iter()
            .filter_map(|layer| match &layer.style.icon {
                Some(UiTableIcon::Raster(icon)) => Some(icon),
                _ => None,
            })
    }

    pub(super) fn retained_snapshot_bytes(&self) -> Option<usize> {
        use crate::plots::clone_budget::{add, arc_slice, vec};
        let mut total = vec::<String>(self.columns.capacity())?;
        add(
            &mut total,
            vec::<UiTableStyleLayer>(self.styles.capacity())?,
        )?;
        for layer in &self.styles {
            if let Some(name) = &layer.style.font_name {
                add(&mut total, arc_slice::<u8>(name.len())?)?;
            }
        }
        for icon in self.raster_icons() {
            add(&mut total, arc_slice::<UiTableRasterIcon>(1)?)?;
            add(&mut total, icon.rgba8().len())?;
        }
        add(&mut total, vec::<Vec<String>>(self.rows.capacity())?)?;
        add(
            &mut total,
            vec::<UiTableTextTail>(self.text_tails.capacity())?,
        )?;
        for tail in &self.text_tails {
            add(&mut total, tail.text.capacity())?;
        }
        for row in &self.rows {
            add(&mut total, vec::<String>(row.capacity())?)?;
        }
        for cell in self.columns.iter().chain(self.rows.iter().flatten()) {
            add(&mut total, cell.capacity())?;
        }
        Some(total)
    }
}
