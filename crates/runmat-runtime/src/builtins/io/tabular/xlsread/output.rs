use super::*;
use calamine::Data as SpreadsheetData;

pub(super) struct XlsReadResult {
    num: Option<Value>,
    txt: Option<Value>,
    raw: Option<Value>,
}

#[derive(Clone, Copy)]
pub(super) struct XlsReadOutputs {
    num: bool,
    txt: bool,
    raw: bool,
    implicit: bool,
}

impl XlsReadOutputs {
    pub(super) fn requested() -> BuiltinResult<Self> {
        let requested = crate::output_count::current_output_count();
        let count = requested.unwrap_or(1);
        let limit = XLSREAD_DESCRIPTOR
            .output_limit(None)
            .expect("bounded worksheet outputs");
        if count > limit {
            return Err(xlsread_error_with(
                &XLSREAD_ERROR_OUTPUT_COUNT,
                format!("xlsread: expected at most {limit} outputs, got {count}"),
            ));
        }
        Ok(Self {
            num: count >= 1,
            txt: count >= 2,
            raw: count >= 3,
            implicit: requested.is_none(),
        })
    }
}

impl XlsReadResult {
    pub(super) async fn from_cells(
        rows: Vec<Vec<SpreadsheetData>>,
        outputs: XlsReadOutputs,
        cooperation: &mut TabularCooperation<'_>,
        selected: &TabularFsPath,
    ) -> BuiltinResult<Self> {
        let num = if outputs.num {
            Some(build_numeric_output(&rows, cooperation, selected).await?)
        } else {
            None
        };
        let txt = if outputs.txt {
            Some(build_text_output(&rows, cooperation, selected).await?)
        } else {
            None
        };
        let raw = if outputs.raw {
            Some(build_raw_output(&rows, cooperation, selected).await?)
        } else {
            None
        };
        Ok(Self { num, txt, raw })
    }

    pub(super) fn into_requested_value(self, outputs: XlsReadOutputs) -> BuiltinResult<Value> {
        if outputs.implicit {
            return Ok(self.num.expect("num output"));
        }
        match (outputs.num, outputs.txt, outputs.raw) {
            (false, false, false) => Ok(Value::output_list(Vec::new())),
            (true, false, false) => Ok(Value::output_list(vec![self.num.expect("num output")])),
            (true, true, false) => Ok(Value::output_list(vec![
                self.num.expect("num output"),
                self.txt.expect("txt output"),
            ])),
            (true, true, true) => Ok(Value::output_list(vec![
                self.num.expect("num output"),
                self.txt.expect("txt output"),
                self.raw.expect("raw output"),
            ])),
            _ => Err(xlsread_error_with(
                &XLSREAD_ERROR_OUTPUT_COUNT,
                "xlsread: invalid requested output state",
            )),
        }
    }
}

async fn build_numeric_output(
    rows: &[Vec<SpreadsheetData>],
    cooperation: &mut TabularCooperation<'_>,
    selected: &TabularFsPath,
) -> BuiltinResult<Value> {
    let Some((first_row, last_row, first_col, last_col)) =
        output_bounds(rows, cooperation, selected, |cell| {
            cell_to_numeric(cell).is_some()
        })
        .await?
    else {
        let tensor = Tensor::new(Vec::new(), vec![0, 0]).map_err(|err| {
            xlsread_error_with(&XLSREAD_ERROR_TENSOR_BUILD, format!("xlsread: {err}"))
        })?;
        return Ok(Value::Tensor(tensor));
    };
    let row_count = last_row - first_row + 1;
    let col_count = last_col - first_col + 1;
    let data_len = row_count.checked_mul(col_count).ok_or_else(|| {
        xlsread_error_with(
            &XLSREAD_ERROR_TENSOR_BUILD,
            "xlsread: numeric output is too large",
        )
    })?;
    let mut data = Vec::new();
    data.try_reserve_exact(data_len).map_err(|source| {
        xlsread_error_with_source(
            &XLSREAD_ERROR_TENSOR_BUILD,
            "xlsread: numeric output allocation failed",
            source,
        )
    })?;
    while data.len() < data_len {
        let chunk = (data_len - data.len()).min(1024);
        let next = data.len() + chunk;
        data.resize(next, f64::NAN);
        checkpoint_cells(cooperation, selected, chunk).await?;
    }
    let mut work = 0;
    for out_row in 0..row_count {
        for out_col in 0..col_count {
            let source_row = first_row + out_row;
            let source_col = first_col + out_col;
            let value = rows
                .get(source_row)
                .and_then(|row| row.get(source_col))
                .and_then(cell_to_numeric)
                .unwrap_or(f64::NAN);
            data[out_row + out_col * row_count] = value;
            work += 1;
            if work == 1024 {
                checkpoint_cells(cooperation, selected, work).await?;
                work = 0;
            }
        }
    }
    checkpoint_cells(cooperation, selected, work).await?;
    let tensor = Tensor::new(data, vec![row_count, col_count]).map_err(|err| {
        xlsread_error_with(&XLSREAD_ERROR_TENSOR_BUILD, format!("xlsread: {err}"))
    })?;
    Ok(Value::Tensor(tensor))
}

async fn output_bounds(
    rows: &[Vec<SpreadsheetData>],
    cooperation: &mut TabularCooperation<'_>,
    selected: &TabularFsPath,
    includes: fn(&SpreadsheetData) -> bool,
) -> BuiltinResult<Option<(usize, usize, usize, usize)>> {
    let mut first_row = None;
    let mut last_row = None;
    let mut first_col = None;
    let mut last_col = None;
    let mut work = 0;
    for (row_idx, row) in rows.iter().enumerate() {
        for (col_idx, cell) in row.iter().enumerate() {
            if includes(cell) {
                first_row = Some(first_row.map_or(row_idx, |current: usize| current.min(row_idx)));
                last_row = Some(last_row.map_or(row_idx, |current: usize| current.max(row_idx)));
                first_col = Some(first_col.map_or(col_idx, |current: usize| current.min(col_idx)));
                last_col = Some(last_col.map_or(col_idx, |current: usize| current.max(col_idx)));
            }
            work += 1;
            if work == 1024 {
                checkpoint_cells(cooperation, selected, work).await?;
                work = 0;
            }
        }
    }
    checkpoint_cells(cooperation, selected, work).await?;
    match (first_row, last_row, first_col, last_col) {
        (Some(first_row), Some(last_row), Some(first_col), Some(last_col)) => {
            Ok(Some((first_row, last_row, first_col, last_col)))
        }
        _ => Ok(None),
    }
}

async fn build_text_output(
    rows: &[Vec<SpreadsheetData>],
    cooperation: &mut TabularCooperation<'_>,
    selected: &TabularFsPath,
) -> BuiltinResult<Value> {
    let legacy = selected
        .path()
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("xls"));
    let bounds = output_bounds(rows, cooperation, selected, |cell| {
        matches!(
            cell,
            SpreadsheetData::String(_)
                | SpreadsheetData::DateTimeIso(_)
                | SpreadsheetData::DurationIso(_)
                | SpreadsheetData::Error(_)
        )
    })
    .await?;
    let Some((first_row, last_row, first_col, last_col)) = bounds else {
        return crate::make_cell(Vec::new(), 0, 0).map_err(|err| {
            xlsread_error_with(&XLSREAD_ERROR_TENSOR_BUILD, format!("xlsread: {err}"))
        });
    };
    // Basic import of binary XLS retains the leading numeric columns.
    let first_col = if legacy { 0 } else { first_col };
    let row_count = last_row - first_row + 1;
    let col_count = last_col - first_col + 1;
    let mut values = output_values(row_count, col_count)?;
    let mut work = 0;
    for row in &rows[first_row..=last_row] {
        for col_idx in first_col..=last_col {
            values.push(text_value(row.get(col_idx), cooperation, selected).await?);
            work += 1;
            if work == 1024 {
                checkpoint_cells(cooperation, selected, work).await?;
                work = 0;
            }
        }
    }
    checkpoint_cells(cooperation, selected, work).await?;
    crate::make_cell(values, row_count, col_count)
        .map_err(|err| xlsread_error_with(&XLSREAD_ERROR_TENSOR_BUILD, format!("xlsread: {err}")))
}

async fn build_raw_output(
    rows: &[Vec<SpreadsheetData>],
    cooperation: &mut TabularCooperation<'_>,
    selected: &TabularFsPath,
) -> BuiltinResult<Value> {
    let (row_count, col_count) = rectangular_shape(rows, cooperation, selected).await?;
    let mut values = output_values(row_count, col_count)?;
    let mut work = 0;
    for row_idx in 0..row_count {
        for col_idx in 0..col_count {
            let cell = rows.get(row_idx).and_then(|row| row.get(col_idx));
            let value = match cell {
                Some(cell) => cell_to_raw(cell, cooperation, selected).await?,
                None => Value::Num(f64::NAN),
            };
            values.push(value);
            work += 1;
            if work == 1024 {
                checkpoint_cells(cooperation, selected, work).await?;
                work = 0;
            }
        }
    }
    checkpoint_cells(cooperation, selected, work).await?;
    crate::make_cell(values, row_count, col_count)
        .map_err(|err| xlsread_error_with(&XLSREAD_ERROR_TENSOR_BUILD, format!("xlsread: {err}")))
}

fn output_values(rows: usize, cols: usize) -> BuiltinResult<Vec<Value>> {
    let count = rows.checked_mul(cols).ok_or_else(|| {
        xlsread_error_with(
            &XLSREAD_ERROR_TENSOR_BUILD,
            "xlsread: output shape exceeds addressable storage",
        )
    })?;
    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(|source| {
        xlsread_error_with_source(
            &XLSREAD_ERROR_TENSOR_BUILD,
            "xlsread: output allocation failed",
            source,
        )
    })?;
    Ok(values)
}

async fn rectangular_shape(
    rows: &[Vec<SpreadsheetData>],
    cooperation: &mut TabularCooperation<'_>,
    selected: &TabularFsPath,
) -> BuiltinResult<(usize, usize)> {
    let row_count = rows.len();
    let mut col_count = 0;
    for (index, row) in rows.iter().enumerate() {
        col_count = col_count.max(row.len());
        if (index + 1).is_multiple_of(1024) {
            checkpoint_cells(cooperation, selected, 1024).await?;
        }
    }
    checkpoint_cells(cooperation, selected, row_count % 1024).await?;
    Ok((row_count, col_count))
}

fn cell_to_numeric(cell: &SpreadsheetData) -> Option<f64> {
    match cell {
        SpreadsheetData::Int(value) => Some(*value as f64),
        SpreadsheetData::Float(value) => Some(*value),
        SpreadsheetData::Bool(value) => Some(if *value { 1.0 } else { 0.0 }),
        SpreadsheetData::DateTime(value) => Some(value.as_f64()),
        _ => None,
    }
}

/// Legacy spreadsheet cells store character rows, including a 0-by-0
/// character array for a numeric or blank cell inside the text rectangle.
async fn text_value(
    cell: Option<&SpreadsheetData>,
    cooperation: &mut TabularCooperation<'_>,
    selected: &TabularFsPath,
) -> BuiltinResult<Value> {
    let error_text;
    let text = match cell {
        Some(
            SpreadsheetData::String(s)
            | SpreadsheetData::DateTimeIso(s)
            | SpreadsheetData::DurationIso(s),
        ) => s.as_str(),
        Some(SpreadsheetData::Error(err)) => {
            error_text = err.to_string();
            &error_text
        }
        _ => "",
    };
    let mut units = Vec::new();
    units.try_reserve(text.len()).map_err(|source| {
        xlsread_error_with_source(
            &XLSREAD_ERROR_TENSOR_BUILD,
            "xlsread: character output allocation failed",
            source,
        )
    })?;
    for unit in text.encode_utf16() {
        units.push(runmat_value::Utf16CodeUnit::from_raw(unit));
        if units.len() % 2048 == 0 {
            checkpoint_cells(cooperation, selected, 2048).await?;
        }
    }
    if units.len() % 2048 != 0 {
        checkpoint_cells(cooperation, selected, units.len() % 2048).await?;
    }
    let cols = units.len();
    runmat_value::CharArray::from_code_units(units, usize::from(cols != 0), cols)
        .map(Value::CharArray)
        .map_err(|err| xlsread_error_with(&XLSREAD_ERROR_TENSOR_BUILD, format!("xlsread: {err}")))
}

async fn cell_to_raw(
    cell: &SpreadsheetData,
    cooperation: &mut TabularCooperation<'_>,
    selected: &TabularFsPath,
) -> BuiltinResult<Value> {
    Ok(match cell {
        SpreadsheetData::Int(value) => Value::Num(*value as f64),
        SpreadsheetData::Float(value) => Value::Num(*value),
        SpreadsheetData::Bool(value) => Value::Bool(*value),
        SpreadsheetData::DateTime(value) => Value::Num(value.as_f64()),
        SpreadsheetData::String(_)
        | SpreadsheetData::DateTimeIso(_)
        | SpreadsheetData::DurationIso(_)
        | SpreadsheetData::Error(_) => text_value(Some(cell), cooperation, selected).await?,
        SpreadsheetData::Empty => Value::Num(f64::NAN),
    })
}

pub(super) async fn copy_cell_text(
    text: &str,
    cooperation: &mut TabularCooperation<'_>,
    selected: &TabularFsPath,
) -> BuiltinResult<String> {
    let mut copy = String::new();
    copy.try_reserve(text.len()).map_err(|source| {
        xlsread_error_with_source(
            &XLSREAD_ERROR_TENSOR_BUILD,
            "xlsread: text output allocation failed",
            source,
        )
    })?;
    let mut work = 0;
    for character in text.chars() {
        copy.push(character);
        work += character.len_utf8();
        if work >= 4096 {
            checkpoint_cells(cooperation, selected, work).await?;
            work = 0;
        }
    }
    checkpoint_cells(cooperation, selected, work).await?;
    Ok(copy)
}
