//! Command Window display of calendarDuration arrays
//! (www.mathworks.com/help/matlab/ref/calendarduration.html): each element in
//! the default 'ymdt' text, laid out in the same column grid as duration.

use super::calendar_duration::{calendar_duration_tensors_from_value, calendar_duration_text};
use super::capabilities::CALENDAR_DURATION_CLASS;
use super::*;
use crate::builtins::common::format::text_grid::TextGrid;
use std::fmt::Write;

pub(crate) struct CalendarDurationTextView {
    months: Tensor,
    days: Tensor,
    seconds: Option<Tensor>,
}

impl CalendarDurationTextView {
    pub(crate) fn new(value: &Value) -> BuiltinResult<Option<Self>> {
        match value {
            Value::Object(object) if object.is_class(CALENDAR_DURATION_CLASS) => {}
            _ => return Ok(None),
        }
        let (months, days) = calendar_duration_tensors_from_value(value)?;
        if months.len() != days.len() {
            return Err(datetime_error(
                "calendarDuration: month and day storage differ in size",
            ));
        }
        Ok(Some(Self {
            months,
            days,
            seconds: Interval::read(value)?.seconds,
        }))
    }

    fn grid(&self) -> TextGrid {
        TextGrid::column_major(self.months.shape(), self.months.len())
    }

    fn write_at(&self, out: &mut dyn Write, index: usize) -> BuiltinResult<()> {
        let months = self
            .months
            .numeric_value_at(index)
            .map(|scalar| scalar.materialize_f64());
        let days = self
            .days
            .numeric_value_at(index)
            .map(|scalar| scalar.materialize_f64());
        match (months, days) {
            (Some(months), Some(days)) => out
                .write_str(&calendar_duration_text(
                    months,
                    days,
                    self.seconds
                        .as_ref()
                        .map_or(0., |s| tensor::tensor_value_f64(s, index)),
                ))
                .map_err(|_| display_error()),
            _ => Err(display_error()),
        }
    }

    pub(crate) fn display_scratch_columns(&self) -> usize {
        self.grid().scratch_columns()
    }

    pub(crate) fn write_display(
        &self,
        out: &mut dyn Write,
        widths: &mut [usize],
    ) -> BuiltinResult<()> {
        self.grid().write(
            out,
            widths,
            |out, index| self.write_at(out, index),
            display_error,
        )
    }
}

fn display_error() -> crate::RuntimeError {
    datetime_error("calendarDuration: unable to write display text")
}

/// Display text of a calendarDuration array, or `None` for other values.
pub fn calendar_duration_display_text(value: &Value) -> BuiltinResult<Option<String>> {
    let Some(view) = CalendarDurationTextView::new(value)? else {
        return Ok(None);
    };
    let mut widths = vec![0; view.display_scratch_columns()];
    let mut text = String::new();
    view.write_display(&mut text, &mut widths)?;
    Ok(Some(text))
}

/// Whether a value is a calendarDuration with exactly one element.
pub fn is_scalar_calendar_duration(value: &Value) -> BuiltinResult<bool> {
    Ok(CalendarDurationTextView::new(value)?.is_some_and(|view| view.months.len() == 1))
}

/// Nested (cell, structure field) summary: the element text for a scalar,
/// `[m×n calendarDuration]` otherwise.
pub fn calendar_duration_summary(value: &Value) -> BuiltinResult<Option<String>> {
    let Some(view) = CalendarDurationTextView::new(value)? else {
        return Ok(None);
    };
    if view.months.len() == 1 {
        let mut text = String::new();
        view.write_at(&mut text, 0)?;
        return Ok(Some(text));
    }
    let dims = view
        .months
        .shape()
        .iter()
        .map(|dim| dim.to_string())
        .collect::<Vec<_>>()
        .join("x");
    Ok(Some(format!("[{dims} calendarDuration]")))
}
