use super::{
    allocation, current_naive_local, days_in_month, month_name, naive_from_datenum,
    parse_legacy_date_text_borrowed, Datelike, NaiveDate, Value,
};
use crate::call::BuiltinArguments;
use crate::context::{RuntimeContext, ZonedCivilCalendar};
use crate::{BuiltinResult, RuntimeError};
use runmat_types::standard::{DATETIME, DATETIME_SERIAL_PROPERTY};
use runmat_value::zoned_datetime::ZonedArray;
use std::io::Write;

const WEEKS: usize = 6;
const DAYS: usize = 7;
const GRID_LEN: usize = WEEKS * DAYS;

#[runmat_macros::runtime_builtin(
    name = "calendar",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::datetime"
)]
pub(super) fn calendar_builtin(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<Value> {
    let count = crate::output_count::current_output_count_in(runtime.as_ref());
    if count.is_some_and(|count| count > 1) {
        return Err(error("expected at most one output"));
    }
    let output = allocation::FixedCalendarOutput::capture(
        runtime.as_ref(),
        "RunMat:calendar:AllocationFailed",
        "calendar: could not allocate the month matrix",
    )?;
    let (year, month) = match args.len() {
        0 => {
            let date = current_naive_local(runtime.as_ref())?;
            (date.year(), date.month())
        }
        1 => timestamp_month(&args[0], runtime.as_ref())?,
        2 => (year_number(&args[0])?, month_number(&args[1])?),
        _ => {
            return Err(error(
                "expected no inputs, a scalar timestamp, or a year and month",
            ))
        }
    };
    let grid = month_grid(year, month)?;
    if count == Some(0) {
        // Select the caller's console owner before handing off the bounded text.
        let _scope = runtime.as_ref().map(RuntimeContext::enter);
        let mut text = [0_u8; 512];
        let rendered = write_month(&mut text, year, month, &grid)?;
        output.check()?;
        crate::console::record_console_line(crate::console::ConsoleStream::Stdout, rendered)?;
        return Ok(Value::output_list(Vec::<Value>::new()));
    }
    output.numeric([WEEKS, DAYS], &grid)
}

fn number(value: &Value) -> Option<f64> {
    match value {
        Value::Num(value) => Some(*value),
        Value::Int(value) => Some(value.to_f64()),
        Value::Tensor(tensor) if tensor.len() == 1 => {
            Some(crate::builtins::common::tensor::tensor_value_f64(tensor, 0))
        }
        _ => None,
    }
}

fn year_number(value: &Value) -> BuiltinResult<i32> {
    let year = number(value)
        .filter(|year| (0.0..=f64::from(i32::MAX)).contains(year) && year.fract() == 0.0)
        .ok_or_else(|| error("year must be a nonnegative integer scalar"))?;
    Ok(year as i32)
}

fn month_number(value: &Value) -> BuiltinResult<u32> {
    let month = number(value)
        .filter(|month| (1.0..=12.0).contains(month) && month.fract() == 0.0)
        .ok_or_else(|| error("month must be an integer scalar from 1 to 12"))?;
    Ok(month as u32)
}

fn timestamp_month(value: &Value, runtime: Option<&RuntimeContext>) -> BuiltinResult<(i32, u32)> {
    let serial = match value {
        Value::Object(object) if object.is_class(DATETIME) => {
            if let Some(zoned) = ZonedArray::from_object(object).map_err(error)? {
                if zoned.len() != 1 {
                    return Err(error("expected a datetime scalar"));
                }
                let instant = zoned
                    .at(0)
                    .map_err(error)?
                    .ok_or_else(|| error("datetime must contain a date"))?;
                let calendar = ZonedCivilCalendar::capture(zoned.time_zone(), runtime)?;
                let date = calendar
                    .at(instant)
                    .ok_or_else(|| error("datetime is outside the supported calendar range"))?;
                return Ok((date.year(), date.month()));
            }
            object
                .property(DATETIME_SERIAL_PROPERTY)
                .and_then(number)
                .ok_or_else(|| error("expected a datetime scalar"))?
        }
        Value::String(_) | Value::StringArray(_) | Value::CharArray(_) => {
            let text = crate::call::argument_text::convert(value, runtime)?;
            // Serial-day rounding can move a late timestamp into the next month.
            let date = parse_legacy_date_text_borrowed(text.as_str(), runtime)?.date();
            return Ok((date.year(), date.month()));
        }
        value => number(value).ok_or_else(|| error("expected a scalar timestamp"))?,
    };
    let date = naive_from_datenum(serial)?;
    Ok((date.year(), date.month()))
}

// MATLAB stores rows for weeks and columns for weekdays, starting on Sunday.
fn month_grid(year: i32, month: u32) -> BuiltinResult<[f64; GRID_LEN]> {
    let first = NaiveDate::from_ymd_opt(year, month, 1)
        .ok_or_else(|| error("year and month are outside the supported calendar range"))?;
    let day_count = days_in_month(year, month)?;
    let first_slot = first.weekday().num_days_from_sunday() as usize;
    let mut grid = [0.0; GRID_LEN];
    for day in 1..=day_count {
        let slot = first_slot + day as usize - 1;
        grid[(slot % DAYS) * WEEKS + slot / DAYS] = f64::from(day);
    }
    Ok(grid)
}

fn write_month<'a>(
    text: &'a mut [u8; 512],
    year: i32,
    month: u32,
    grid: &[f64; GRID_LEN],
) -> BuiltinResult<&'a str> {
    let mut writer = text.as_mut_slice();
    writeln!(
        writer,
        "                   {} {year}",
        month_name(month, true)
    )
    .and_then(|()| writer.write_all(b"     S     M    Tu     W    Th     F     S\n"))
    .map_err(render_error)?;
    for week in 0..WEEKS {
        for day in 0..DAYS {
            write!(writer, "{:>6}", grid[day * WEEKS + week] as u32).map_err(render_error)?;
        }
        writer.write_all(b"\n").map_err(render_error)?;
    }
    let spare = writer.len();
    std::str::from_utf8(&text[..text.len() - spare]).map_err(render_error)
}

fn render_error(source: impl std::error::Error + Send + Sync + 'static) -> RuntimeError {
    crate::build_runtime_error("calendar: could not format the month")
        .with_builtin("calendar")
        .with_source(source)
        .build()
}

fn error(message: &str) -> RuntimeError {
    crate::build_runtime_error(format!("calendar: {message}"))
        .with_builtin("calendar")
        .with_identifier("RunMat:calendar:InvalidArgument")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builtins::datetime::parse_datenum_text_borrowed;

    #[test]
    fn leap_and_six_week_grids_have_sunday_first_and_column_major_storage() {
        let leap = month_grid(2024, 2).unwrap();
        assert_eq!(&leap[..WEEKS], &[0.0, 4.0, 11.0, 18.0, 25.0, 0.0]);
        assert_eq!(
            &leap[4 * WEEKS..5 * WEEKS],
            &[1.0, 8.0, 15.0, 22.0, 29.0, 0.0]
        );
        let grid = month_grid(2021, 5).unwrap();
        assert_eq!(&grid[0..WEEKS], &[0.0, 2.0, 9.0, 16.0, 23.0, 30.0]);
        assert_eq!(grid[WEEKS + 5], 31.0);
        assert!(month_grid(i32::MAX, 12).is_err());
    }

    #[test]
    fn timestamp_forms_agree_and_display_formats_the_same_grid() {
        let text = Value::CharArray(runmat_value::CharArray::new_row("2024-02-29"));
        let serial = parse_datenum_text_borrowed("2024-02-29", None).unwrap();
        let (year, month) = timestamp_month(&text, None).unwrap();
        assert_eq!((year, month), (2024, 2));
        let before_midnight = Value::CharArray(runmat_value::CharArray::new_row(
            "2024/02/29 23:59:59.999999",
        ));
        assert_eq!(timestamp_month(&before_midnight, None).unwrap(), (2024, 2));
        assert_eq!(
            (year, month),
            timestamp_month(&Value::Num(serial), None).unwrap()
        );
        let grid = month_grid(year, month).unwrap();
        let mut buffer = [0; 512];
        let rendered = write_month(&mut buffer, year, month, &grid).unwrap();
        assert_eq!(rendered.lines().count(), 8);
        assert_eq!(rendered.lines().next().unwrap().trim(), "Feb 2024");
        assert!(rendered.contains("     0     0     0     0     1     2     3\n"));
        assert!(month_number(&Value::Num(1.5)).is_err());
    }
}
