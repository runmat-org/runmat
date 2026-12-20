//! Text export shares selection, filesystem authority and value preflight with MAT export.
use super::super::format::MatData;
use super::*;
use runmat_value::NumericStorage;
use std::io::Write;

fn io_error(e: std::io::Error) -> RuntimeError {
    save_error_with_source(
        &SAVE_ERROR_IO,
        format!("save: text file operation failed: {e}"),
        e,
    )
}

pub(super) async fn write(
    destination: &MatFsPath,
    vars: &[MatVar],
    cooperation: &mut MatCodecCooperation<'_>,
    tabs: bool,
    double: bool,
    append: bool,
) -> BuiltinResult<()> {
    // Prepare the entire export before replacing an existing destination.
    let mut bytes = Vec::new();
    if append {
        destination.check_current().map_err(io_error)?;
        match cooperation
            .await_io(destination.provider().read(destination.path()))
            .await?
        {
            Ok(existing) => bytes = existing,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(io_error(e)),
        }
        destination.check_current().map_err(io_error)?;
    }
    let mut formatted = String::new();
    let precision = if double { 16 } else { 7 };
    for var in vars {
        let invalid = || {
            save_error_with(
                &SAVE_ERROR_INVALID_ARGUMENT,
                format!(
                    "save: -ascii requires a two-dimensional double or character array for '{}'",
                    var.name
                ),
            )
        };
        let [rows, cols] = var.array.dims.as_slice() else {
            return Err(invalid());
        };
        let (rows, cols) = (*rows, *cols);
        let elements = rows.checked_mul(cols).ok_or_else(invalid)?;
        enum Source<'a> {
            Double(&'a [f64]),
            Char(&'a [u16]),
        }
        let source = match &var.array.data {
            MatData::Numeric {
                real: NumericStorage::F64(real),
                ..
            } if real.len() == elements => Source::Double(real),
            MatData::Char { data } if data.len() == elements => Source::Char(data),
            _ => return Err(invalid()),
        };
        if elements == 0 {
            continue;
        }
        for row in 0..rows {
            for col in 0..cols {
                if col != 0 {
                    bytes.push(if tabs { b'\t' } else { b' ' });
                }
                let idx = row + col * rows;
                let x = match source {
                    Source::Double(data) => data[idx],
                    Source::Char(data) => f64::from(data[idx]),
                };
                if x.is_finite() {
                    use std::fmt::Write as _;
                    formatted.clear();
                    write!(&mut formatted, "{x:.precision$e}").expect("writing to String");
                    let (mantissa, exponent) =
                        formatted.split_once('e').expect("scientific notation");
                    let exponent = exponent.parse::<i32>().expect("f64 exponent");
                    write!(bytes, "{mantissa}e{exponent:+04}").map_err(io_error)?;
                } else {
                    bytes.extend_from_slice(if x.is_nan() {
                        b"NaN"
                    } else if x.is_sign_negative() {
                        b"-Inf"
                    } else {
                        b"Inf"
                    });
                }
                if col % 4096 == 4095 {
                    cooperation.completed(4096).await?;
                }
            }
            bytes.push(b'\n');
            cooperation.completed(cols % 4096).await?;
        }
    }
    cooperation.completed(0).await?;
    cooperation
        .await_io(destination.write(&bytes))
        .await?
        .map_err(io_error)
}
