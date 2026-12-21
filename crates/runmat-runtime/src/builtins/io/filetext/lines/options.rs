//! Admitted text-line controls; parsed completely before filesystem access.
use super::super::encoding::TextEncoding;
use super::{line_error, scalar_text};
use crate::BuiltinResult;

pub(super) fn read_options(
    args: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<(bool, TextEncoding)> {
    let mut encoding = None;
    let mut seen_rule = false;
    let mut omit_empty = false;
    let mut idx = 0usize;
    while idx < args.len() {
        if idx + 1 >= args.len() {
            return Err(line_error(
                "readlines",
                "readlines: name-value options must be paired",
            ));
        }
        let name = scalar_text(&args[idx], "readlines", "option")?;
        if name.eq_ignore_ascii_case("Encoding") && encoding.is_none() {
            let label = scalar_text(&args[idx + 1], "readlines", "Encoding")?;
            encoding = Some(
                TextEncoding::parse(&label)
                    .map_err(|e| line_error("readlines", format!("readlines: {e}")))?,
            );
        } else if name.eq_ignore_ascii_case("EmptyLineRule") && !seen_rule {
            seen_rule = true;
            let value = scalar_text(&args[idx + 1], "readlines", "EmptyLineRule")?;
            omit_empty = match value.to_ascii_lowercase().as_str() {
                "skip" | "omit" | "omitempty" => true,
                "read" => false,
                _ => {
                    return Err(line_error(
                        "readlines",
                        "readlines: unsupported EmptyLineRule",
                    ))
                }
            };
        } else {
            return Err(line_error(
                "readlines",
                format!("readlines: unsupported option {name}"),
            ));
        }
        idx += 2;
    }
    Ok((
        omit_empty,
        encoding.unwrap_or(TextEncoding::Encoded(encoding_rs::UTF_8)),
    ))
}

pub(super) struct WriteOptions {
    pub newline: &'static str,
    pub append: bool,
    pub encoding: TextEncoding,
}

pub(super) fn write_options(
    args: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<WriteOptions> {
    let mut append = None;
    let mut encoding = None;
    let mut newline = None;
    let mut idx = 0usize;
    while idx < args.len() {
        if idx + 1 >= args.len() {
            return Err(line_error(
                "writelines",
                "writelines: name-value options must be paired",
            ));
        }
        let name = scalar_text(&args[idx], "writelines", "option")?;
        if name.eq_ignore_ascii_case("WriteMode") && append.is_none() {
            append = Some(
                match scalar_text(&args[idx + 1], "writelines", "WriteMode")?
                    .to_ascii_lowercase()
                    .as_str()
                {
                    "append" => true,
                    "overwrite" => false,
                    _ => {
                        return Err(line_error(
                            "writelines",
                            "writelines: unsupported WriteMode",
                        ))
                    }
                },
            );
        } else if name.eq_ignore_ascii_case("Encoding") && encoding.is_none() {
            let label = scalar_text(&args[idx + 1], "writelines", "Encoding")?;
            encoding = Some(
                TextEncoding::parse(&label)
                    .map_err(|e| line_error("writelines", format!("writelines: {e}")))?,
            );
        } else if name.eq_ignore_ascii_case("LineEnding") && newline.is_none() {
            let value = scalar_text(&args[idx + 1], "writelines", "LineEnding")?;
            newline = Some(match value.to_ascii_lowercase().as_str() {
                "windows" | "pc" | "crlf" | "\r\n" | "\\r\\n" => "\r\n",
                "mac" | "cr" | "\r" | "\\r" => "\r",
                "unix" | "lf" | "\n" | "\\n" => "\n",
                _ => {
                    return Err(line_error(
                        "writelines",
                        "writelines: unsupported LineEnding",
                    ))
                }
            });
        } else {
            return Err(line_error(
                "writelines",
                format!("writelines: unsupported option {name}"),
            ));
        }
        idx += 2;
    }
    Ok(WriteOptions {
        append: append.unwrap_or(false),
        encoding: encoding.unwrap_or(TextEncoding::Encoded(encoding_rs::UTF_8)),
        newline: newline.unwrap_or("\n"),
    })
}
