//! One narrow MATLAB datetime input-format translation used by datetime and
//! tabular variable import. Unsupported patterns fail at their caller boundary.

use chrono::{NaiveDate, NaiveDateTime, NaiveTime};
use std::fmt::{self, Write};

pub(crate) fn datetime_format_to_strftime(format: &str) -> String {
    let mut out = String::new();
    translate(&mut out, format, false).expect("writing to a String");
    out
}

/// Translate a datetime `Format` (www.mathworks.com/help/matlab/ref/datetime.html,
/// "Format" property) to a strftime pattern. Each run of one letter is one
/// field: `y` (`yy` two digits, `yyy`+ the year), `M`/`MM` month number
/// without/with padding, `MMM`/`MMMM` month name, `d`/`dd` day, `D`/`DDD` day
/// of year, `E`-`EEE`/`EEEE` weekday name, `h`/`hh` 12-hour, `H`/`HH`
/// 24-hour, `m`/`mm` minute, `s`/`ss` second, `SSS`/`SSSSSS`/`SSSSSSSSS`
/// fractional seconds, `a` day period. Text in single quotes is literal
/// (`''` is a quote); other characters are literal.
pub(crate) fn write_datetime_format_to_strftime(out: &mut dyn Write, format: &str) -> fmt::Result {
    translate(out, format, true)
}

fn translate(out: &mut dyn Write, format: &str, display: bool) -> fmt::Result {
    let chars: Vec<char> = format.chars().collect();
    let mut index = 0;
    while index < chars.len() {
        let ch = chars[index];
        if ch == '\'' {
            index += 1;
            if chars.get(index) == Some(&'\'') {
                out.write_char('\'')?;
                index += 1;
                continue;
            }
            while index < chars.len() {
                if chars[index] == '\'' {
                    if chars.get(index + 1) == Some(&'\'') {
                        out.write_char('\'')?;
                        index += 2;
                        continue;
                    }
                    index += 1;
                    break;
                }
                write_literal(out, chars[index])?;
                index += 1;
            }
            continue;
        }
        let run = chars[index..]
            .iter()
            .take_while(|&&next| next == ch)
            .count();
        index += run;
        let field = match (ch, run) {
            ('u', 1) => Some("%-Y"),
            // Preserve the distinction between a signed year and a year of era
            // for the civil display writer. Input parsing uses chrono's year.
            ('u', _) if display => Some("%_Y"),
            ('u', _) => Some("%Y"),
            ('y', 2) => Some("%y"),
            ('y', _) => Some("%Y"),
            ('M', 1) => Some("%-m"),
            ('M', 2) => Some("%m"),
            ('M', 3) => Some("%b"),
            ('M', _) => Some("%B"),
            ('d', 1) => Some("%-d"),
            ('d', _) => Some("%d"),
            ('D', 1 | 2) => Some("%-j"),
            ('D', _) => Some("%j"),
            ('E', 1..=3) => Some("%a"),
            ('E', _) | ('e', 4) => Some("%A"),
            ('h', 1) => Some("%-I"),
            ('h', _) => Some("%I"),
            ('H', 1) => Some("%-H"),
            ('H', _) => Some("%H"),
            ('m', 1) => Some("%-M"),
            ('m', _) => Some("%M"),
            ('s', 1) => Some("%-S"),
            ('s', _) => Some("%S"),
            ('S', 3) => Some("%3f"),
            ('S', 6) => Some("%6f"),
            ('S', 9) => Some("%9f"),
            ('a', _) => Some("%p"),
            _ => None,
        };
        match field {
            Some(field) => out.write_str(field)?,
            None => {
                for _ in 0..run {
                    write_literal(out, ch)?;
                }
            }
        }
    }
    Ok(())
}

fn write_literal(out: &mut dyn Write, ch: char) -> fmt::Result {
    if ch == '%' {
        out.write_str("%%")
    } else {
        out.write_char(ch)
    }
}

pub(crate) fn supported_datetime_input_format(format: &str) -> bool {
    let mut rest = format;
    let mut year = false;
    let mut month = false;
    let mut day = false;
    while !rest.is_empty() {
        if let Some(token) = ["yyyy", "MMM", "MM", "dd", "HH", "mm", "ss"]
            .into_iter()
            .find(|token| rest.starts_with(token))
        {
            year |= token == "yyyy";
            month |= matches!(token, "MMM" | "MM");
            day |= token == "dd";
            rest = &rest[token.len()..];
        } else {
            let Some(ch) = rest.chars().next() else { break };
            if !matches!(ch, '-' | '/' | '.' | ':' | ' ' | ',') {
                return false;
            }
            rest = &rest[ch.len_utf8()..];
        }
    }
    year && month && day
}

pub(crate) fn parse_datetime_with_input_format(
    text: &str,
    format: &str,
) -> Option<(NaiveDateTime, bool)> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    let chrono_format = datetime_format_to_strftime(format);
    if let Ok(value) = NaiveDateTime::parse_from_str(trimmed, &chrono_format) {
        return Some((value, true));
    }
    NaiveDate::parse_from_str(trimmed, &chrono_format)
        .ok()
        .map(|date| (date.and_time(NaiveTime::MIN), false))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shown(format: &str) -> String {
        let at = NaiveDate::from_ymd_opt(2026, 3, 7)
            .unwrap()
            .and_hms_milli_opt(14, 5, 9, 250)
            .unwrap();
        at.format(&datetime_format_to_strftime(format)).to_string()
    }

    /// Format tokens from the datetime page's "Format" property table
    /// (www.mathworks.com/help/matlab/ref/datetime.html).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn single_and_repeated_letters_are_fields() {
        assert_eq!(shown("dd-MMM-yyyy HH:mm:ss"), "07-Mar-2026 14:05:09");
        assert_eq!(shown("d/M/yy"), "7/3/26");
        assert_eq!(shown("M/d/yyyy h:mm a"), "3/7/2026 2:05 PM");
        assert_eq!(shown("hh:mm:ss.SSS"), "02:05:09.250");
        assert_eq!(shown("H:m:s"), "14:5:9");
        assert_eq!(shown("EEEE, MMMM d, y"), "Saturday, March 7, 2026");
        assert_eq!(shown("EEE"), "Sat");
        assert_eq!(shown("DDD"), "066");
        assert_eq!(shown("yyyy-MM-dd'T'HH:mm"), "2026-03-07T14:05");
        assert_eq!(shown("'Day' d 'of' MMMM"), "Day 7 of March");
        assert_eq!(shown("h 'o''clock'"), "2 o'clock");
        assert_eq!(shown("d%"), "7%");
    }
}
