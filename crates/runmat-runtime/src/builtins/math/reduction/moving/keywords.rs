//! Borrow the original text storage; count-window parsing needs no String copy.
use super::*;

pub(super) use runmat_builtins::MovingKeyword as Keyword;

pub(super) fn keyword(value: &Value) -> Option<Keyword> {
    let is_text = matches!(value, Value::String(_))
        || matches!(value, Value::StringArray(array) if array.data().len() == 1)
        || matches!(value, Value::CharArray(array) if array.rows == 1);
    if !is_text {
        return None;
    }
    Some(Keyword::recognize(|text| text_eq(value, text)))
}

fn text_eq(value: &Value, expected: &str) -> bool {
    match value {
        Value::String(runmat_value::StringElement::Text(text)) => {
            text.as_str().eq_ignore_ascii_case(expected)
        }
        Value::StringArray(array) if array.data().len() == 1 && !array.data()[0].is_missing() => {
            array.data()[0]
                .text_ref()
                .expect("checked nonmissing scalar string")
                .as_str()
                .eq_ignore_ascii_case(expected)
        }
        Value::CharArray(array) if array.rows == 1 => array
            .data()
            .iter()
            .map(|unit| {
                let unit = unit.raw();
                if (65..=90).contains(&unit) {
                    unit + 32
                } else {
                    unit
                }
            })
            .eq(expected.encode_utf16()),
        _ => false,
    }
}
