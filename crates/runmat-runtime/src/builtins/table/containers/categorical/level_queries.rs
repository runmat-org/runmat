//! Borrow string, cellstr, and character queries without converting their payloads.

use super::*;
use crate::context::{host_allocation::CapturedHostAllocation, RuntimeContext};
use runmat_value::Utf8Text;

pub(super) enum LevelQueries<'a> {
    Text(&'a StringElement),
    Strings(&'a StringArray),
    Cells(&'a CellArray),
    Characters {
        array: &'a CharArray,
        shape: [usize; 2],
    },
}

impl<'a> LevelQueries<'a> {
    pub(super) fn from_value(value: &'a Value) -> BuiltinResult<Self> {
        match value {
            Value::String(text) => Ok(Self::Text(text)),
            Value::StringArray(array) => {
                array.validate_layout().map_err(invalid_argument)?;
                Ok(Self::Strings(array))
            }
            Value::Cell(array) => {
                array.validate_layout().map_err(invalid_argument)?;
                Ok(Self::Cells(array))
            }
            Value::CharArray(array) if array.shape().iter().skip(2).all(|&extent| extent == 1) => {
                array.validate_layout().map_err(invalid_argument)?;
                let shape = [array.rows, 1];
                Ok(Self::Characters { array, shape })
            }
            _ => Err(invalid_queries()),
        }
    }

    pub(super) fn shape(&self) -> &[usize] {
        match self {
            Self::Text(_) => &[1, 1],
            Self::Strings(array) => array.shape(),
            Self::Cells(array) => array.shape(),
            Self::Characters { shape, .. } => shape,
        }
    }

    pub(super) fn len(&self) -> usize {
        match self {
            Self::Text(_) => 1,
            Self::Strings(array) => array.data().len(),
            Self::Cells(array) => array.data().len(),
            Self::Characters { shape, .. } => shape[0],
        }
    }

    pub(super) fn at(&self, index: usize) -> BuiltinResult<LevelQuery<'a>> {
        match self {
            Self::Text(text) => Ok(LevelQuery::Text(text.text_ref())),
            Self::Strings(array) => Ok(LevelQuery::Text(array.data()[index].text_ref())),
            Self::Cells(array) => match array.data().get(index) {
                Some(Value::CharArray(chars)) if nominal_character_vector(chars) => {
                    LevelQuery::characters(chars.data())
                }
                _ => Err(invalid_queries()),
            },
            Self::Characters { array, .. } => {
                let start = index * array.cols;
                LevelQuery::characters(&array.data()[start..start + array.cols])
            }
        }
    }
}

pub(super) enum LevelQuery<'a> {
    Text(Option<&'a Utf8Text>),
    Characters(&'a [runmat_value::Utf16CodeUnit]),
}

impl<'a> LevelQuery<'a> {
    fn characters(mut units: &'a [runmat_value::Utf16CodeUnit]) -> BuiltinResult<Self> {
        // Character matrices pad rows with spaces; compare the labels without
        // copying or changing the stored UTF-8 dictionary strings.
        while units
            .last()
            .is_some_and(|unit| unit.raw() == u16::from(b' '))
        {
            units = &units[..units.len() - 1];
        }
        if std::char::decode_utf16(units.iter().map(|unit| unit.raw())).any(|unit| unit.is_err()) {
            return Err(invalid_argument(
                "nominal level labels must contain valid UTF-16",
            ));
        }
        Ok(Self::Characters(units))
    }

    pub(super) fn matches(&self, label: &str) -> bool {
        match self {
            Self::Text(query) => query.map(|text| text.as_str()) == Some(label),
            Self::Characters(units) => units.iter().map(|unit| unit.raw()).eq(label.encode_utf16()),
        }
    }

    pub(super) fn to_label(
        &self,
        runtime: Option<&RuntimeContext>,
        captured: Option<&CapturedHostAllocation>,
    ) -> BuiltinResult<Utf8Text> {
        match (self, runtime.zip(captured)) {
            (Self::Text(Some(text)), Some((runtime, captured))) if !text.as_str().is_empty() => {
                super::dictionary::selected_categorical_text(text, runtime, captured)
            }
            (Self::Text(Some(text)), None) if !text.as_str().is_empty() => Ok((*text).clone()),
            (Self::Characters(units), Some((runtime, captured))) if !units.is_empty() => {
                crate::call::argument_text::copy_chars_captured(units, runtime, captured)
            }
            (Self::Characters(units), None) if !units.is_empty() => {
                crate::call::argument_text::copy_chars(units, None)
            }
            _ => Err(invalid_argument(
                "nominal level labels must be nonempty and nonmissing",
            )),
        }
    }
}

fn invalid_queries() -> crate::RuntimeError {
    invalid_argument("nominal level labels must be a character vector or matrix, string array, or cell array of character vectors")
}
