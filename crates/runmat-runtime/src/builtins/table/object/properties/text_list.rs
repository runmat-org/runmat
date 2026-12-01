//! Properties text lists (VariableNames, RowNames, DimensionNames,
//! VariableUnits, VariableDescriptions) are cell arrays of character vectors,
//! as the R2026a table and timetable Properties pages specify. Writers build
//! them here; every reader goes through [`TextList`], which also accepts the
//! string-array and character-row forms a caller may assign.
use super::*;
use crate::context::host_allocation::{HostAllocationPolicy, HostAllocationReceipt};
use crate::context::RuntimeContext;
use crate::execution::RootedValue;
use runmat_value::{CharArray, Utf16CodeUnit};

/// Build a cell array of character vectors of `shape`. An empty text is
/// 0x0, the shape of the `''` literal, so `isequal` with an authored
/// `{'m', ''}` holds.
pub(in crate::builtins::table) fn text_list_cell<'t>(
    runtime: Option<&RuntimeContext>,
    shape: [usize; 2],
    text: impl Fn(usize) -> BuiltinResult<std::borrow::Cow<'t, str>>,
) -> BuiltinResult<RootedValue> {
    use crate::indexing::plan::admission;
    let managed = HostAllocationReceipt::policy(runtime).map_err(|cause| {
        crate::context::host_allocation::host_allocation_runtime_error(
            runtime,
            "RunMat:table:HostAllocation",
            "Properties text list admission failed",
            cause,
        )
    })? == HostAllocationPolicy::Managed;
    let count = shape[0]
        .checked_mul(shape[1])
        .ok_or_else(|| invalid_variable("table: Properties text list is too large"))?;
    let owner = admission::Owner::new(runtime)?;
    let slots = admission::array(runtime, count, |index| {
        let text = text(index)?;
        let len = text.encode_utf16().count();
        let mut units = text.encode_utf16().map(Utf16CodeUnit::from_raw);
        let data = admission::array(runtime, len, |_| {
            units
                .next()
                .ok_or_else(|| invalid_variable("table: Properties text changed length"))
        })?;
        let char_shape = admission::shape(runtime, 2, |axis| {
            Ok(match (axis, len) {
                (_, 0) => 0,
                (0, _) => 1,
                _ => len,
            })
        })?;
        let chars = if managed {
            CharArray::from_admitted(data, char_shape)
        } else {
            CharArray::from_shared_storage(data, char_shape)
        }
        .map_err(invalid_variable)?;
        Ok(Value::CharArray(chars))
    })?;
    let cell_shape = admission::shape(runtime, 2, |axis| Ok(shape[axis]))?;
    let cell = if managed {
        CellArray::from_admitted(slots, cell_shape)
    } else {
        CellArray::from_shared_storage(slots, cell_shape)
    }
    .map_err(invalid_variable)?;
    owner.check()?;
    RootedValue::in_optional_context(Value::Cell(cell), runtime)
}

/// `''` (0x0) for an empty Description.
pub(in crate::builtins::table) fn empty_character_vector(
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<Value> {
    use crate::indexing::plan::admission;
    let managed = HostAllocationReceipt::policy(runtime).map_err(|cause| {
        crate::context::host_allocation::host_allocation_runtime_error(
            runtime,
            "RunMat:table:HostAllocation",
            "Properties text admission failed",
            cause,
        )
    })? == HostAllocationPolicy::Managed;
    let data = admission::array(runtime, 0, |_| Ok(Utf16CodeUnit::from_raw(0)))?;
    let shape = admission::shape(runtime, 2, |_| Ok(0))?;
    if managed {
        CharArray::from_admitted(data, shape)
    } else {
        CharArray::from_shared_storage(data, shape)
    }
    .map(Value::CharArray)
    .map_err(invalid_variable)
}

/// Build a text list from owned names.
pub(in crate::builtins::table) fn text_list_from_names(
    runtime: Option<&RuntimeContext>,
    shape: [usize; 2],
    names: &[String],
) -> BuiltinResult<RootedValue> {
    text_list_cell(runtime, shape, |index| {
        names
            .get(index)
            .map(|name| std::borrow::Cow::Borrowed(name.as_str()))
            .ok_or_else(|| invalid_variable("table: Properties text list changed length"))
    })
}

/// RowNames for a table another family builds (an Nx1 cell array of
/// character vectors, or `{}` for no names).
pub(crate) fn table_row_names_value(
    runtime: Option<&RuntimeContext>,
    names: &[String],
) -> BuiltinResult<Value> {
    let shape = if names.is_empty() {
        [0, 0]
    } else {
        [names.len(), 1]
    };
    Ok(text_list_from_names(runtime, shape, names)?
        .into_value_and_lease()
        .0)
}

/// Build per-variable metadata (VariableUnits, VariableDescriptions). MATLAB
/// stores `{}` until some variable has nonempty text; then the list has one
/// entry per variable.
pub(in crate::builtins::table) fn variable_metadata_cell(
    runtime: Option<&RuntimeContext>,
    texts: &[String],
) -> BuiltinResult<RootedValue> {
    if texts.iter().all(String::is_empty) {
        text_list_from_names(runtime, [0, 0], &[])
    } else {
        text_list_from_names(runtime, [1, texts.len()], texts)
    }
}

/// Borrowed read access to a Properties text list in any accepted form.
#[derive(Clone, Copy)]
pub(in crate::builtins::table) enum TextList<'a> {
    Cell(&'a CellArray),
    Strings(&'a StringArray),
    Chars(&'a CharArray),
    Scalar(&'a runmat_value::StringElement),
}

impl<'a> TextList<'a> {
    /// Accept a cell array of character vectors or string scalars, a string
    /// array, a string scalar or a character row (a single entry). Other
    /// values are not text lists.
    pub(in crate::builtins::table) fn read(value: &'a Value) -> Option<Self> {
        match value {
            Value::Cell(cell) => Some(Self::Cell(cell)),
            Value::StringArray(array) => Some(Self::Strings(array)),
            Value::CharArray(chars) if chars.rows <= 1 => Some(Self::Chars(chars)),
            Value::String(text) => Some(Self::Scalar(text)),
            _ => None,
        }
    }

    pub(in crate::builtins::table) fn len(&self) -> usize {
        match self {
            Self::Cell(cell) => cell.data().len(),
            Self::Strings(array) => array.data().len(),
            Self::Chars(chars) if chars.data().is_empty() && chars.cols == 0 && chars.rows == 0 => {
                0
            }
            Self::Chars(_) | Self::Scalar(_) => 1,
        }
    }

    pub(in crate::builtins::table) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(in crate::builtins::table) fn shape(&self) -> [usize; 2] {
        let dims = |shape: &[usize]| {
            [
                shape.first().copied().unwrap_or(0),
                shape.get(1).copied().unwrap_or(1),
            ]
        };
        match self {
            Self::Cell(cell) => dims(cell.shape.as_slice()),
            Self::Strings(array) => dims(array.shape()),
            _ => [1, self.len()],
        }
    }

    /// Entry `index` in column-major order. Missing strings and non-text
    /// cells are errors.
    pub(in crate::builtins::table) fn text(&self, index: usize) -> BuiltinResult<String> {
        let missing = || invalid_variable("table: Properties text list entry is missing");
        match self {
            Self::Cell(cell) => match cell.get_column_major(index).ok_or_else(missing)? {
                Value::CharArray(chars) if chars.rows <= 1 => {
                    runmat_value::decode_utf16_code_units(chars.data())
                        .map_err(|error| invalid_variable(error.to_string()))
                }
                Value::String(text) => text.as_str().map(str::to_owned).ok_or_else(missing),
                _ => Err(invalid_variable(
                    "table: Properties text lists must contain character vectors or strings",
                )),
            },
            Self::Strings(array) => array
                .data()
                .get(index)
                .and_then(|text| text.as_str())
                .map(str::to_owned)
                .ok_or_else(missing),
            Self::Chars(chars) if index == 0 => runmat_value::decode_utf16_code_units(chars.data())
                .map_err(|error| invalid_variable(error.to_string())),
            Self::Scalar(text) if index == 0 => {
                text.as_str().map(str::to_owned).ok_or_else(missing)
            }
            _ => Err(missing()),
        }
    }

    /// Whether entry `index` is exactly `expected`, without decoding into a
    /// new owner.
    pub(in crate::builtins::table) fn matches(&self, index: usize, expected: &str) -> bool {
        let units = |data: &[Utf16CodeUnit]| {
            data.iter()
                .map(|unit| unit.raw())
                .eq(expected.encode_utf16())
        };
        match self {
            Self::Cell(cell) => match cell.get_column_major(index) {
                Some(Value::CharArray(chars)) if chars.rows <= 1 => units(chars.data()),
                Some(Value::String(text)) => text.as_str() == Some(expected),
                _ => false,
            },
            Self::Strings(array) => {
                array.data().get(index).and_then(|text| text.as_str()) == Some(expected)
            }
            Self::Chars(chars) => index == 0 && units(chars.data()),
            Self::Scalar(text) => index == 0 && text.as_str() == Some(expected),
        }
    }

    pub(in crate::builtins::table) fn texts(&self) -> BuiltinResult<Vec<String>> {
        (0..self.len()).map(|index| self.text(index)).collect()
    }
}

/// Read a stored or assigned text list field into owned names.
pub(in crate::builtins::table) fn text_list_names(
    value: &Value,
    what: &str,
) -> BuiltinResult<Vec<String>> {
    TextList::read(value)
        .ok_or_else(|| {
            invalid_variable(format!(
                "table: {what} must be a cell array of character vectors or a string array"
            ))
        })?
        .texts()
}

/// Test view of a stored text list: its entries and its 2-D shape.
#[cfg(test)]
pub(crate) fn text_list_strings(value: &Value) -> (Vec<String>, [usize; 2]) {
    let list = TextList::read(value).expect("Properties text list");
    (list.texts().expect("text entries"), list.shape())
}

/// Test fixture: the stored form of a text list.
#[cfg(test)]
pub(crate) fn cellstr_value(names: &[&str], shape: [usize; 2]) -> Value {
    let names: Vec<String> = names.iter().map(|name| (*name).to_owned()).collect();
    text_list_from_names(None, shape, &names)
        .expect("cellstr fixture")
        .into_value_and_lease()
        .0
}
