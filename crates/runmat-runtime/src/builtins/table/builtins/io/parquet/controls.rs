use super::{invalid, scalar_text, BuiltinResult, Value};
use crate::call::FunctionArgumentView;
use parquet::basic::Compression;
use parquet::file::properties::WriterVersion;
use runmat_builtins::ParquetWriteControl;
use runmat_value::NumericScalar;
use std::collections::HashSet;
use std::num::NonZeroUsize;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Encoding {
    Auto,
    Dictionary,
    Plain,
}

pub(super) enum RowGroups {
    Uniform(NonZeroUsize),
    Exact(Vec<usize>),
}

pub(super) struct Options {
    pub names: Vec<String>,
    pub compression: Vec<Compression>,
    pub encoding: Vec<Encoding>,
    pub groups: RowGroups,
    pub version: WriterVersion,
}

impl Options {
    pub(super) fn parse(
        args: FunctionArgumentView<'_>,
        mut names: Vec<String>,
        rows: usize,
    ) -> BuiltinResult<Self> {
        if !args.len().is_multiple_of(2) {
            return Err(invalid("name-value options must be paired"));
        }
        let columns = names.len();
        let mut compression = vec![Compression::SNAPPY; columns];
        let mut encoding = vec![Encoding::Auto; columns];
        let mut groups = RowGroups::Uniform(NonZeroUsize::new(67_108_864).unwrap());
        let mut version = WriterVersion::PARQUET_2_0;
        for pair in args.chunks_exact(2) {
            let option = text(&pair[0], "option name")?;
            let value = &pair[1];
            match ParquetWriteControl::parse(&option) {
                Some(ParquetWriteControl::VariableNames) => {
                    names = text_list(value, "VariableNames", false)?;
                    if names.len() != columns {
                        return Err(invalid("VariableNames must name every table variable"));
                    }
                    validate_names(&names)?;
                }
                Some(ParquetWriteControl::VariableCompression) => {
                    compression = per_column(value, "VariableCompression", columns, |name| {
                        match name.to_ascii_lowercase().as_str() {
                            "snappy" => Some(Compression::SNAPPY),
                            "brotli" => Some(Compression::BROTLI(Default::default())),
                            "zstd" => Some(Compression::ZSTD(Default::default())),
                            "gzip" => Some(Compression::GZIP(Default::default())),
                            "uncompressed" => Some(Compression::UNCOMPRESSED),
                            _ => None,
                        }
                    })?;
                }
                Some(ParquetWriteControl::VariableEncoding) => {
                    encoding = per_column(value, "VariableEncoding", columns, |name| {
                        match name.to_ascii_lowercase().as_str() {
                            "auto" => Some(Encoding::Auto),
                            "dictionary" => Some(Encoding::Dictionary),
                            "plain" => Some(Encoding::Plain),
                            _ => None,
                        }
                    })?;
                }
                Some(ParquetWriteControl::RowGroupHeights) => {
                    groups = group_heights(value, rows)?;
                }
                Some(ParquetWriteControl::Version) => {
                    version = match text(value, "Version")?.as_str() {
                        "1.0" => WriterVersion::PARQUET_1_0,
                        "2.0" => WriterVersion::PARQUET_2_0,
                        _ => return Err(invalid("Version must be '1.0' or '2.0'")),
                    };
                }
                None => return Err(invalid(format!("unsupported option '{option}'"))),
            }
        }
        validate_names(&names)?;
        Ok(Self {
            names,
            compression,
            encoding,
            groups,
            version,
        })
    }
}

fn text(value: &Value, what: &str) -> BuiltinResult<String> {
    scalar_text(value, what).map_err(|error| invalid(error.message()))
}

fn text_list(value: &Value, what: &str, require_vector: bool) -> BuiltinResult<Vec<String>> {
    match value {
        Value::StringArray(array) if !require_vector || vector(array.shape()) => array
            .data()
            .iter()
            .map(|element| {
                element
                    .as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| invalid(format!("{what} cannot contain missing strings")))
            })
            .collect(),
        Value::Cell(cell) if !require_vector || vector(&cell.shape) => cell
            .data()
            .iter()
            .map(|element| {
                if !matches!(element, Value::CharArray(_)) {
                    return Err(invalid(format!(
                        "{what} cells must contain character vectors"
                    )));
                }
                text(element, what)
            })
            .collect(),
        value => text(value, what).map(|value| vec![value]),
    }
}

fn validate_names(names: &[String]) -> BuiltinResult<()> {
    let mut unique = HashSet::new();
    if names
        .iter()
        .any(|name| name.is_empty() || !unique.insert(name.as_str()))
    {
        return Err(invalid(
            "Parquet variable names must be nonempty and unique",
        ));
    }
    Ok(())
}

fn per_column<T: Clone>(
    value: &Value,
    what: &str,
    columns: usize,
    parse: impl Fn(&str) -> Option<T>,
) -> BuiltinResult<Vec<T>> {
    let labels = text_list(value, what, true)?;
    let mut values = labels
        .iter()
        .map(|name| {
            parse(name).ok_or_else(|| invalid(format!("unsupported {what} value '{name}'")))
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    if values.len() == 1 {
        let only = values.pop().unwrap();
        return Ok(vec![only; columns]);
    }
    if values.len() != columns {
        return Err(invalid(format!(
            "{what} must be scalar or match the table width"
        )));
    }
    Ok(values)
}

fn vector(shape: &[usize]) -> bool {
    shape.iter().skip(2).all(|&extent| extent == 1)
        && shape.iter().take(2).filter(|&&extent| extent > 1).count() <= 1
}

fn group_heights(value: &Value, rows: usize) -> BuiltinResult<RowGroups> {
    let invalid_geometry =
        || invalid("RowGroupHeights must be a nonnegative integer scalar or vector");
    let heights = match value {
        Value::Num(number) => {
            vec![exact_height(NumericScalar::F64(*number)).ok_or_else(invalid_geometry)?]
        }
        Value::Int(number) => {
            vec![exact_height(number.clone().into()).ok_or_else(invalid_geometry)?]
        }
        Value::Tensor(array) if vector(array.shape()) && !array.is_empty() => (0..array.len())
            .map(|index| {
                array
                    .numeric_value_at(index)
                    .and_then(exact_height)
                    .ok_or_else(invalid_geometry)
            })
            .collect::<BuiltinResult<Vec<_>>>()?,
        _ => return Err(invalid_geometry()),
    };
    if let [height] = heights.as_slice() {
        if let Some(nonzero) = NonZeroUsize::new(*height) {
            return Ok(RowGroups::Uniform(nonzero));
        }
    }
    if heights
        .iter()
        .try_fold(0usize, |total, &height| total.checked_add(height))
        != Some(rows)
    {
        return Err(invalid(
            "explicit RowGroupHeights must sum to the table height",
        ));
    }
    // ArrowWriter's flush omits empty groups. Reject instead of writing
    // a file whose row-group numbering differs from the caller's layout.
    if heights.contains(&0) && rows != 0 {
        return Err(invalid(
            "the current Parquet writer cannot emit explicit empty row groups",
        ));
    }
    Ok(RowGroups::Exact(heights))
}

fn exact_height(value: NumericScalar) -> Option<usize> {
    match value {
        NumericScalar::F32(value) => exact_height(NumericScalar::F64(value as f64)),
        NumericScalar::F64(value)
            if value >= 0.0 && value < u64::MAX as f64 && value.fract() == 0.0 =>
        {
            usize::try_from(value as u64).ok()
        }
        value => usize::try_from(value.into_int_value()?.try_to_u64()?).ok(),
    }
}
