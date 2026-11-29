use super::{invalid, FixFailure, Region, Row};
use crate::{
    builtins::table::table_from_columns, context::RuntimeContext, execution::RootedValue,
    BuiltinResult,
};
use runmat_value::{LogicalArray, StringArray, StringElement, Tensor, Value};

pub(super) fn table(
    runtime: &RuntimeContext,
    rows: &[Row<'_>],
    failures: &[Option<FixFailure>],
) -> BuiltinResult<RootedValue> {
    let _scope = runtime.enter();
    let column_shape = || vec![rows.len(), 1];
    let text = |select: for<'a> fn(Row<'a>) -> &'a str| {
        StringArray::new(
            rows.iter()
                .copied()
                .map(|row| select(row).to_owned())
                .collect(),
            column_shape(),
        )
        .map(Value::StringArray)
        .map_err(invalid)
    };
    let errors = |select: fn(&FixFailure) -> &str| {
        StringArray::from_elements_unbounded(
            failures
                .iter()
                .map(|value| match value {
                    Some(value) => StringElement::from(select(value)),
                    None => StringElement::Missing,
                })
                .collect(),
            column_shape(),
        )
        .map(Value::StringArray)
        .map_err(invalid)
    };
    let extent = |select: fn(Region) -> u64| {
        Tensor::new(
            rows.iter()
                .map(|row| row.region.map_or(f64::NAN, |region| select(region) as f64))
                .collect(),
            column_shape(),
        )
        .map(Value::Tensor)
        .map_err(invalid)
    };
    let success = LogicalArray::new(
        failures
            .iter()
            .map(|error| u8::from(error.is_none()))
            .collect(),
        column_shape(),
    )
    .map_err(invalid)?;
    let fields = [
        ("Success", Value::LogicalArray(success)),
        ("ErrorMessage", errors(|error| &error.message)?),
        ("FullFilename", text(|row| row.path)?),
        (
            "CheckID",
            crate::builtins::table::categorical_from_args(
                crate::call::FunctionArgumentView::from_slice(&[text(|row| row.check)?]),
            )?,
        ),
        ("LineStart", extent(|region| region.start_line)?),
        ("LineEnd", extent(|region| region.end_line)?),
        ("ColumnStart", extent(|region| region.start_column)?),
        ("ColumnEnd", extent(|region| region.inclusive_end_column)?),
        ("ErrorID", errors(|error| &error.id)?),
    ];
    let (names, columns) = fields
        .into_iter()
        .map(|(name, value)| (name.to_owned(), value))
        .unzip();
    RootedValue::in_context(table_from_columns(names, columns)?, runtime)
}
