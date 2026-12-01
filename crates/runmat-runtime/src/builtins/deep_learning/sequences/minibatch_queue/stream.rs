//! A custom datastore that is not subsettable is read as a stream: the queue
//! calls the datastore's `read` only when it needs more observations for a
//! mini-batch, and keeps the observations of a read that a mini-batch did not
//! use (`_Pending`, one row per observation) for the next one. `reset`
//! resets the datastore. Shuffling and partitioning need random access to
//! observations, which only a subsettable datastore provides.

use runmat_value::Value;

use crate::{
    builtins::table::builtins::datastores::{self, custom},
    context::RuntimeContext,
    BuiltinResult,
};

use super::fail;

/// The stored pending observations as a cell array, one row each.
pub(super) fn rows_value(rows: Vec<Vec<Value>>) -> BuiltinResult<Value> {
    let count = rows.len();
    let width = rows.first().map_or(0, Vec::len);
    datastores::cell(rows.into_iter().flatten().collect(), count, width)
}

/// The pending observations stored in `value`.
pub(super) fn value_rows(
    value: Option<&Value>,
    function: &'static str,
) -> BuiltinResult<Vec<Vec<Value>>> {
    match value {
        Some(Value::Cell(cells)) => {
            let data = cells.data();
            Ok((0..cells.rows)
                .map(|row| data[row * cells.cols..(row + 1) * cells.cols].to_vec())
                .collect())
        }
        _ => Err(fail(
            function,
            "queue has invalid pending observation storage",
        )),
    }
}

/// Reads from the datastore until `rows` holds `want` observations or the
/// datastore has no more data.
pub(super) async fn fill(
    runtime: Option<&RuntimeContext>,
    ds: &Value,
    rows: &mut Vec<Vec<Value>>,
    want: usize,
    function: &'static str,
) -> BuiltinResult<()> {
    while rows.len() < want && custom::has_data(runtime, ds).await? {
        let read = custom::read_rows(runtime, ds, function).await?;
        if let (Some(first), Some(next)) = (rows.first(), read.first()) {
            if first.len() != next.len() {
                return Err(fail(
                    function,
                    "every read of the custom datastore must return the same number of variables",
                ));
            }
        }
        rows.extend(read);
    }
    Ok(())
}
