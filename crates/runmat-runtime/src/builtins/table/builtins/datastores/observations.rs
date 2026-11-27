//! Whole-datastore observations for the training and prediction functions
//! that accept a datastore in place of arrays (`trainNetwork(imds,layers,
//! options)`, `classify(net,imds)`, `predict(net,imds)`).

use runmat_value::Value;

use super::{call, handle, snapshot, Kind};
use crate::{context::RuntimeContext, BuiltinResult};

/// The images of an image datastore stacked along the fourth dimension
/// (height × width × channels × observations), and its `Labels` when it has
/// any. Returns `None` for a value that is not an image datastore. Reading
/// does not move the datastore's position.
pub(crate) async fn image_observations(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    function: &'static str,
) -> BuiltinResult<Option<(Value, Option<Value>)>> {
    if super::kind_of(value) != Some(Kind::Image) {
        return Ok(None);
    }
    let (handle, _) = handle(value, function)?;
    let labels = snapshot(handle, function)?
        .property("Labels")
        .cloned()
        .filter(|labels| !matches!(labels, Value::Cell(cell) if cell.data().is_empty()));
    let images = call(runtime, "readall", std::slice::from_ref(value)).await?;
    let Value::Cell(images) = images else {
        return Err(super::fail(function, "readall did not return a cell array"));
    };
    let mut args = Vec::with_capacity(images.data().len() + 1);
    args.push(Value::Num(4.0));
    args.extend(images.data().iter().cloned());
    let stacked = call(runtime, "cat", &args).await?;
    Ok(Some((stacked, labels)))
}
