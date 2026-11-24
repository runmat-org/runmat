//! Missing string elements have no text to search. extract returns
//! `<missing>` in every match column of a missing element's row: a missing
//! element does not constrain the common match count, and an input whose
//! elements are all missing yields one column.
use super::*;

pub(super) async fn extract(
    runtime: Option<&RuntimeContext>,
    subject: &Value,
    selector: &Value,
) -> BuiltinResult<Option<Value>> {
    let array = match subject {
        Value::String(element) if element.is_missing() => {
            return Ok(Some(Value::String(StringElement::missing())))
        }
        Value::StringArray(array) if array.data().iter().any(StringElement::is_missing) => array,
        _ => return Ok(None),
    };
    require_unbounded_workspace(
        runtime,
        NAME,
        "extraction from missing text requires an unbounded workspace",
    )?;
    let total = array.data().len();
    let present: Vec<usize> = (0..total)
        .filter(|&index| !array.data()[index].is_missing())
        .collect();
    let (width, matches) = if present.is_empty() {
        (1, Vec::new())
    } else {
        let column = StringArray::from_elements_unbounded(
            present
                .iter()
                .map(|&index| array.data()[index].clone())
                .collect(),
            vec![present.len(), 1],
        )
        .map_err(|detail| invalid(&detail))?;
        let result = Box::pin(extract_materialized(
            runtime,
            &Value::StringArray(column),
            selector,
        ))
        .await?;
        let matches = match result {
            Value::StringArray(result) => result.data().to_vec(),
            Value::String(element) => vec![element],
            _ => return Err(invalid("string extraction returned a non-string result")),
        };
        (matches.len() / present.len(), matches)
    };
    let size = total
        .checked_mul(width)
        .ok_or_else(|| invalid("match array size exceeds platform limits"))?;
    let mut output = vec![StringElement::missing(); size];
    for (row, &index) in present.iter().enumerate() {
        for column in 0..width {
            output[column * total + index] = matches[column * present.len() + row].clone();
        }
    }
    let shape = literal::ResultShape::from_source(array.shape(), total, width, false).to_vec();
    StringArray::from_elements_unbounded(output, shape)
        .map(|result| Some(Value::StringArray(result)))
        .map_err(|detail| invalid(&detail))
}
