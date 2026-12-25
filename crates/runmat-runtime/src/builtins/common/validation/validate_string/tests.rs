use super::*;
use runmat_value::StringArray;

fn strings(values: &[&str]) -> Value {
    Value::StringArray(
        StringArray::new(
            values.iter().map(|value| value.to_string()).collect(),
            vec![1, values.len()],
        )
        .unwrap(),
    )
}

fn call(args: Vec<Value>) -> BuiltinResult<Value> {
    let args = crate::execution::RootedValues::new(args).unwrap().into();
    futures::executor::block_on(evaluate(args))
}

/// The page's "Validate Text" examples.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn page_matching_examples() {
    let valid = strings(&["wind", "wonder", "when"]);
    let matched = call(vec![Value::string("wind"), valid.clone()]).unwrap();
    assert_eq!(matched, Value::string("wind"));
    let matched = call(vec![Value::string("WON"), valid]).unwrap();
    assert_eq!(matched, Value::string("wonder"));
    let error = call(vec![
        Value::string("show"),
        strings(&["showcase", "show up", "showtimes"]),
    ])
    .unwrap_err();
    assert_eq!(
            error.message(),
            "Expected input to match one of these values:\n\n'showcase', 'show up', 'showtimes'\n\nThe input, show, matched more than one valid value."
        );
    assert_eq!(error.identifier(), Some("MATLAB:ambiguousStringChoice"));
    let matched = call(vec![
        Value::string("rig"),
        strings(&["righteously", "right", "righteous"]),
    ])
    .unwrap();
    assert_eq!(matched, Value::string("right"));
}
