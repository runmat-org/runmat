use super::*;

fn prefix() -> Vec<Value> {
    vec![
        Value::String("library".into()),
        Value::String("header".into()),
        Value::String("alias".into()),
    ]
}

#[test]
fn omitted_alias_has_no_load_trailer() {
    let arguments = vec![Value::from("library"), Value::from("header")];
    let (includes, headers) = parse_load_trailer(&arguments).unwrap();
    assert!(includes.is_empty());
    assert!(headers.is_empty());
}

#[test]
fn named_options_decode_once_and_positional_include_paths_remain_admitted() {
    let mut named = prefix();
    named.extend([
        Value::String("includePATH".into()),
        Value::String("inc".into()),
        Value::String("AddHeader".into()),
        Value::String("extra.h".into()),
    ]);
    let (includes, headers) = parse_load_trailer(&named).unwrap();
    assert_eq!(includes, vec![PathBuf::from("inc")]);
    assert_eq!(headers, vec![PathBuf::from("extra.h")]);

    let mut positional = prefix();
    positional.extend([
        Value::String("IncludePath".into()),
        Value::String("inc".into()),
        Value::String("other".into()),
    ]);
    let (includes, headers) = parse_load_trailer(&positional).unwrap();
    assert_eq!(
        includes,
        vec![
            PathBuf::from("IncludePath"),
            PathBuf::from("inc"),
            PathBuf::from("other")
        ]
    );
    assert!(headers.is_empty());
}

#[test]
fn admitted_named_option_with_invalid_value_keeps_invalid_call() {
    let mut named = prefix();
    named.extend([
        Value::String("AddHeader".into()),
        Value::output_list(Vec::new()),
    ]);
    let error = parse_load_trailer(&named).expect_err("invalid named value");
    assert_eq!(error.identifier(), Some("RunMat:Foreign:InvalidCall"));
}
