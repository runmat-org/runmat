use super::*;
use futures::executor::block_on;

fn translate(args: &[Value]) -> Value {
    crate::builtins::wasm_registry::register_all();
    block_on(crate::call_builtin_async("regexptranslate", args))
        .expect("regexptranslate")
        .value()
        .clone()
}

fn text(value: &Value) -> String {
    match value {
        Value::CharArray(chars) => chars.row_string().expect("char row"),
        other => panic!("expected a char row, got {other:?}"),
    }
}

#[test]
fn documented_examples_translate_as_matlab() {
    assert_eq!(
        text(&translate(&[char_row("escape"), char_row(r"\n")])),
        r"\\n"
    );
    assert_eq!(
        text(&translate(&[char_row("escape"), char_row("$0.02")])),
        r"\$0\.02"
    );
    assert_eq!(
        text(&translate(&[char_row("wildcard"), char_row("*.mat")])),
        r".*\.mat"
    );
    assert_eq!(
        text(&translate(&[char_row("wildcard"), char_row("file?.m")])),
        r"file.\.m"
    );
    assert_eq!(
        text(&translate(&[
            char_row("flexible"),
            char_row("Whose woods these\nare"),
            char_row(r"\s"),
        ])),
        r"Whose\swoods\sthese\sare"
    );
}

#[test]
fn output_keeps_the_class_of_the_text_and_rejects_unknown_operations() {
    let strings = Value::StringArray(
        runmat_value::StringArray::new(vec!["a.b".into(), "c*".into()], vec![1, 2]).unwrap(),
    );
    let Value::StringArray(out) = translate(&[Value::from("escape"), strings]) else {
        panic!("escape of a string array returns a string array");
    };
    let texts: Vec<_> = out
        .data()
        .iter()
        .map(|element| element.as_str().unwrap_or_default().to_string())
        .collect();
    assert_eq!(texts, [r"a\.b", r"c\*"]);
    crate::builtins::wasm_registry::register_all();
    let error = block_on(crate::call_builtin_async(
        "regexptranslate",
        &[char_row("lower"), char_row("x")],
    ))
    .expect_err("unknown operation");
    assert_eq!(
        error.identifier(),
        Some("MATLAB:regexptranslate:InvalidOperation")
    );
}
