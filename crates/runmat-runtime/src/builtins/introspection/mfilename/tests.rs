use super::*;

fn char_row(text: &str) -> Value {
    Value::CharArray(runmat_value::CharArray::literal(text))
}

#[test]
fn mfilename_uses_source_context_name() {
    let _guard = crate::source_context::replace_current_source_context(
        Some("/tmp/demo_file.m"),
        Some("name = mfilename();"),
    );
    let value = dispatch_mfilename(Vec::new()).expect("mfilename succeeds");
    assert_eq!(value, char_row("demo_file"));
}

#[test]
fn mfilename_fullpath_strips_extension() {
    let _guard = crate::source_context::replace_current_source_context(
        Some("/tmp/demo_file.m"),
        Some("name = mfilename('fullpath');"),
    );
    let value = dispatch_mfilename(vec![Value::String("fullpath".to_string().into())])
        .expect("mfilename fullpath succeeds");
    assert_eq!(value, char_row("/tmp/demo_file"));
}

#[test]
fn mfilename_class_and_unknown_options_preserve_existing_modes() {
    let _guard = crate::source_context::replace_current_source_context(
        Some("/project/probe.m"),
        Some("name = mfilename();"),
    );
    assert_eq!(
        dispatch_mfilename(vec![Value::from("class")]).expect("class mode"),
        char_row(""),
    );
    assert_eq!(
        dispatch_mfilename(vec![Value::from("unsupported")]).expect("default mode"),
        char_row("probe"),
    );
    assert_eq!(
        dispatch_mfilename(vec![Value::Num(7.0)]).expect("non-text default mode"),
        char_row("probe"),
    );
    let error = dispatch_mfilename(vec![Value::from("class"), Value::from("fullpath")])
        .expect_err("two options");
    assert_eq!(error.identifier(), Some("RunMat:TooManyInputs"));
}

#[test]
fn mfilename_uses_lexical_file_while_nested_source_remains_distinct() {
    let runtime = crate::context::RuntimeContext::new(std::rc::Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ));
    let _runtime = runtime.enter();
    let outer = crate::source_context::lease_source_context_in_context(
        &runtime,
        "outer_file.m",
        Some(std::sync::Arc::from("/project/outer_file.m")),
        "value = eval('mfilename()');",
    )
    .expect("outer source identity");
    let _outer = crate::source_context::replace_current_source_id_in_context(
        &runtime,
        Some(outer.source_id()),
    );
    let nested = crate::source_context::lease_nested_source_context_in_context(
        &runtime,
        "<eval>",
        "mfilename()",
        Some(outer.source_id()),
    )
    .expect("nested source identity");
    let _nested = crate::source_context::replace_current_source_id_in_context(
        &runtime,
        Some(nested.source_id()),
    );

    let current = crate::source_context::current_source_info().expect("nested source active");
    assert_eq!(current.name.as_ref(), "<eval>");
    assert_eq!(current.text.as_ref(), "mfilename()");
    assert_eq!(
        dispatch_mfilename(Vec::new()).expect("mfilename succeeds"),
        char_row("outer_file")
    );
    assert_eq!(
        dispatch_mfilename(vec![Value::String("fullpath".to_string().into())])
            .expect("mfilename fullpath succeeds"),
        char_row("/project/outer_file")
    );
}
