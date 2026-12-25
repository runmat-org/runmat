use super::*;
use runmat_builtins::BuiltinIntegerAuditKind;

fn string_value(value: Value) -> String {
    match value {
        Value::String(text) => text.as_str().expect("nonmissing test text").to_owned(),
        other => panic!("expected string, got {other:?}"),
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn extracts_text_from_scalar_html() {
    let html = Value::String(
        "<html><body><h1>THE SONNETS</h1><p>by William Shakespeare</p></body></html>"
            .to_string()
            .into(),
    );
    let out = futures::executor::block_on(extract_html_text_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![html]),
    ))
    .expect("extract");
    assert_eq!(string_value(out), "THE SONNETS\n\nby William Shakespeare");
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn extraction_preserves_string_array_shape() {
    let input = StringArray::new(
        vec![
            "<p>alpha</p>".to_string(),
            "<div>beta&nbsp;two</div>".to_string(),
        ],
        vec![1, 2],
    )
    .unwrap();
    let out = futures::executor::block_on(extract_html_text_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![Value::StringArray(input)]),
    ))
    .expect("extract");
    let Value::StringArray(array) = out else {
        panic!("expected string array");
    };
    assert_eq!(array.shape, vec![1, 2]);
    assert_eq!(array.data(), vec!["alpha", "beta two"]);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn all_text_skips_scripts_and_styles() {
    let html = Value::String(
        "<body><style>.x{}</style><p>visible</p><script>hidden()</script><span>tail</span></body>"
            .to_string()
            .into(),
    );
    let out = futures::executor::block_on(extract_html_text_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            html,
            Value::String("ExtractionMethod".to_string().into()),
            Value::String("all-text".to_string().into()),
        ]),
    ))
    .expect("extract");
    assert_eq!(string_value(out), "visible tail");
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn quoted_attribute_gt_does_not_end_tag() {
    let html = Value::String("<p title=\"1 > 0\">ok &amp; done</p>".to_string().into());
    let out = futures::executor::block_on(extract_html_text_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![html]),
    ))
    .expect("extract");
    assert_eq!(string_value(out), "ok & done");
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn extraction_accepts_cell_array_of_text() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let cell = CellArray::new(
        vec![
            Value::String("<p>first</p>".to_string().into()),
            Value::String("<p>second</p>".to_string().into()),
        ],
        2,
        1,
    )
    .unwrap();
    let out = futures::executor::block_on(extract_html_text_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Cell(cell)]),
    ))
    .expect("extract");
    let Value::StringArray(array) = out else {
        panic!("expected string array");
    };
    assert_eq!(array.shape, vec![2, 1]);
    assert_eq!(array.data(), vec!["first", "second"]);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn html_tree_returns_object_with_core_properties() {
    let tree = futures::executor::block_on(html_tree_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![Value::String(
            "<html><body><p class='lead'>RunMat</p></body></html>"
                .to_string()
                .into(),
        )]),
    ))
    .expect("tree");
    let Value::Object(object) = tree else {
        panic!("expected object");
    };
    assert!(object.class_name().is(HTML_TREE_CLASS));
    assert_eq!(
        object.properties().get("Name"),
        Some(&Value::String("HTML".to_string().into()))
    );
    assert_eq!(
        object.properties().get("Text"),
        Some(&Value::String("RunMat".to_string().into()))
    );
    assert!(matches!(
        object.properties().get("Children"),
        Some(Value::Cell(_))
    ));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn html_tree_preserves_array_shape_as_cell_of_objects() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let input = StringArray::new(
        vec!["<p>one</p>".to_string(), "<p>two</p>".to_string()],
        vec![1, 2],
    )
    .unwrap();
    let out = futures::executor::block_on(html_tree_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![Value::StringArray(input)]),
    ))
    .expect("tree");
    let Value::Cell(cell) = out else {
        panic!("expected cell");
    };
    assert_eq!(cell.shape, vec![1, 2]);
    assert!(cell
        .data()
        .iter()
        .all(|value| matches!(value, Value::Object(object) if object.is_class(HTML_TREE_CLASS))));
}

#[test]
fn html_tree_rejects_numeric_and_resident_inputs_before_gather() {
    let numeric = futures::executor::block_on(html_tree_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(1.0)]),
    ))
    .expect_err("numeric input must reject");
    assert_eq!(numeric.identifier(), Some("RunMat:html:InvalidInput"));

    let resident = Value::GpuTensor(
        runmat_accelerate_api::test_support::TestAllocationOwner::new()
            .allocate_zeroed(
                vec![1, 1],
                runmat_accelerate_api::NumericElementType::F64,
                runmat_accelerate_api::GpuTensorStorage::Real,
            )
            .expect("resident numeric admission fixture")
            .handle,
    );
    let resident = futures::executor::block_on(html_tree_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![resident]),
    ))
    .expect_err("resident input must reject before provider access");
    assert_eq!(resident.identifier(), Some("RunMat:html:InvalidInput"));
    assert_eq!(
        HTML_TREE_INTEGER_AUDIT.kind,
        BuiltinIntegerAuditKind::NotApplicable
    );
}

#[test]
fn html_tree_truthfully_gates_runmat_cell_container_and_broad_cell_forms() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    let input = StringArray::new(
        vec!["<p>one</p>".to_string(), "<p>two</p>".to_string()],
        vec![1, 2],
    )
    .unwrap();
    let array = futures::executor::block_on(html_tree_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![Value::StringArray(input)]),
    ))
    .expect_err("cell object-array representation is gated");
    assert_eq!(
        array.identifier(),
        Some("RunMat:compatibility:HtmlTreeCellObjectArrayExtension")
    );

    let broad = Value::Cell(CellArray::new(vec![Value::from("<p>x</p>")], 1, 1).unwrap());
    let broad = futures::executor::block_on(html_tree_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![broad]),
    ))
    .expect_err("string-valued cell is gated");
    assert_eq!(
        broad.identifier(),
        Some("RunMat:compatibility:HtmlTreeBroadCellExtension")
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn extracts_from_html_tree_object() {
    let tree = futures::executor::block_on(html_tree_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![Value::String(
            "<article><h2>Title</h2><p>Body &amp; tail</p></article>"
                .to_string()
                .into(),
        )]),
    ))
    .expect("tree");
    let out = futures::executor::block_on(extract_html_text_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![tree]),
    ))
    .expect("extract");
    assert_eq!(string_value(out), "Title\n\nBody & tail");
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn find_element_supports_common_selectors_and_attribute_reads() {
    let tree = futures::executor::block_on(html_tree_builtin(None, crate::builtins::common::test_support::builtin_arguments(vec![Value::String(
            "<div><a id='home' class='nav primary' href='/home'>Home</a><a class='nav'>Docs</a><p data-kind='lead'>Lead</p></div>"
                .to_string().into(),
        )])))
        .expect("tree");
    let links = futures::executor::block_on(find_element_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            tree.clone(),
            Value::String("a.nav".to_string().into()),
        ]),
    ))
    .expect("find links");
    let Value::Cell(link_cell) = links else {
        panic!("expected cell of htmlTree objects");
    };
    assert_eq!(link_cell.shape, vec![2, 1]);

    let link_text = futures::executor::block_on(extract_html_text_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Cell(
            link_cell.clone(),
        )]),
    ))
    .expect("extract link text");
    let Value::StringArray(link_text) = link_text else {
        panic!("expected string array");
    };
    assert_eq!(link_text.shape, vec![2, 1]);
    assert_eq!(link_text.data(), vec!["Home", "Docs"]);

    let hrefs = futures::executor::block_on(get_attribute_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Cell(link_cell),
            Value::String("href".to_string().into()),
        ]),
    ))
    .expect("hrefs");
    let Value::StringArray(hrefs) = hrefs else {
        panic!("expected string array");
    };
    assert_eq!(hrefs.shape, vec![2, 1]);
    assert_eq!(
        hrefs.data(),
        &[
            runmat_value::StringElement::text("/home"),
            runmat_value::StringElement::Missing
        ]
    );

    let lead = futures::executor::block_on(find_element_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            tree.clone(),
            Value::String("[data-kind=lead]".to_string().into()),
        ]),
    ))
    .expect("find attr");
    let Value::Cell(lead) = lead else {
        panic!("expected cell");
    };
    assert_eq!(lead.shape, vec![1, 1]);

    let home = futures::executor::block_on(find_element_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            tree,
            Value::String("#home".to_string().into()),
        ]),
    ))
    .expect("find id");
    let Value::Cell(home) = home else {
        panic!("expected cell");
    };
    assert_eq!(home.shape, vec![1, 1]);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn find_element_supports_combinators_empty_not_empty_and_groups() {
    let tree = futures::executor::block_on(html_tree_builtin(None, crate::builtins::common::test_support::builtin_arguments(vec![Value::String(
            "<section><h1>Title</h1>\n<p class='lead'>Lead</p><label></label><label>Name</label></section>"
                .to_string().into(),
        )])))
        .expect("tree");
    let adjacent = futures::executor::block_on(find_element_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            tree.clone(),
            Value::String("h1 + p".to_string().into()),
        ]),
    ))
    .expect("adjacent");
    let Value::Cell(adjacent) = adjacent else {
        panic!("expected cell");
    };
    assert_eq!(adjacent.shape, vec![1, 1]);

    let child = futures::executor::block_on(find_element_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            tree.clone(),
            Value::String("section > p.lead".to_string().into()),
        ]),
    ))
    .expect("child");
    let Value::Cell(child) = child else {
        panic!("expected cell");
    };
    assert_eq!(child.shape, vec![1, 1]);

    let empty = futures::executor::block_on(find_element_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            tree.clone(),
            Value::String("label:empty".to_string().into()),
        ]),
    ))
    .expect("empty");
    let Value::Cell(empty) = empty else {
        panic!("expected cell");
    };
    assert_eq!(empty.shape, vec![1, 1]);

    let not_empty = futures::executor::block_on(find_element_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            tree,
            Value::String("label:not(:empty), h1".to_string().into()),
        ]),
    ))
    .expect("not empty");
    let Value::Cell(not_empty) = not_empty else {
        panic!("expected cell");
    };
    assert_eq!(not_empty.shape, vec![2, 1]);
    let text = futures::executor::block_on(extract_html_text_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Cell(not_empty)]),
    ))
    .expect("extract group order");
    let Value::StringArray(text) = text else {
        panic!("expected string array");
    };
    assert_eq!(text.data(), vec!["Title", "Name"]);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn get_attribute_returns_missing_for_absent_scalar_attribute() {
    let tree = futures::executor::block_on(html_tree_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![Value::String(
            "<a href='/home' data-literal='<missing>'>Home</a>"
                .to_string()
                .into(),
        )]),
    ))
    .expect("tree");
    let out = futures::executor::block_on(get_attribute_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            tree.clone(),
            Value::String("title".to_string().into()),
        ]),
    ))
    .expect("attribute");
    assert_eq!(out, Value::String(runmat_value::StringElement::Missing));
    let literal = futures::executor::block_on(get_attribute_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            tree,
            Value::string("data-literal"),
        ]),
    ))
    .expect("literal attribute");
    assert_eq!(literal, Value::String("<missing>".into()));
}

#[test]
fn get_attribute_accepts_scalar_cell_character_attribute_name() {
    let tree = futures::executor::block_on(html_tree_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![Value::String(
            "<a href='/home'>Home</a>".to_string().into(),
        )]),
    ))
    .expect("tree");
    let attr = Value::Cell(
        CellArray::new(
            vec![Value::CharArray(runmat_value::CharArray::new_row("href"))],
            1,
            1,
        )
        .expect("scalar cell attribute"),
    );
    let out = futures::executor::block_on(get_attribute_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![tree, attr]),
    ))
    .expect("attribute");
    assert_eq!(string_value(out), "/home");
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn find_element_handles_quoted_attribute_selectors_and_empty_results() {
    let tree = futures::executor::block_on(html_tree_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![Value::String(
            "<div><p data-kind=\"lead item\">Lead</p></div>"
                .to_string()
                .into(),
        )]),
    ))
    .expect("tree");
    let quoted = futures::executor::block_on(find_element_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            tree.clone(),
            Value::String("p[data-kind=\"lead item\"]".to_string().into()),
        ]),
    ))
    .expect("quoted attribute selector");
    let Value::Cell(quoted) = quoted else {
        panic!("expected cell");
    };
    assert_eq!(quoted.shape, vec![1, 1]);

    let missing = futures::executor::block_on(find_element_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            tree,
            Value::String("span.unknown".to_string().into()),
        ]),
    ))
    .expect("empty result");
    let Value::Cell(missing) = missing else {
        panic!("expected cell");
    };
    assert_eq!(missing.shape, vec![0, 1]);
    assert!(missing.data().is_empty());
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn find_element_supports_css_attribute_operator_selectors() {
    let tree = futures::executor::block_on(html_tree_builtin(None, crate::builtins::common::test_support::builtin_arguments(vec![Value::String(
            "<div><a href='manual.pdf' hreflang='en-US' rel='tag external' data-code='abc-123'>Manual</a><a href='guide.html' hreflang='en' rel='external' data-code='xyz'>Guide</a><a href='notes.txt' data-code='a$=b'>Notes</a></div>"
                .to_string().into(),
        )])))
        .expect("tree");

    for (selector, expected) in [
        ("a[href$='.pdf']", vec!["Manual"]),
        ("a[href^='guide']", vec!["Guide"]),
        ("a[rel~='tag']", vec!["Manual"]),
        ("a[hreflang|='en']", vec!["Manual", "Guide"]),
        ("a[data-code*='bc-']", vec!["Manual"]),
        ("a[data-code='a$=b']", vec!["Notes"]),
    ] {
        let matches = futures::executor::block_on(find_element_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                tree.clone(),
                Value::String(selector.to_string().into()),
            ]),
        ))
        .unwrap_or_else(|err| panic!("{selector} failed: {err}"));
        let text = futures::executor::block_on(extract_html_text_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![matches]),
        ))
        .unwrap_or_else(|err| panic!("{selector} text extraction failed: {err}"));
        match text {
            Value::String(text) => assert_eq!(vec![text], expected),
            Value::StringArray(array) => assert_eq!(array.data(), expected),
            other => panic!("expected extracted text for {selector}, got {other:?}"),
        }
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn find_element_supports_first_child_first_of_type_and_general_sibling() {
    let tree = futures::executor::block_on(html_tree_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![Value::String(
            "<section><p>Intro</p><span>Aside</span><a>First link</a><a>Second link</a></section>"
                .to_string()
                .into(),
        )]),
    ))
    .expect("tree");

    let first_child = futures::executor::block_on(find_element_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            tree.clone(),
            Value::String("p:first-child".to_string().into()),
        ]),
    ))
    .expect("first child");
    let text = futures::executor::block_on(extract_html_text_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![first_child]),
    ))
    .expect("first child text");
    assert_eq!(string_value(text), "Intro");

    let first_of_type = futures::executor::block_on(find_element_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            tree.clone(),
            Value::String("a:first-of-type".to_string().into()),
        ]),
    ))
    .expect("first of type");
    let text = futures::executor::block_on(extract_html_text_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![first_of_type]),
    ))
    .expect("first of type text");
    assert_eq!(string_value(text), "First link");

    let following_links = futures::executor::block_on(find_element_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            tree,
            Value::String("p ~ a".to_string().into()),
        ]),
    ))
    .expect("general sibling");
    let text = futures::executor::block_on(extract_html_text_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![following_links]),
    ))
    .expect("general sibling text");
    let Value::StringArray(text) = text else {
        panic!("expected string array");
    };
    assert_eq!(text.data(), vec!["First link", "Second link"]);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn find_element_rejects_unsupported_selectors() {
    let tree = futures::executor::block_on(html_tree_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![Value::String(
            "<p>x</p>".into(),
        )]),
    ))
    .expect("tree");
    let err = futures::executor::block_on(find_element_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            tree,
            Value::String("p:hover".to_string().into()),
        ]),
    ))
    .expect_err("unsupported selector");
    assert!(err.to_string().contains("unsupported pseudo-class"));

    let tree = futures::executor::block_on(html_tree_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![Value::String(
            "<p>x</p>".into(),
        )]),
    ))
    .expect("tree");
    let err = futures::executor::block_on(find_element_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            tree,
            Value::String("div > + p".to_string().into()),
        ]),
    ))
    .expect_err("repeated combinator");
    assert!(err.to_string().contains("repeated combinators"));
}

#[test]
fn find_element_integer_audit_rejects_numeric_inputs_before_provider_access() {
    assert_eq!(
        FIND_ELEMENT_INTEGER_AUDIT.kind,
        BuiltinIntegerAuditKind::NotApplicable
    );
    for value in [
        Value::Int(runmat_value::IntValue::I8(1)),
        Value::Int(runmat_value::IntValue::I16(1)),
        Value::Int(runmat_value::IntValue::I32(1)),
        Value::Int(runmat_value::IntValue::I64(1)),
        Value::Int(runmat_value::IntValue::U8(1)),
        Value::Int(runmat_value::IntValue::U16(1)),
        Value::Int(runmat_value::IntValue::U32(1)),
        Value::Int(runmat_value::IntValue::U64(1)),
    ] {
        let error = futures::executor::block_on(find_element_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                value,
                Value::String("p".into()),
            ]),
        ))
        .expect_err("integer tree input");
        assert_eq!(error.identifier(), ERROR_INVALID_INPUT.identifier);
    }
    let resident = Value::GpuTensor(
        runmat_accelerate_api::test_support::TestAllocationOwner::new()
            .allocate_zeroed(
                vec![1, 1],
                runmat_accelerate_api::NumericElementType::F64,
                runmat_accelerate_api::GpuTensorStorage::Real,
            )
            .expect("resident numeric admission fixture")
            .handle,
    );
    let error = futures::executor::block_on(find_element_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            resident,
            Value::String("p".into()),
        ]),
    ))
    .expect_err("resident tree input");
    assert_eq!(error.identifier(), ERROR_INVALID_INPUT.identifier);
}

#[test]
fn get_attribute_integer_audit_rejects_all_numeric_roles_before_provider_access() {
    assert_eq!(
        GET_ATTRIBUTE_INTEGER_AUDIT.kind,
        BuiltinIntegerAuditKind::NotApplicable
    );
    for value in [
        Value::Int(runmat_value::IntValue::I8(1)),
        Value::Int(runmat_value::IntValue::I16(1)),
        Value::Int(runmat_value::IntValue::I32(1)),
        Value::Int(runmat_value::IntValue::I64(1)),
        Value::Int(runmat_value::IntValue::U8(1)),
        Value::Int(runmat_value::IntValue::U16(1)),
        Value::Int(runmat_value::IntValue::U32(1)),
        Value::Int(runmat_value::IntValue::U64(1)),
    ] {
        let error = futures::executor::block_on(get_attribute_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                value.clone(),
                Value::String("href".into()),
            ]),
        ))
        .expect_err("integer tree input");
        assert_eq!(error.identifier(), ERROR_INVALID_INPUT.identifier);
        let tree = futures::executor::block_on(html_tree_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![Value::String(
                "<a href='x'>x</a>".into(),
            )]),
        ))
        .expect("tree");
        let error = futures::executor::block_on(get_attribute_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![tree, value]),
        ))
        .expect_err("integer attribute input");
        assert_eq!(error.identifier(), ERROR_INVALID_INPUT.identifier);
    }

    let resident = Value::GpuTensor(
        runmat_accelerate_api::test_support::TestAllocationOwner::new()
            .allocate_zeroed(
                vec![1, 1],
                runmat_accelerate_api::NumericElementType::F64,
                runmat_accelerate_api::GpuTensorStorage::Real,
            )
            .expect("resident numeric admission fixture")
            .handle,
    );
    let error = futures::executor::block_on(get_attribute_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            resident,
            Value::String("href".into()),
        ]),
    ))
    .expect_err("resident tree input");
    assert_eq!(error.identifier(), ERROR_INVALID_INPUT.identifier);
}

#[test]
fn get_attribute_remains_scoped_to_html_tree_objects() {
    let object = ObjectInstance::new("OtherClass".to_string());
    let error = futures::executor::block_on(get_attribute_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Object(object),
            Value::String("href".into()),
        ]),
    ))
    .expect_err("non-html object");
    assert_eq!(error.identifier(), ERROR_INVALID_INPUT.identifier);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn invalid_extraction_method_errors() {
    let err = futures::executor::block_on(extract_html_text_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::String("<p>x</p>".to_string().into()),
            Value::String("ExtractionMethod".to_string().into()),
            Value::String("summary".to_string().into()),
        ]),
    ))
    .expect_err("invalid method");
    assert!(err.to_string().contains("ExtractionMethod"));
}

#[test]
fn extract_html_text_integer_audit_is_not_applicable() {
    assert_eq!(
        EXTRACT_HTML_INTEGER_AUDIT.kind,
        BuiltinIntegerAuditKind::NotApplicable
    );
    assert!(EXTRACT_HTML_INTEGER_AUDIT
        .notes
        .contains("All eight integer"));
}

#[test]
fn extract_html_text_rejects_integer_and_resident_numeric_input_before_gather() {
    for value in [
        Value::Int(runmat_value::IntValue::I8(1)),
        Value::Int(runmat_value::IntValue::I16(1)),
        Value::Int(runmat_value::IntValue::I32(1)),
        Value::Int(runmat_value::IntValue::I64(1)),
        Value::Int(runmat_value::IntValue::U8(1)),
        Value::Int(runmat_value::IntValue::U16(1)),
        Value::Int(runmat_value::IntValue::U32(1)),
        Value::Int(runmat_value::IntValue::U64(1)),
    ] {
        let error = futures::executor::block_on(extract_html_text_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![value]),
        ))
        .expect_err("integer HTML input");
        assert_eq!(error.identifier(), ERROR_INVALID_INPUT.identifier);
    }
    let resident = Value::GpuTensor(
        runmat_accelerate_api::test_support::TestAllocationOwner::new()
            .allocate_zeroed(
                vec![1, 1],
                runmat_accelerate_api::NumericElementType::F64,
                runmat_accelerate_api::GpuTensorStorage::Real,
            )
            .expect("resident numeric admission fixture")
            .handle,
    );
    let error = futures::executor::block_on(extract_html_text_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![resident]),
    ))
    .expect_err("resident HTML input");
    assert_eq!(error.identifier(), ERROR_INVALID_INPUT.identifier);
}

#[test]
fn extract_html_text_strict_mode_gates_broad_text_containers() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    let matrix = Value::CharArray(
        runmat_value::CharArray::from_unicode_scalars(vec!['a', 'b', 'c', 'd'], 2, 2).unwrap(),
    );
    let error = futures::executor::block_on(extract_html_text_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![matrix]),
    ))
    .expect_err("strict char matrix gate");
    assert_eq!(
        error.identifier(),
        EXTRACT_HTML_CHAR_MATRIX_EXTENSION.error_identifier
    );
    let broad_cell =
        Value::Cell(CellArray::new(vec![Value::String("<p>x</p>".into())], 1, 1).unwrap());
    let error = futures::executor::block_on(extract_html_text_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![broad_cell]),
    ))
    .expect_err("strict broad cell gate");
    assert_eq!(
        error.identifier(),
        EXTRACT_HTML_BROAD_CELL_EXTENSION.error_identifier
    );
}
