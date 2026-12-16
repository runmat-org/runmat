use super::*;

fn parse(source: &str) -> BuiltinResult<XmlNode> {
    let mut cooperation = XmlCooperation::new(None, XmlOperation::XmlRead);
    futures::executor::block_on(parse_xml_document_with_context(source, &mut cooperation))
}

#[test]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn quoted_gt_cdata_comments_and_entities_retain_projected_content() {
    let root = parse(
            "<?xml version=\"1.0\"?><root note=\"a>b\"><!--x>y--><item><![CDATA[a>b]]>&amp;&#65;</item></root>",
        )
        .expect("valid XML");
    assert_eq!(root.name, "root");
    assert_eq!(root.attributes.get("note").map(String::as_str), Some("a>b"));
    assert_eq!(root.content.len(), 2);
    assert!(matches!(&root.content[0], XmlContent::Comment(text) if text == "x>y"));
    assert!(matches!(&root.content[1], XmlContent::Element(child)
            if child.name == "item" && matches!(&child.content[..], [XmlContent::Text(text)] if text == "a>b&A")));
}

#[test]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn long_numeric_reference_and_literal_newlines_preserve_xml_text() {
    let zeros = "0".repeat(12 * 1024);
    let document = format!("<root>a\r\nb&#{zeros}65;\nc</root>");
    let root = parse(&document).expect("valid large character reference");
    assert!(matches!(&root.content[..], [XmlContent::Text(text)] if text == "a\nbA\nc"));
}

#[test]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn mixed_content_has_one_exact_ordered_authority() {
    let root = parse("<p> a<b/> c<![CDATA[d]]>&amp; e<!--note--><?pi data?>z</p>")
        .expect("valid mixed content");
    assert_eq!(root.content.len(), 6);
    assert!(matches!(&root.content[0], XmlContent::Text(text) if text == " a"));
    assert!(matches!(&root.content[1], XmlContent::Element(child) if child.name == "b"));
    assert!(matches!(&root.content[2], XmlContent::Text(text) if text == " cd& e"));
    assert!(matches!(&root.content[3], XmlContent::Comment(text) if text == "note"));
    assert!(
        matches!(&root.content[4], XmlContent::ProcessingInstruction { target, content }
            if target == "pi" && content == " data")
    );
    assert!(matches!(&root.content[5], XmlContent::Text(text) if text == "z"));
}

#[test]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn literal_newlines_normalize_before_character_references() {
    let root = parse("<root>a\r\nb&#13;c</root>").expect("valid XML text");
    assert!(matches!(&root.content[..], [XmlContent::Text(text)] if text == "a\nb\rc"));

    // Markup separates the two source line endings. A local CR state
    // must not collapse them merely because the semantic text run joins.
    let root = parse("<root>a\r<![CDATA[\n]]>b</root>").expect("valid adjacent text");
    assert!(matches!(&root.content[..], [XmlContent::Text(text)] if text == "a\n\nb"));
}

#[test]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn readstruct_projection_groups_elements_and_loses_mixed_order_explicitly() {
    let root = parse("<p>before<b>inner</b>after<b>last</b></p>").expect("valid XML");
    let mut cooperation = XmlCooperation::new(None, XmlOperation::ReadStruct);
    let projected = futures::executor::block_on(xml_node_to_struct(
        &root,
        &ReadStructOptions::default(),
        &mut cooperation,
    ))
    .expect("legacy grouped projection");
    assert_eq!(
        projected.fields.get("Text"),
        Some(&Value::string("beforeafter"))
    );
    let Some(Value::Cell(elements)) = projected.fields.get("b") else {
        panic!("expected grouped repeated elements");
    };
    assert_eq!(
        elements.data(),
        vec![Value::string("inner"), Value::string("last")]
    );
    assert!(
        matches!(&root.content[..], [XmlContent::Text(before), XmlContent::Element(_), XmlContent::Text(after), XmlContent::Element(_)] if before == "before" && after == "after")
    );
}

#[test]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn readstruct_many_distinct_and_repeated_fields_keep_first_seen_order() {
    let mut document = String::from("<root>");
    for index in 0..64 {
        document.push_str(&format!("<n{index}>first{index}</n{index}>"));
    }
    for index in (0..64).rev() {
        document.push_str(&format!("<n{index}>second{index}</n{index}>"));
    }
    document.push_str("</root>");
    let root = parse(&document).expect("valid XML with many fields");
    let mut cooperation = XmlCooperation::new(None, XmlOperation::ReadStruct);
    let projected = futures::executor::block_on(xml_node_to_struct_value(
        &root,
        &ReadStructOptions::default(),
        &mut cooperation,
    ))
    .expect("grouped projection");
    let Value::Struct(projected) = projected else {
        panic!("expected structured root with child elements");
    };
    let names: Vec<_> = projected.field_names().collect();
    let expected: Vec<_> = (0..64).map(|index| format!("n{index}")).collect();
    assert_eq!(
        names,
        expected.iter().map(String::as_str).collect::<Vec<_>>()
    );
    for index in 0..64 {
        let Some(Value::Cell(values)) = projected.fields.get(&format!("n{index}")) else {
            panic!("expected repeated element cell");
        };
        assert_eq!(
            values.data(),
            vec![
                Value::string(format!("first{index}")),
                Value::string(format!("second{index}")),
            ]
        );
    }
}

#[test]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn readstruct_parent_projection_observes_service_cancellation() {
    use crate::execution::{CpuCooperationBudget, CpuCooperationPolicy};
    use runmat_execution::cancellation::CancellationSource;
    use runmat_execution::CancellationReason;
    use std::num::NonZeroU64;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    let mut document = String::from("<root>");
    for index in 0..128 {
        document.push_str(&format!("<n{index}/>"));
    }
    document.push_str("</root>");
    let root = parse(&document).expect("valid XML with many empty children");
    let source = CancellationSource::new();
    let canceller = source.clone();
    let turns = Arc::new(AtomicUsize::new(0));
    let observed = turns.clone();
    let budget = CpuCooperationBudget::with_test_turn(
        CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(1).unwrap()),
        source.token(),
        move || {
            if observed.fetch_add(1, Ordering::Relaxed) >= 64 {
                canceller.cancel(CancellationReason::User);
            }
            Box::pin(async { Ok(()) })
        },
    );
    let mut cooperation = XmlCooperation::with_budget(budget, XmlOperation::ReadStruct);
    let error = futures::executor::block_on(xml_node_to_struct_value(
        &root,
        &ReadStructOptions::default(),
        &mut cooperation,
    ))
    .expect_err("parent projection must observe a cancelled service turn");
    assert_eq!(error.identifier(), Some("RunMat:readstruct:Cancelled"));
    assert!(turns.load(Ordering::Relaxed) >= 65);
    assert!(cooperation.budget_owner().unwrap().borrow().is_some());
}

#[test]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn malformed_tails_external_text_and_dtd_are_typed_parser_failures() {
    for source in [
        "<root attr/>",
        "<root a=\"x\" a=\"y\"/>",
        "outside<root/>",
        "<root/>outside",
        "<root/><other/>",
        "<!DOCTYPE root [<!ENTITY name 'text'>]><root>&name;</root>",
        "<![CDATA[ ]]><root/>",
        "<?xml version='1.0' encoding='UTF-8' version='1.0'?><root/>",
        "<?xml encoding='UTF-8' version='1.0'?><root/>",
        "<?xml version='1.1'?><root/>",
        "<?xml version='1.0' standalone='maybe'?><root/>",
        "<?xml version='1.0' standalone='yes' encoding='UTF-8'?><root/>",
        "<!--comment--><?xml version='1.0'?><root/>",
        " <?xml version='1.0'?><root/>",
        "<?XML?><root/>",
        "<?xml version='1.0' encoding='&#85;TF-8'?><root/>",
    ] {
        let error = parse(source).expect_err(source);
        assert_eq!(error.identifier(), Some("RunMat:xmlread:MalformedXml"));
    }
}

#[test]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn long_single_text_event_yields_and_cancels_before_projection() {
    use crate::execution::{CpuCooperationBudget, CpuCooperationPolicy};
    use runmat_execution::cancellation::CancellationSource;
    use runmat_execution::CancellationReason;
    use std::num::NonZeroU64;

    let source = CancellationSource::new();
    let canceller = source.clone();
    let budget = CpuCooperationBudget::with_test_turn(
        CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(1).unwrap()),
        source.token(),
        move || {
            canceller.cancel(CancellationReason::User);
            Box::pin(async { Ok(()) })
        },
    );
    let mut cooperation = XmlCooperation::with_budget(budget, XmlOperation::XmlRead);
    let document = format!("<root>{}</root>", "x".repeat(12 * 1024));
    let error =
        futures::executor::block_on(parse_xml_document_with_context(&document, &mut cooperation))
            .expect_err("reader refill must observe the cancelled service turn");
    assert_eq!(error.identifier(), Some("RunMat:xmlread:Cancelled"));
    assert!(cooperation.budget_owner().unwrap().borrow().is_some());
}
