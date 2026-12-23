use super::*;
use runmat_value::CellArray;

#[test]
fn library_signature_document_escapes_metadata_as_text() {
    let rows = Value::Cell(
        CellArray::new(
            vec![
                Value::string("int32"),
                Value::string("</td><script>"),
                Value::string("α &'\""),
            ],
            1,
            3,
        )
        .unwrap(),
    );
    let html = render_document("<fixture>", &rows).unwrap();
    assert!(html.contains("<title>&lt;fixture&gt;</title>"));
    assert!(html.contains("<td>&lt;/td&gt;&lt;script&gt;</td>"));
    assert!(html.contains("<td>α &amp;&#39;&quot;</td>"));
    assert!(!html.contains("<script>"));
}
