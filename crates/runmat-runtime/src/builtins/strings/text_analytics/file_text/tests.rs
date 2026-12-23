use super::*;
#[cfg(not(target_arch = "wasm32"))]
use crate::builtins::common::test_support;
use runmat_time::unix_timestamp_ms;
#[cfg(not(target_arch = "wasm32"))]
use runmat_value::CellArray;
use runmat_value::{IntegerStorage, Tensor};
#[cfg(not(target_arch = "wasm32"))]
use std::io::Write;

fn run(args: Vec<Value>) -> BuiltinResult<Value> {
    futures::executor::block_on(extract_file_text_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(args),
    ))
}

fn unique_path(name: &str, ext: &str) -> PathBuf {
    let mut path = std::env::temp_dir();
    path.push(format!(
        "runmat_extract_file_text_{}_{}_{}.{}",
        name,
        std::process::id(),
        unix_timestamp_ms(),
        ext
    ));
    path
}

fn string_value(value: Value) -> String {
    match value {
        Value::String(text) => text.as_str().expect("nonmissing test text").to_owned(),
        other => panic!("expected string, got {other:?}"),
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn parse_pages_reads_typed_integer_storage_and_preserves_vector_grammar() {
    for (storage, shape, expected) in [
        (IntegerStorage::U16(vec![2]), vec![], vec![2]),
        (IntegerStorage::U16(vec![2, 5]), vec![2], vec![2, 5]),
        (IntegerStorage::U16(vec![2, 5]), vec![1, 2, 1], vec![2, 5]),
    ] {
        let tensor = Tensor::new_integer(storage, shape).expect("integer tensor");
        assert_eq!(
            parse_pages(&Value::Tensor(tensor)).expect("pages"),
            expected
        );
    }
}

#[test]
fn parse_pages_accepts_every_integer_scalar_class() {
    for page in [
        IntValue::I8(2),
        IntValue::I16(2),
        IntValue::I32(2),
        IntValue::I64(2),
        IntValue::U8(2),
        IntValue::U16(2),
        IntValue::U32(2),
        IntValue::U64(2),
    ] {
        assert_eq!(parse_pages(&Value::Int(page)).unwrap(), vec![2]);
    }
}

#[cfg(target_pointer_width = "64")]
#[test]
fn parse_pages_preserves_wide_u64_values_without_f64_materialization() {
    let page = (1_u64 << 53) + 1;
    let tensor = Tensor::new_integer(IntegerStorage::U64(vec![page]), vec![1, 1]).unwrap();
    assert_eq!(
        parse_pages(&Value::Tensor(tensor)).unwrap(),
        vec![page as usize]
    );
}

#[test]
fn parse_pages_rejects_nonvector_and_invalid_numeric_controls() {
    let matrix = Tensor::new_integer(IntegerStorage::U8(vec![1, 2, 3, 4]), vec![2, 2]).unwrap();
    assert!(parse_pages(&Value::Tensor(matrix)).is_err());
    for value in [Value::Num(0.0), Value::Num(-1.0), Value::Num(1.5)] {
        assert!(parse_pages(&value).is_err());
    }
}

#[test]
fn extract_file_text_strict_mode_rejects_resident_pages_before_gather() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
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
    let error = run(vec![
        Value::String("document.pdf".into()),
        Value::String("Pages".into()),
        resident,
    ])
    .expect_err("strict resident Pages gate");
    assert_eq!(
        error.identifier(),
        RESIDENT_PAGES_EXTENSION.error_identifier
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn reads_plain_text_file_with_encoding_option() {
    let path = unique_path("plain", "txt");
    test_support::fs::write(&path, b"caf\xe9").expect("write sample");
    let value = run(vec![
        Value::String(path.to_string_lossy().to_string().into()),
        Value::String("Encoding".to_string().into()),
        Value::String("windows-1252".to_string().into()),
    ])
    .expect("extract");
    assert_eq!(string_value(value), "café");
    let _ = test_support::fs::remove_file(&path);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn extracts_visible_text_from_html_file() {
    let path = unique_path("html", "html");
    test_support::fs::write(
        &path,
        "<html><body><h1>Title</h1><script>hidden()</script><p>Body</p></body></html>",
    )
    .expect("write sample");
    let value = run(vec![
        Value::String(path.to_string_lossy().to_string().into()),
        Value::String("ExtractionMethod".to_string().into()),
        Value::String("all-text".to_string().into()),
    ])
    .expect("extract");
    let text = string_value(value);
    assert!(text.contains("Title"));
    assert!(text.contains("Body"));
    assert!(!text.contains("hidden"));
    let _ = test_support::fs::remove_file(&path);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn extracts_text_from_docx_document_xml() {
    let path = unique_path("docx", "docx");
    let file = std::fs::File::create(&path).expect("create docx");
    let mut zip = zip::ZipWriter::new(file);
    let options =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    zip.start_file("word/document.xml", options)
        .expect("start document");
    zip.write_all(
            br#"<w:document><w:body><w:p><w:r><w:t>Hello &amp; welcome</w:t></w:r></w:p><w:p><w:r><w:t>Second</w:t></w:r></w:p></w:body></w:document>"#,
        )
        .expect("write document");
    zip.finish().expect("finish docx");

    let value = run(vec![Value::String(
        path.to_string_lossy().to_string().into(),
    )])
    .expect("extract");
    assert_eq!(string_value(value), "Hello & welcome\nSecond");
    let _ = test_support::fs::remove_file(&path);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn rejects_pdf_options_and_urls_as_tracked_gaps() {
    let err = run(vec![
        Value::String("https://example.com".to_string().into()),
        Value::String("ExtractionMethod".to_string().into()),
        Value::String("tree".to_string().into()),
    ])
    .expect_err("expected URL rejection");
    assert!(err.to_string().contains("URL extraction"));

    let err = run(vec![
        Value::String("paper.pdf".to_string().into()),
        Value::String("Pages".to_string().into()),
        Value::Tensor(Tensor::new(vec![1.0], vec![1, 1]).unwrap()),
    ])
    .expect_err("expected PDF option rejection");
    assert!(err.to_string().contains("PDF extraction"));

    let err = run(vec![Value::String("paper.pdf".to_string().into())])
        .expect_err("expected PDF rejection");
    assert!(err.to_string().contains("PDF extraction"));

    let err = run(vec![
        Value::String("report.docx".to_string().into()),
        Value::String("Encoding".to_string().into()),
        Value::String("UTF-8".to_string().into()),
    ])
    .expect_err("expected DOCX encoding rejection");
    assert!(err.to_string().contains("Encoding is supported"));
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn accepts_single_cell_filename_input() {
    let path = unique_path("cell", "txt");
    test_support::fs::write(&path, "cell path").expect("write sample");
    let cell = CellArray::new(
        vec![Value::CharArray(runmat_value::CharArray::new_row(
            &path.to_string_lossy(),
        ))],
        1,
        1,
    )
    .unwrap();
    let value = run(vec![Value::Cell(cell)]).expect("extract");
    assert_eq!(string_value(value), "cell path");
    let _ = test_support::fs::remove_file(&path);
}
