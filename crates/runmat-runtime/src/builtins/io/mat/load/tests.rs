use super::super::format::{MatArray, MatClass, MatData, MAT_HEADER_LEN, MI_COMPRESSED};
use super::*;
use runmat_builtins::LOAD_DESCRIPTOR;
use runmat_value::{CellArray, ComplexTensor, IntValue, NumericStorage, SparseTensor, Tensor};

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn numeric_resident_text_control_rejects_without_download() {
    let _state = crate::builtins::io::mat::tests::state_guard();
    let owner = Box::leak(Box::new(super::super::tests::CountingProvider::new()));
    let _provider = runmat_accelerate_api::ThreadProviderGuard::set(Some(owner));
    let resident = owner.resident();
    let error = block_on(evaluate(&[Value::GpuTensor(resident)]))
        .expect_err("numeric resident handle cannot be a MAT filename");
    assert_eq!(error.identifier(), Some("RunMat:load:InvalidArgument"));
    assert_eq!(owner.downloads(), 0);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn selected_outer_load_revoked_during_pending_open_never_reads_or_publishes() {
    let _state = crate::builtins::io::mat::tests::state_guard();
    use super::super::tests::receipt::{GatedOpenFs, Witness};

    let directory = "/mat";
    let filename = "/mat/gated.mat";
    let bytes = block_on(encode_workspace_to_mat_bytes(&[(
        "answer".to_string(),
        Value::Num(42.0),
    )]))
    .expect("valid MAT input");
    let (provider, release) = GatedOpenFs::new(directory, filename, &bytes);
    let provider = std::sync::Arc::new(provider);
    let _selected = runmat_filesystem::replace_provider(provider.clone());
    runmat_filesystem::set_current_dir(directory).expect("virtual cwd");
    let witness = Witness::new(provider.clone());
    let mut future = Box::pin(super::load_builtin(
        Some(witness.runtime.clone()),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::from(filename)]),
    ));
    assert!(matches!(
        super::super::tests::receipt::poll_once(future.as_mut()),
        std::task::Poll::Pending
    ));
    assert_eq!(witness.selections(), 1);
    assert_eq!(witness.probes(), 1);
    assert_eq!(provider.opens(), 1);
    assert_eq!(provider.reads(), 0);
    witness.revoke();
    release.send(()).expect("release pending open");
    let error = block_on(future).expect_err("revoked source cannot enter decoder");
    assert_eq!(
        error.identifier(),
        Some("RunMat:Placement:StaleResourceAuthority")
    );
    assert_eq!(provider.reads(), 0);
    assert_eq!(witness.probes(), 0);
    assert!(witness.outcomes().is_empty());
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn selected_outer_load_revoked_by_first_read_stops_decode_before_more_reads() {
    let _state = crate::builtins::io::mat::tests::state_guard();
    use super::super::tests::receipt::{GatedOpenFs, Witness};

    let directory = "/mat";
    let filename = "/mat/read-revoked.mat";
    let bytes = block_on(encode_workspace_to_mat_bytes(&[(
        "answer".to_string(),
        Value::Num(42.0),
    )]))
    .expect("valid MAT input");
    let (provider, release) = GatedOpenFs::new(directory, filename, &bytes);
    let provider = std::sync::Arc::new(provider);
    let _selected = runmat_filesystem::replace_provider(provider.clone());
    runmat_filesystem::set_current_dir(directory).expect("virtual cwd");
    let witness = Witness::new(provider.clone());
    provider.revoke_on_read(witness.revocation_flag());
    release
        .send(())
        .expect("open immediately for first-read revocation");
    let error = block_on(super::load_builtin(
        Some(witness.runtime.clone()),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::from(filename)]),
    ))
    .expect_err("first read revokes codec continuation");
    assert_eq!(
        error.identifier(),
        Some("RunMat:Placement:StaleResourceAuthority")
    );
    assert_eq!(provider.opens(), 1);
    assert_eq!(provider.reads(), 1);
    assert_eq!(witness.selections(), 1);
    assert_eq!(witness.probes(), 0);
    assert!(witness.outcomes().is_empty());
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn known_invalid_option_rejects_before_resident_preparation() {
    let _state = crate::builtins::io::mat::tests::state_guard();
    let args = [Value::from("case.mat"), Value::from("-unsupported")];
    let error = preflight_known_options(crate::call::FunctionArgumentView::from_slice(&args))
        .expect_err("unsupported flag");
    assert_eq!(error.identifier(), Some("RunMat:load:InvalidOption"));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn regexp_followed_by_another_option_has_no_pattern() {
    let _state = crate::builtins::io::mat::tests::state_guard();
    let args = [
        Value::from("case.mat"),
        Value::from("-regexp"),
        Value::from("-mat"),
    ];
    let error = preflight_known_options(crate::call::FunctionArgumentView::from_slice(&args))
        .expect_err("missing regexp pattern");
    assert_eq!(error.identifier(), Some("RunMat:load:InvalidOption"));
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn nested_implicit_load_does_not_inherit_outer_zero_output_workspace_mode() {
    let _state = crate::builtins::io::mat::tests::state_guard();
    let folder = tempdir().expect("MAT fixture folder");
    let path = folder.path().join("nested-output.mat");
    let bytes = block_on(encode_workspace_to_mat_bytes(&[(
        "x".into(),
        Value::Num(7.0),
    )]))
    .expect("encode fixture");
    std::fs::write(&path, bytes).expect("write fixture");
    let _presentation = crate::output_context::push_output_count(0).expect("output-count scope");
    let value = block_on(crate::dispatcher::call_builtin_async(
        "load",
        &[Value::String(path.to_string_lossy().into_owned().into())],
    ))
    .expect("implicit nested load returns a struct");
    let Value::Struct(result) = value.value() else {
        panic!("implicit nested load must not publish workspace bindings");
    };
    assert_eq!(result.fields.get("x"), Some(&Value::Num(7.0)));
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn current_zero_output_load_publishes_workspace_despite_outer_captured_mode() {
    let _state = crate::builtins::io::mat::tests::state_guard();
    ensure_test_resolver();
    set_workspace(&[]);
    let folder = tempdir().expect("MAT fixture folder");
    let path = folder.path().join("current-zero.mat");
    let bytes = block_on(encode_workspace_to_mat_bytes(&[(
        "x".into(),
        Value::Num(9.0),
    )]))
    .expect("encode fixture");
    std::fs::write(&path, bytes).expect("write fixture");
    let _presentation = crate::output_context::push_output_count(1).expect("output-count scope");
    let result = block_on(crate::dispatcher::call_builtin_async_with_outputs(
        "load",
        &[Value::String(path.to_string_lossy().into_owned().into())],
        0,
    ))
    .expect("zero-output statement");
    assert_eq!(result, Value::output_list(Vec::new()));
    TEST_WORKSPACE.with(|slot| assert_eq!(slot.borrow().get("x"), Some(&Value::Num(9.0))));
}
use crate::builtins::common::test_support::filesystem::tempdir;
use crate::builtins::io::mat::encoding::encode_workspace_to_mat_bytes;
use crate::workspace::WorkspaceResolver;
use flate2::write::ZlibEncoder;
use flate2::Compression;
use futures::executor::block_on;
use runmat_thread_local::runmat_thread_local;
use runmat_value::{IntegerComplexStorage, IntegerStorage, NumericDType, StringArray};
use std::cell::RefCell;
use std::collections::HashMap;
use std::io::Write;

runmat_thread_local! {
    static TEST_WORKSPACE: RefCell<HashMap<String, Value>> = RefCell::new(HashMap::new());
}

fn ensure_test_resolver() {
    crate::workspace::register_workspace_resolver(WorkspaceResolver {
        lookup: |name| TEST_WORKSPACE.with(|slot| slot.borrow().get(name).cloned()),
        snapshot: || {
            let mut entries: Vec<(String, Value)> =
                TEST_WORKSPACE.with(|slot| slot.borrow().clone().into_iter().collect());
            entries.sort_by(|a, b| a.0.cmp(&b.0));
            entries
        },
        globals: || Vec::new(),
        assign: Some(|name, value| {
            TEST_WORKSPACE.with(|slot| {
                slot.borrow_mut().insert(name.to_string(), value);
            });
            Ok(())
        }),
        clear: None,
        remove: None,
    });
}

fn set_workspace(entries: &[(&str, Value)]) {
    TEST_WORKSPACE.with(|slot| {
        let mut map = slot.borrow_mut();
        map.clear();
        for (name, value) in entries {
            map.insert((*name).to_string(), value.clone());
        }
    });
}

fn assert_error_contains<T>(result: crate::BuiltinResult<T>, snippet: &str) {
    match result {
        Err(err) => {
            assert!(
                err.message().contains(snippet),
                "expected error to contain '{snippet}', got '{}'",
                err.message()
            );
        }
        Ok(_) => panic!("expected error containing '{snippet}'"),
    }
}

fn wrap_payload_as_compressed(mat_bytes: &[u8]) -> Vec<u8> {
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(&mat_bytes[MAT_HEADER_LEN..]).unwrap();
    let compressed = encoder.finish().unwrap();

    let mut out = mat_bytes[..MAT_HEADER_LEN].to_vec();
    out.extend_from_slice(&MI_COMPRESSED.to_le_bytes());
    out.extend_from_slice(&(compressed.len() as u32).to_le_bytes());
    out.extend_from_slice(&compressed);
    out
}

fn load_entries_from_bytes(bytes: Vec<u8>) -> Vec<(String, Value)> {
    let mut cursor = Cursor::new(bytes);
    read_mat_reader(&mut cursor).expect("read MAT bytes")
}

#[test]
fn parsed_struct_node_fields_are_consumed_in_field_major_order() {
    let _state = crate::builtins::io::mat::tests::state_guard();
    fn scalar(value: f64) -> MatArray {
        MatArray {
            class: MatClass::Double,
            dims: vec![1, 1],
            data: MatData::Numeric {
                real: NumericStorage::F64(vec![value]),
                imag: None,
            },
        }
    }

    // The codec node is field-major: every element of `left`, then `right`.
    // The Level-5 byte reader reorders the file's element-major subelements.
    let fixture = MatArray {
        class: MatClass::Struct,
        dims: vec![2, 2],
        data: MatData::Struct {
            field_names: vec!["left".into(), "right".into()],
            field_values: vec![
                scalar(1.0),
                scalar(2.0),
                scalar(3.0),
                scalar(4.0),
                scalar(10.0),
                scalar(20.0),
                scalar(30.0),
                scalar(40.0),
            ],
        },
    };
    let Value::StructArray(array) = mat_array_to_value(fixture).unwrap() else {
        panic!("expected structure array")
    };
    assert_eq!(array.shape(), [2, 2]);
    assert_eq!(
        array.field_values("left").unwrap(),
        [
            Value::Num(1.0),
            Value::Num(2.0),
            Value::Num(3.0),
            Value::Num(4.0),
        ]
    );
    assert_eq!(
        array.field_values("right").unwrap(),
        [
            Value::Num(10.0),
            Value::Num(20.0),
            Value::Num(30.0),
            Value::Num(40.0),
        ]
    );
}

/// Level-5 bytes built by hand from the published MAT-file format
/// (matfile_format.pdf, "Structure MAT-File Data Element"): after the field
/// name table come the field values of element 1 (`a`, `b`), then the field
/// values of element 2. `field_name_width` 32 and small data elements for
/// short names are how the format's own examples are laid out; width 2 with
/// full tags is how RunMat writes them.
mod level5_reference {
    pub const MI_INT8: u32 = 1;
    pub const MI_INT32: u32 = 5;
    pub const MI_UINT32: u32 = 6;
    pub const MI_DOUBLE: u32 = 9;
    pub const MI_MATRIX: u32 = 14;
    pub const MI_UINT16: u32 = 4;
    pub const MX_STRUCT: u8 = 2;
    pub const MX_CHAR: u8 = 4;
    pub const MX_DOUBLE: u8 = 6;

    pub fn header() -> Vec<u8> {
        let mut out = vec![b' '; 116];
        let text = b"MATLAB 5.0 MAT-file, hand-built reference";
        out[..text.len()].copy_from_slice(text);
        out.extend_from_slice(&[0u8; 8]);
        out.extend_from_slice(&0x0100u16.to_le_bytes());
        out.extend_from_slice(b"IM");
        out
    }

    pub fn element(data_type: u32, payload: &[u8], small: bool) -> Vec<u8> {
        let mut out = Vec::new();
        if small && payload.len() <= 4 {
            out.extend_from_slice(&(((payload.len() as u32) << 16) | data_type).to_le_bytes());
            out.extend_from_slice(payload);
            out.resize(8, 0);
            return out;
        }
        out.extend_from_slice(&data_type.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(payload);
        while out.len() % 8 != 0 {
            out.push(0);
        }
        out
    }

    pub fn matrix(class: u8, dims: &[i32], name: &str, body: &[u8], small: bool) -> Vec<u8> {
        let mut payload = Vec::new();
        let mut flags = [0u8; 8];
        flags[0] = class;
        payload.extend(element(MI_UINT32, &flags, false));
        let dims = dims
            .iter()
            .flat_map(|d| d.to_le_bytes())
            .collect::<Vec<_>>();
        payload.extend(element(MI_INT32, &dims, false));
        payload.extend(element(MI_INT8, name.as_bytes(), small));
        payload.extend_from_slice(body);
        element(MI_MATRIX, &payload, false)
    }

    pub fn double(value: f64) -> Vec<u8> {
        matrix(
            MX_DOUBLE,
            &[1, 1],
            "",
            &element(MI_DOUBLE, &value.to_le_bytes(), false),
            false,
        )
    }

    pub fn chars(text: &str) -> Vec<u8> {
        let units = text
            .encode_utf16()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>();
        let dims = [1, text.encode_utf16().count() as i32];
        matrix(
            MX_CHAR,
            &dims,
            "",
            &element(MI_UINT16, &units, false),
            false,
        )
    }

    /// `s = struct('a', {1, 2}, 'b', {'x', 'yz'})`, a 1x2 struct array.
    pub fn struct_file(width: usize, small: bool) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend(element(MI_INT32, &(width as i32).to_le_bytes(), small));
        let mut names = vec![0u8; width * 2];
        names[0] = b'a';
        names[width] = b'b';
        body.extend(element(MI_INT8, &names, false));
        body.extend(double(1.0));
        body.extend(chars("x"));
        body.extend(double(2.0));
        body.extend(chars("yz"));
        let mut out = header();
        out.extend(matrix(MX_STRUCT, &[1, 2], "s", &body, small));
        out
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn level5_struct_arrays_read_and_write_element_major_reference_bytes() {
    let _state = crate::builtins::io::mat::tests::state_guard();
    use runmat_value::CharArray;
    for (width, small) in [(32, true), (2, false)] {
        let entries = load_entries_from_bytes(level5_reference::struct_file(width, small));
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].0, "s");
        let Value::StructArray(array) = &entries[0].1 else {
            panic!("expected structure array, got {:?}", entries[0].1)
        };
        assert_eq!(array.shape(), [1, 2]);
        assert_eq!(
            array.field_values("a").unwrap(),
            [Value::Num(1.0), Value::Num(2.0)]
        );
        assert_eq!(
            array.field_values("b").unwrap(),
            [
                Value::CharArray(CharArray::new_row("x")),
                Value::CharArray(CharArray::new_row("yz")),
            ]
        );
    }
    let entries = load_entries_from_bytes(level5_reference::struct_file(2, false));
    use crate::builtins::common::test_support::builtin_arguments;
    use crate::builtins::io::mat::stream::{
        get_array_from_byte_stream_builtin, get_byte_stream_from_array_builtin,
    };
    let encoded = block_on(get_byte_stream_from_array_builtin(
        None,
        builtin_arguments(vec![entries[0].1.clone()]),
    ))
    .unwrap();
    let Value::Tensor(stream) = &encoded else {
        panic!("expected a byte row")
    };
    assert_eq!(stream.shape()[0], 1);
    assert!(matches!(
        stream.integer_storage(),
        Some(runmat_value::IntegerStorage::U8(_))
    ));
    let decoded = block_on(get_array_from_byte_stream_builtin(
        None,
        builtin_arguments(vec![encoded]),
    ))
    .unwrap();
    assert_eq!(decoded, entries[0].1);
    let malformed = Value::Tensor(
        runmat_value::Tensor::new_integer(
            runmat_value::IntegerStorage::U8(vec![0, 1, 2]),
            vec![1, 3],
        )
        .unwrap(),
    );
    assert!(block_on(get_array_from_byte_stream_builtin(
        None,
        builtin_arguments(vec![malformed])
    ))
    .is_err());
    let written = block_on(encode_workspace_to_mat_bytes(&entries)).expect("encode struct");
    let reference = level5_reference::struct_file(2, false);
    assert_eq!(
        written[MAT_HEADER_LEN..],
        reference[MAT_HEADER_LEN..],
        "RunMat must write struct-array fields element-major"
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn load_descriptor_signatures_cover_core_forms() {
    let _state = crate::builtins::io::mat::tests::state_guard();
    let labels: Vec<&str> = LOAD_DESCRIPTOR
        .signatures
        .iter()
        .map(|sig| sig.label)
        .collect();
    assert!(labels.contains(&"S = load()"));
    assert!(labels.contains(&"S = load(filename)"));
    assert!(labels.contains(&"S = load(filename, varName1, varName2, ...)"));
    assert!(labels.contains(&"S = load(filename, '-regexp', pattern1, ...)"));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn load_roundtrip_numeric() {
    let _state = crate::builtins::io::mat::tests::state_guard();
    ensure_test_resolver();
    let tensor = Tensor::new(vec![1.0, 4.0, 2.0, 5.0], vec![2, 2]).unwrap();
    set_workspace(&[("A", Value::Tensor(tensor))]);

    let dir = tempdir().unwrap();
    let path = dir.path().join("numeric.mat");
    let save_arg = Value::from(path.to_string_lossy().to_string());
    block_on(crate::call_builtin_async(
        "save",
        std::slice::from_ref(&save_arg),
    ))
    .unwrap();

    let eval = block_on(evaluate(&[Value::from(path.to_string_lossy().to_string())]))
        .expect("load numeric");
    let search = crate::builtins::common::path_state::SearchPath::new(
        dir.path().to_string_lossy().into_owned(),
    );
    let runtime = crate::context::RuntimeContext::new(Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ))
    .with_search_path(std::sync::Arc::new(search));
    let _scope = runtime.enter();
    for name in ["numeric", "numeric.mat"] {
        let found = block_on(evaluate(&[Value::from(name)])).expect("search a bare MAT name");
        assert_eq!(found.variables(), eval.variables());
    }
    assert!(block_on(evaluate(&[Value::from("./numeric.mat")])).is_err());
    {
        let shadow = tempdir().unwrap();
        runmat_filesystem::write(shadow.path().join("numeric.mat"), b"invalid MAT header").unwrap();
        let search = crate::builtins::common::path_state::SearchPath::for_job(
            shadow.path().to_path_buf(),
            dir.path().to_string_lossy().into_owned(),
        );
        let other = crate::context::RuntimeContext::new(Rc::new(
            crate::execution::RuntimeExecutionService::new(),
        ))
        .with_search_path(std::sync::Arc::new(search));
        let _other = other.enter();
        assert!(block_on(evaluate(&[Value::from("numeric.mat")])).is_err());
    }
    let struct_value = eval.first_output().unwrap();
    match struct_value.value() {
        Value::Struct(sv) => {
            assert!(sv.fields.contains_key("A"));
            match sv.fields.get("A").unwrap() {
                Value::Tensor(t) => {
                    assert_eq!(t.shape(), &[2, 2]);
                    assert_eq!(t.materialize_f64(), vec![1.0, 4.0, 2.0, 5.0]);
                }
                other => panic!("expected tensor, got {other:?}"),
            }
        }
        other => panic!("expected struct, got {other:?}"),
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn load_roundtrip_nominal_restores_its_class_and_typed_dictionary() {
    use runmat_types::standard::NOMINAL;
    use runmat_value::CharArray;

    let _state = crate::builtins::io::mat::tests::state_guard();
    ensure_test_resolver();
    let nominal = |data, shape| {
        block_on(crate::call_builtin_async(
            "nominal",
            &[
                Value::Tensor(Tensor::new(data, shape).unwrap()),
                Value::Cell(
                    CellArray::new(
                        ["low", "high", "unused"]
                            .map(|label| Value::CharArray(CharArray::new_row(label)))
                            .to_vec(),
                        1,
                        3,
                    )
                    .unwrap(),
                ),
                Value::Tensor(Tensor::new(vec![1., 3., 5.], vec![1, 3]).unwrap()),
            ],
        ))
        .unwrap()
        .value()
        .clone()
    };
    set_workspace(&[
        ("A", nominal(vec![3., 1., f64::NAN, 3.], vec![2, 2])),
        ("B", nominal(vec![f64::NAN], vec![1, 1])),
    ]);
    let directory = tempdir().unwrap();
    let file = Value::from(
        directory
            .path()
            .join("nominal.mat")
            .to_string_lossy()
            .into_owned(),
    );
    block_on(crate::call_builtin_async(
        "save",
        std::slice::from_ref(&file),
    ))
    .unwrap();

    let restored = block_on(evaluate(&[file])).expect("load nominal arrays");
    let expected: [(&str, &[usize], &[f64]); 2] = [
        ("A", &[2, 2], &[2., 1., f64::NAN, 2.]),
        ("B", &[1, 1], &[f64::NAN]),
    ];
    for (name, shape, expected_codes) in expected {
        let (_, value) = restored
            .variables()
            .iter()
            .find(|(key, _)| key == name)
            .unwrap();
        let Value::Object(object) = value else {
            panic!("{name} must remain a nominal value");
        };
        assert!(object.is_class(NOMINAL));
        let Some(Value::StringArray(labels)) = object.property("Categories") else {
            panic!("{name} must restore its typed level dictionary");
        };
        assert_eq!(labels.shape(), &[1, 3]);
        assert_eq!(labels.data(), ["low", "high", "unused"]);
        let Some(Value::Tensor(codes)) = object.property("Codes") else {
            panic!("{name} must restore typed codes, even for a scalar");
        };
        assert_eq!(codes.shape(), shape);
        for (actual, &expected) in codes.materialize_f64().into_iter().zip(expected_codes) {
            assert!(actual == expected || (actual.is_nan() && expected.is_nan()));
        }
        let labels = block_on(crate::call_builtin_async(
            "getlabels",
            std::slice::from_ref(value),
        ))
        .expect("restored class dispatches its label accessor");
        let Value::Cell(labels) = labels.value() else {
            panic!("expected cell array of level names");
        };
        assert_eq!((labels.rows, labels.cols), (1, 3));
        assert_eq!(
            labels.data()[2],
            Value::CharArray(CharArray::new_row("unused"))
        );
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn load_selected_variables() {
    let _state = crate::builtins::io::mat::tests::state_guard();
    ensure_test_resolver();
    set_workspace(&[
        ("signal", Value::Num(42.0)),
        ("noise", Value::FunctionHandle("sin".into())),
    ]);
    let dir = tempdir().unwrap();
    let path = dir.path().join("selection.mat");
    let save_arg = Value::from(path.to_string_lossy().to_string());
    block_on(crate::call_builtin_async(
        "save",
        &[save_arg.clone(), Value::from("-v6")],
    ))
    .unwrap();

    // Make the unselected handle unsafe to restore. Loading everything must
    // reject it, but selecting just the signal must still succeed.
    use crate::builtins::common::test_support::fs;
    let mut bytes = fs::read(&path).unwrap();
    let index = bytes.windows(6).position(|w| w == b"s\0i\0n\0").unwrap();
    bytes[index] = b'!';
    fs::write(&path, bytes).unwrap();
    let err = block_on(evaluate(&[save_arg])).expect_err("invalid function name");
    assert!(err.to_string().contains("simple named function handle"));

    let eval = block_on(evaluate(&[
        Value::from(path.to_string_lossy().to_string()),
        Value::from("signal"),
    ]))
    .expect("load selection");
    let vars = eval.variables();
    assert_eq!(vars.len(), 1);
    assert_eq!(vars[0].0, "signal");
    assert!(matches!(vars[0].1, Value::Num(42.0)));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn load_regex_selection() {
    let _state = crate::builtins::io::mat::tests::state_guard();
    ensure_test_resolver();
    set_workspace(&[
        ("w1", Value::Num(1.0)),
        ("w2", Value::Num(2.0)),
        ("bias", Value::Num(3.0)),
    ]);
    let dir = tempdir().unwrap();
    let path = dir.path().join("regex.mat");
    let save_arg = Value::from(path.to_string_lossy().to_string());
    block_on(crate::call_builtin_async(
        "save",
        std::slice::from_ref(&save_arg),
    ))
    .unwrap();

    let eval = block_on(evaluate(&[
        Value::from(path.to_string_lossy().to_string()),
        Value::from("-regexp"),
        Value::from("^w\\d$"),
    ]))
    .expect("load regex");
    let mut names: Vec<_> = eval.variables().iter().map(|(n, _)| n.clone()).collect();
    names.sort();
    assert_eq!(names, vec!["w1".to_string(), "w2".to_string()]);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn load_missing_variable_errors() {
    let _state = crate::builtins::io::mat::tests::state_guard();
    ensure_test_resolver();
    set_workspace(&[("existing", Value::Num(7.0))]);
    let dir = tempdir().unwrap();
    let path = dir.path().join("missing.mat");
    let save_arg = Value::from(path.to_string_lossy().to_string());
    block_on(crate::call_builtin_async(
        "save",
        std::slice::from_ref(&save_arg),
    ))
    .unwrap();

    assert_error_contains(
        block_on(evaluate(&[
            Value::from(path.to_string_lossy().to_string()),
            Value::from("missing"),
        ])),
        "variable 'missing' was not found",
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn load_string_array_roundtrip() {
    let _state = crate::builtins::io::mat::tests::state_guard();
    ensure_test_resolver();
    let strings = StringArray::new(vec!["foo".into(), "bar".into()], vec![1, 2]).unwrap();
    let dictionary = block_on(crate::call_builtin_async(
        "dictionary",
        &[
            Value::StringArray(strings.clone()),
            Value::StringArray(strings.clone()),
        ],
    ))
    .expect("text dictionary");
    let mixed = StringArray::from_elements_unbounded(
        vec![
            "ab".into(),
            "".into(),
            runmat_value::StringElement::Missing,
            "🍊".into(),
        ],
        vec![2, 2],
    )
    .unwrap();
    let nested = Value::Cell(
        runmat_value::CellArray::new(
            vec![Value::Num(42.0), Value::StringArray(mixed.clone())],
            1,
            2,
        )
        .unwrap(),
    );
    set_workspace(&[
        ("mixed", Value::StringArray(mixed.clone())),
        ("nested", nested.clone()),
        ("labels", Value::StringArray(strings)),
        ("entries", dictionary.value().clone()),
    ]);
    let dir = tempdir().unwrap();
    let path = dir.path().join("strings.mat");
    let save_arg = Value::from(path.to_string_lossy().to_string());
    block_on(crate::call_builtin_async(
        "save",
        &[save_arg, Value::from("-v7")],
    ))
    .unwrap();

    let bytes = crate::builtins::common::test_support::fs::read(&path).unwrap();
    let subsystem = u64::from_le_bytes(bytes[116..124].try_into().unwrap()) as usize;
    assert!((128..bytes.len()).contains(&subsystem));
    // The offset must point to the compressed subsystem tag. Class names
    // reside inside the compressed payload and are checked after decoding.
    assert_eq!(
        &bytes[subsystem..subsystem + 4],
        &crate::builtins::io::mat::format::MI_COMPRESSED.to_le_bytes()
    );
    let eval = block_on(evaluate(&[Value::from(path.to_string_lossy().to_string())]))
        .expect("load strings");
    let struct_value = eval.first_output().unwrap();
    match struct_value.value() {
        Value::Struct(sv) => {
            assert_eq!(sv.fields.get("nested"), Some(&nested));
            assert_eq!(sv.fields.get("mixed"), Some(&Value::StringArray(mixed)));
            let Some(Value::Object(entries)) = sv.fields.get("entries") else {
                panic!("missing dictionary")
            };
            assert_eq!(entries.class_name().display_name(), "dictionary");
            for field in ["Keys", "Values"] {
                let Some(Value::Cell(cells)) = entries.properties().get(field) else {
                    panic!("expected dictionary cells")
                };
                assert_eq!(
                    cells.data(),
                    &[Value::String("foo".into()), Value::String("bar".into())]
                );
            }
            let value = sv
                .fields
                .get("labels")
                .expect("labels field missing in struct");
            match value {
                Value::StringArray(sa) => {
                    assert_eq!(sa.shape, vec![1, 2]);
                    assert_eq!(sa.data(), vec![String::from("foo"), String::from("bar")]);
                }
                other => panic!("expected string array, got {other:?}"),
            }
        }
        other => panic!("expected struct, got {other:?}"),
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn mat_string_cell_roundtrip_decodes_utf16_surrogate_pairs() {
    let _state = crate::builtins::io::mat::tests::state_guard();
    let source =
        StringArray::new(vec!["A😀".into(), "plain".into()], vec![1, 2]).expect("two strings");
    let chars = Value::Cell(
        runmat_value::CellArray::new(
            vec![
                Value::CharArray(CharArray::new_row("A😀")),
                Value::CharArray(CharArray::new_row("plain")),
            ],
            2,
            1,
        )
        .unwrap(),
    );
    let bytes = block_on(encode_workspace_to_mat_bytes(&[
        ("labels".into(), Value::StringArray(source.clone())),
        ("names".into(), chars.clone()),
    ]))
    .expect("encode UTF-16 MAT cells");
    // An unrelated writer can also use miUTF16 for ordinary character data.
    let mut external = bytes.clone();
    external[..116].fill(b' ');
    external[..19].copy_from_slice(b"MATLAB 5.0 MAT-file");
    let imported = load_entries_from_bytes(external);
    assert!(matches!(imported[0].1, Value::Cell(_)));
    let entries = load_entries_from_bytes(bytes);
    assert_eq!(entries[1].1, chars);
    let Value::StringArray(actual) = &entries[0].1 else {
        panic!("expected string array from char cells");
    };
    assert_eq!(actual.shape, source.shape);
    assert_eq!(actual.data(), source.data());
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn mat_unicode_char_row_roundtrip_restores_scalar_geometry() {
    let _state = crate::builtins::io::mat::tests::state_guard();
    let source = CharArray::new_row("A😀");
    let bytes = block_on(encode_workspace_to_mat_bytes(&[(
        "text".into(),
        Value::CharArray(source.clone()),
    )]))
    .expect("encode Unicode character row");
    let entries = load_entries_from_bytes(bytes);
    assert_eq!(entries[0].1, Value::CharArray(source));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn external_utf16_char_matrix_preserves_rectangular_code_unit_geometry() {
    let _state = crate::builtins::io::mat::tests::state_guard();
    let value = mat_array_to_value(MatArray {
        class: MatClass::Char,
        dims: vec![2, 1],
        data: MatData::Char {
            data: vec![0xd83d, 0xde00],
        },
    })
    .expect("MAT UTF-16 units are the canonical character payload");
    let Value::CharArray(array) = value else {
        panic!("expected character array");
    };
    assert_eq!(array.shape(), &[2, 1]);
    assert_eq!(
        array
            .data()
            .iter()
            .map(|unit| unit.raw())
            .collect::<Vec<_>>(),
        vec![0xd83d, 0xde00]
    );
}

#[test]
fn load_save_nd_char_and_cell_roundtrip_preserves_shape_and_order() {
    let _state = crate::builtins::io::mat::tests::state_guard();
    ensure_test_resolver();
    let chars = CharArray::from_unicode_scalars_with_shape("abcd".chars().collect(), vec![1, 2, 2])
        .expect("chars");
    let cells = CellArray::new_with_shape(vec![Value::Num(1.0), Value::Num(2.0)], vec![1, 1, 2])
        .expect("cells");
    set_workspace(&[
        ("chars", Value::CharArray(chars.clone())),
        ("cells", Value::Cell(cells.clone())),
    ]);
    let dir = tempdir().unwrap();
    let path = dir.path().join("nd_char_cell.mat");
    let save_arg = Value::from(path.to_string_lossy().to_string());
    block_on(crate::call_builtin_async(
        "save",
        std::slice::from_ref(&save_arg),
    ))
    .expect("save nd values");

    let eval = block_on(evaluate(&[Value::from(path.to_string_lossy().to_string())]))
        .expect("load nd values");
    let output = eval.first_output().unwrap();
    let Value::Struct(output) = output.value() else {
        panic!("expected struct");
    };
    assert_eq!(output.fields.get("chars"), Some(&Value::CharArray(chars)));
    assert_eq!(output.fields.get("cells"), Some(&Value::Cell(cells)));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn load_compressed_level5_payload() {
    let _state = crate::builtins::io::mat::tests::state_guard();
    let mat_bytes = block_on(encode_workspace_to_mat_bytes(&[
        ("A".to_string(), Value::Num(123.0)),
        ("B".to_string(), Value::from("text")),
    ]))
    .unwrap();
    let compressed = wrap_payload_as_compressed(&mat_bytes);

    let entries = load_entries_from_bytes(compressed);
    assert_eq!(entries.len(), 2);
    assert_eq!(entries[0].0, "A");
    assert!(matches!(entries[0].1, Value::Num(123.0)));
    assert_eq!(entries[1].0, "B");
    match &entries[1].1 {
        Value::CharArray(ca) => assert_eq!(
            runmat_value::decode_utf16_code_units(ca.data()).unwrap(),
            "text"
        ),
        other => panic!("expected char array, got {other:?}"),
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn load_preserves_supported_numeric_mat_classes() {
    let _state = crate::builtins::io::mat::tests::state_guard();
    let single = Tensor::new_with_dtype(vec![1.5, 2.5], vec![1, 2], NumericDType::F32)
        .expect("single tensor");
    let single_scalar = Tensor::from_f32(vec![0.1], vec![1, 1]).expect("single scalar");
    let complex_single = ComplexTensor::from_f32(vec![(0.1, -0.2), (3.5, 4.25)], vec![1, 2])
        .expect("complex single tensor");
    let uint16 = Tensor::new_with_dtype(vec![10.0, 20.0], vec![1, 2], NumericDType::U16)
        .expect("uint16 tensor");
    let bytes = block_on(encode_workspace_to_mat_bytes(&[
        ("s".to_string(), Value::Tensor(single)),
        ("ss".to_string(), Value::Tensor(single_scalar)),
        ("cs".to_string(), Value::ComplexTensor(complex_single)),
        ("u16".to_string(), Value::Tensor(uint16)),
        ("i".to_string(), Value::Int(IntValue::I16(-7))),
    ]))
    .unwrap();

    let entries = load_entries_from_bytes(bytes);
    let values: HashMap<_, _> = entries.into_iter().collect();
    match values.get("s").unwrap() {
        Value::Tensor(t) => {
            assert_eq!(t.numeric_dtype(), NumericDType::F32);
            assert_eq!(t.materialize_f64(), vec![1.5, 2.5]);
        }
        other => panic!("expected tensor, got {other:?}"),
    }
    match values.get("u16").unwrap() {
        Value::Tensor(t) => {
            assert_eq!(t.numeric_dtype(), NumericDType::U16);
            assert_eq!(t.materialize_f64(), vec![10.0, 20.0]);
        }
        other => panic!("expected tensor, got {other:?}"),
    }
    match values.get("ss").unwrap() {
        Value::Tensor(t) => {
            assert_eq!(t.numeric_dtype(), NumericDType::F32);
            assert_eq!(
                t.clone().into_numeric_storage(),
                Ok(NumericStorage::F32(vec![0.1_f32]))
            );
        }
        other => panic!("expected single scalar tensor, got {other:?}"),
    }
    match values.get("cs").unwrap() {
        Value::ComplexTensor(t) => {
            assert_eq!(t.numeric_dtype(), NumericDType::F32);
            assert_eq!(
                t.as_f32_slice().map(|values| values
                    .iter()
                    .copied()
                    .map(<(f32, f32)>::from)
                    .collect::<Vec<_>>()),
                Some(vec![(0.1_f32, -0.2_f32), (3.5_f32, 4.25_f32)])
            );
        }
        other => panic!("expected complex single tensor, got {other:?}"),
    }
    assert_eq!(values.get("i"), Some(&Value::Int(IntValue::I16(-7))));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn load_save_roundtrip_preserves_every_integer_tensor_class_exactly() {
    let _state = crate::builtins::io::mat::tests::state_guard();
    let cases = vec![
        ("i8", IntegerStorage::I8(vec![i8::MIN, i8::MAX])),
        ("u8", IntegerStorage::U8(vec![0, u8::MAX])),
        ("i16", IntegerStorage::I16(vec![i16::MIN, i16::MAX])),
        ("u16", IntegerStorage::U16(vec![0, u16::MAX])),
        ("i32", IntegerStorage::I32(vec![i32::MIN, i32::MAX])),
        ("u32", IntegerStorage::U32(vec![0, u32::MAX])),
        ("i64", IntegerStorage::I64(vec![i64::MIN, i64::MAX])),
        ("u64", IntegerStorage::U64(vec![1_u64 << 63, u64::MAX])),
    ];
    let mut entries = Vec::new();
    for (name, storage) in &cases {
        let tensor = Tensor::new_integer(storage.clone(), vec![2, 1]).expect("integer tensor");
        entries.push(((*name).to_string(), Value::Tensor(tensor)));
    }
    let empty = Tensor::new_integer(IntegerStorage::U64(Vec::new()), vec![0, 2])
        .expect("empty integer tensor");
    entries.push(("empty_u64".to_string(), Value::Tensor(empty)));
    entries.push((
        "scalar_u64".to_string(),
        Value::Int(IntValue::U64(u64::MAX)),
    ));

    let bytes = block_on(encode_workspace_to_mat_bytes(&entries)).expect("encode MAT bytes");
    let values: HashMap<_, _> = load_entries_from_bytes(bytes).into_iter().collect();

    for (name, storage) in cases {
        match values.get(name).expect("loaded integer tensor") {
            Value::Tensor(tensor) => assert_eq!(tensor.integer_storage(), Some(&storage)),
            other => panic!("expected tensor for {name}, got {other:?}"),
        }
    }
    match values.get("empty_u64").expect("loaded empty tensor") {
        Value::Tensor(tensor) => {
            assert_eq!(tensor.shape(), &[0, 2]);
            assert_eq!(
                tensor.integer_storage(),
                Some(&IntegerStorage::U64(Vec::new()))
            );
        }
        other => panic!("expected empty tensor, got {other:?}"),
    }
    assert_eq!(
        values.get("scalar_u64"),
        Some(&Value::Int(IntValue::U64(u64::MAX)))
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn load_save_roundtrip_preserves_every_complex_integer_tensor_class_exactly() {
    let _state = crate::builtins::io::mat::tests::state_guard();
    let cases = vec![
        (
            "i8",
            IntegerStorage::I8(vec![i8::MIN, i8::MAX]),
            IntegerStorage::I8(vec![1, -2]),
        ),
        (
            "u8",
            IntegerStorage::U8(vec![0, u8::MAX]),
            IntegerStorage::U8(vec![3, 4]),
        ),
        (
            "i16",
            IntegerStorage::I16(vec![i16::MIN, i16::MAX]),
            IntegerStorage::I16(vec![5, -6]),
        ),
        (
            "u16",
            IntegerStorage::U16(vec![0, u16::MAX]),
            IntegerStorage::U16(vec![7, 8]),
        ),
        (
            "i32",
            IntegerStorage::I32(vec![i32::MIN, i32::MAX]),
            IntegerStorage::I32(vec![9, -10]),
        ),
        (
            "u32",
            IntegerStorage::U32(vec![0, u32::MAX]),
            IntegerStorage::U32(vec![11, 12]),
        ),
        (
            "i64",
            IntegerStorage::I64(vec![i64::MIN, i64::MAX]),
            IntegerStorage::I64(vec![13, i64::MIN]),
        ),
        (
            "u64",
            IntegerStorage::U64(vec![1_u64 << 63, u64::MAX]),
            IntegerStorage::U64(vec![u64::MAX, 14]),
        ),
    ];
    let mut entries = Vec::new();
    for (name, real, imag) in &cases {
        let storage = IntegerComplexStorage::new(real.clone(), imag.clone()).expect("components");
        let tensor = ComplexTensor::new_integer(storage, vec![2, 1]).expect("typed complex");
        entries.push(((*name).to_string(), Value::ComplexTensor(tensor)));
    }

    let bytes = block_on(encode_workspace_to_mat_bytes(&entries)).expect("encode MAT bytes");
    let values: HashMap<_, _> = load_entries_from_bytes(bytes).into_iter().collect();

    for (name, real, imag) in cases {
        match values.get(name).expect("loaded typed complex tensor") {
            Value::ComplexTensor(tensor) => assert_eq!(
                tensor.integer_storage().cloned(),
                Some(IntegerComplexStorage::new(real, imag).expect("components"))
            ),
            other => panic!("expected typed complex tensor for {name}, got {other:?}"),
        }
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn load_save_roundtrip_preserves_nested_integer_tensors() {
    let _state = crate::builtins::io::mat::tests::state_guard();
    let unsigned =
        Tensor::new_integer(IntegerStorage::U64(vec![1_u64 << 63, u64::MAX]), vec![1, 2])
            .expect("unsigned tensor");
    let signed = Tensor::new_integer(IntegerStorage::I64(vec![i64::MIN, i64::MAX]), vec![2, 1])
        .expect("signed tensor");
    let cell = crate::make_cell(
        vec![
            Value::Tensor(unsigned.clone()),
            Value::Tensor(signed.clone()),
        ],
        1,
        2,
    )
    .expect("cell");
    let mut nested = runmat_value::UnboundedStructValueBuilder::new();
    nested.insert("unsigned", Value::Tensor(unsigned));
    nested.insert("values", cell);

    let bytes = block_on(encode_workspace_to_mat_bytes(&[(
        "nested".to_string(),
        Value::Struct(nested.finish()),
    )]))
    .expect("encode MAT bytes");
    let values: HashMap<_, _> = load_entries_from_bytes(bytes).into_iter().collect();

    let Value::Struct(nested) = values.get("nested").expect("nested struct") else {
        panic!("expected struct");
    };
    match nested.fields.get("unsigned") {
        Some(Value::Tensor(tensor)) => assert_eq!(
            tensor.integer_storage(),
            Some(&IntegerStorage::U64(vec![1_u64 << 63, u64::MAX]))
        ),
        other => panic!("expected unsigned tensor, got {other:?}"),
    }
    match nested.fields.get("values") {
        Some(Value::Cell(cell)) => {
            match &cell.data()[0] {
                Value::Tensor(tensor) => assert_eq!(
                    tensor.integer_storage(),
                    Some(&IntegerStorage::U64(vec![1_u64 << 63, u64::MAX]))
                ),
                other => panic!("expected unsigned cell tensor, got {other:?}"),
            }
            match &cell.data()[1] {
                Value::Tensor(tensor) => assert_eq!(
                    tensor.integer_storage(),
                    Some(&IntegerStorage::I64(vec![i64::MIN, i64::MAX]))
                ),
                other => panic!("expected signed cell tensor, got {other:?}"),
            }
        }
        other => panic!("expected cell, got {other:?}"),
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn load_save_real_sparse_roundtrip() {
    let _state = crate::builtins::io::mat::tests::state_guard();
    let sparse = SparseTensor::new(3, 3, vec![0, 1, 1, 3], vec![1, 0, 2], vec![4.0, 5.0, 6.0])
        .expect("sparse");
    let bytes = block_on(encode_workspace_to_mat_bytes(&[(
        "S".to_string(),
        Value::SparseTensor(sparse.clone()),
    )]))
    .unwrap();

    // Level 5 writers may store all allocated row indices but only
    // the used values. A short value buffer must still fail.
    use level5_reference as mat;
    let ints = |data: &[i32]| {
        mat::element(
            mat::MI_INT32,
            &data
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
            false,
        )
    };
    for count in [2, 3, 4] {
        let mut body = ints(&[1, 0, 2, 0]);
        body.extend(ints(&[0, 1, 1, 3]));
        let data = [4.0f64, 5.0, 6.0, 0.0]
            .into_iter()
            .take(count)
            .flat_map(f64::to_le_bytes)
            .collect::<Vec<_>>();
        body.extend(mat::element(mat::MI_DOUBLE, &data, false));
        let mut matrix = mat::matrix(5, &[3, 3], "S", &body, false);
        // Matrix tag, flags tag and first flags word precede nzmax.
        matrix[20..24].copy_from_slice(&4u32.to_le_bytes());
        let mut file = mat::header();
        file.extend(matrix);
        let result = read_mat_reader(&mut Cursor::new(file));
        if count == 2 {
            assert!(result.is_err());
        } else {
            assert_eq!(result.unwrap()[0].1, Value::SparseTensor(sparse.clone()));
        }
    }

    let entries = load_entries_from_bytes(bytes);
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].0, "S");
    assert_eq!(entries[0].1, Value::SparseTensor(sparse));
}

#[test]
fn load_save_native_single_sparse_roundtrip_preserves_dtype_and_values() {
    let _state = crate::builtins::io::mat::tests::state_guard();
    let sparse =
        SparseTensor::new_f32(3, 3, vec![0, 1, 1, 3], vec![1, 0, 2], vec![4.25, 5.5, 6.75])
            .expect("single sparse");
    let bytes = block_on(encode_workspace_to_mat_bytes(&[(
        "single_sparse".to_string(),
        Value::SparseTensor(sparse.clone()),
    )]))
    .expect("save single sparse");
    let entries = load_entries_from_bytes(bytes);
    assert_eq!(
        entries,
        vec![("single_sparse".to_string(), Value::SparseTensor(sparse))]
    );
}

#[test]
fn load_save_logical_sparse_roundtrip_preserves_pattern_and_class() {
    let _state = crate::builtins::io::mat::tests::state_guard();
    let sparse = SparseTensor::new_logical(3, 3, vec![0, 1, 1, 3], vec![1, 0, 2]).expect("logical");
    let bytes = block_on(encode_workspace_to_mat_bytes(&[(
        "logical_sparse".to_string(),
        Value::SparseTensor(sparse.clone()),
    )]))
    .expect("save logical sparse");
    let entries = load_entries_from_bytes(bytes);
    assert_eq!(
        entries,
        vec![("logical_sparse".to_string(), Value::SparseTensor(sparse))]
    );
}

#[test]
fn registered_load_gates_restored_sparse_integer_by_compatibility_mode() {
    let _state = crate::builtins::io::mat::tests::state_guard();
    let sparse = SparseTensor::new_integer(
        1,
        1,
        vec![0, 1],
        vec![0],
        IntegerStorage::U64(vec![u64::MAX]),
    )
    .expect("sparse integer");
    let bytes = block_on(encode_workspace_to_mat_bytes(&[(
        "S".to_string(),
        Value::SparseTensor(sparse),
    )]))
    .expect("encode sparse integer");
    let dir = tempdir().expect("tempdir");
    let path = dir.path().join("sparse_integer.mat");
    crate::builtins::common::test_support::fs::write(&path, bytes).expect("write MAT file");
    let args = [Value::String(path.to_string_lossy().into_owned().into())];

    {
        let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
        let error = crate::dispatcher::call_builtin("load", &args)
            .expect_err("MATLAB mode must reject restored sparse integer");
        assert_eq!(
            error.identifier(),
            Some("RunMat:compatibility:SparseIntegerExtension")
        );
    }
    {
        let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
        let restored = crate::dispatcher::call_builtin("load", &args).expect("RunMat mode load");
        assert!(matches!(
            restored.value(),
            Value::Struct(ref fields)
                if matches!(
                    fields.fields.get("S"),
                    Some(Value::SparseTensor(sparse))
                        if sparse.integer_storage()
                            == Some(&IntegerStorage::U64(vec![u64::MAX]))
                )
        ));
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn load_save_sparse_integer_roundtrips_preserve_every_dtype_and_exact_values() {
    let _state = crate::builtins::io::mat::tests::state_guard();
    let cases = [
        (
            "i8",
            SparseTensor::new_integer(
                2,
                1,
                vec![0, 2],
                vec![0, 1],
                IntegerStorage::I8(vec![i8::MIN, i8::MAX]),
            )
            .expect("int8 sparse"),
        ),
        (
            "u8",
            SparseTensor::new_integer(
                2,
                1,
                vec![0, 2],
                vec![0, 1],
                IntegerStorage::U8(vec![0, u8::MAX]),
            )
            .expect("uint8 sparse"),
        ),
        (
            "i16",
            SparseTensor::new_integer(
                2,
                1,
                vec![0, 2],
                vec![0, 1],
                IntegerStorage::I16(vec![i16::MIN, i16::MAX]),
            )
            .expect("int16 sparse"),
        ),
        (
            "u16",
            SparseTensor::new_integer(
                2,
                1,
                vec![0, 2],
                vec![0, 1],
                IntegerStorage::U16(vec![0, u16::MAX]),
            )
            .expect("uint16 sparse"),
        ),
        (
            "i32",
            SparseTensor::new_integer(
                2,
                1,
                vec![0, 2],
                vec![0, 1],
                IntegerStorage::I32(vec![i32::MIN, i32::MAX]),
            )
            .expect("int32 sparse"),
        ),
        (
            "u32",
            SparseTensor::new_integer(
                2,
                1,
                vec![0, 2],
                vec![0, 1],
                IntegerStorage::U32(vec![0, u32::MAX]),
            )
            .expect("uint32 sparse"),
        ),
        (
            "i64",
            SparseTensor::new_integer(
                4,
                3,
                vec![0, 1, 1, 3],
                vec![0, 1, 3],
                IntegerStorage::I64(vec![i64::MIN + 1, i64::MAX, -(1_i64 << 54)]),
            )
            .expect("int64 sparse"),
        ),
        (
            "u64",
            SparseTensor::new_integer(
                2,
                4,
                vec![0, 0, 1, 2, 2],
                vec![1, 0],
                IntegerStorage::U64(vec![(1_u64 << 53) + 1, u64::MAX]),
            )
            .expect("uint64 sparse"),
        ),
    ];

    let workspace: Vec<_> = cases
        .iter()
        .map(|(name, sparse)| (name.to_string(), Value::SparseTensor(sparse.clone())))
        .collect();
    let bytes = block_on(encode_workspace_to_mat_bytes(&workspace)).expect("encode MAT bytes");
    let entries: HashMap<_, _> = load_entries_from_bytes(bytes).into_iter().collect();

    for (name, expected) in cases {
        let Value::SparseTensor(actual) = entries.get(name).expect("loaded sparse") else {
            panic!("expected sparse matrix");
        };
        assert_eq!(actual.shape(), expected.shape());
        assert_eq!(actual.col_ptrs, expected.col_ptrs);
        assert_eq!(actual.row_indices, expected.row_indices);
        assert_eq!(actual.integer_storage(), expected.integer_storage());
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn load_save_empty_sparse_integer_roundtrip_preserves_dtype_and_shape() {
    let _state = crate::builtins::io::mat::tests::state_guard();
    let sparse = SparseTensor::new_integer(
        0,
        5,
        vec![0, 0, 0, 0, 0, 0],
        Vec::new(),
        IntegerStorage::U64(Vec::new()),
    )
    .expect("empty sparse");
    let bytes = block_on(encode_workspace_to_mat_bytes(&[(
        "empty".to_string(),
        Value::SparseTensor(sparse),
    )]))
    .expect("encode MAT bytes");

    let entries = load_entries_from_bytes(bytes);
    let Value::SparseTensor(actual) = &entries[0].1 else {
        panic!("expected sparse matrix");
    };
    assert_eq!(actual.shape(), vec![0, 5]);
    assert_eq!(actual.col_ptrs, vec![0, 0, 0, 0, 0, 0]);
    assert_eq!(
        actual.integer_storage(),
        Some(&IntegerStorage::U64(Vec::new()))
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn load_option_before_filename() {
    let _state = crate::builtins::io::mat::tests::state_guard();
    ensure_test_resolver();
    set_workspace(&[("alpha", Value::Num(1.0)), ("beta", Value::Num(2.0))]);
    let dir = tempdir().unwrap();
    let path = dir.path().join("option_first.mat");
    let save_arg = Value::from(path.to_string_lossy().to_string());
    block_on(crate::call_builtin_async(
        "save",
        std::slice::from_ref(&save_arg),
    ))
    .unwrap();

    let eval = block_on(evaluate(&[
        Value::from("-mat"),
        Value::from(path.to_string_lossy().to_string()),
        Value::from("beta"),
    ]))
    .expect("load with option first");
    let vars = eval.variables();
    assert_eq!(vars.len(), 1);
    assert_eq!(vars[0].0, "beta");
    assert!(matches!(vars[0].1, Value::Num(2.0)));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn load_char_array_names_trimmed() {
    let _state = crate::builtins::io::mat::tests::state_guard();
    ensure_test_resolver();
    set_workspace(&[("short", Value::Num(5.0)), ("longer", Value::Num(9.0))]);
    let dir = tempdir().unwrap();
    let path = dir.path().join("char_names.mat");
    let save_arg = Value::from(path.to_string_lossy().to_string());
    block_on(crate::call_builtin_async(
        "save",
        std::slice::from_ref(&save_arg),
    ))
    .unwrap();

    let cols = 6;
    let mut data = Vec::new();
    for name in ["short", "longer"] {
        let mut chars: Vec<char> = name.chars().collect();
        while chars.len() < cols {
            chars.push(' ');
        }
        data.extend(chars);
    }
    let name_array = CharArray::from_unicode_scalars(data, 2, cols).unwrap();

    let eval = block_on(evaluate(&[
        Value::from(path.to_string_lossy().to_string()),
        Value::CharArray(name_array),
    ]))
    .expect("load with char array names");
    let vars = eval.variables();
    assert_eq!(vars.len(), 2);
    assert_eq!(vars[0].0, "short");
    assert!(matches!(vars[0].1, Value::Num(5.0)));
    assert_eq!(vars[1].0, "longer");
    assert!(matches!(vars[1].1, Value::Num(9.0)));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn load_duplicate_names_last_wins() {
    let _state = crate::builtins::io::mat::tests::state_guard();
    ensure_test_resolver();
    set_workspace(&[("dup", Value::Num(11.0))]);
    let dir = tempdir().unwrap();
    let path = dir.path().join("duplicates.mat");
    let save_arg = Value::from(path.to_string_lossy().to_string());
    block_on(crate::call_builtin_async(
        "save",
        std::slice::from_ref(&save_arg),
    ))
    .unwrap();

    let eval = block_on(evaluate(&[
        Value::from(path.to_string_lossy().to_string()),
        Value::from("dup"),
        Value::from("dup"),
    ]))
    .expect("load with duplicate names");
    let vars = eval.variables();
    assert_eq!(vars.len(), 1);
    assert_eq!(vars[0].0, "dup");
    assert!(matches!(vars[0].1, Value::Num(11.0)));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
#[cfg(feature = "wgpu")]
fn load_wgpu_tensor_roundtrip() {
    let _state = crate::builtins::io::mat::tests::state_guard();
    ensure_test_resolver();
    if runmat_accelerate::backend::wgpu::provider::register_wgpu_provider(
        runmat_accelerate::backend::wgpu::provider::WgpuProviderOptions::default(),
    )
    .is_err()
    {
        return;
    }
    let Some(provider) = runmat_accelerate_api::provider() else {
        return;
    };

    use runmat_accelerate_api::HostTensorView;

    let tensor = Tensor::new(vec![0.0, 1.0, 2.0, 3.0], vec![2, 2]).unwrap();
    let view = HostTensorView {
        data: &tensor.materialize_f64(),
        shape: tensor.shape(),
    };
    let handle = provider.upload(&view).expect("upload tensor");
    set_workspace(&[("gpu_var", Value::GpuTensor(handle))]);

    let dir = tempdir().unwrap();
    let path = dir.path().join("wgpu_load.mat");
    let save_args = vec![
        Value::from(path.to_string_lossy().to_string()),
        Value::from("gpu_var"),
    ];
    block_on(crate::call_builtin_async("save", &save_args)).unwrap();

    let eval = block_on(evaluate(&[Value::from(path.to_string_lossy().to_string())]))
        .expect("load wgpu file");
    let struct_value = eval.first_output().unwrap();
    match struct_value.value() {
        Value::Struct(sv) => match sv.fields.get("gpu_var") {
            Some(Value::Tensor(t)) => {
                assert_eq!(t.shape(), &[2, 2]);
                assert_eq!(t.materialize_f64(), tensor.materialize_f64());
            }
            other => panic!("expected tensor, got {other:?}"),
        },
        other => panic!("expected struct, got {other:?}"),
    }
}
