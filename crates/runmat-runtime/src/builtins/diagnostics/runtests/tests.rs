use super::*;
use runmat_value::{
    CellArray, CharArray, IntegerStorage, LogicalArray, StringArray, Tensor, Utf16CodeUnit,
};

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn first_argument_detection_preserves_target_arrays_and_decode_errors() {
    let targets = Value::StringArray(
        StringArray::new(vec!["one".into(), "two".into()], vec![1, 2]).expect("valid target array"),
    );
    assert!(!is_option_name(&targets).expect("target arrays remain targets"));

    let malformed = Value::CharArray(
        CharArray::from_code_units(vec![Utf16CodeUnit::from_raw(0xd83d)], 1, 1)
            .expect("valid character geometry"),
    );
    let error = is_option_name(&malformed).expect_err("invalid UTF-16 is not an option");
    assert_eq!(error.identifier(), RUNTESTS_ERROR_INVALID_INPUT.identifier);
}

#[test]
fn finite_test_discovery_refuses_before_missing_target_resolution() {
    use crate::context::{
        ParallelCapability, RuntimeContext, RuntimeParallelResources, RuntimeParallelService,
        RuntimeServicePorts,
    };
    use std::rc::Rc;
    struct Finite;
    impl RuntimeParallelService for Finite {
        fn supports(&self, _: ParallelCapability) -> bool {
            false
        }
        fn placement_resources(&self) -> RuntimeParallelResources {
            RuntimeParallelResources {
                memory_available_bytes: Some(1),
                ..Default::default()
            }
        }
    }
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(RuntimeServicePorts::default().with_parallel(Rc::new(Finite)));
    let args = crate::call::BuiltinArguments::from_borrowed(
        &[Value::String("/absent/testMissing.m".into())],
        None,
    )
    .unwrap();
    let error =
        futures::executor::block_on(resolve_runtests_targets(args, Some(&runtime))).unwrap_err();
    assert_eq!(
        error.identifier(),
        Some("RunMat:Placement:InsufficientResourceEvidence")
    );
}

#[test]
fn runtime_identity_is_the_single_canonical_default_binding() {
    let entry =
        runmat_builtins::builtin_catalog_entry_by_name("runtests").expect("canonical runtests");
    let bindings = crate::builtin::runtime_builtin_bindings_by_name("runtests");
    assert_eq!(bindings.len(), 1);
    assert_eq!(
        bindings[0].identity,
        entry.binding_identity(&entry.bindings[0])
    );
}

#[test]
fn parse_accepts_target_and_include_subfolders() {
    let opts = parse_options(vec![
        Value::String("tests".to_string().into()),
        Value::String("IncludeSubfolders".to_string().into()),
        Value::Bool(true),
    ])
    .expect("parse options");
    assert_eq!(opts.targets, vec!["tests"]);
    assert!(opts.include_subfolders);
}

#[test]
fn parse_accepts_coverage_collection() {
    let options = parse_options(vec![Value::String("Coverage".into()), Value::Bool(true)]).unwrap();
    assert!(!options.strict);
    let strict = parse_options(vec![Value::String("Strict".into()), Value::Num(1.0)]).unwrap();
    assert!(strict.strict);
    assert!(options.coverage);
}

#[test]
fn parse_rejects_integer_flags_other_than_exact_zero_or_one() {
    let flag = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U8(vec![2]), vec![1, 1]).expect("scalar uint8 flag"),
    );
    let error = parse_options(vec![
        Value::String("IncludeSubfolders".to_string().into()),
        flag,
    ])
    .expect_err("invalid integer flag");
    assert_eq!(error.identifier(), Some("RunMat:runtests:InvalidInput"));
    assert!(error.message().contains("0 or 1"));
}

#[test]
fn parse_rejects_parallel_execution() {
    let err = parse_options(vec![
        Value::String("UseParallel".to_string().into()),
        Value::LogicalArray(LogicalArray::new(vec![1], vec![1, 1]).unwrap()),
    ])
    .unwrap_err();
    assert_eq!(
        err.identifier().map(str::to_string),
        Some("RunMat:runtests:UnsupportedOption".to_string())
    );
}

#[test]
fn string_collection_accepts_cell_targets() {
    let cell = CellArray::new(
        vec![
            Value::CharArray(CharArray::new_row("testOne")),
            Value::String("testTwo".to_string().into()),
        ],
        1,
        2,
    )
    .unwrap();
    assert_eq!(
        value_to_strings(&Value::Cell(cell)).unwrap(),
        vec!["testOne".to_string(), "testTwo".to_string()]
    );
}

#[test]
fn discovers_matlab_test_file_names() {
    assert!(is_test_file(Path::new("testSmoke.m")));
    assert!(is_test_file(Path::new("SmokeTest.m")));
    assert!(!is_test_file(Path::new("helper.m")));
    assert!(!is_test_file(Path::new("testSmoke.txt")));
}

#[test]
fn string_array_targets_are_flattened() {
    let array = StringArray::new(vec!["a".into(), "b".into()], vec![1, 2]).unwrap();
    assert_eq!(
        value_to_strings(&Value::StringArray(array)).unwrap(),
        vec!["a".to_string(), "b".to_string()]
    );
}
