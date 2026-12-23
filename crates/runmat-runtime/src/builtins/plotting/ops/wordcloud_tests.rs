use super::*;
use crate::builtins::plotting::get::get_builtin;
use crate::builtins::plotting::set::set_builtin;
use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use crate::builtins::plotting::{clear_figure, clone_figure, reset_hold_state_for_run};
use runmat_value::CellArray;

fn setup() -> crate::builtins::plotting::state::PlotTestLockGuard {
    let guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    guard
}

fn str_array(values: &[&str], shape: Vec<usize>) -> Value {
    Value::StringArray(
        StringArray::new(
            values.iter().map(|value| value.to_string()).collect(),
            shape,
        )
        .unwrap(),
    )
}

fn tensor(values: Vec<f64>, shape: Vec<usize>) -> Value {
    Value::Tensor(Tensor::new(values, shape).unwrap())
}

fn integer_scalar_storages(value: u64) -> [runmat_value::IntegerStorage; 8] {
    [
        runmat_value::IntegerStorage::I8(vec![value as i8]),
        runmat_value::IntegerStorage::I16(vec![value as i16]),
        runmat_value::IntegerStorage::I32(vec![value as i32]),
        runmat_value::IntegerStorage::I64(vec![value as i64]),
        runmat_value::IntegerStorage::U8(vec![value as u8]),
        runmat_value::IntegerStorage::U16(vec![value as u16]),
        runmat_value::IntegerStorage::U32(vec![value as u32]),
        runmat_value::IntegerStorage::U64(vec![value]),
    ]
}

#[test]
fn wordcloud_integer_options_read_all_typed_storage_classes_exactly() {
    for storage in integer_scalar_storages(2) {
        let tensor = Tensor::new_integer(storage, vec![1, 1]).expect("integer option");
        let value = Value::Tensor(tensor);

        let mut options = WordCloudOptions::default();
        apply_option(&mut options, "maxdisplaywords", &value).expect("MaxDisplayWords");
        assert_eq!(options.max_display_words, 2);
        apply_option(&mut options, "layoutnum", &value).expect("LayoutNum");
        assert_eq!(options.layout_num, 2);
    }
}

#[test]
fn wordcloud_parent_reads_all_typed_storage_classes_exactly() {
    for storage in integer_scalar_storages(1) {
        let tensor = Tensor::new_integer(storage, vec![1, 1]).expect("integer parent");
        assert_eq!(
            numeric_figure_parent(&Value::Tensor(tensor)),
            Some(FigureHandle::from(1))
        );
    }
}

#[test]
fn wordcloud_runmat_extensions_are_gated_before_chart_selection() {
    let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
    let parent_error = futures::executor::block_on(wordcloud_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(1.0),
            str_array(&["alpha"], vec![1, 1]),
        ]),
    ))
    .expect_err("numeric parent is a gated extension");
    assert_eq!(
        parent_error.identifier(),
        WORDCLOUD_NUMERIC_PARENT_EXTENSION.error_identifier
    );

    let property_error = futures::executor::block_on(wordcloud_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            str_array(&["alpha"], vec![1, 1]),
            Value::String("MaxDisplayWords".into()),
            Value::Int(IntValue::U8(1)),
        ]),
    ))
    .expect_err("typed integer property is a gated extension");
    assert_eq!(
        property_error.identifier(),
        WORDCLOUD_INTEGER_PROPERTIES_EXTENSION.error_identifier
    );
}

#[test]
fn wordcloud_numeric_vector_reads_typed_integer_storage_exactly() {
    let sizes = Tensor::new_integer(runmat_value::IntegerStorage::U16(vec![2, 4, 8]), vec![1, 3])
        .expect("typed size vector");

    assert_eq!(
        numeric_vector(&Value::Tensor(sizes), "SizeData").expect("numeric vector"),
        vec![2.0, 4.0, 8.0]
    );
}

#[test]
fn wordcloud_color_reads_typed_integer_storage_exactly() {
    let color = Tensor::new_integer(runmat_value::IntegerStorage::U16(vec![1, 0, 0]), vec![1, 3])
        .expect("typed color vector");

    assert_eq!(
        color_list(&Value::Tensor(color), "Color", None).expect("color list"),
        vec![Vec4::new(1.0, 0.0, 0.0, 1.0)]
    );
}

#[test]
fn wordcloud_color_matrix_reads_typed_integer_storage_exactly() {
    let color = Tensor::new_integer(
        runmat_value::IntegerStorage::U16(vec![1, 0, 0, 1, 0, 0]),
        vec![2, 3],
    )
    .expect("typed color matrix");

    assert_eq!(
        color_list(&Value::Tensor(color), "Color", Some(2)).expect("color list"),
        vec![Vec4::new(1.0, 0.0, 0.0, 1.0), Vec4::new(0.0, 1.0, 0.0, 1.0)]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn wordcloud_preserves_dense_rank_one_color_matrix_geometry() {
    let _guard = setup();
    let handle = futures::executor::block_on(wordcloud_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            str_array(&["alpha"], vec![1, 1]),
            tensor(vec![2.0], vec![1, 1]),
            Value::String("Color".into()),
            tensor(vec![1.0, 0.0, 0.0], vec![3]),
        ]),
    ))
    .expect("rank-one RGB data is one color row");
    assert!(handle.is_finite());

    let error = futures::executor::block_on(wordcloud_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            str_array(&["alpha"], vec![1, 1]),
            tensor(vec![2.0], vec![1, 1]),
            Value::String("Color".into()),
            tensor(vec![1.0], Vec::new()),
        ]),
    ))
    .expect_err("rank-zero color data has no RGB columns");
    assert!(error.message().contains("three columns"));
}

#[test]
fn descriptor_covers_documented_common_forms() {
    let labels = WORDCLOUD_DESCRIPTOR
        .signatures
        .iter()
        .map(|sig| sig.label)
        .collect::<Vec<_>>();
    assert!(labels.contains(&"wc = wordcloud(str)"));
    assert!(labels.contains(&"wc = wordcloud(documents)"));
    assert!(labels.contains(&"wc = wordcloud(bag)"));
    assert!(labels.contains(&"wc = wordcloud(words, sizeData)"));
    assert!(labels.contains(&"wc = wordcloud(tbl, wordVar, sizeVar)"));
    assert!(labels.contains(&"wc = wordcloud(C)"));
}

#[test]
fn wordcloud_from_words_sizes_exposes_chart_properties() {
    let _guard = setup();
    let handle = futures::executor::block_on(wordcloud_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            str_array(&["alpha", "beta", "gamma"], vec![1, 3]),
            tensor(vec![3.0, 7.0, 2.0], vec![1, 3]),
            Value::String("MaxDisplayWords".into()),
            Value::Num(2.0),
            Value::String("Shape".into()),
            Value::String("rectangle".into()),
        ]),
    ))
    .unwrap();

    let words = get_builtin(vec![Value::Num(handle), Value::String("WordData".into())]).unwrap();
    let Value::StringArray(words) = words else {
        panic!("expected WordData string array");
    };
    assert_eq!(words.data(), vec!["alpha", "beta", "gamma"]);
    assert_eq!(
        get_builtin(vec![
            Value::Num(handle),
            Value::String("MaxDisplayWords".into())
        ])
        .unwrap(),
        Value::Num(2.0)
    );
    assert_eq!(
        get_builtin(vec![Value::Num(handle), Value::String("Shape".into())]).unwrap(),
        Value::String("rectangle".into())
    );

    let figure = clone_figure(crate::builtins::plotting::current_figure_handle()).unwrap();
    assert_eq!(figure.axes_text_annotations(0).len(), 2);
}

#[test]
fn wordcloud_accepts_figure_parent_and_chart_properties() {
    let _guard = setup();
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let parent = crate::builtins::plotting::current_figure_handle();
    let handle = futures::executor::block_on(wordcloud_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(parent.as_u32() as f64),
            str_array(&["alpha", "beta"], vec![1, 2]),
            tensor(vec![1.0, 2.0], vec![1, 2]),
            Value::String("Title".into()),
            Value::String("Vocabulary".into()),
            Value::String("Box".into()),
            Value::String("on".into()),
            Value::String("DisplayName".into()),
            Value::String("Client words".into()),
            Value::String("Tag".into()),
            Value::String("wc1".into()),
        ]),
    ))
    .unwrap();

    assert_eq!(
        get_builtin(vec![Value::Num(handle), Value::String("Parent".into())]).unwrap(),
        Value::Num(parent.as_u32() as f64)
    );
    assert_eq!(
        get_builtin(vec![
            Value::Num(handle),
            Value::String("DisplayName".into())
        ])
        .unwrap(),
        Value::String("Client words".into())
    );
    assert_eq!(
        get_builtin(vec![Value::Num(handle), Value::String("Tag".into())]).unwrap(),
        Value::String("wc1".into())
    );

    let figure = clone_figure(parent).unwrap();
    let meta = figure.axes_metadata(0).unwrap();
    assert_eq!(meta.title.as_deref(), Some("Vocabulary"));
    assert!(meta.box_enabled);
}

#[test]
fn wordcloud_counts_text_and_tokenized_documents() {
    let _guard = setup();
    let handle = futures::executor::block_on(wordcloud_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![Value::String(
            "alpha beta alpha and gamma".into(),
        )]),
    ))
    .unwrap();
    let sizes = get_builtin(vec![Value::Num(handle), Value::String("SizeData".into())]).unwrap();
    let Value::Tensor(sizes) = sizes else {
        panic!("expected SizeData tensor");
    };
    assert_eq!(sizes.materialize_f64(), vec![2.0, 1.0, 1.0]);

    let docs = tokenized_document_object(vec![
        vec!["delta".into(), "epsilon".into(), "delta".into()],
        vec!["epsilon".into()],
    ]);
    let handle = futures::executor::block_on(wordcloud_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![docs]),
    ))
    .unwrap();
    let words = get_builtin(vec![Value::Num(handle), Value::String("WordData".into())]).unwrap();
    let Value::StringArray(words) = words else {
        panic!("expected WordData string array");
    };
    assert_eq!(words.data(), vec!["delta", "epsilon"]);
}

#[test]
fn wordcloud_accepts_bag_ngram_categorical_and_table_inputs() {
    let _guard = setup();
    let bag = bag_of_ngrams_object(&["alpha", "beta", "alpha", "gamma"], vec![2.0, 1.0]);
    let handle = futures::executor::block_on(wordcloud_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![bag]),
    ))
    .unwrap();
    let words = get_builtin(vec![Value::Num(handle), Value::String("WordData".into())]).unwrap();
    let Value::StringArray(words) = words else {
        panic!("expected ngram labels");
    };
    assert_eq!(words.data(), vec!["alpha alpha", "beta gamma"]);

    let categorical = categorical_object(&["red", "blue"], vec![1.0, 2.0, 1.0]);
    let handle = futures::executor::block_on(wordcloud_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![categorical]),
    ))
    .unwrap();
    let sizes = get_builtin(vec![Value::Num(handle), Value::String("SizeData".into())]).unwrap();
    let Value::Tensor(sizes) = sizes else {
        panic!("expected categorical counts");
    };
    assert_eq!(sizes.materialize_f64(), vec![2.0, 1.0]);

    let table = table_object(
        &["Word", "Count"],
        vec![
            str_array(&["alpha", "beta"], vec![2, 1]),
            tensor(vec![5.0, 1.0], vec![2, 1]),
        ],
    );
    let handle = futures::executor::block_on(wordcloud_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            table,
            Value::String("Word".into()),
            Value::String("Count".into()),
        ]),
    ))
    .unwrap();
    assert_eq!(
        get_builtin(vec![
            Value::Num(handle),
            Value::String("MaxDisplayWords".into())
        ])
        .unwrap(),
        Value::Num(100.0)
    );
}

#[test]
fn wordcloud_set_refreshes_properties_and_rendering() {
    let _guard = setup();
    let handle = futures::executor::block_on(wordcloud_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            str_array(&["alpha", "beta", "gamma"], vec![1, 3]),
            tensor(vec![1.0, 2.0, 3.0], vec![1, 3]),
        ]),
    ))
    .unwrap();
    set_builtin(vec![
        Value::Num(handle),
        Value::String("MaxDisplayWords".into()),
        Value::Num(1.0),
        Value::String("Visible".into()),
        Value::String("off".into()),
    ])
    .unwrap();
    assert_eq!(
        get_builtin(vec![Value::Num(handle), Value::String("Visible".into())]).unwrap(),
        Value::String("off".into())
    );
    let figure = clone_figure(crate::builtins::plotting::current_figure_handle()).unwrap();
    assert!(!figure.axes_text_annotations(0)[0].style.visible);
}

#[test]
fn wordcloud_set_gates_typed_integer_properties_before_mutation() {
    let _guard = setup();
    let handle = futures::executor::block_on(wordcloud_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            str_array(&["alpha", "beta"], vec![1, 2]),
            tensor(vec![1.0, 2.0], vec![1, 2]),
        ]),
    ))
    .unwrap();
    let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
    let error = set_builtin(vec![
        Value::Num(handle),
        Value::String("MaxDisplayWords".into()),
        Value::Int(IntValue::U8(1)),
    ])
    .expect_err("typed integer set value is a gated extension");
    assert_eq!(
        error.identifier(),
        WORDCLOUD_INTEGER_PROPERTIES_EXTENSION.error_identifier
    );
}

#[test]
fn wordcloud_rejects_invalid_sizes_and_unsupported_lda() {
    let _guard = setup();
    let err = futures::executor::block_on(wordcloud_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            str_array(&["alpha"], vec![1, 1]),
            tensor(vec![-1.0], vec![1, 1]),
        ]),
    ))
    .expect_err("negative sizes should fail");
    assert_eq!(err.identifier(), ERROR_INVALID_ARGUMENT.identifier);

    let err = futures::executor::block_on(wordcloud_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            str_array(&["alpha", "beta"], vec![1, 2]),
            tensor(vec![1.0, 2.0], vec![1, 2]),
            Value::String("Color".into()),
            tensor(
                vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                vec![3, 3],
            ),
        ]),
    ))
    .expect_err("Color rows must match words at creation");
    assert!(err.to_string().contains("Color matrix rows"));

    let lda = Value::Object(ObjectInstance::new("ldaModel"));
    let err = futures::executor::block_on(wordcloud_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![lda, Value::Num(1.0)]),
    ))
    .expect_err("LDA model should be explicit unsupported");
    assert!(err.to_string().contains("ldaModel"));
}

#[test]
fn wordcloud_rejects_unrepresentable_integer_options_before_cast() {
    let boundary = if usize::BITS == 64 {
        usize::MAX as f64
    } else {
        (usize::MAX as f64) + 1.0
    };
    assert!(max_display_words_value(&Value::Num(boundary)).is_err());
}

fn tokenized_document_object(documents: Vec<Vec<String>>) -> Value {
    let doc_count = documents.len();
    let cell_values = documents
        .into_iter()
        .map(|words| {
            Value::StringArray(StringArray::new(words.clone(), vec![1, words.len()]).unwrap())
        })
        .collect::<Vec<_>>();
    let mut object =
        runmat_value::UnboundedObjectBuilder::with_property_capacity("tokenizedDocument", 1);
    object.insert(
        "Documents".into(),
        Value::Cell(CellArray::new(cell_values, doc_count, 1).unwrap()),
    );
    Value::Object(object.finish())
}

fn bag_of_ngrams_object(ngrams_column_major: &[&str], counts: Vec<f64>) -> Value {
    let mut object = runmat_value::UnboundedObjectBuilder::with_property_capacity("bagOfNgrams", 2);
    object.insert("Ngrams".into(), str_array(ngrams_column_major, vec![2, 2]));
    object.insert("Counts".into(), tensor(counts, vec![1, 2]));
    Value::Object(object.finish())
}

fn categorical_object(categories: &[&str], codes: Vec<f64>) -> Value {
    let mut object = runmat_value::UnboundedObjectBuilder::with_property_capacity("categorical", 2);
    object.insert(
        "Categories".into(),
        str_array(categories, vec![1, categories.len()]),
    );
    object.insert("Codes".into(), tensor(codes.clone(), vec![codes.len(), 1]));
    Value::Object(object.finish())
}

fn table_object(names: &[&str], columns: Vec<Value>) -> Value {
    let mut variables = runmat_value::UnboundedStructValueBuilder::new();
    for (name, column) in names.iter().zip(columns) {
        variables.insert(*name, column);
    }
    let mut props = runmat_value::UnboundedStructValueBuilder::new();
    props.insert("VariableNames", str_array(names, vec![1, names.len()]));
    let mut object = runmat_value::UnboundedObjectBuilder::with_property_capacity("table", 3);
    object.insert(
        TABLE_VARIABLES_FIELD.into(),
        Value::Struct(variables.finish()),
    );
    let props = props.finish();
    object.insert(TABLE_PROPERTIES_FIELD.into(), Value::Struct(props.clone()));
    object.insert("Properties".into(), Value::Struct(props));
    Value::Object(object.finish())
}
