use super::*;
use crate::builtins::plotting::get::get_builtin;
use crate::builtins::plotting::set::set_builtin;
use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use crate::builtins::plotting::{
    clear_figure, clone_figure, current_figure_handle, reset_hold_state_for_run,
};
use runmat_plot::plots::PlotElement;
use runmat_value::{CellArray, IntegerStorage, StringArray, Value};

async fn heatmap_builtin(args: Vec<Value>) -> crate::BuiltinResult<f64> {
    super::heatmap_builtin(crate::call::BuiltinArguments::from_borrowed(&args, None)?).await
}

fn setup() -> crate::builtins::plotting::state::PlotTestLockGuard {
    let guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    guard
}

fn tensor(data: Vec<f64>, rows: usize, cols: usize) -> Tensor {
    Tensor::new(data, vec![rows, cols]).expect("heatmap test matrix")
}

fn int_tensor(data: Vec<i16>, rows: usize, cols: usize) -> Tensor {
    Tensor::new_integer(runmat_value::IntegerStorage::I16(data), vec![rows, cols])
        .expect("integer tensor")
}

#[test]
fn heatmap_transpose_reads_typed_integer_storage_exactly() {
    let transposed = transpose_for_surface(&int_tensor(vec![1, 2, 3, 4, 5, 6], 2, 3));

    assert_eq!(transposed.shape(), [3, 2]);
    assert_eq!(
        transposed.materialize_f64(),
        vec![1.0, 3.0, 5.0, 2.0, 4.0, 6.0]
    );
    assert_eq!(transposed.numeric_dtype(), runmat_value::NumericDType::I16);
    assert_eq!(
        transposed.integer_storage(),
        Some(&runmat_value::IntegerStorage::I16(vec![1, 3, 5, 2, 4, 6]))
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn heatmap_preserves_dense_rank_one_grid_and_rank_zero_rejection() {
    let _guard = setup();
    let handle = futures::executor::block_on(heatmap_builtin(vec![Value::Tensor(
        Tensor::new(vec![1.0, 2.0, 3.0], vec![3]).expect("rank-one CData"),
    )]))
    .expect("rank-one CData is one heatmap row");
    assert!(handle.is_finite());
    let figure = clone_figure(current_figure_handle()).expect("heatmap figure");
    let PlotElement::Surface(surface) = figure.plots().next().expect("heatmap surface") else {
        panic!("expected heatmap surface")
    };
    assert_eq!(surface.x_data, vec![1.0, 2.0, 3.0]);
    assert_eq!(surface.y_data, vec![1.0]);

    let error = futures::executor::block_on(heatmap_builtin(vec![Value::Tensor(
        Tensor::new(vec![1.0], Vec::new()).expect("rank-zero CData"),
    )]))
    .expect_err("rank-zero CData has no grid extent");
    assert!(error.message().contains("at least a 2-D grid"));
}

#[test]
fn heatmap_cdata_builds_heatmap_handle() {
    let _guard = setup();
    let handle = futures::executor::block_on(heatmap_builtin(vec![Value::Tensor(tensor(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        2,
        3,
    ))]))
    .expect("heatmap should render");
    assert!(handle.is_finite());

    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Surface(surface) = fig.plots().next().unwrap() else {
        panic!("expected surface");
    };
    assert!(surface.flatten_z);
    assert!(surface.image_mode);
    assert_eq!(surface.x_data, vec![1.0, 2.0, 3.0]);
    assert_eq!(surface.y_data, vec![1.0, 2.0]);
    // Rows are drawn in reverse so the first row is at the top, as in MATLAB.
    assert_eq!(
        surface.z_data.as_deref(),
        Some(&[vec![2.0, 1.0], vec![4.0, 3.0], vec![6.0, 5.0]][..])
    );
    assert!(fig.axes_metadata(0).unwrap().colorbar_enabled);
}

#[test]
fn heatmap_accepts_labels_and_exposes_chart_properties() {
    let _guard = setup();
    let x = CellArray::new(
        vec![
            Value::String("Small".into()),
            Value::String("Medium".into()),
            Value::String("Large".into()),
        ],
        1,
        3,
    )
    .unwrap();
    let y = CellArray::new(
        vec![
            Value::String("Green".into()),
            Value::String("Red".into()),
            Value::String("Blue".into()),
            Value::String("Gray".into()),
        ],
        1,
        4,
    )
    .unwrap();
    let cdata = tensor(
        vec![
            45.0, 43.0, 32.0, 23.0, 60.0, 54.0, 94.0, 95.0, 32.0, 76.0, 68.0, 58.0,
        ],
        4,
        3,
    );
    let handle = futures::executor::block_on(heatmap_builtin(vec![
        Value::Cell(x),
        Value::Cell(y),
        Value::Tensor(cdata),
    ]))
    .expect("heatmap should render");

    set_builtin(vec![
        Value::Num(handle),
        Value::String("Title".into()),
        Value::String("T-Shirt Orders".into()),
        Value::String("XLabel".into()),
        Value::String("Sizes".into()),
        Value::String("YLabel".into()),
        Value::String("Colors".into()),
    ])
    .unwrap();

    assert_eq!(
        get_builtin(vec![Value::Num(handle), Value::String("Title".into())]).unwrap(),
        Value::String("T-Shirt Orders".into())
    );
    assert_eq!(
        get_builtin(vec![Value::Num(handle), Value::String("XLabel".into())]).unwrap(),
        Value::String("Sizes".into())
    );
    let fig = clone_figure(current_figure_handle()).unwrap();
    let meta = fig.axes_metadata(0).unwrap();
    assert_eq!(
        meta.x_tick_labels.as_deref().unwrap(),
        &vec![
            "Small".to_string(),
            "Medium".to_string(),
            "Large".to_string()
        ]
    );
    // The first row is drawn at the top, so the axis labels run bottom-up reversed.
    assert_eq!(
        meta.y_tick_labels.as_deref().unwrap(),
        &vec![
            "Gray".to_string(),
            "Blue".to_string(),
            "Red".to_string(),
            "Green".to_string()
        ]
    );
    let labels = get_builtin(vec![
        Value::Num(handle),
        Value::String("XDisplayLabels".into()),
    ])
    .unwrap();
    let Value::StringArray(labels) = labels else {
        panic!("expected string array");
    };
    assert_eq!(labels.data(), vec!["Small", "Medium", "Large"]);

    set_builtin(vec![
        Value::Num(handle),
        Value::String("XDisplayLabels".into()),
        Value::Cell(
            CellArray::new(
                vec![
                    Value::String("S".into()),
                    Value::String("M".into()),
                    Value::String("L".into()),
                ],
                1,
                3,
            )
            .unwrap(),
        ),
        Value::String("YDisplayLabels".into()),
        Value::Cell(
            CellArray::new(
                vec![
                    Value::String("G".into()),
                    Value::String("R".into()),
                    Value::String("B".into()),
                    Value::String("Y".into()),
                ],
                1,
                4,
            )
            .unwrap(),
        ),
    ])
    .unwrap();
    let fig = clone_figure(current_figure_handle()).unwrap();
    let meta = fig.axes_metadata(0).unwrap();
    assert_eq!(
        meta.x_tick_labels.as_deref().unwrap(),
        &vec!["S".to_string(), "M".to_string(), "L".to_string()]
    );
    assert_eq!(
        meta.y_tick_labels.as_deref().unwrap(),
        &vec![
            "Y".to_string(),
            "B".to_string(),
            "R".to_string(),
            "G".to_string()
        ]
    );
}

#[test]
fn heatmap_rejects_bad_property_pairs_before_mutating_figure() {
    let _guard = setup();
    let before = clone_figure(current_figure_handle())
        .map(|figure| figure.plots().count())
        .unwrap_or(0);

    let err = futures::executor::block_on(heatmap_builtin(vec![
        Value::Cell(
            CellArray::new(
                vec![Value::String("A".into()), Value::String("B".into())],
                1,
                2,
            )
            .unwrap(),
        ),
        Value::Cell(
            CellArray::new(
                vec![Value::String("C".into()), Value::String("D".into())],
                1,
                2,
            )
            .unwrap(),
        ),
        Value::Tensor(tensor(vec![1.0, 2.0, 3.0, 4.0], 2, 2)),
        Value::String("NotAHeatmapProperty".into()),
        Value::Num(1.0),
    ]))
    .expect_err("invalid property should fail");
    assert!(err.to_string().contains("unsupported heatmap property"));

    let after = clone_figure(current_figure_handle())
        .map(|figure| figure.plots().count())
        .unwrap_or(0);
    assert_eq!(after, before);
}

#[test]
fn heatmap_descriptor_includes_core_signatures() {
    let labels: Vec<&str> = HEATMAP_DESCRIPTOR
        .signatures
        .iter()
        .map(|sig| sig.label)
        .collect();
    assert!(labels.contains(&"h = heatmap(CData)"));
    assert!(labels.contains(&"h = heatmap(XValues, YValues, CData)"));
    assert!(labels.contains(&"h = heatmap(CData, Name, Value, ...)"));
}

#[test]
fn heatmap_integer_capabilities_cover_documented_matrix_roles() {
    assert_eq!(HEATMAP_INTEGER_CAPABILITIES.len(), 8);
    for capability in HEATMAP_INTEGER_CAPABILITIES {
        for input in capability.inputs {
            assert_eq!(
                input.classes,
                crate::builtins::common::integer_capability::ALL_INTEGER_CLASSES
            );
            assert_eq!(
                input.availability,
                BuiltinIntegerInputAvailability::Documented
            );
        }
    }
}

#[test]
fn heatmap_wide_integer_labels_are_formatted_exactly() {
    let wide = u64::MAX;
    let labels = crate::builtins::plotting::properties::label_strings_from_value(
        &Value::Tensor(
            Tensor::new_integer(IntegerStorage::U64(vec![wide - 1, wide]), vec![1, 2])
                .expect("wide labels"),
        ),
        BUILTIN_NAME,
        "XValues",
    )
    .expect("integer labels");
    assert_eq!(labels, vec![(wide - 1).to_string(), wide.to_string()]);
}

#[test]
fn heatmap_wide_integer_color_normalization_keeps_adjacent_values_distinct() {
    let wide = u64::MAX;
    let input = Tensor::new_integer(
        IntegerStorage::U64(vec![wide - 2, wide - 1, wide]),
        vec![1, 3],
    )
    .expect("wide ColorData");
    let normalized = normalize_integer_color_data(&input).materialize_f64();
    assert_eq!(normalized, vec![0.0, 0.5, 1.0]);
    assert!(normalized.windows(2).all(|pair| pair[0] < pair[1]));
}

#[test]
fn heatmap_gpu_cdata_extension_is_gated_before_provider_access() {
    let gpu = Value::GpuTensor(
        runmat_accelerate_api::test_support::TestAllocationOwner::new()
            .allocate_zeroed(
                vec![2, 2],
                runmat_accelerate_api::NumericElementType::F64,
                runmat_accelerate_api::GpuTensorStorage::Real,
            )
            .unwrap()
            .handle,
    );
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    let err = futures::executor::block_on(heatmap_builtin(vec![gpu]))
        .expect_err("strict mode must reject GPU CData");
    assert_eq!(err.identifier(), GPU_CDATA_EXTENSION.error_identifier);
}

#[test]
#[cfg(feature = "wgpu")]
fn heatmap_wgpu_integer_cdata_download_is_exact_and_non_destructive() {
    let _guard = crate::builtins::common::test_support::accel_test_lock();
    if runmat_accelerate::backend::wgpu::provider::register_wgpu_provider(
        runmat_accelerate::backend::wgpu::provider::WgpuProviderOptions::default(),
    )
    .is_err()
    {
        return;
    }
    let provider = runmat_accelerate_api::provider().expect("WGPU provider");
    let source = Tensor::new_integer(
        IntegerStorage::U64(vec![9_007_199_254_740_993, u64::MAX]),
        vec![1, 2],
    )
    .expect("wide CData");
    let handle = crate::builtins::common::gpu_helpers::upload_tensor(provider, &source)
        .expect("upload exact CData");
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let downloaded = futures::executor::block_on(cdata_tensor(Value::GpuTensor(handle.clone())))
        .expect("download CData");
    assert_eq!(downloaded.integer_storage(), source.integer_storage());
    assert!(runmat_accelerate_api::provider_for_handle(&handle).is_some());
    assert_eq!(
        runmat_accelerate_api::handle_integer_type(&handle),
        Some(runmat_accelerate_api::IntegerElementType::U64)
    );
    handle.release().expect("release exact CData input");
}

#[test]
fn heatmap_validates_documented_integer_on_off_and_font_size_properties() {
    let one = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![1]), vec![1, 1]).expect("integer scalar"),
    );
    crate::builtins::plotting::properties::validate_heatmap_property_pairs(
        &[
            Value::String("ColorbarVisible".into()),
            one.clone(),
            Value::String("GridVisible".into()),
            one,
            Value::String("FontSize".into()),
            Value::Int(runmat_value::IntValue::U64(12)),
        ],
        2,
        2,
        BUILTIN_NAME,
    )
    .expect("documented integer properties");

    let err = crate::builtins::plotting::properties::validate_heatmap_property_pairs(
        &[
            Value::String("ColorbarVisible".into()),
            Value::Int(runmat_value::IntValue::U64(2)),
        ],
        2,
        2,
        BUILTIN_NAME,
    )
    .expect_err("numeric on/off values must be exact zero or one");
    assert!(err.message.contains("0, or 1"));
}

#[test]
fn heatmap_cdata_property_form_preserves_grammar_and_public_limits() {
    let _guard = setup();
    let source = Tensor::new_integer(IntegerStorage::U64(vec![10, 20, 30, 40]), vec![2, 2])
        .expect("integer CData");
    let handle = futures::executor::block_on(heatmap_builtin(vec![
        Value::Tensor(source.clone()),
        Value::String("FontSize".into()),
        Value::Int(runmat_value::IntValue::U8(12)),
        Value::String("ColorLimits".into()),
        Value::Tensor(Tensor::new_integer(IntegerStorage::U64(vec![15, 35]), vec![1, 2]).unwrap()),
    ]))
    .expect("CData plus properties");
    assert_eq!(
        get_builtin(vec![Value::Num(handle), Value::String("ColorData".into())]).unwrap(),
        Value::Tensor(source)
    );
    let Value::Tensor(limits) = get_builtin(vec![
        Value::Num(handle),
        Value::String("ColorLimits".into()),
    ])
    .unwrap() else {
        panic!("expected public ColorLimits");
    };
    assert_eq!(limits.materialize_f64(), vec![15.0, 35.0]);
    let figure = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Surface(surface) = figure.plots().next().unwrap() else {
        panic!("expected heatmap surface");
    };
    assert_eq!(surface.color_limits, Some((1.0 / 6.0, 5.0 / 6.0)));
}

#[test]
fn heatmap_rejects_nd_cdata_before_plot_mutation() {
    let _guard = setup();
    let before = clone_figure(current_figure_handle())
        .map(|figure| figure.plots().count())
        .unwrap_or(0);
    let cdata = Tensor::new_integer(IntegerStorage::U8(vec![1; 8]), vec![2, 2, 2]).unwrap();
    let error = futures::executor::block_on(heatmap_builtin(vec![Value::Tensor(cdata)]))
        .expect_err("N-D CData must reject");
    assert_eq!(
        error.identifier(),
        HEATMAP_ERROR_INVALID_ARGUMENT.identifier
    );
    assert_eq!(
        clone_figure(current_figure_handle())
            .map(|figure| figure.plots().count())
            .unwrap_or(0),
        before
    );
}

#[test]
fn heatmap_rejects_resident_nd_cdata_before_provider_lookup() {
    let _guard = setup();
    let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
    let resident = Value::GpuTensor(
        runmat_accelerate_api::test_support::TestAllocationOwner::new()
            .allocate_zeroed(
                vec![2, 2, 2],
                runmat_accelerate_api::NumericElementType::F64,
                runmat_accelerate_api::GpuTensorStorage::Real,
            )
            .unwrap()
            .handle,
    );
    let error = futures::executor::block_on(heatmap_builtin(vec![resident]))
        .expect_err("N-D resident CData must reject from handle metadata");
    assert_eq!(
        error.identifier(),
        HEATMAP_ERROR_INVALID_ARGUMENT.identifier
    );
    assert!(!error.message.contains("provider"));
}

#[test]
fn heatmap_wide_integer_color_limits_compare_before_f64_conversion() {
    let lower = 9_007_199_254_740_992_u64;
    let limits = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![lower, lower + 1]), vec![1, 2]).unwrap(),
    );
    crate::builtins::plotting::properties::validate_heatmap_property_pairs(
        &[Value::String("ColorLimits".into()), limits],
        2,
        2,
        BUILTIN_NAME,
    )
    .expect("adjacent wide integer limits remain ordered exactly");
    let source = Tensor::new_integer(
        IntegerStorage::U64(vec![lower - 1, lower, lower + 1]),
        vec![1, 3],
    )
    .unwrap();
    let limits = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![lower, lower + 1]), vec![1, 2]).unwrap(),
    );
    assert_eq!(
        renderer_color_limits_for_value(&source, &limits, BUILTIN_NAME).unwrap(),
        (0.5, 1.0)
    );
    let _guard = setup();
    let handle = futures::executor::block_on(heatmap_builtin(vec![
        Value::Tensor(source),
        Value::String("ColorLimits".into()),
        limits.clone(),
    ]))
    .expect("wide heatmap limits");
    let returned = get_builtin(vec![
        Value::Num(handle),
        Value::String("ColorLimits".into()),
    ])
    .unwrap();
    assert_eq!(returned, limits);
}

#[test]
fn heatmap_auto_limits_cover_negative_adjacent_and_constant_wide_integers() {
    for storage in [
        IntegerStorage::I64(vec![-9_007_199_254_740_993, -9_007_199_254_740_992]),
        IntegerStorage::U64(vec![u64::MAX, u64::MAX]),
    ] {
        let _guard = setup();
        let handle = futures::executor::block_on(heatmap_builtin(vec![Value::Tensor(
            Tensor::new_integer(storage, vec![1, 2]).unwrap(),
        )]))
        .expect("wide integer heatmap");
        let Value::Tensor(returned) = get_builtin(vec![
            Value::Num(handle),
            Value::String("ColorLimits".into()),
        ])
        .unwrap() else {
            panic!("expected exact public ColorLimits")
        };
        let values = returned.materialize_f64();
        let figure = clone_figure(current_figure_handle()).unwrap();
        let axes = figure.axes_metadata(0).unwrap();
        let (lo, hi) = axes.color_limits.expect("client auto limits");
        assert!(lo < hi, "client limits must increase: {lo:?}, {hi:?}");
        assert_eq!(values.len(), 2);
        assert!(returned.integer_storage().is_some());
    }
}

#[test]
fn heatmap_missing_input_uses_stable_identifier() {
    let err = futures::executor::block_on(heatmap_builtin(Vec::new()))
        .expect_err("expected heatmap argument validation error");
    assert_eq!(err.identifier(), HEATMAP_ERROR_INVALID_ARGUMENT.identifier);
}

#[test]
fn table_heatmap_aggregates_before_scene_publication_and_preserves_matrix_forms() {
    let _guard = setup();
    let table = crate::builtins::table::table_from_columns(
        vec!["Hour".into(), "Fixture".into(), "Force".into()],
        vec![
            Value::Tensor(tensor(vec![8.0, 8.0, 9.0], 3, 1)),
            Value::StringArray(
                StringArray::new(vec!["A".into(), "A".into(), "B".into()], vec![3, 1]).unwrap(),
            ),
            Value::Tensor(tensor(vec![2.0, 4.0, 10.0], 3, 1)),
        ],
    )
    .unwrap();
    let inputs = vec![
        table.clone(),
        Value::String("Hour".into()),
        Value::String("Fixture".into()),
        Value::String("ColorVariable".into()),
        Value::String("Force".into()),
        Value::String("ColorMethod".into()),
        Value::String("mean".into()),
    ];
    let handle = futures::executor::block_on(heatmap_builtin(inputs)).unwrap();
    let Value::Tensor(colors) =
        get_builtin(vec![Value::Num(handle), Value::String("ColorData".into())]).unwrap()
    else {
        panic!("expected aggregated ColorData")
    };
    assert_eq!(colors.shape(), [2, 2]);
    let values = colors.materialize_f64();
    assert_eq!(values[0], 3.0);
    assert!(values[1].is_nan() && values[2].is_nan());
    assert_eq!(values[3], 10.0);
    let figure = clone_figure(current_figure_handle()).unwrap();
    assert_eq!(figure.plots().count(), 1);
    let metadata = figure.axes_metadata(0).unwrap();
    assert_eq!(metadata.x_tick_labels.as_deref().unwrap(), &["8", "9"]);
    // Rendering reverses rows and labels together; source table order stays A, B below.
    assert_eq!(metadata.y_tick_labels.as_deref().unwrap(), &["B", "A"]);
    let indexed = parse_table_heatmap_args(&[
        table.clone(),
        Value::Num(1.0),
        Value::Num(2.0),
        Value::from("ColorVariable"),
        Value::Num(3.0),
    ])
    .expect("declared table order, not lexical field order");
    assert_eq!(indexed.x_labels, vec!["8".to_string(), "9".to_string()]);
    assert_eq!(indexed.y_labels, vec!["A".to_string(), "B".to_string()]);
    assert_eq!(indexed.color_data.materialize_f64()[0], 3.0);

    let table_with_missing_color = crate::builtins::table::table_from_columns(
        vec!["Hour".into(), "Fixture".into(), "Force".into()],
        vec![
            Value::Tensor(tensor(vec![8.0, 8.0, 9.0], 3, 1)),
            Value::StringArray(
                StringArray::new(vec!["A".into(), "A".into(), "B".into()], vec![3, 1]).unwrap(),
            ),
            Value::Tensor(tensor(vec![f64::NAN, 4.0, 10.0], 3, 1)),
        ],
    )
    .unwrap();
    let count = parse_table_heatmap_args(&[
        table_with_missing_color,
        Value::String("Hour".into()),
        Value::String("Fixture".into()),
        Value::String("ColorVariable".into()),
        Value::String("Force".into()),
        Value::String("ColorMethod".into()),
        Value::String("count".into()),
    ])
    .unwrap();
    assert_eq!(count.color_data.materialize_f64(), vec![2.0, 0.0, 0.0, 1.0]);

    let before = clone_figure(current_figure_handle())
        .unwrap()
        .plots()
        .count();
    let error = futures::executor::block_on(heatmap_builtin(vec![
        table,
        Value::String("Hour".into()),
        Value::String("Fixture".into()),
        Value::String("ColorVariable".into()),
        Value::String("Force".into()),
        Value::String("ColorMethod".into()),
        Value::String("none".into()),
    ]))
    .expect_err("duplicate axis pairs cannot use no aggregation");
    assert_eq!(
        error.identifier(),
        HEATMAP_ERROR_INVALID_ARGUMENT.identifier
    );
    assert_eq!(
        clone_figure(current_figure_handle())
            .unwrap()
            .plots()
            .count(),
        before
    );

    let literal_missing = crate::builtins::table::table_from_columns(
        vec!["X".into(), "Y".into()],
        vec![
            Value::StringArray(
                StringArray::new(vec!["".into(), "missing".into()], vec![2, 1]).unwrap(),
            ),
            Value::StringArray(
                StringArray::new(vec!["one".into(), "one".into()], vec![2, 1]).unwrap(),
            ),
        ],
    )
    .unwrap();
    let categorized =
        parse_table_heatmap_args(&[literal_missing, Value::from("X"), Value::from("Y")])
            .expect("only observed nonmissing axis categories");
    assert_eq!(categorized.x_labels, vec!["missing".to_string()]);
    assert_eq!(categorized.color_data.materialize_f64(), vec![1.0]);
    let only_missing = crate::builtins::table::table_from_columns(
        vec!["X".into(), "Y".into()],
        vec![
            Value::StringArray(StringArray::new(vec!["".into()], vec![1, 1]).unwrap()),
            Value::StringArray(StringArray::new(vec!["A".into()], vec![1, 1]).unwrap()),
        ],
    )
    .unwrap();
    assert!(
        parse_table_heatmap_args(&[only_missing, Value::from("X"), Value::from("Y"),]).is_err()
    );

    let exact = crate::builtins::table::table_from_columns(
        vec!["X".into(), "Y".into(), "Color".into()],
        vec![
            Value::Tensor(tensor(vec![1.0, 2.0], 2, 1)),
            Value::StringArray(StringArray::new(vec!["A".into(), "A".into()], vec![2, 1]).unwrap()),
            Value::Tensor(
                Tensor::new_integer(
                    IntegerStorage::U64(vec![9_007_199_254_740_993, u64::MAX]),
                    vec![2, 1],
                )
                .unwrap(),
            ),
        ],
    )
    .unwrap();
    let exact_none = parse_table_heatmap_args(&[
        exact.clone(),
        Value::from("X"),
        Value::from("Y"),
        Value::from("ColorVariable"),
        Value::from("Color"),
        Value::from("ColorMethod"),
        Value::from("none"),
    ])
    .expect("complete unaggregated integer grid");
    assert_eq!(
        exact_none.color_data.integer_storage(),
        Some(&IntegerStorage::U64(vec![9_007_199_254_740_993, u64::MAX]))
    );
    let exact_handle = futures::executor::block_on(heatmap_builtin(vec![
        exact,
        Value::from("X"),
        Value::from("Y"),
        Value::from("ColorVariable"),
        Value::from("Color"),
        Value::from("ColorMethod"),
        Value::from("none"),
    ]))
    .expect("publish exact integer ColorData");
    let Value::Tensor(observed) =
        get_builtin(vec![Value::Num(exact_handle), Value::from("ColorData")])
            .expect("read retained ColorData")
    else {
        panic!("expected exact integer ColorData");
    };
    assert_eq!(
        observed.integer_storage(),
        Some(&IntegerStorage::U64(vec![9_007_199_254_740_993, u64::MAX]))
    );

    let incomplete = crate::builtins::table::table_from_columns(
        vec!["X".into(), "Y".into(), "Color".into()],
        vec![
            Value::Tensor(tensor(vec![1.0, 2.0], 2, 1)),
            Value::StringArray(StringArray::new(vec!["A".into(), "B".into()], vec![2, 1]).unwrap()),
            Value::Tensor(
                Tensor::new_integer(
                    IntegerStorage::U64(vec![9_007_199_254_740_993, u64::MAX]),
                    vec![2, 1],
                )
                .unwrap(),
            ),
        ],
    )
    .unwrap();
    let incomplete_result = parse_table_heatmap_args(&[
        incomplete,
        Value::from("X"),
        Value::from("Y"),
        Value::from("ColorVariable"),
        Value::from("Color"),
        Value::from("ColorMethod"),
        Value::from("none"),
    ]);
    let incomplete_error = match incomplete_result {
        Ok(_) => panic!("wide integer ColorData cannot be widened for holes"),
        Err(error) => error,
    };
    assert_eq!(
        incomplete_error.identifier(),
        runmat_builtins::HEATMAP_ERROR_UNSUPPORTED_COLOR_DATA.identifier
    );
    let single_holes = crate::builtins::table::table_from_columns(
        vec!["X".into(), "Y".into(), "Color".into()],
        vec![
            Value::Tensor(tensor(vec![1.0, 2.0], 2, 1)),
            Value::StringArray(StringArray::new(vec!["A".into(), "B".into()], vec![2, 1]).unwrap()),
            Value::Tensor(Tensor::from_f32(vec![1.5, 2.5], vec![2, 1]).unwrap()),
        ],
    )
    .unwrap();
    let projected = parse_table_heatmap_args(&[
        single_holes,
        Value::from("X"),
        Value::from("Y"),
        Value::from("ColorVariable"),
        Value::from("Color"),
        Value::from("ColorMethod"),
        Value::from("none"),
    ])
    .expect("single class with missing grid cells");
    assert_eq!(
        projected.color_data.numeric_dtype(),
        runmat_value::NumericDType::F32
    );
    let data = projected.color_data.materialize_f64();
    assert_eq!(data[0], 1.5);
    assert!(data[1].is_nan() && data[2].is_nan());
    assert_eq!(data[3], 2.5);
}
