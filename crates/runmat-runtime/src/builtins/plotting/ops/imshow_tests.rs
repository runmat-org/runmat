use super::*;
async fn imshow_builtin(args: Vec<Value>) -> crate::BuiltinResult<f64> {
    super::imshow_builtin(
        crate::context::legacy::active(),
        crate::builtins::common::test_support::builtin_arguments(args),
    )
    .await
}

use crate::builtins::common::test_support;
use crate::builtins::plotting::get::get_builtin;
use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use crate::builtins::plotting::{
    clear_figure, clone_figure, current_figure_handle, reset_hold_state_for_run,
};
use runmat_plot::plots::PlotElement;
use runmat_value::{IntValue, IntegerStorage, LogicalArray};

fn matrix(data: Vec<f64>, rows: usize, cols: usize) -> Tensor {
    Tensor::new(data, vec![rows, cols]).expect("imshow test matrix")
}

fn reset() -> crate::builtins::plotting::state::PlotTestLockGuard {
    let guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    guard
}

#[test]
fn imshow_repro_displays_ones_as_grayscale_image() {
    let _guard = reset();
    let handle = futures::executor::block_on(imshow_builtin(vec![Value::Tensor(matrix(
        vec![1.0; 100 * 100],
        100,
        100,
    ))]))
    .unwrap();
    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Surface(surface) = fig.plots().next().unwrap() else {
        panic!("expected surface");
    };
    assert!(surface.flatten_z);
    assert!(surface.image_mode);
    assert_eq!(surface.colormap, ColorMap::Gray);
    assert_eq!(surface.color_limits, Some((0.0, 1.0)));
    let grid = surface.color_grid.as_ref().expect("grayscale color grid");
    assert_eq!(grid[0][0], glam::Vec4::new(1.0, 1.0, 1.0, 1.0));
    assert_eq!(
        get_builtin(vec![Value::Num(handle), Value::String("Type".into())]).unwrap(),
        Value::String("image".into())
    );
}

#[test]
fn grayscale_integer_classes_use_their_representable_display_ranges() {
    assert_eq!(
        dtype_default_limits(NumericDType::I8),
        (i8::MIN as f64, i8::MAX as f64)
    );
    assert_eq!(
        dtype_default_limits(NumericDType::I16),
        (i16::MIN as f64, i16::MAX as f64)
    );
    assert_eq!(
        dtype_default_limits(NumericDType::I32),
        (i32::MIN as f64, i32::MAX as f64)
    );
    assert_eq!(
        dtype_default_limits(NumericDType::I64),
        (i64::MIN as f64, i64::MAX as f64)
    );
    assert_eq!(
        dtype_default_limits(NumericDType::U8),
        (0.0, u8::MAX as f64)
    );
    assert_eq!(
        dtype_default_limits(NumericDType::U16),
        (0.0, u16::MAX as f64)
    );
    assert_eq!(
        dtype_default_limits(NumericDType::U32),
        (0.0, u32::MAX as f64)
    );
    assert_eq!(
        dtype_default_limits(NumericDType::U64),
        (0.0, u64::MAX as f64)
    );
}

#[test]
fn gpu_integer_grayscale_uses_underlying_class_display_range() {
    let handle = runmat_accelerate_api::test_support::TestAllocationOwner::new()
        .allocate_zeroed(
            vec![2, 2],
            runmat_accelerate_api::NumericElementType::I32,
            runmat_accelerate_api::GpuTensorStorage::Real,
        )
        .unwrap()
        .handle;
    assert_eq!(
        gpu_default_limits(&handle),
        (i32::MIN as f64, i32::MAX as f64)
    );
}

#[test]
fn normalize_integer_scalar_preserves_exact_class() {
    let normalized = normalize_image_value(Value::Int(IntValue::U64(u64::MAX))).expect("normalize");
    let Value::Tensor(tensor) = normalized else {
        panic!("expected tensor");
    };
    assert_eq!(tensor.numeric_dtype(), NumericDType::U64);
    assert_eq!(
        tensor.integer_storage(),
        Some(&IntegerStorage::U64(vec![u64::MAX]))
    );
}

#[test]
fn display_range_reads_typed_integer_storage_exactly() {
    let range = Tensor::new_integer(runmat_value::IntegerStorage::U8(vec![1, 7]), vec![1, 2])
        .expect("typed range");

    let parsed = futures::executor::block_on(parse_display_range(Value::Tensor(range))).unwrap();
    assert_eq!(parsed, DisplayRange::Limits(1.0, 7.0));
}

#[test]
fn imshow_is_registered_with_dispatcher() {
    let _guard = reset();
    let result = futures::executor::block_on(crate::call_builtin_async(
        BUILTIN_NAME,
        &[Value::Tensor(matrix(vec![1.0; 4], 2, 2))],
    ))
    .expect("imshow should be registered");
    assert!(matches!(result.value(), Value::Num(handle) if handle.is_finite()));
}

#[test]
fn imshow_accepts_explicit_display_range() {
    let _guard = reset();
    let range = Tensor::new(vec![10.0, 20.0], vec![1, 2]).unwrap();
    futures::executor::block_on(imshow_builtin(vec![
        Value::Tensor(matrix(vec![10.0, 15.0, 20.0, 12.0], 2, 2)),
        Value::Tensor(range),
    ]))
    .unwrap();
    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Surface(surface) = fig.plots().next().unwrap() else {
        panic!("expected surface");
    };
    assert_eq!(surface.color_limits, Some((10.0, 20.0)));
}

#[test]
fn imshow_empty_display_range_auto_scales() {
    let _guard = reset();
    let empty = Tensor::new(Vec::new(), vec![0, 0]).unwrap();
    futures::executor::block_on(imshow_builtin(vec![
        Value::Tensor(matrix(vec![10.0, 15.0, 20.0, 12.0], 2, 2)),
        Value::Tensor(empty),
    ]))
    .unwrap();
    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Surface(surface) = fig.plots().next().unwrap() else {
        panic!("expected surface");
    };
    assert_eq!(surface.color_limits, Some((10.0, 20.0)));
}

#[test]
fn imshow_uint8_grayscale_defaults_to_0_255() {
    let _guard = reset();
    let tensor = Tensor::new_integer(IntegerStorage::U8(vec![0, 128, 200, 255]), vec![2, 2])
        .expect("uint8 grayscale image");
    futures::executor::block_on(imshow_builtin(vec![Value::Tensor(tensor)])).unwrap();
    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Surface(surface) = fig.plots().next().unwrap() else {
        panic!("expected surface");
    };
    assert_eq!(surface.color_limits, Some((0.0, 255.0)));
    let grid = surface.color_grid.as_ref().expect("grayscale color grid");
    assert_eq!(grid.len(), 2);
    assert_eq!(grid[0].len(), 2);
    assert_eq!(grid[0][0], glam::Vec4::new(0.0, 0.0, 0.0, 1.0));
    assert_eq!(grid[1][1], glam::Vec4::new(1.0, 1.0, 1.0, 1.0));
    let mid = grid[0][1];
    assert_eq!(mid.x, mid.y);
    assert_eq!(mid.y, mid.z);
    assert!((mid.x - (128.0 / 255.0)).abs() < f32::EPSILON);
}

#[test]
fn imshow_uint16_grayscale_defaults_to_0_65535() {
    let _guard = reset();
    let tensor = Tensor::new_integer(IntegerStorage::U16(vec![0, 1000, 40000, 65535]), vec![2, 2])
        .expect("uint16 grayscale image");
    futures::executor::block_on(imshow_builtin(vec![Value::Tensor(tensor)])).unwrap();
    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Surface(surface) = fig.plots().next().unwrap() else {
        panic!("expected surface");
    };
    assert_eq!(surface.color_limits, Some((0.0, 65535.0)));
}

#[test]
fn imshow_grayscale_reads_typed_integer_storage_exactly() {
    let _guard = reset();
    let tensor = Tensor::new_integer(IntegerStorage::U16(vec![0, 1000, 40000, 65535]), vec![2, 2])
        .expect("typed grayscale image");

    futures::executor::block_on(imshow_builtin(vec![Value::Tensor(tensor)])).unwrap();
    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Surface(surface) = fig.plots().next().unwrap() else {
        panic!("expected surface");
    };
    assert_eq!(surface.color_limits, Some((0.0, 65535.0)));
    let z = surface.z_data.as_ref().expect("image z grid");
    assert_eq!(z[0][0], 0.0);
    assert_eq!(z[0][1], 1000.0);
    assert_eq!(z[1][0], 40000.0);
    assert_eq!(z[1][1], 65535.0);
    let grid = surface.color_grid.as_ref().expect("grayscale color grid");
    assert_eq!(grid[0][0], glam::Vec4::new(0.0, 0.0, 0.0, 1.0));
    assert_eq!(grid[1][1], glam::Vec4::new(1.0, 1.0, 1.0, 1.0));
}

#[test]
fn imshow_logical_image_uses_binary_limits() {
    let _guard = reset();
    let logical = LogicalArray::new(vec![1, 0, 0, 1], vec![2, 2]).unwrap();
    futures::executor::block_on(imshow_builtin(vec![Value::LogicalArray(logical)])).unwrap();
    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Surface(surface) = fig.plots().next().unwrap() else {
        panic!("expected surface");
    };
    assert_eq!(surface.color_limits, Some((0.0, 1.0)));
    assert_eq!(surface.colormap, ColorMap::Gray);
}

#[test]
fn imshow_truecolor_builds_color_grid() {
    let _guard = reset();
    let tensor = Tensor::new(
        vec![1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0],
        vec![2, 2, 3],
    )
    .expect("truecolor image");
    futures::executor::block_on(imshow_builtin(vec![Value::Tensor(tensor)])).unwrap();
    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Surface(surface) = fig.plots().next().unwrap() else {
        panic!("expected surface");
    };
    assert!(surface.image_mode);
    let grid = surface.color_grid.as_ref().expect("color grid");
    assert_eq!(surface.x_data.len(), 2);
    assert_eq!(surface.y_data.len(), 2);
    assert_eq!(surface.y_data, vec![2.0, 1.0]);
    assert_eq!(grid.len(), 2);
    assert_eq!(grid[0].len(), 2);
    assert_eq!(surface.color_limits, None);
}

#[test]
fn imshow_four_channel_image_follows_compatibility_mode() {
    let rgba = || {
        Value::Tensor(
            Tensor::new(vec![1.0, 0.0, 0.0, 0.5], vec![1, 1, 4]).expect("four-channel image"),
        )
    };
    {
        let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
        let error = futures::executor::block_on(imshow_builtin(vec![rgba()]))
            .expect_err("MATLAB mode rejects four-channel numeric image data");
        assert_eq!(
            error.identifier(),
            Some("RunMat:compatibility:ImshowFourChannelImageExtension")
        );

        let range = Value::Tensor(Tensor::new(vec![0.0, 1.0], vec![1, 2]).expect("display range"));
        let error = futures::executor::block_on(imshow_builtin(vec![rgba(), range]))
            .expect_err("display ranges remain invalid for four-channel data");
        assert_eq!(error.identifier(), Some("RunMat:imshow:InvalidArgument"));
    }
    {
        let _guard = reset();
        let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
        assert!(futures::executor::block_on(imshow_builtin(vec![rgba()])).is_ok());
    }

    let handle = runmat_accelerate_api::test_support::TestAllocationOwner::new()
        .allocate_zeroed(
            vec![1, 1, 4],
            runmat_accelerate_api::NumericElementType::F64,
            runmat_accelerate_api::GpuTensorStorage::Real,
        )
        .unwrap()
        .handle;
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    let error = futures::executor::block_on(imshow_builtin(vec![Value::GpuTensor(handle)]))
        .expect_err("MATLAB mode rejects resident four-channel input before gather");
    assert_eq!(
        error.identifier(),
        Some("RunMat:compatibility:ImshowFourChannelImageExtension")
    );
}

#[test]
fn imshow_rejects_resident_logical_truecolor_before_gather() {
    let handle = runmat_accelerate_api::test_support::TestAllocationOwner::new()
        .allocate_logical_zeroed(vec![1, 1, 3], runmat_accelerate_api::ProviderPrecision::F64)
        .unwrap()
        .handle;
    let error = futures::executor::block_on(imshow_builtin(vec![Value::GpuTensor(handle.clone())]))
        .expect_err("logical truecolor is not numeric truecolor");
    assert_eq!(error.identifier(), Some("RunMat:imshow:InvalidArgument"));
    assert!(error
        .message()
        .contains("must be single, double, uint8, or uint16"));
}

#[test]
fn imshow_truecolor_reads_typed_integer_storage_exactly() {
    let _guard = reset();
    let tensor = Tensor::new_integer(
        IntegerStorage::U8(vec![255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255]),
        vec![2, 2, 3],
    )
    .expect("typed truecolor image");

    futures::executor::block_on(imshow_builtin(vec![Value::Tensor(tensor)])).unwrap();
    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Surface(surface) = fig.plots().next().unwrap() else {
        panic!("expected surface");
    };
    assert!(surface.image_mode);
    let grid = surface.color_grid.as_ref().expect("color grid");
    assert_eq!(grid[0][0], glam::Vec4::new(1.0, 0.0, 0.0, 1.0));
    assert_eq!(grid[0][1], glam::Vec4::new(0.0, 1.0, 0.0, 1.0));
    assert_eq!(grid[1][0], glam::Vec4::new(0.0, 0.0, 1.0, 1.0));
    assert_eq!(grid[1][1], glam::Vec4::new(1.0, 1.0, 1.0, 1.0));
}

#[test]
fn truecolor_accepts_only_documented_numeric_classes() {
    let single = Tensor::from_f32(vec![0.0, 0.5, 1.0], vec![1, 1, 3]).expect("single RGB");
    build_truecolor_image_surface(single, vec![1.0], vec![1.0]).expect("single truecolor");
    let uint16 = Tensor::new_integer(IntegerStorage::U16(vec![0, 32768, 65535]), vec![1, 1, 3])
        .expect("uint16 RGB");
    build_truecolor_image_surface(uint16, vec![1.0], vec![1.0]).expect("uint16 truecolor");

    let unsupported = [
        IntegerStorage::I8(vec![0, 1, 2]),
        IntegerStorage::I16(vec![0, 1, 2]),
        IntegerStorage::I32(vec![0, 1, 2]),
        IntegerStorage::I64(vec![0, 1, 2]),
        IntegerStorage::U32(vec![0, 1, 2]),
        IntegerStorage::U64(vec![0, 1, 2]),
    ];
    for storage in unsupported {
        let class_name = storage.class_name();
        let tensor = Tensor::new_integer(storage, vec![1, 1, 3]).expect("unsupported RGB");
        let err = build_truecolor_image_surface(tensor, vec![1.0], vec![1.0])
            .expect_err("unsupported truecolor class");
        assert!(
            err.to_string().contains(class_name),
            "missing {class_name} in {err}"
        );
    }
}

#[test]
fn imshow_rejects_logical_truecolor_before_numeric_normalization() {
    let logical = LogicalArray::new(vec![1; 12], vec![2, 2, 3]).expect("logical RGB");
    let err = futures::executor::block_on(imshow_builtin(vec![Value::LogicalArray(logical)]))
        .expect_err("logical truecolor must be rejected");
    assert!(err
        .to_string()
        .contains("must be single, double, uint8, or uint16"));
}

#[test]
fn imshow_decodes_filename_input_without_rotating() {
    // Provider lock first, then the plot fixture's global test state.
    let _filesystem_lock = runmat_filesystem::provider_override_lock();
    let _guard = reset();
    let mut path = std::env::temp_dir();
    path.push(format!("runmat_imshow_{}.png", std::process::id()));
    let mut image = image::RgbaImage::new(3, 2);
    image.put_pixel(0, 0, image::Rgba([255, 0, 0, 255]));
    image.put_pixel(1, 0, image::Rgba([0, 255, 0, 255]));
    image.put_pixel(2, 0, image::Rgba([0, 0, 255, 255]));
    image.put_pixel(0, 1, image::Rgba([0, 255, 255, 255]));
    image.put_pixel(1, 1, image::Rgba([255, 0, 255, 255]));
    image.put_pixel(2, 1, image::Rgba([255, 255, 0, 255]));
    image.save(&path).expect("save png");

    futures::executor::block_on(imshow_builtin(vec![Value::String(
        path.to_string_lossy().to_string().into(),
    )]))
    .unwrap();
    let fig = clone_figure(current_figure_handle()).unwrap();
    let PlotElement::Surface(surface) = fig.plots().next().unwrap() else {
        panic!("expected surface");
    };
    assert_eq!(surface.x_data.len(), 3);
    assert_eq!(surface.y_data.len(), 2);
    assert_eq!(surface.x_data, vec![1.0, 2.0, 3.0]);
    assert_eq!(surface.y_data, vec![2.0, 1.0]);
    let grid = surface.color_grid.as_ref().expect("color grid");
    assert_eq!(grid.len(), 3);
    assert_eq!(grid[0].len(), 2);
    assert_eq!(grid[0][0], glam::Vec4::new(1.0, 0.0, 0.0, 1.0));
    assert_eq!(grid[1][0], glam::Vec4::new(0.0, 1.0, 0.0, 1.0));
    assert_eq!(grid[2][0], glam::Vec4::new(0.0, 0.0, 1.0, 1.0));
    assert_eq!(grid[0][1], glam::Vec4::new(0.0, 1.0, 1.0, 1.0));
    assert_eq!(grid[1][1], glam::Vec4::new(1.0, 0.0, 1.0, 1.0));
    assert_eq!(grid[2][1], glam::Vec4::new(1.0, 1.0, 0.0, 1.0));

    // A provider replacement after capture cannot redirect the decoder.
    let captured = filesystem::ImageFile::capture(&path.to_string_lossy()).unwrap();
    let replacement =
        std::sync::Arc::new(runmat_filesystem::MemoryFsProvider::with_current_dir("/"));
    let restore = runmat_filesystem::replace_provider(replacement);
    let decoded = futures::executor::block_on(tensor_from_image_file(
        &path.to_string_lossy(),
        None,
        &captured,
    ))
    .unwrap();
    assert_eq!(decoded.shape(), &[2, 3, 4]);
    assert_eq!(
        decoded.numeric_value_at(0),
        Some(runmat_value::NumericScalar::F64(1.0))
    );
    drop(restore);

    let _ = test_support::fs::remove_file(&path);
}

#[test]
fn imshow_descriptor_includes_core_signatures() {
    let labels: Vec<&str> = runmat_builtins::IMSHOW_DESCRIPTOR
        .signatures
        .iter()
        .map(|sig| sig.label)
        .collect();
    assert!(labels.contains(&"h = imshow(I)"));
    assert!(labels.contains(&"h = imshow(I, [low high])"));
}

#[test]
fn imshow_missing_input_uses_stable_identifier() {
    let err = futures::executor::block_on(imshow_builtin(Vec::new()))
        .expect_err("expected imshow argument validation error");
    assert_eq!(err.identifier(), IMSHOW_ERROR_INVALID_ARGUMENT.identifier);
}
