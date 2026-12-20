use super::*;
use crate::builtins::math::trigonometry::test_owner;
use runmat_accelerate_api::{
    AccelDownloadFuture, AccelNumericDownloadFuture, HostTensorView, ThreadProviderGuard,
};

struct NoReadProvider(test_owner::Owner);
impl AccelProvider for NoReadProvider {
    fn device_id(&self) -> u32 {
        self.0.device_id()
    }
    fn device_info(&self) -> String {
        "atan2d preeffect fixture".into()
    }
    fn upload(&self, host: &HostTensorView<'_>) -> anyhow::Result<GpuTensorHandle> {
        self.0.upload(host)
    }
    fn download<'a>(&'a self, _: &'a GpuTensorHandle) -> AccelDownloadFuture<'a> {
        Box::pin(async { panic!("invalid atan2d input must not download") })
    }
    fn download_numeric<'a>(&'a self, _: &'a GpuTensorHandle) -> AccelNumericDownloadFuture<'a> {
        Box::pin(async { panic!("invalid atan2d input must not download numeric storage") })
    }
}

#[test]
fn four_quadrants_and_signed_zero_use_degrees() {
    let y = Value::Tensor(Tensor::new(vec![0.0, 1.0, 0.0, -1.0], vec![1, 4]).unwrap());
    let x = Value::Tensor(Tensor::new(vec![1.0, 0.0, -1.0, 0.0], vec![1, 4]).unwrap());
    let actual = futures::executor::block_on(atan2d_builtin(y, x)).unwrap();
    let Value::Tensor(actual) = actual.value() else {
        panic!("four-angle array")
    };
    assert_eq!(actual.materialize_f64(), vec![0.0, 90.0, 180.0, -90.0]);
    let broadcast = futures::executor::block_on(atan2d_builtin(
        Value::Tensor(Tensor::new(vec![0.0, 1.0], vec![1, 2]).unwrap()),
        Value::Num(1.0),
    ))
    .unwrap();
    let Value::Tensor(broadcast) = broadcast.value() else {
        panic!("scalar expansion result")
    };
    assert_eq!(broadcast.materialize_f64(), vec![0.0, 45.0]);
    let both_single = futures::executor::block_on(atan2d_builtin(
        Value::Tensor(Tensor::from_f32(vec![0.0, 1.0], vec![1, 2]).unwrap()),
        Value::Tensor(Tensor::from_f32(vec![1.0, 0.0], vec![1, 2]).unwrap()),
    ))
    .unwrap();
    let Value::Tensor(both_single) = both_single.value() else {
        panic!("single angle array")
    };
    assert_eq!(both_single.as_f32_slice(), Some([0.0, 90.0].as_slice()));
    let mixed = futures::executor::block_on(atan2d_builtin(
        Value::Tensor(Tensor::from_f32(vec![1.4e32_f32, 0.0], vec![1, 2]).unwrap()),
        Value::Tensor(Tensor::new(vec![-5.305e32, 1.0], vec![1, 2]).unwrap()),
    ))
    .unwrap();
    let Value::Tensor(mixed) = mixed.value() else {
        panic!("mixed precision angle array")
    };
    let expected =
        super::super::atan2::binary_angle::Unit::Degrees.f64(1.4e32_f32 as f64, -5.305e32) as f32;
    assert_eq!(mixed.as_f32_slice(), Some([expected, 0.0].as_slice()));
    assert_eq!(
        super::super::atan2::binary_angle::Unit::Degrees
            .f64(-0.0, -0.0)
            .to_bits(),
        0.0_f64.to_bits()
    );
}

#[test]
fn complex_coordinates_are_rejected() {
    let error =
        futures::executor::block_on(atan2d_builtin(Value::Complex(1.0, 1.0), Value::Num(1.0)))
            .unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:atan2d:ComplexUnsupported"));
}

#[test]
fn bad_direct_or_later_tabular_column_rejects_before_provider_read() {
    let _serial = crate::builtins::common::test_support::accel_test_lock();
    let provider = Box::leak(Box::new(NoReadProvider(test_owner::Owner::new())));
    let _selected = ThreadProviderGuard::set(Some(provider));
    let source = Value::GpuTensor(
        provider
            .0
            .upload(&HostTensorView {
                data: &[1.0, 2.0],
                shape: &[2, 1],
            })
            .unwrap(),
    );
    let error =
        futures::executor::block_on(atan2d_builtin(source.clone(), Value::Complex(1.0, 1.0)))
            .unwrap_err();
    assert_eq!(
        error.identifier(),
        ATAN2D_ERROR_COMPLEX_UNSUPPORTED.identifier
    );
    let table = crate::builtins::table::table_from_columns(
        vec!["valid".into(), "invalid".into()],
        vec![
            source.clone(),
            Value::ComplexTensor(
                runmat_value::ComplexTensor::new(vec![(1.0, 1.0); 2], vec![2, 1]).unwrap(),
            ),
        ],
    )
    .unwrap();
    let error = futures::executor::block_on(atan2d_builtin(table, Value::Num(1.0))).unwrap_err();
    assert_eq!(
        error.identifier(),
        ATAN2D_ERROR_COMPLEX_UNSUPPORTED.identifier
    );
    assert!(
        matches!(source, Value::GpuTensor(handle) if handle.allocation_lease().validate_live().is_ok())
    );
}

#[test]
fn tabular_columns_preserve_names_and_publish_degree_angles() {
    let table = crate::builtins::table::table_from_columns(
        vec!["North".into(), "West".into()],
        vec![Value::Num(1.0), Value::Num(0.0)],
    )
    .unwrap();
    let output = futures::executor::block_on(atan2d_builtin(table, Value::Num(1.0))).unwrap();
    let Value::Object(object) = output.value() else {
        panic!("tabular result")
    };
    let variables = crate::builtins::table::table_variables(object).unwrap();
    assert!(
        matches!(&variables.fields["North"], Value::Num(angle) if (angle - 45.0).abs() < 1e-12)
    );
    assert!(matches!(&variables.fields["West"], Value::Num(angle) if *angle == 0.0));
}
