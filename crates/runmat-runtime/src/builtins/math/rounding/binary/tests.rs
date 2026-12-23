use futures::executor::block_on;
use runmat_accelerate_api::{HostIntegerDataView, HostIntegerTensorView};

use super::*;
use crate::builtins::common::test_support;

#[test]
fn duration_plan_accepts_numeric_day_counts_in_either_operand_position() {
    let duration = crate::builtins::duration::duration_object_from_days_tensor(
        None,
        Tensor::new(vec![1.25, 2.5], vec![1, 2]).unwrap(),
        "hh:mm:ss",
    )
    .expect("duration");
    for (left, right) in [
        (duration.clone(), Value::Num(1.0)),
        (Value::Num(1.0), duration.clone()),
    ] {
        let BinaryInputPlan::Structured(plan) =
            plan_duration(left, right, "test remainder").expect("duration plan")
        else {
            panic!("expected duration plan")
        };
        assert_eq!(plan.format, "hh:mm:ss");
        let output = finish_duration(
            plan,
            Value::Tensor(Tensor::new(vec![0.25, 0.5], vec![1, 2]).unwrap()),
            "test remainder",
        )
        .expect("duration output");
        assert!(crate::builtins::duration::is_duration_object(&output));
    }
}

#[test]
fn binary_provider_outputs_require_exact_shape_type_owner_and_non_aliasing() {
    test_support::with_test_provider(|provider| {
        let left = provider
            .upload_integer(&HostIntegerTensorView {
                data: HostIntegerDataView::I64(&[-7, 7]),
                shape: &[2, 1],
            })
            .expect("upload left");
        let right = provider
            .upload_integer(&HostIntegerTensorView {
                data: HostIntegerDataView::I64(&[4, -4]),
                shape: &[2, 1],
            })
            .expect("upload right");
        let valid = provider
            .upload_integer(&HostIntegerTensorView {
                data: HostIntegerDataView::I64(&[-3, 3]),
                shape: &[2, 1],
            })
            .expect("upload valid output");
        let contract = crate::builtins::common::gpu_helpers::BinaryGpuOutputContract {
            shape: left.shape().to_vec(),
            storage: runmat_accelerate_api::GpuTensorStorage::Real,
            precision: None,
            integer: runmat_accelerate_api::handle_integer_type(&left),
            logical: false,
            alias: crate::builtins::common::gpu_helpers::GpuOutputAliasPolicy::RequireDistinct,
        };
        let Value::GpuTensor(validated) =
            crate::builtins::common::binary::validate_resident_output(
                provider, &left, &right, valid, &contract,
            )
            .expect("valid provider output")
        else {
            panic!("validated output must remain resident")
        };
        assert_eq!(validated.shape(), &[2, 1]);

        let malformed = provider
            .upload_integer(&HostIntegerTensorView {
                data: HostIntegerDataView::I64(&[-3, 3]),
                shape: &[1, 2],
            })
            .expect("upload malformed output");
        let rejected = malformed.allocation_lease().downgrade();
        let error = crate::builtins::common::binary::validate_resident_output(
            provider, &left, &right, malformed, &contract,
        )
        .unwrap_err();
        assert_eq!(
            error.message(),
            "provider returned a malformed binary output"
        );
        assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
        assert!(rejected.acquire().is_none());

        let error = crate::builtins::common::binary::validate_resident_output(
            provider,
            &left,
            &right,
            left.clone(),
            &contract,
        )
        .unwrap_err();
        assert_eq!(
            error.message(),
            "provider returned a malformed binary output"
        );
        assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
        assert!(block_on(provider.download_integer(&left)).is_ok());

        for handle in [left, right, validated] {
            let physical = handle.allocation_lease().downgrade();
            handle.release().expect("release binary test handle");
            assert!(physical.acquire().is_none());
        }
    });
}
