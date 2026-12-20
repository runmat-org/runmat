use super::*;
use runmat_builtins::DeepLearningInputKind;

#[test]
fn image_mean_fit_groups_by_semantic_axis_not_physical_order() {
    let shape = vec![3, 2, 2, 2];
    let axes = AxisPlan::for_input("BSSC", DeepLearningInputKind::Image2d, &shape).unwrap();
    let mut data = Vec::new();
    for channel in 0..2 {
        for width in 0..2 {
            for height in 0..2 {
                for batch in 0..3 {
                    data.push((channel * 100 + width * 10 + height + batch * 2) as f64);
                }
            }
        }
    }
    let input = Tensor::new(data, shape).unwrap();
    for (dimension, shape, expected) in [
        ("auto", vec![1, 1, 2], vec![7.5, 107.5]),
        ("channel", vec![1, 1, 2], vec![7.5, 107.5]),
        ("all", vec![1, 1], vec![57.5]),
        (
            "element",
            vec![2, 2, 2],
            vec![2., 3., 12., 13., 102., 103., 112., 113.],
        ),
    ] {
        let plan = ImageStatisticsFit::admit(
            &Value::string(dimension),
            &axes,
            NumericDType::F64,
            ImageFitKind::Mean,
            "test",
        )
        .unwrap();
        let FittedImageStatistics::Mean(mean) =
            futures::executor::block_on(plan.fit(&input, None, "test")).unwrap()
        else {
            panic!("fitted Mean")
        };
        assert_eq!(mean.shape(), shape);
        let got = mean.as_f64_slice().unwrap();
        assert_eq!(got.len(), expected.len());
        for (&got, want) in got.iter().zip(expected) {
            assert!(
                (got - want).abs() <= want * f64::EPSILON * 2.0,
                "{got} vs {want}"
            );
        }
    }
}

#[test]
fn image_rescaling_fit_keeps_paired_extrema_in_semantic_axis_order() {
    let shape = vec![3, 2, 2, 2];
    let axes = AxisPlan::for_input("BSSC", DeepLearningInputKind::Image2d, &shape).unwrap();
    let mut data = Vec::new();
    for channel in 0..2 {
        for width in 0..2 {
            for height in 0..2 {
                for batch in 0..3 {
                    data.push((channel * 100 + width * 10 + height + batch * 2) as f32);
                }
            }
        }
    }
    let input = Tensor::from_f32(data, shape.clone()).unwrap();
    for (dimension, expected_shape, lo, hi) in [
        ("auto", vec![1, 1, 2], vec![0., 100.], vec![15., 115.]),
        ("channel", vec![1, 1, 2], vec![0., 100.], vec![15., 115.]),
        ("all", vec![1, 1], vec![0.], vec![115.]),
        (
            "element",
            vec![2, 2, 2],
            vec![0., 1., 10., 11., 100., 101., 110., 111.],
            vec![4., 5., 14., 15., 104., 105., 114., 115.],
        ),
    ] {
        let plan = ImageStatisticsFit::admit(
            &Value::string(dimension),
            &axes,
            NumericDType::F32,
            ImageFitKind::Range,
            "test",
        )
        .unwrap();
        let FittedImageStatistics::Range { minimum, maximum } =
            futures::executor::block_on(plan.fit(&input, None, "test")).unwrap()
        else {
            panic!("fitted Min and Max")
        };
        for (statistic, values) in [(minimum, lo), (maximum, hi)] {
            assert_eq!(statistic.shape(), expected_shape);
            assert_eq!(statistic.as_f32_slice(), Some(values.as_slice()));
        }
    }
    let plan = ImageStatisticsFit::admit(
        &Value::string("auto"),
        &axes,
        NumericDType::F32,
        ImageFitKind::Range,
        "test",
    )
    .unwrap();
    let constant = Tensor::from_f32(vec![1.; input.len()], shape).unwrap();
    let error = futures::executor::block_on(plan.fit(&constant, None, "test")).unwrap_err();
    assert!(error.message().contains("strictly positive range"));
}

#[test]
fn image_mean_fit_handles_finite_values_that_overflow_an_unscaled_sum() {
    let mut mean = ScaledMean::default();
    for value in [f64::MAX, f64::MAX, -f64::MAX] {
        mean.push(value);
    }
    assert!((mean.mean(3) / (f64::MAX / 3.0) - 1.0).abs() <= f64::EPSILON);
    let mut mean = ScaledMean::default();
    mean.push(f64::INFINITY);
    mean.push(-f64::INFINITY);
    assert!(mean.mean(2).is_nan());
}

#[test]
fn image_mean_fit_charges_its_retained_output_before_scanning() {
    use crate::context::{
        host_effect::ManagedHostEffectLedger, ParallelCapability, RuntimeParallelResources,
        RuntimeParallelService, RuntimeServicePorts,
    };
    use std::rc::Rc;

    struct Managed(ManagedHostEffectLedger);
    impl RuntimeParallelService for Managed {
        fn supports(&self, _: ParallelCapability) -> bool {
            false
        }
        fn placement_resources(&self) -> RuntimeParallelResources {
            let snapshot = self.0.snapshot();
            RuntimeParallelResources {
                memory_available_bytes: Some(snapshot.free_bytes()),
                epoch: snapshot.epoch,
                ..RuntimeParallelResources::default()
            }
        }
        fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
            Some(self.0.clone())
        }
    }
    let axes = AxisPlan::for_input("", DeepLearningInputKind::Image2d, &[2, 1, 2, 2]).unwrap();
    let input =
        Tensor::from_f32(vec![1., 5., 3., 7., 1., 5., 3., 7.], axes.shape().to_vec()).unwrap();
    let bytes_per_stat =
        HostAllocationPlan::retained_tensor_bytes(NumericDType::F32, &[1, 1, 2]).unwrap();
    for (kind, fields) in [(ImageFitKind::Mean, 1), (ImageFitKind::Range, 2)] {
        let plan = ImageStatisticsFit::admit(
            &Value::string("channel"),
            &axes,
            NumericDType::F32,
            kind,
            "test",
        )
        .unwrap();
        let retained = bytes_per_stat * fields;
        for bytes in [retained - 1, retained] {
            let ledger = ManagedHostEffectLedger::new(bytes);
            let context =
                RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                    .with_service_ports(
                        RuntimeServicePorts::default()
                            .with_parallel(Rc::new(Managed(ledger.clone()))),
                    );
            let result = futures::executor::block_on(plan.fit(&input, Some(&context), "test"));
            if bytes < retained {
                let error = result.unwrap_err();
                assert_eq!(
                    error.identifier(),
                    Some("RunMat:deepLearning:ImageNormalization")
                );
            } else {
                let fitted = result.unwrap();
                assert_eq!(
                    fitted.fields().into_iter().flatten().count(),
                    fields as usize
                );
                assert_eq!(ledger.snapshot().live_claimed_bytes, retained);
                drop(fitted);
            }
            assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
        }
    }
}
