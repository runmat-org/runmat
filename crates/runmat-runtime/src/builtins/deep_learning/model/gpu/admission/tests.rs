use super::*;
use runmat_accelerate_api::{AccelProvider, HostTensorView};
use runmat_builtins::DeepLearningLayerKind as K;
use runmat_value::Tensor;
use std::sync::Mutex;

struct StageProbe {
    observed: Mutex<Vec<DeepLearningFeedForwardStage>>,
    fail_with_error: bool,
}

impl AccelProvider for StageProbe {
    fn upload(&self, _: &HostTensorView<'_>) -> anyhow::Result<GpuTensorHandle> {
        panic!("pure stage admission must not upload")
    }

    fn download<'a>(
        &'a self,
        _: &'a GpuTensorHandle,
    ) -> runmat_accelerate_api::AccelDownloadFuture<'a> {
        panic!("pure stage admission must not download")
    }

    fn device_info(&self) -> String {
        "stage admission probe".into()
    }

    fn deep_learning_feed_forward_stage_capability(
        &self,
        _anchor: &GpuTensorHandle,
        stage: DeepLearningFeedForwardStage,
    ) -> anyhow::Result<DeepLearningFeedForwardCapability> {
        self.observed.lock().unwrap().push(stage);
        if matches!(stage, DeepLearningFeedForwardStage::Dense { .. }) {
            if self.fail_with_error {
                return Err(anyhow::anyhow!("invalid descriptor"));
            }
            return Ok(DeepLearningFeedForwardCapability::UnsupportedOperation);
        }
        Ok(DeepLearningFeedForwardCapability::Ready)
    }
}

fn layers() -> Vec<Value> {
    use crate::builtins::deep_learning::object_with_identity;
    vec![
        object_with_identity(
            K::FeatureInput.class(),
            vec![("InputSize", Value::Num(2.0))],
        )
        .expect("fixture object"),
        object_with_identity(K::Relu.class(), Vec::<(&str, Value)>::new()).expect("fixture object"),
        object_with_identity(
            K::FullyConnected.class(),
            vec![
                ("OutputSize", Value::Num(1.0)),
                (
                    "Weights",
                    Value::Tensor(Tensor::new(vec![2.0, -1.0], vec![1, 2]).unwrap()),
                ),
                (
                    "Bias",
                    Value::Tensor(Tensor::new(vec![0.5], vec![1, 1]).unwrap()),
                ),
            ],
        )
        .expect("fixture object"),
        object_with_identity(K::Softmax.class(), Vec::<(&str, Value)>::new())
            .expect("fixture object"),
    ]
}

#[test]
fn later_unsupported_stage_is_found_before_any_execution() {
    crate::builtins::common::test_support::with_test_provider(|owner| {
        let input = owner
            .upload(&HostTensorView {
                data: &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                shape: &[2, 3],
            })
            .unwrap();
        let probe = Box::leak(Box::new(StageProbe {
            observed: Mutex::new(Vec::new()),
            fail_with_error: false,
        }));
        let reason = classify_layers(
            &layers(),
            &input,
            GpuForwardLayout::ChannelsBatch,
            probe,
            "forward",
        )
        .unwrap();
        assert_eq!(reason, Some(GpuCapabilityReason::ProviderOperation));
        assert_eq!(
            *probe.observed.lock().unwrap(),
            vec![
                DeepLearningFeedForwardStage::Transpose2D {
                    rows: 2,
                    columns: 3,
                },
                DeepLearningFeedForwardStage::Relu { elements: 6 },
                DeepLearningFeedForwardStage::Dense {
                    batch: 3,
                    input_channels: 2,
                    output_channels: 1,
                },
            ]
        );
    });
}

#[test]
fn invalid_later_stage_query_is_an_error_not_a_capability_fallback() {
    crate::builtins::common::test_support::with_test_provider(|owner| {
        let input = owner
            .upload(&HostTensorView {
                data: &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                shape: &[2, 3],
            })
            .unwrap();
        let probe = Box::leak(Box::new(StageProbe {
            observed: Mutex::new(Vec::new()),
            fail_with_error: true,
        }));
        let error = classify_layers(
            &layers(),
            &input,
            GpuForwardLayout::ChannelsBatch,
            probe,
            "forward",
        )
        .unwrap_err();
        assert!(error.to_string().contains("resident stage admission"));
    });
}
