use super::*;
use runmat_builtins::DeepLearningInputKind;

fn tensor(data: Vec<f64>, shape: Vec<usize>) -> Tensor {
    Tensor::new(data, shape).unwrap()
}

#[test]
fn normalizes_each_channel_of_an_sscb_image_with_trained_statistics() {
    // 1x2 spatial, 2 channels, 1 observation: channel 0 = [1 3], channel 1 = [10 20].
    let axes = AxisPlan::for_input("SSCB", DeepLearningInputKind::Image2d, &[1, 2, 2, 1]).unwrap();
    let input = tensor(vec![1.0, 3.0, 10.0, 20.0], vec![1, 2, 2, 1]);
    let scale = tensor(vec![2.0, 1.0], vec![1, 1, 2]);
    let offset = tensor(vec![0.5, -1.0], vec![1, 1, 2]);
    let mean = tensor(vec![2.0, 15.0], vec![1, 1, 2]);
    let variance = tensor(vec![4.0 - 1e-5, 25.0 - 1e-5], vec![1, 1, 2]);
    let output = forward(
        &input,
        &Channels {
            scale: &scale,
            offset: &offset,
            mean: &mean,
            variance: &variance,
        },
        &axes,
        1e-5,
    )
    .unwrap();
    let expected = [-0.5, 1.5, -2.0, 0.0];
    for (got, want) in output.as_f64_slice().unwrap().iter().zip(expected) {
        assert!((got - want).abs() < 1e-9, "{got} vs {want}");
    }
}
