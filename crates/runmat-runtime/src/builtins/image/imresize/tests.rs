use futures::executor::block_on;
use runmat_value::Value;

use super::call_builtin_async;

fn resize(args: &[Value]) -> Value {
    block_on(call_builtin_async("imresize", args)).expect("imresize")
}

fn size_of(value: &Value) -> Vec<usize> {
    crate::indexing::value::shape(value).expect("array")
}

#[test]
fn sizes_scales_and_nan_dimensions() {
    let image = Value::Tensor(
        runmat_value::Tensor::new(vec![1.0; 384 * 512 * 3], vec![384, 512, 3]).unwrap(),
    );
    let out = resize(&[
        image.clone(),
        Value::Tensor(runmat_value::Tensor::new(vec![227.0, 227.0], vec![1, 2]).unwrap()),
    ]);
    assert_eq!(size_of(&out), vec![227, 227, 3]);
    let out = resize(&[image.clone(), Value::Num(0.5)]);
    assert_eq!(size_of(&out), vec![192, 256, 3]);
    let out = resize(&[
        image,
        Value::Tensor(runmat_value::Tensor::new(vec![f64::NAN, 100.0], vec![1, 2]).unwrap()),
    ]);
    assert_eq!(size_of(&out), vec![75, 100, 3]);
}

#[test]
fn uint8_images_keep_their_class_and_methods_parse() {
    let ramp = Value::Tensor(
        runmat_value::Tensor::new((0..16).map(|v| v as f64 * 16.0).collect(), vec![4, 4]).unwrap(),
    );
    let image = block_on(call_builtin_async("uint8", &[ramp])).unwrap();
    for method in ["nearest", "bilinear", "bicubic"] {
        let out = resize(&[image.clone(), Value::Num(2.0), Value::string(method)]);
        let class = block_on(call_builtin_async("class", std::slice::from_ref(&out))).unwrap();
        assert_eq!(super::value_to_string(&class).as_deref(), Some("uint8"));
        assert_eq!(size_of(&out), vec![8, 8]);
    }
    let err = block_on(call_builtin_async(
        "imresize",
        &[image, Value::string("bogus"), Value::Num(1.0)],
    ))
    .unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:imresize:InvalidInput"));
}
