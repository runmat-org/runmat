//! Each reverse pass against central finite differences of its forward
//! kernel, on the loss `sum(R .* f(x))` with a fixed random weighting `R`.

use super::*;
use crate::builtins::deep_learning::model::execution::host::{
    conv::spatial as conv, pooling::spatial as pool, prelu as prelu_kernel, spatial as flat,
};
use runmat_builtins::DeepLearningInputKind;

fn seeded(count: usize, seed: u64) -> Vec<f64> {
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        })
        .collect()
}

fn tensor(data: Vec<f64>, shape: &[usize]) -> Tensor {
    Tensor::new(data, shape.to_vec()).unwrap()
}

fn image_axes(shape: &[usize]) -> AxisPlan {
    AxisPlan::for_input("SSCB", DeepLearningInputKind::Image2d, shape).unwrap()
}

fn dot(a: &Tensor, b: &[f64]) -> f64 {
    values(a).unwrap().iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Central differences of `loss` at each element of `point`.
fn numeric(point: &[f64], shape: &[usize], loss: &dyn Fn(&Tensor) -> f64) -> Vec<f64> {
    let h = 1e-6;
    (0..point.len())
        .map(|i| {
            let mut up = point.to_vec();
            up[i] += h;
            let mut down = point.to_vec();
            down[i] -= h;
            (loss(&tensor(up, shape)) - loss(&tensor(down, shape))) / (2.0 * h)
        })
        .collect()
}

fn assert_close(analytic: &Tensor, numeric: &[f64], what: &str) {
    let analytic = values(analytic).unwrap();
    assert_eq!(analytic.len(), numeric.len(), "{what}");
    for (i, (a, n)) in analytic.iter().zip(numeric).enumerate() {
        assert!(
            (a - n).abs() <= 1e-5 * (1.0 + n.abs()),
            "{what}[{i}]: analytic {a} vs numeric {n}"
        );
    }
}

fn conv_spec(same: bool, stride: [usize; 2], pad: [usize; 4]) -> conv::Spec {
    conv::Spec {
        kernel: [2, 3],
        stride,
        dilation: [1, 1],
        pad,
        same,
        filters: 2,
        has_bias: true,
        groups: None,
    }
}

#[test]
fn convolution2d_reverse_matches_finite_differences() {
    for spec in [
        conv_spec(false, [1, 1], [0, 0, 0, 0]),
        conv_spec(true, [2, 1], [0, 0, 0, 0]),
        conv_spec(false, [1, 2], [1, 0, 2, 1]),
    ] {
        let shape = [4, 5, 3, 2];
        let axes = image_axes(&shape);
        let x = seeded(4 * 5 * 3 * 2, 1);
        let w = seeded(2 * 3 * 3 * 2, 2);
        let b = seeded(2, 3);
        let w_shape = [2, 3, 3, 2];
        let b_shape = [1, 1, 2];
        let forward =
            |x: &Tensor, w: &Tensor, b: &Tensor| conv::forward(x, w, Some(b), &axes, spec).unwrap();
        let (y, out_axes) = forward(
            &tensor(x.clone(), &shape),
            &tensor(w.clone(), &w_shape),
            &tensor(b.clone(), &b_shape),
        );
        let r = seeded(y.len(), 4);
        let grads = convolution2d(
            &tensor(x.clone(), &shape),
            &tensor(w.clone(), &w_shape),
            Some(&tensor(b.clone(), &b_shape)),
            &tensor(r.clone(), y.shape()),
            &axes,
            &out_axes,
            spec,
        )
        .unwrap();
        let wt = tensor(w.clone(), &w_shape);
        let bt = tensor(b.clone(), &b_shape);
        let xt = tensor(x.clone(), &shape);
        assert_close(
            &grads.input,
            &numeric(&x, &shape, &|x| dot(&forward(x, &wt, &bt).0, &r)),
            "conv dX",
        );
        assert_close(
            &grads.weights,
            &numeric(&w, &w_shape, &|w| dot(&forward(&xt, w, &bt).0, &r)),
            "conv dW",
        );
        assert_close(
            grads.bias.as_ref().unwrap(),
            &numeric(&b, &b_shape, &|b| dot(&forward(&xt, &wt, b).0, &r)),
            "conv dB",
        );
    }
}

#[test]
fn pooling2d_reverse_matches_finite_differences() {
    for (reduction, same, stride) in [
        (pool::Reduction::Maximum, false, [2, 2]),
        (pool::Reduction::Maximum, true, [2, 2]),
        (pool::Reduction::Average, false, [1, 1]),
        (pool::Reduction::Average, true, [2, 2]),
    ] {
        let spec = pool::Spec {
            kernel: [2, 2],
            stride,
            pad: [0, 0, 0, 0],
            same,
            reduction,
            policy: pool::WindowPolicy::Full,
        };
        let shape = [5, 4, 2, 2];
        let axes = image_axes(&shape);
        let x = seeded(5 * 4 * 2 * 2, 7);
        let (y, out_axes) = pool::forward(&tensor(x.clone(), &shape), &axes, spec).unwrap();
        let r = seeded(y.len(), 8);
        let dx = pooling2d(
            &tensor(x.clone(), &shape),
            &tensor(r.clone(), y.shape()),
            &axes,
            &out_axes,
            spec,
        )
        .unwrap();
        assert_close(
            &dx,
            &numeric(&x, &shape, &|x| {
                dot(&pool::forward(x, &axes, spec).unwrap().0, &r)
            }),
            "pool dX",
        );
    }
}

#[test]
fn flatten_reverse_is_the_inverse_permutation() {
    for order in [
        flat::ImageFlattenOrder::Chw,
        flat::ImageFlattenOrder::Hwc,
        flat::ImageFlattenOrder::ColumnMajor,
    ] {
        let shape = [3, 2, 4, 2];
        let axes = image_axes(&shape);
        let x = seeded(48, 11);
        let (y, _) = flat::flatten_image(&tensor(x.clone(), &shape), &axes, order).unwrap();
        let r = seeded(y.len(), 12);
        let dx = flatten(
            &tensor(x.clone(), &shape),
            &tensor(r.clone(), y.shape()),
            &axes,
            order,
        )
        .unwrap();
        assert_close(
            &dx,
            &numeric(&x, &shape, &|x| {
                dot(&flat::flatten_image(x, &axes, order).unwrap().0, &r)
            }),
            "flatten dX",
        );
    }
}

#[test]
fn prelu_reverse_matches_finite_differences() {
    let shape = [3, 3, 2, 2];
    let axes = image_axes(&shape);
    let x = seeded(36, 21);
    for alpha in [seeded(1, 22), seeded(2, 23)] {
        let a_shape = if alpha.len() == 1 {
            vec![1, 1]
        } else {
            vec![1, 1, 2]
        };
        let at = tensor(alpha.clone(), &a_shape);
        let xt = tensor(x.clone(), &shape);
        let y = prelu_kernel::forward(&xt, &at, &axes).unwrap();
        let r = seeded(y.len(), 24);
        let (dx, da) = prelu(&xt, &at, &tensor(r.clone(), &shape), &axes).unwrap();
        assert_close(
            &dx,
            &numeric(&x, &shape, &|x| {
                dot(&prelu_kernel::forward(x, &at, &axes).unwrap(), &r)
            }),
            "prelu dX",
        );
        assert_close(
            &da,
            &numeric(&alpha, &a_shape, &|a| {
                dot(&prelu_kernel::forward(&xt, a, &axes).unwrap(), &r)
            }),
            "prelu dAlpha",
        );
    }
}

#[test]
fn batch_norm_training_reverse_matches_finite_differences() {
    let shape = [3, 2, 2, 4];
    let axes = image_axes(&shape);
    let x = seeded(48, 31);
    let gamma = seeded(2, 32);
    let beta = seeded(2, 33);
    let c_shape = [1, 1, 2];
    let eps = 1e-5;
    let forward =
        |x: &Tensor, g: &Tensor, b: &Tensor| batch_norm_training(x, g, b, &axes, eps).unwrap().0;
    let (xt, gt, bt) = (
        tensor(x.clone(), &shape),
        tensor(gamma.clone(), &c_shape),
        tensor(beta.clone(), &c_shape),
    );
    let (y, stats) = batch_norm_training(&xt, &gt, &bt, &axes, eps).unwrap();
    // Mini-batch statistics: channel means are zero after normalization.
    assert_eq!(stats.count, 3 * 2 * 4);
    let r = seeded(y.len(), 34);
    let grads = batch_norm(
        &xt,
        &gt,
        &bt,
        &tensor(r.clone(), &shape),
        &axes,
        eps,
        &stats,
    )
    .unwrap();
    assert_close(
        &grads.input,
        &numeric(&x, &shape, &|x| dot(&forward(x, &gt, &bt), &r)),
        "batchnorm dX",
    );
    assert_close(
        &grads.scale,
        &numeric(&gamma, &c_shape, &|g| dot(&forward(&xt, g, &bt), &r)),
        "batchnorm dScale",
    );
    assert_close(
        &grads.offset,
        &numeric(&beta, &c_shape, &|b| dot(&forward(&xt, &gt, b), &r)),
        "batchnorm dOffset",
    );
}
