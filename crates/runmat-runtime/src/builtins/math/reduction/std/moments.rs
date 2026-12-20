//! Shared accumulation for variance, standard deviation and their optional mean.
use super::*;
use runmat_builtins::DispersionNormalization;

#[derive(Default, Clone, Copy)]
struct Moment {
    mass: f64,
    mean: f64,
    squares: f64,
    missing: bool,
    positive_inf: bool,
    negative_inf: bool,
}
impl Moment {
    fn update(&mut self, x: f64, w: f64, nan: ReductionNaN) {
        if x.is_nan() || w.is_nan() {
            self.missing |= matches!(nan, ReductionNaN::Include);
            return;
        }
        if w == 0. {
            return;
        }
        if x.is_infinite() {
            self.positive_inf |= x.is_sign_positive();
            self.negative_inf |= x.is_sign_negative();
            return;
        }
        if self.mass == 0. {
            self.mean = x;
            self.mass = w;
            return;
        }
        let delta = x - self.mean;
        self.mass += w;
        let fraction = w / self.mass;
        self.mean = if delta.is_finite() {
            self.mean + delta * fraction
        } else {
            self.mean * (1. - fraction) + x * fraction
        };
        self.squares += w * delta * (x - self.mean);
    }

    fn result(self, sample: bool, root: bool) -> (f64, f64) {
        if self.missing || (self.positive_inf && self.negative_inf) {
            return (f64::NAN, f64::NAN);
        }
        if self.positive_inf {
            return (f64::NAN, f64::INFINITY);
        }
        if self.negative_inf {
            return (f64::NAN, f64::NEG_INFINITY);
        }
        if self.mass == 0. {
            return (f64::NAN, f64::NAN);
        }
        let divisor = if sample && self.mass > 1. {
            self.mass - 1.
        } else {
            self.mass
        };
        let variance = self.squares / divisor;
        (if root { variance.sqrt() } else { variance }, self.mean)
    }
}

pub(in crate::builtins::math::reduction) fn reduce(
    tensor: Tensor,
    dims: &[usize],
    normalization: DispersionNormalization,
    nan: ReductionNaN,
    weights: Option<&[f64]>,
    root: bool,
) -> BuiltinResult<Value> {
    let invalid = |reason: &str| {
        if root {
            std_invalid_argument(format!("std: {reason}"))
        } else {
            super::super::var::var_invalid_argument(format!("var: {reason}"))
        }
    };
    let shape = tensor.shape();
    let output_shape = if shape == [0, 0] && dims == [0] {
        vec![1, 1]
    } else {
        reduced_shape(shape, dims)
    };
    let weight_scale = if let Some(w) = weights {
        if dims.len() != 1 || shape.get(dims[0]).copied() != Some(w.len()) {
            return Err(invalid("weights must match the selected dimension"));
        }
        if w.iter().any(|v| *v < 0. || v.is_infinite()) {
            return Err(invalid("weights must be nonnegative and finite or missing"));
        }
        let largest = w.iter().copied().fold(0., f64::max);
        if largest > 0. {
            largest
        } else {
            1.
        }
    } else {
        1.
    };
    let mut cells = vec![Moment::default(); tensor::element_count(&output_shape)];
    let mut coords = vec![0; shape.len()];
    let values = tensor::tensor_values_f64_cow(&tensor);
    for (i, &x) in values.iter().enumerate() {
        linear_to_multi(i, shape, &mut coords);
        let weight = weights.map_or(1., |w| w[coords[dims[0]]] / weight_scale);
        for &d in dims {
            if let Some(c) = coords.get_mut(d) {
                *c = 0;
            }
        }
        cells[multi_to_linear(&coords, &output_shape)].update(x, weight, nan);
    }
    let sample = weights.is_none() && matches!(normalization, DispersionNormalization::Sample);
    let mut output = Vec::with_capacity(cells.len());
    let mut means = (crate::output_count::current_output_count() == Some(2))
        .then(|| Vec::with_capacity(cells.len()));
    for moment in cells {
        let (v, m) = moment.result(sample, root);
        output.push(v);
        if let Some(means) = &mut means {
            means.push(m);
        }
    }
    let pack = |v| {
        Tensor::new_with_dtype(v, output_shape.clone(), tensor.numeric_dtype())
            .map(tensor::tensor_into_value)
            .map_err(|e| invalid(&e))
    };
    let first = pack(output)?;
    match means {
        Some(means) => Ok(Value::output_list(vec![first, pack(means)?])),
        None => Ok(first),
    }
}
