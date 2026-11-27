//! `augmentedImageDatastore`: resizes, crops and converts the color of the
//! images of an image datastore or a 4-D image array.
//!
//! Resizing follows the augmentedImageDatastore reference: bilinear
//! interpolation with antialiasing, the triangle kernel widened by the
//! shrink factor, and mirrored image borders, as `imresize` computes it.

use runmat_macros::runtime_builtin;
use runmat_value::{ObjectInstance, Tensor, Value};

use super::{
    array::ArraySlices, call, cell, char_row, fail, image::label_set, kind_of, number,
    observation as read_observation, Form, Kind, Observation, RESPONSES, SOURCE,
};
use crate::{context::RuntimeContext, execution::RootedValue, BuiltinResult};

pub(super) const PUBLIC: &[&str] = &[
    "NumObservations",
    "MiniBatchSize",
    "DataAugmentation",
    "ColorPreprocessing",
    "OutputSize",
    "OutputSizeMode",
    "DispatchInBackground",
];
const FUNCTION: &str = "augmentedImageDatastore";
const WITH_RESPONSE: &[&str] = &["input", "response"];
const INPUT_ONLY: &[&str] = &["input"];

fn property<'a>(object: &'a ObjectInstance, name: &str) -> BuiltinResult<&'a Value> {
    object
        .property(name)
        .ok_or_else(|| fail(FUNCTION, format!("datastore has no {name}")))
}

fn has_responses(object: &ObjectInstance) -> bool {
    !matches!(object.property(RESPONSES), None | Some(Value::Cell(_)))
        || matches!(object.property(RESPONSES), Some(Value::Cell(c)) if !c.data().is_empty())
}

pub(super) fn source_count(
    object: &ObjectInstance,
    function: &'static str,
) -> BuiltinResult<usize> {
    let source = property(object, SOURCE)?;
    if kind_of(source).is_some() {
        return super::count(source, function);
    }
    Ok(ArraySlices::over(source, 3, function)?.count())
}

pub(super) fn variable_count(object: &ObjectInstance) -> usize {
    if has_responses(object) {
        2
    } else {
        1
    }
}

#[runtime_builtin(
    name = "augmentedImageDatastore",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins::datastores::augmented"
)]
pub(crate) async fn augmented_image_datastore_builtin(
    runtime: Option<RuntimeContext>,
    output_size: Value,
    source: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    let runtime = runtime.as_ref();
    let size = call(runtime, "double", &[output_size]).await?;
    let size: Vec<f64> = match &size {
        Value::Tensor(t) => t.as_f64_slice().map(<[f64]>::to_vec).unwrap_or_default(),
        Value::Num(n) => vec![*n],
        _ => Vec::new(),
    };
    if size.len() < 2 || size[..2].iter().any(|v| *v < 1.0 || v.fract() != 0.0) {
        return Err(fail(
            FUNCTION,
            "outputSize must be a vector of two positive integers",
        ));
    }
    let mut rest = rest.view().iter().cloned().collect::<Vec<Value>>();
    let mut keep = Vec::new();
    let (stored_source, responses) = if kind_of(&source) == Some(Kind::Image) {
        let copy = super::copy(runtime, &source, FUNCTION)?;
        let Value::HandleObject(handle) = &source else {
            unreachable!("checked image datastore")
        };
        let labels = super::snapshot(handle, FUNCTION)?
            .property("Labels")
            .cloned()
            .unwrap_or(cell(Vec::new(), 0, 0)?);
        let value = copy.value().clone();
        keep.push(copy);
        (value, labels)
    } else if matches!(
        source,
        Value::Tensor(_) | Value::Num(_) | Value::LogicalArray(_)
    ) {
        let responses = if rest
            .first()
            .is_some_and(|v| !matches!(v, Value::String(_) | Value::CharArray(_)))
        {
            rest.remove(0)
        } else {
            cell(Vec::new(), 0, 0)?
        };
        (source.clone(), responses)
    } else {
        return Err(fail(
            FUNCTION,
            "the source must be an ImageDatastore or a 4-D numeric array of images",
        ));
    };
    if !rest.len().is_multiple_of(2) {
        return Err(fail(
            FUNCTION,
            "name-value arguments must be given in pairs",
        ));
    }
    let mut color = "none".to_string();
    let mut mode = "resize".to_string();
    let mut background = false;
    for pair in rest.chunks_exact(2) {
        let name = super::text(&pair[0], FUNCTION)?;
        let value = &pair[1];
        match name.to_ascii_lowercase().as_str() {
            "colorpreprocessing" => {
                color = super::text(value, FUNCTION)?.to_ascii_lowercase();
                if !["none", "gray2rgb", "rgb2gray"].contains(&color.as_str()) {
                    return Err(fail(
                        FUNCTION,
                        "ColorPreprocessing must be 'none', 'gray2rgb' or 'rgb2gray'",
                    ));
                }
            }
            "outputsizemode" => {
                mode = super::text(value, FUNCTION)?.to_ascii_lowercase();
                if !["resize", "centercrop", "randcrop"].contains(&mode.as_str()) {
                    return Err(fail(
                        FUNCTION,
                        "OutputSizeMode must be 'resize', 'centercrop' or 'randcrop'",
                    ));
                }
            }
            "dataaugmentation" => {
                let none = super::text(value, FUNCTION)
                    .is_ok_and(|text| text.eq_ignore_ascii_case("none"));
                if !none {
                    return Err(fail(
                        FUNCTION,
                        "DataAugmentation must be 'none'; imageDataAugmenter is not available yet",
                    ));
                }
            }
            "dispatchinbackground" => {
                background = crate::builtins::deep_learning::logical_scalar(
                    value,
                    FUNCTION,
                    "DispatchInBackground",
                )?;
            }
            _ => return Err(fail(FUNCTION, format!("unknown option '{name}'"))),
        }
    }
    let count = if let Some(Kind::Image) = kind_of(&stored_source) {
        super::count(&stored_source, FUNCTION)?
    } else {
        ArraySlices::over(&stored_source, 3, FUNCTION)?.count()
    };
    if let Some(set) = label_set(&responses, FUNCTION).ok().flatten() {
        if set.labels.len() != count {
            return Err(fail(
                FUNCTION,
                "the responses must have one element per image",
            ));
        }
    } else if let Value::Tensor(t) = &responses {
        if t.len() != count && !t.is_empty() {
            return Err(fail(
                FUNCTION,
                "the responses must have one element per image",
            ));
        }
    }
    let output =
        Value::Tensor(Tensor::new(size[..2].to_vec(), vec![1, 2]).map_err(|e| fail(FUNCTION, e))?);
    let result = super::allocate(
        runtime,
        Kind::Augmented,
        vec![
            ("NumObservations", Value::Num(count as f64)),
            ("MiniBatchSize", Value::Num(128.0)),
            ("DataAugmentation", char_row("none")),
            ("ColorPreprocessing", char_row(&color)),
            ("OutputSize", output),
            ("OutputSizeMode", char_row(&mode)),
            ("DispatchInBackground", Value::Bool(background)),
            (SOURCE, stored_source),
            (RESPONSES, responses),
            ("_Cursor", number(0)),
        ],
    );
    drop(keep);
    result
}

async fn response(
    runtime: Option<&RuntimeContext>,
    object: &ObjectInstance,
    indices: &[usize],
) -> BuiltinResult<Option<Value>> {
    let responses = property(object, RESPONSES)?;
    if let Some(set) = label_set(responses, FUNCTION).ok().flatten() {
        return Ok(Some(set.select(runtime, indices).await?));
    }
    match responses {
        Value::Tensor(tensor) if !tensor.is_empty() => {
            let data = call(runtime, "double", std::slice::from_ref(responses)).await?;
            let Value::Tensor(data) = data else {
                return Err(fail(FUNCTION, "responses must be numeric"));
            };
            let values = data.as_f64_slice().unwrap_or_default();
            let picked: Vec<f64> = indices.iter().map(|&i| values[i]).collect();
            let len = picked.len();
            Ok(Some(Value::Tensor(
                Tensor::new(picked, vec![len, 1]).map_err(|e| fail(FUNCTION, e))?,
            )))
        }
        Value::Num(n) => Ok(Some(Value::Num(*n))),
        _ => Ok(None),
    }
}

/// Observation `index` of the source (zero-based, after any `_Order`).
pub(super) async fn observation(
    runtime: Option<&RuntimeContext>,
    object: &ObjectInstance,
    index: usize,
    function: &'static str,
) -> BuiltinResult<Observation> {
    let source = property(object, SOURCE)?;
    let image = if kind_of(source).is_some() {
        read_observation(runtime, source, index, function)
            .await?
            .vars
            .into_iter()
            .next()
            .ok_or_else(|| fail(function, "the source returned no image"))?
    } else {
        let slices = ArraySlices::over(source, 3, function)?;
        slices
            .select(&[index as u64], runtime)?
            .pop()
            .expect("one image")
    };
    let image = augment(runtime, object, image).await?;
    Ok(match response(runtime, object, &[index]).await? {
        Some(response) => Observation {
            vars: vec![image, response],
            form: Form::Table(WITH_RESPONSE),
        },
        None => Observation {
            vars: vec![image],
            form: Form::Table(INPUT_ONLY),
        },
    })
}

/// The table `read` returns for observations `range`.
pub(super) async fn batch_table(
    runtime: Option<&RuntimeContext>,
    object: &ObjectInstance,
    range: std::ops::Range<usize>,
    observations: Vec<Observation>,
) -> BuiltinResult<Value> {
    let rows = observations.len();
    let images = cell(
        observations
            .into_iter()
            .map(|o| o.vars.into_iter().next().expect("image"))
            .collect(),
        rows,
        1,
    )?;
    let indices: Vec<usize> = match super::order(object) {
        Some(order) => range.map(|i| order[i] as usize).collect(),
        None => range.collect(),
    };
    match response(runtime, object, &indices).await? {
        Some(responses) => super::table(runtime, vec![images, responses], WITH_RESPONSE).await,
        None => super::table(runtime, vec![images], INPUT_ONLY).await,
    }
}

async fn augment(
    runtime: Option<&RuntimeContext>,
    object: &ObjectInstance,
    image: Value,
) -> BuiltinResult<Value> {
    let color = super::text(property(object, "ColorPreprocessing")?, FUNCTION)?;
    let mode = super::text(property(object, "OutputSizeMode")?, FUNCTION)?;
    let size = call(
        runtime,
        "double",
        &[property(object, "OutputSize")?.clone()],
    )
    .await?;
    let size: Vec<usize> = match &size {
        Value::Tensor(t) => t
            .as_f64_slice()
            .unwrap_or_default()
            .iter()
            .map(|v| *v as usize)
            .collect(),
        _ => return Err(fail(FUNCTION, "OutputSize is invalid")),
    };
    let shape = crate::indexing::value::shape(&image)
        .ok_or_else(|| fail(FUNCTION, "an image must be an array"))?;
    let channels = shape.get(2).copied().unwrap_or(1);
    let mut image = image;
    if color == "rgb2gray" && channels == 3 {
        image = call(runtime, "rgb2gray", &[image]).await?;
    } else if color == "gray2rgb" && channels == 1 {
        image = call(
            runtime,
            "cat",
            &[Value::Num(3.0), image.clone(), image.clone(), image],
        )
        .await?;
    }
    let class = super::text(&call(runtime, "class", &[image.clone()]).await?, FUNCTION)?;
    let data = call(runtime, "double", &[image]).await?;
    let tensor = match data {
        Value::Tensor(t) => t,
        Value::Num(n) => Tensor::new(vec![n], vec![1, 1]).map_err(|e| fail(FUNCTION, e))?,
        _ => return Err(fail(FUNCTION, "an image must be numeric")),
    };
    let mut dims = tensor.shape().to_vec();
    dims.resize(3, 1);
    let (h, w, c) = (dims[0], dims[1], dims[2]);
    let values = tensor.as_f64_slice().unwrap_or_default();
    let (out, oh, ow) = match mode.as_str() {
        "resize" => (resize(values, h, w, c, size[0], size[1]), size[0], size[1]),
        _ => {
            if h < size[0] || w < size[1] {
                return Err(fail(
                    FUNCTION,
                    "OutputSize must not exceed the image size for cropping",
                ));
            }
            let (top, left) = if mode == "centercrop" {
                ((h - size[0]) / 2, (w - size[1]) / 2)
            } else {
                let top = random_offset(runtime, h - size[0]).await?;
                let left = random_offset(runtime, w - size[1]).await?;
                (top, left)
            };
            (
                crop(values, h, w, c, top, left, size[0], size[1]),
                size[0],
                size[1],
            )
        }
    };
    let shape = if c == 1 {
        vec![oh, ow]
    } else {
        vec![oh, ow, c]
    };
    let result = Value::Tensor(Tensor::new(out, shape).map_err(|e| fail(FUNCTION, e))?);
    if class == "double" {
        Ok(result)
    } else {
        call(runtime, &class, &[result]).await
    }
}

/// A uniform integer in `0..=max` from the session random stream.
async fn random_offset(runtime: Option<&RuntimeContext>, max: usize) -> BuiltinResult<usize> {
    if max == 0 {
        return Ok(0);
    }
    let value = call(runtime, "randi", &[Value::Num((max + 1) as f64)]).await?;
    match value {
        Value::Num(n) => Ok(n as usize - 1),
        Value::Tensor(t) => Ok(t.as_f64_slice().unwrap_or(&[1.0])[0] as usize - 1),
        _ => Err(fail(FUNCTION, "random crop offset failed")),
    }
}

#[allow(clippy::too_many_arguments)]
fn crop(
    values: &[f64],
    h: usize,
    w: usize,
    c: usize,
    top: usize,
    left: usize,
    oh: usize,
    ow: usize,
) -> Vec<f64> {
    let mut out = Vec::with_capacity(oh * ow * c);
    for k in 0..c {
        for j in 0..ow {
            for i in 0..oh {
                out.push(values[(top + i) + (left + j) * h + k * h * w]);
            }
        }
    }
    out
}

/// Weights and source indices of each output sample along one axis
/// (bilinear, antialiased when shrinking, mirrored borders).
fn contributions(input: usize, output: usize) -> Vec<Vec<(usize, f64)>> {
    let scale = output as f64 / input as f64;
    let kernel_width = if scale < 1.0 { 2.0 / scale } else { 2.0 };
    let triangle = |x: f64| (1.0 - x.abs()).max(0.0);
    (1..=output)
        .map(|x| {
            let u = x as f64 / scale + 0.5 * (1.0 - 1.0 / scale);
            let left = (u - kernel_width / 2.0).floor() as i64;
            let taps = kernel_width.ceil() as i64 + 2;
            let mut weights: Vec<(usize, f64)> = (0..taps)
                .map(|p| {
                    let j = left + p;
                    let distance = u - j as f64;
                    let weight = if scale < 1.0 {
                        scale * triangle(scale * distance)
                    } else {
                        triangle(distance)
                    };
                    // Mirror out-of-range indices: 1..n, n..1, repeated.
                    let n = input as i64;
                    let period = 2 * n;
                    let k = (j - 1).rem_euclid(period);
                    let index = if k < n { k } else { period - 1 - k };
                    (index as usize, weight)
                })
                .filter(|(_, weight)| *weight != 0.0)
                .collect();
            let total: f64 = weights.iter().map(|(_, w)| w).sum();
            if total != 0.0 {
                for (_, weight) in weights.iter_mut() {
                    *weight /= total;
                }
            }
            weights
        })
        .collect()
}

/// Resizes an `h`-by-`w`-by-`c` column-major image to `oh`-by-`ow`.
pub(crate) fn resize(
    values: &[f64],
    h: usize,
    w: usize,
    c: usize,
    oh: usize,
    ow: usize,
) -> Vec<f64> {
    let rows = contributions(h, oh);
    let cols = contributions(w, ow);
    // Rows first (h -> oh), then columns (w -> ow), as imresize orders
    // the dimensions by scale; both orders agree for separable kernels up
    // to rounding.
    let mut tall = vec![0.0; oh * w * c];
    for k in 0..c {
        for j in 0..w {
            for (i, taps) in rows.iter().enumerate() {
                tall[i + j * oh + k * oh * w] = taps
                    .iter()
                    .map(|(src, weight)| values[src + j * h + k * h * w] * weight)
                    .sum();
            }
        }
    }
    let mut out = vec![0.0; oh * ow * c];
    for k in 0..c {
        for (j, taps) in cols.iter().enumerate() {
            for i in 0..oh {
                out[i + j * oh + k * oh * ow] = taps
                    .iter()
                    .map(|(src, weight)| tall[i + src * oh + k * oh * w] * weight)
                    .sum();
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resize_keeps_constant_images_and_identity_sizes() {
        let image = vec![7.0; 6 * 4];
        assert!(resize(&image, 6, 4, 1, 3, 2)
            .iter()
            .all(|v| (*v - 7.0).abs() < 1e-12));
        let ramp: Vec<f64> = (0..12).map(f64::from).collect();
        assert_eq!(resize(&ramp, 3, 4, 1, 3, 4), ramp);
    }

    #[test]
    fn halving_averages_neighbor_pairs_with_the_antialiasing_kernel() {
        // The widened triangle kernel weights (1/8, 3/8, 3/8, 1/8) with
        // mirrored ends give 1.625 and 3.375 for [1 2 3 4] -> 2 samples.
        let row = vec![1.0, 2.0, 3.0, 4.0];
        let out = resize(&row, 1, 4, 1, 1, 2);
        assert!(
            (out[0] - 1.625).abs() < 1e-12 && (out[1] - 3.375).abs() < 1e-12,
            "{out:?}"
        );
        // Doubling uses plain bilinear interpolation.
        let up = resize(&[0.0, 4.0], 1, 2, 1, 1, 4);
        assert_eq!(up, vec![0.0, 1.0, 3.0, 4.0]);
    }
}
