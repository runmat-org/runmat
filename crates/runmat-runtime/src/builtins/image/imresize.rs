//! `imresize`: resize an image by a scale factor or to a number of rows and
//! columns, with nearest, bilinear or bicubic interpolation (bicubic by
//! default) and antialiasing when shrinking.

use runmat_macros::runtime_builtin;
use runmat_value::{Tensor, Value};

use super::resize::{Method, Resize};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

const NAME: &str = "imresize";

fn invalid(message: impl Into<String>) -> RuntimeError {
    build_runtime_error(format!("imresize: {}", message.into()))
        .with_builtin(NAME)
        .with_identifier("RunMat:imresize:InvalidInput")
        .build()
}

/// Text arguments only (a string scalar or character row); numbers are not
/// text here.
fn value_to_string(value: &Value) -> Option<String> {
    match value {
        Value::String(_) | Value::StringArray(_) | Value::CharArray(_) => {
            String::try_from(value).ok()
        }
        _ => None,
    }
}

/// One builtin call's value.
async fn call_builtin_async(name: &str, args: &[Value]) -> BuiltinResult<Value> {
    Ok(crate::dispatcher::call_builtin_async(name, args)
        .await?
        .value()
        .clone())
}

fn numbers(value: &Value) -> Option<Vec<f64>> {
    match value {
        Value::Num(n) => Some(vec![*n]),
        Value::Int(i) => Some(vec![i.to_f64()]),
        Value::Tensor(t) => t.as_f64_slice().map(<[f64]>::to_vec),
        _ => None,
    }
}

enum Target {
    Scale(f64),
    Size([Option<f64>; 2]),
}

fn target(value: &Value) -> BuiltinResult<Target> {
    let values =
        numbers(value).ok_or_else(|| invalid("scale or [numrows numcols] must be numeric"))?;
    match values.as_slice() {
        [scale] if scale.is_finite() && *scale > 0.0 => Ok(Target::Scale(*scale)),
        [rows, cols] => {
            let size = [*rows, *cols].map(|v| (!v.is_nan()).then_some(v));
            if size.iter().all(Option::is_none)
                || size
                    .iter()
                    .flatten()
                    .any(|v| !v.is_finite() || *v < 1.0 || v.fract() != 0.0)
            {
                return Err(invalid(
                    "[numrows numcols] must be positive integers, at most one of them NaN",
                ));
            }
            Ok(Target::Size(size))
        }
        _ => Err(invalid(
            "scale must be a positive scalar or a two-element size",
        )),
    }
}

/// `B = imresize(A, scale)`, `imresize(A, [numrows numcols])`, an optional
/// method ('nearest', 'bilinear', 'bicubic'), and the Name-Value arguments
/// Method, Antialiasing, Scale and OutputSize. A is an M-by-N or
/// M-by-N-by-C array (any further dimensions are resized page by page);
/// B has A's class: integer results round and saturate, logical results
/// threshold at 0.5.
#[runtime_builtin(
    name = "imresize",
    binding_variant = "default",
    builtin_path = "crate::builtins::image::imresize"
)]
async fn imresize_builtin(
    image: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let rest: Vec<Value> = rest.iter().cloned().collect();
    let mut target_arg = None;
    let mut method = Method::Bicubic;
    let mut antialias = None;
    let mut index = 0;
    if let Some(first) = rest.first() {
        if value_to_string(first).is_none() {
            target_arg = Some(target(first)?);
            index = 1;
        }
    }
    if let Some(text) = rest.get(index).and_then(value_to_string) {
        if let Some(parsed) = Method::parse(&text) {
            method = parsed;
            index += 1;
        }
    }
    use runmat_builtins::ResizeOption;
    let tail = &rest[index..];
    let options = ResizeOption::bind(tail.len(), |i| value_to_string(&tail[i])).map_err(invalid)?;
    if options.len() != tail.len() / 2 {
        return Err(invalid("expected a Name-Value argument name"));
    }
    for (option, offset) in options {
        let value = &tail[offset];
        match option {
            ResizeOption::Method => {
                method = value_to_string(value)
                    .as_deref()
                    .and_then(Method::parse)
                    .ok_or_else(|| invalid("Method must be 'nearest', 'bilinear' or 'bicubic'"))?;
            }
            ResizeOption::Antialiasing => {
                antialias = Some(match value {
                    Value::Bool(b) => *b,
                    other => numbers(other)
                        .filter(|v| v.len() == 1)
                        .map(|v| v[0] != 0.0)
                        .ok_or_else(|| invalid("Antialiasing must be a logical scalar"))?,
                });
            }
            ResizeOption::Target => target_arg = Some(target(value)?),
        }
    }
    let target_arg = target_arg.ok_or_else(|| invalid("expected a scale or [numrows numcols]"))?;
    let antialias = antialias.unwrap_or(method != Method::Nearest);

    let class = value_to_string(&call_builtin_async("class", std::slice::from_ref(&image)).await?)
        .unwrap_or_default();
    let data = call_builtin_async("double", &[image]).await?;
    let tensor = match data {
        Value::Tensor(t) => t,
        Value::Num(n) => Tensor::new(vec![n], vec![1, 1]).map_err(|e| invalid(e.to_string()))?,
        _ => return Err(invalid("A must be a numeric or logical image")),
    };
    let shape = tensor.shape().to_vec();
    let h = shape.first().copied().unwrap_or(1);
    let w = shape.get(1).copied().unwrap_or(1);
    let pages: usize = shape.iter().skip(2).product();
    if h == 0 || w == 0 {
        return Err(invalid("A must not be empty"));
    }
    let (output, scale) = match target_arg {
        Target::Scale(s) => (
            [
                (s * h as f64).ceil() as usize,
                (s * w as f64).ceil() as usize,
            ],
            [s, s],
        ),
        Target::Size([rows, cols]) => {
            let (rows, cols) = match (rows, cols) {
                (Some(r), Some(c)) => (r, c),
                (Some(r), None) => (r, (r / h as f64 * w as f64).ceil()),
                (None, Some(c)) => ((c / w as f64 * h as f64).ceil(), c),
                (None, None) => unreachable!("target() rejects two NaN sizes"),
            };
            let output = [rows as usize, cols as usize];
            (output, [rows / h as f64, cols / w as f64])
        }
    };
    let values = tensor
        .as_f64_slice()
        .ok_or_else(|| invalid("A must be real"))?;
    let resized = Resize {
        input: [h, w, pages],
        output,
        scale,
        method,
        antialias,
    }
    .apply(values);
    let mut out_shape = vec![output[0], output[1]];
    out_shape.extend(shape.iter().skip(2));
    let result =
        Value::Tensor(Tensor::new(resized, out_shape).map_err(|e| invalid(e.to_string()))?);
    match class.as_str() {
        "double" => Ok(result),
        "logical" => call_builtin_async("gt", &[result, Value::Num(0.5)]).await,
        _ => call_builtin_async(&class, &[result]).await,
    }
}

#[cfg(test)]
mod tests {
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
            runmat_value::Tensor::new((0..16).map(|v| v as f64 * 16.0).collect(), vec![4, 4])
                .unwrap(),
        );
        let image = block_on(call_builtin_async("uint8", &[ramp])).unwrap();
        for method in ["nearest", "bilinear", "bicubic"] {
            let out = resize(&[image.clone(), Value::Num(2.0), Value::string(method)]);
            let class = block_on(call_builtin_async("class", std::slice::from_ref(&out))).unwrap();
            assert_eq!(super::value_to_string(&class).as_deref(), Some("uint8"));
            assert_eq!(size_of(&out), vec![8, 8]);
        }
        let named = resize(&[
            image.clone(),
            Value::string("Scale"),
            Value::Num(2.0),
            Value::string("Method"),
            Value::string("nearest"),
        ]);
        assert_eq!(size_of(&named), vec![8, 8]);
        let err = block_on(call_builtin_async(
            "imresize",
            &[image, Value::string("bogus"), Value::Num(1.0)],
        ))
        .unwrap_err();
        assert_eq!(err.identifier(), Some("RunMat:imresize:InvalidInput"));
    }
}
