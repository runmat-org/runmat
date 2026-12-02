//! `squeezenet`: the pretrained SqueezeNet v1.1 ImageNet classifier, read
//! from the authors' Caffe files that `runmat models install squeezenet`
//! placed in the model folder. The network is the ordinary
//! `importCaffeNetwork` import of those files with the training mean as
//! AverageImage and the ImageNet class names as Classes.
use runmat_value::{StringArray, Tensor, Value};

use crate::builtins::strings::text_analytics::bert::pretrained::{model_root, squeezenet};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

const NAME: &str = "squeezenet";

fn error(kind: &str, message: String) -> RuntimeError {
    build_runtime_error(format!("{NAME}: {message}"))
        .with_builtin(NAME)
        .with_identifier(format!("RunMat:{NAME}:{kind}"))
        .build()
}

/// `squeezenet` and `squeezenet('Weights','imagenet')`.
pub(in crate::builtins::deep_learning::model) async fn pretrained(
    args: &[Value],
) -> BuiltinResult<Value> {
    match args {
        [] => {}
        [key, value]
            if String::try_from(key).is_ok_and(|key| key.eq_ignore_ascii_case("Weights")) =>
        {
            match String::try_from(value) {
                Ok(weights) if weights.eq_ignore_ascii_case("imagenet") => {}
                Ok(weights) if weights.eq_ignore_ascii_case("none") => {
                    return Err(error(
                        "Unsupported",
                        "Weights 'none' (an untrained layer graph) is not supported yet".into(),
                    ))
                }
                _ => {
                    return Err(error(
                        "InvalidInput",
                        "Weights must be 'imagenet' or 'none'".into(),
                    ))
                }
            }
        }
        _ => return Err(error("InvalidInput", "the only option is 'Weights'".into())),
    }
    let dir = squeezenet::model_dir(&model_root());
    let not_installed = || {
        error(
            "ModelNotInstalled",
            format!(
                "squeezenet is not installed in {}. Install it with `runmat models install squeezenet`.",
                dir.display()
            ),
        )
    };
    for file in &squeezenet::FILES {
        let length = runmat_filesystem::metadata_async(dir.join(file.name))
            .await
            .map_err(|_| not_installed())?
            .len();
        if length != file.bytes {
            return Err(error(
                "InvalidModel",
                format!(
                    "{} has {length} bytes; the published file has {}. Reinstall with `runmat models install squeezenet --force`.",
                    file.name, file.bytes
                ),
            ));
        }
    }
    let classes = runmat_filesystem::read_async(dir.join(squeezenet::CLASSES_FILE))
        .await
        .map_err(|_| not_installed())?;
    let names = squeezenet::class_names(&String::from_utf8_lossy(&classes))
        .map_err(|detail| error("InvalidModel", detail))?;
    let count = names.len();
    let classes = StringArray::new(names, vec![count, 1])
        .map_err(|detail| error("InvalidModel", detail.to_string()))?;
    let [height, width, channels] = squeezenet::INPUT_SIZE;
    let plane = height * width;
    let mean = (0..plane * channels)
        .map(|index| squeezenet::MEAN_RGB[index / plane])
        .collect::<Vec<_>>();
    let mean = Tensor::new(mean, vec![height, width, channels])
        .map_err(|detail| error("InvalidModel", detail.to_string()))?;
    let path = |name: &str| Value::string(dir.join(name).to_string_lossy().into_owned());
    let args = [
        path(squeezenet::DEPLOYMENT_FILE),
        path(squeezenet::WEIGHTS_FILE),
        Value::string("AverageImage"),
        Value::Tensor(mean),
        Value::string("Classes"),
        Value::StringArray(classes),
    ];
    Ok(
        crate::dispatcher::call_builtin_async("importCaffeNetwork", &args)
            .await?
            .value()
            .clone(),
    )
}
