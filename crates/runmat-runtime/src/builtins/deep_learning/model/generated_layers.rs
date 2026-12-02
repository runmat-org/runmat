//! Custom layer classes that a model importer generates: each class is
//! written to `+Namespace/<class>.m` in the current folder and constructed
//! with the layer name, as MATLAB importers do.

use runmat_value::Value;

use crate::{context::RuntimeContext, BuiltinResult};

/// One generated layer class: the layer name, the class name (without the
/// namespace) and the class file source.
pub(in crate::builtins::deep_learning) struct GeneratedLayer {
    pub name: String,
    pub class: String,
    pub source: String,
}

/// Writes every class of `layers` to `+namespace` in the current folder and
/// returns one constructed layer object per entry, in order.
pub(in crate::builtins::deep_learning) async fn write_and_construct(
    runtime: Option<&RuntimeContext>,
    namespace: &str,
    layers: &[GeneratedLayer],
    function: &'static str,
) -> BuiltinResult<Vec<Value>> {
    if layers.is_empty() {
        return Ok(Vec::new());
    }
    let mut folder = std::path::PathBuf::new();
    for part in namespace.split('.') {
        folder.push(format!("+{part}"));
    }
    let write = async {
        let folder = runmat_filesystem::current_dir()?.join(&folder);
        runmat_filesystem::create_dir_all_async(&folder).await?;
        for layer in layers {
            runmat_filesystem::write_async(
                folder.join(format!("{}.m", layer.class)),
                layer.source.as_bytes(),
            )
            .await?;
        }
        Ok::<_, std::io::Error>(())
    };
    match runtime {
        Some(runtime) => runtime.scope(write).await,
        None => write.await,
    }
    .map_err(|source| {
        crate::build_runtime_error(format!(
            "{function}: writing the generated custom layers to +{namespace}: {source}"
        ))
        .with_builtin(function)
        .with_identifier("RunMat:deepLearning:InvalidInput")
        .with_source(source)
        .build()
    })?;
    if let Some(Err(error)) = crate::user_functions::try_refresh_dynamic_functions(
        crate::user_functions::DynamicFunctionRefreshRequest::Default,
    )
    .await
    {
        return Err(error);
    }
    let mut objects = Vec::with_capacity(layers.len());
    for layer in layers {
        let qualified = format!("{namespace}.{}", layer.class);
        let args = [Value::CharArray(runmat_value::CharArray::new_row(
            &layer.name,
        ))];
        let result = match runtime {
            Some(runtime) => {
                crate::call_feval_async_with_outputs_in_context(
                    runtime,
                    Value::string(qualified.clone()),
                    &args,
                    1,
                )
                .await
            }
            None => {
                crate::call_feval_async_with_outputs(Value::string(qualified.clone()), &args, 1)
                    .await
            }
        }
        .map_err(|error| {
            crate::builtins::deep_learning::unsupported_error(
                function,
                format!(
                    "{function}: cannot construct the generated custom layer {qualified}: {}",
                    error.message()
                ),
            )
        })?;
        objects.push(match result.value() {
            Value::OutputList(values) if values.len() == 1 => values[0].clone(),
            other => other.clone(),
        });
    }
    Ok(objects)
}
