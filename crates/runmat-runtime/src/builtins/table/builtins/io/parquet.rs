//! Write a typed table through the same captured file owner as other table writers.
use super::*;
use crate::context::RuntimeContext;

#[cfg(not(target_arch = "wasm32"))]
mod controls;
#[cfg(not(target_arch = "wasm32"))]
mod encoding;

const NAME: &str = "parquetwrite";

fn invalid(message: impl AsRef<str>) -> crate::RuntimeError {
    crate::build_runtime_error(format!("{NAME}: {}", message.as_ref()))
        .with_builtin(NAME)
        .with_identifier("RunMat:parquetwrite:InvalidArgument")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

#[runtime_builtin(
    name = "parquetwrite",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn parquetwrite_builtin(
    runtime: Option<RuntimeContext>,
    filename: Value,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    if crate::output_count::current_output_count_in(runtime.as_ref()).is_some_and(|n| n != 0) {
        return Err(invalid("parquetwrite does not return an output"));
    }
    let Some(value) = args.first() else {
        return Err(invalid("a table or timetable is required"));
    };
    let Value::Object(table) = value else {
        return Err(invalid("expected a table or timetable"));
    };
    if !is_tabular_class(table) {
        return Err(invalid("expected a table or timetable"));
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = filename;
        Err(invalid(
            "Parquet encoding is available in native host runtimes",
        ))
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        use crate::builtins::io::tabular::table_write::{self, WriterIdentity};
        use runmat_builtins::PARQUETWRITE_IO_ERROR;

        let runtime = runtime.as_ref();
        let work =
            super::super::constructors::allocation::UnboundedTabularWork::admit(runtime, NAME)?;
        let path = resolve_path(&filename).map_err(|err| invalid(err.message()))?;
        if path.as_os_str().is_empty() {
            return Err(invalid("filename must be nonempty scalar text"));
        }
        // Remote locations (s3://, gs://, wasbs://, hdfs://, runmat-server://)
        // route through the filesystem layer; other URLs (http) are read-only.
        if scalar_text(&filename, "filename")?.contains("://")
            && !runmat_filesystem::remote_location::is_remote_location(&path)
        {
            return Err(invalid(
                "writing to this URL is not supported; write to a file or a remote storage location",
            ));
        }
        if selected_row_names(table, &[])?.is_some() {
            return Err(invalid(
                "Parquet table row-name encoding is not available yet",
            ));
        }
        let writer = WriterIdentity {
            name: NAME,
            io_error: &PARQUETWRITE_IO_ERROR,
        };
        let owner = match runtime {
            Some(runtime) => {
                runtime
                    .scope(async { table_write::capture(writer, Some(&path)) })
                    .await?
            }
            None => table_write::capture(writer, Some(&path))?,
        };
        let selected = table_write::resolve(writer, owner, path)?;
        let original_names = table_variable_names_from_object(table)?;
        let rows = table_height(table)?;
        let axis = parquet_write_axis(table, rows).map_err(|cause| invalid(cause.message()))?;
        let options =
            controls::Options::parse(args.view().range(1..)?, original_names.clone(), rows)?;
        let values =
            table_variables_ref(table)?.ok_or_else(|| invalid("missing variable storage"))?;
        work.check()?;
        let data = encoding::encode(rows, &original_names, values, options, axis)?;
        work.check()?;
        let publication = table_write::publish(runtime, writer, &selected, &data);
        match runtime {
            Some(runtime) => runtime.scope(publication).await?,
            None => publication.await?,
        }
        Ok(Value::output_list(Vec::new()))
    }
}
