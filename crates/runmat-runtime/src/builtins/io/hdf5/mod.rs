//! MATLAB-compatible HDF5 structured file I/O builtins and native backend.

use std::path::{Path, PathBuf};

#[cfg(not(target_arch = "wasm32"))]
use runmat_builtins::HDF5_ERROR_PROVIDER as ERR_PROVIDER;
#[cfg(target_arch = "wasm32")]
use runmat_builtins::HDF5_ERROR_WASM as ERR_WASM;
use runmat_builtins::{
    BuiltinDescriptor, BuiltinErrorDescriptor, H5CREATE_DESCRIPTOR, H5DISP_CAPTURE_EXTENSION,
    H5DISP_DESCRIPTOR, H5INFO_DESCRIPTOR, H5READ_DESCRIPTOR, H5WRITEATT_DESCRIPTOR,
    H5WRITE_DESCRIPTOR, HDF5INFO_DESCRIPTOR, HDF5READ_DESCRIPTOR, HDF5WRITE_DESCRIPTOR,
    HDF5_ERROR_ARGUMENT as ERR_ARGUMENT, HDF5_ERROR_IO as ERR_IO,
    HDF5_ERROR_UNSUPPORTED as ERR_UNSUPPORTED,
};
use runmat_filesystem::NativePathIntent;
use runmat_macros::runtime_builtin;
#[cfg(not(target_arch = "wasm32"))]
use runmat_value::NumericStorage;
use runmat_value::{
    IntValue, IntegerStorage, LogicalArray, NumericScalar, StringArray, Tensor, Value,
};

use crate::builtins::common::fs::expand_user_path;
use crate::builtins::common::validation::value_text_scalar_string;
use crate::console::{record_console_line, ConsoleStream};
use crate::{build_runtime_error, gather_if_needed_async, BuiltinResult, RuntimeError};

mod path;
use path::Hdf5PathLease;
mod h5disp_controls;
use h5disp_controls::H5DispControls;

const H5READ_NAME: &str = "h5read";
const H5WRITE_NAME: &str = "h5write";
const H5WRITEATT_NAME: &str = "h5writeatt";
const H5INFO_NAME: &str = "h5info";
const H5DISP_NAME: &str = "h5disp";
const HDF5READ_NAME: &str = "hdf5read";
const HDF5WRITE_NAME: &str = "hdf5write";
const HDF5INFO_NAME: &str = "hdf5info";

fn hdf5_error(
    builtin: &'static str,
    error: &'static BuiltinErrorDescriptor,
    message: impl Into<String>,
) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(builtin);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn admit_output_count(
    builtin: &'static str,
    descriptor: &'static BuiltinDescriptor,
) -> BuiltinResult<()> {
    crate::output_count::validate_fixed_outputs(descriptor, &ERR_ARGUMENT, builtin).map_err(
        |source| {
            build_runtime_error(format!("{builtin}: too many output arguments"))
                .with_builtin(builtin)
                .with_identifier(
                    ERR_ARGUMENT
                        .identifier
                        .expect("declared HDF5 argument identifier"),
                )
                .with_source(source)
                .build()
        },
    )
}

fn map_control_flow(builtin: &'static str, err: RuntimeError) -> RuntimeError {
    let identifier = err.identifier().map(|value| value.to_string());
    let message = err.message().to_string();
    let mut builder = build_runtime_error(message)
        .with_builtin(builtin)
        .with_source(err);
    if let Some(identifier) = identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn string_scalar(value: &Value, builtin: &'static str, label: &str) -> BuiltinResult<String> {
    value_text_scalar_string(value).ok_or_else(|| {
        hdf5_error(
            builtin,
            &ERR_ARGUMENT,
            format!("{builtin}: expected {label} as a string scalar or character vector"),
        )
    })
}

fn resolve_path(value: &Value, builtin: &'static str) -> BuiltinResult<PathBuf> {
    let raw = string_scalar(value, builtin, "filename")?;
    if raw.trim().is_empty() {
        return Err(hdf5_error(
            builtin,
            &ERR_ARGUMENT,
            format!("{builtin}: filename must not be empty"),
        ));
    }
    let expanded = expand_user_path(raw.trim(), builtin)
        .map_err(|msg| hdf5_error(builtin, &ERR_ARGUMENT, msg))?;
    Ok(Path::new(&expanded).to_path_buf())
}

fn hdf5_path(value: &Value, builtin: &'static str, label: &str) -> BuiltinResult<String> {
    let raw = string_scalar(value, builtin, label)?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(hdf5_error(
            builtin,
            &ERR_ARGUMENT,
            format!("{builtin}: {label} must not be empty"),
        ));
    }
    Ok(if trimmed.starts_with('/') {
        trimmed.to_string()
    } else {
        format!("/{trimmed}")
    })
}

async fn finish_selection_args(
    builtin: &'static str,
    runtime: Option<&crate::context::RuntimeContext>,
    rest: &crate::call::BuiltinArguments,
    host_controls: Option<SelectionControls>,
) -> BuiltinResult<SelectionControls> {
    if let Some(controls) = host_controls {
        return Ok(controls);
    }
    let gather = rest.try_map_preserving_roots_async(rest.len(), runtime, async |index| {
        gather_if_needed_async(&rest[index])
            .await
            .map_err(|err| map_control_flow(builtin, err))
    });
    let gathered = match runtime {
        Some(runtime) => runtime.scope(gather).await?,
        None => gather.await?,
    };
    parse_selection_controls(gathered.view(), builtin)
}

fn preflight_writable_data(value: &Value, builtin: &'static str) -> BuiltinResult<()> {
    if matches!(
        value,
        Value::Num(_)
            | Value::Int(_)
            | Value::Tensor(_)
            | Value::Bool(_)
            | Value::LogicalArray(_)
            | Value::String(_)
            | Value::StringArray(_)
            | Value::CharArray(_)
            | Value::GpuTensor(_)
    ) {
        Ok(())
    } else {
        Err(hdf5_error(
            builtin,
            &ERR_UNSUPPORTED,
            format!("{builtin}: only dense numeric, logical, string, and char data can be written to HDF5"),
        ))
    }
}

#[runtime_builtin(
    name = "h5read",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::io::hdf5"
)]
async fn h5read_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    filename: Value,
    dataset: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    admit_output_count(H5READ_NAME, &H5READ_DESCRIPTOR)?;
    let path = resolve_path(&filename, H5READ_NAME)?;
    let dataset_path = hdf5_path(&dataset, H5READ_NAME, "dataset")?;
    let host_controls = prepare_host_selection_controls(rest.view(), H5READ_NAME)?;
    let path = path::capture(path, NativePathIntent::Read, H5READ_NAME)?;
    let selection =
        finish_selection_args(H5READ_NAME, runtime.as_ref(), &rest, host_controls).await?;
    path::check(&path, H5READ_NAME)?;
    let result = imp::read_dataset(H5READ_NAME, &path, dataset_path, selection)?;
    path::check(&path, H5READ_NAME)?;
    Ok(result)
}

#[runtime_builtin(
    name = "hdf5read",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::io::hdf5"
)]
async fn hdf5read_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    filename: Value,
    dataset: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    admit_output_count(HDF5READ_NAME, &HDF5READ_DESCRIPTOR)?;
    let path = resolve_path(&filename, HDF5READ_NAME)?;
    let dataset_path = hdf5_path(&dataset, HDF5READ_NAME, "dataset")?;
    let host_controls = prepare_host_selection_controls(rest.view(), HDF5READ_NAME)?;
    let path = path::capture(path, NativePathIntent::Read, HDF5READ_NAME)?;
    let selection =
        finish_selection_args(HDF5READ_NAME, runtime.as_ref(), &rest, host_controls).await?;
    path::check(&path, HDF5READ_NAME)?;
    let result = imp::read_dataset(HDF5READ_NAME, &path, dataset_path, selection)?;
    path::check(&path, HDF5READ_NAME)?;
    Ok(result)
}

#[runtime_builtin(
    name = "h5write",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::io::hdf5"
)]
async fn h5write_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    filename: Value,
    dataset: Value,
    data: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    admit_output_count(H5WRITE_NAME, &H5WRITE_DESCRIPTOR)?;
    let path = resolve_path(&filename, H5WRITE_NAME)?;
    let dataset_path = hdf5_path(&dataset, H5WRITE_NAME, "dataset")?;
    preflight_writable_data(&data, H5WRITE_NAME)?;
    let host_controls = prepare_host_selection_controls(rest.view(), H5WRITE_NAME)?;
    let path = path::capture(path, NativePathIntent::ReadWriteCreate, H5WRITE_NAME)?;
    let selection =
        finish_selection_args(H5WRITE_NAME, runtime.as_ref(), &rest, host_controls).await?;
    let gather = gather_if_needed_async(&data);
    let data = match runtime.as_ref() {
        Some(runtime) => runtime.scope(gather).await,
        None => gather.await,
    }
    .map_err(|err| map_control_flow(H5WRITE_NAME, err))?;
    path::check(&path, H5WRITE_NAME)?;
    imp::write_dataset(H5WRITE_NAME, &path, dataset_path, data, selection)?;
    path::finish(path, H5WRITE_NAME)?;
    Ok(Value::output_list(Vec::new()))
}

#[runtime_builtin(
    name = "hdf5write",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::io::hdf5"
)]
async fn hdf5write_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    filename: Value,
    dataset: Value,
    data: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    admit_output_count(HDF5WRITE_NAME, &HDF5WRITE_DESCRIPTOR)?;
    let path = resolve_path(&filename, HDF5WRITE_NAME)?;
    let dataset_path = hdf5_path(&dataset, HDF5WRITE_NAME, "dataset")?;
    preflight_writable_data(&data, HDF5WRITE_NAME)?;
    let host_controls = prepare_host_selection_controls(rest.view(), HDF5WRITE_NAME)?;
    let path = path::capture(path, NativePathIntent::ReadWriteCreate, HDF5WRITE_NAME)?;
    let selection =
        finish_selection_args(HDF5WRITE_NAME, runtime.as_ref(), &rest, host_controls).await?;
    let gather = gather_if_needed_async(&data);
    let data = match runtime.as_ref() {
        Some(runtime) => runtime.scope(gather).await,
        None => gather.await,
    }
    .map_err(|err| map_control_flow(HDF5WRITE_NAME, err))?;
    path::check(&path, HDF5WRITE_NAME)?;
    imp::write_dataset(HDF5WRITE_NAME, &path, dataset_path, data, selection)?;
    path::finish(path, HDF5WRITE_NAME)?;
    Ok(Value::output_list(Vec::new()))
}

#[runtime_builtin(
    name = "h5writeatt",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::io::hdf5"
)]
async fn h5writeatt_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    filename: Value,
    location: Value,
    attribute: Value,
    data: Value,
) -> BuiltinResult<Value> {
    admit_output_count(H5WRITEATT_NAME, &H5WRITEATT_DESCRIPTOR)?;
    let path = resolve_path(&filename, H5WRITEATT_NAME)?;
    let location_path = hdf5_path(&location, H5WRITEATT_NAME, "location")?;
    let attr_name = string_scalar(&attribute, H5WRITEATT_NAME, "attribute")?;
    if attr_name.trim().is_empty() {
        return Err(hdf5_error(
            H5WRITEATT_NAME,
            &ERR_ARGUMENT,
            "h5writeatt: attribute must not be empty",
        ));
    }
    preflight_writable_data(&data, H5WRITEATT_NAME)?;
    let path = path::capture(path, NativePathIntent::ReadWriteCreate, H5WRITEATT_NAME)?;
    let gather = gather_if_needed_async(&data);
    let data = match runtime.as_ref() {
        Some(runtime) => runtime.scope(gather).await,
        None => gather.await,
    }
    .map_err(|err| map_control_flow(H5WRITEATT_NAME, err))?;
    path::check(&path, H5WRITEATT_NAME)?;
    imp::write_attribute(H5WRITEATT_NAME, &path, location_path, attr_name, data)?;
    path::finish(path, H5WRITEATT_NAME)?;
    Ok(Value::output_list(Vec::new()))
}

#[runtime_builtin(
    name = "h5info",
    binding_variant = "default",
    builtin_path = "crate::builtins::io::hdf5"
)]
async fn h5info_builtin(
    filename: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    admit_output_count(H5INFO_NAME, &H5INFO_DESCRIPTOR)?;
    let path = resolve_path(&filename, H5INFO_NAME)?;
    let location = optional_location(rest.view(), H5INFO_NAME)?;
    let path = path::capture(path, NativePathIntent::Read, H5INFO_NAME)?;
    path::check(&path, H5INFO_NAME)?;
    let result = imp::info(H5INFO_NAME, &path, location)?;
    path::check(&path, H5INFO_NAME)?;
    Ok(result)
}

#[runtime_builtin(
    name = "hdf5info",
    binding_variant = "default",
    builtin_path = "crate::builtins::io::hdf5"
)]
async fn hdf5info_builtin(
    filename: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    admit_output_count(HDF5INFO_NAME, &HDF5INFO_DESCRIPTOR)?;
    let path = resolve_path(&filename, HDF5INFO_NAME)?;
    let location = optional_location(rest.view(), HDF5INFO_NAME)?;
    let path = path::capture(path, NativePathIntent::Read, HDF5INFO_NAME)?;
    path::check(&path, HDF5INFO_NAME)?;
    let result = imp::info(HDF5INFO_NAME, &path, location)?;
    path::check(&path, HDF5INFO_NAME)?;
    Ok(result)
}

#[runtime_builtin(
    name = "h5disp",
    binding_variant = "default",
    builtin_path = "crate::builtins::io::hdf5"
)]
async fn h5disp_builtin(
    filename: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    admit_output_count(H5DISP_NAME, &H5DISP_DESCRIPTOR)?;
    if crate::output_count::current_output_count().is_some_and(|requested| requested > 0) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &H5DISP_CAPTURE_EXTENSION,
            H5DISP_NAME,
        )?;
    }
    let path = resolve_path(&filename, H5DISP_NAME)?;
    let controls = h5disp_controls::parse(rest.view())?;
    let path = path::capture(path, NativePathIntent::Read, H5DISP_NAME)?;
    path::check(&path, H5DISP_NAME)?;
    let result = imp::disp(H5DISP_NAME, &path, controls)?;
    path::check(&path, H5DISP_NAME)?;
    if crate::output_count::current_output_count() == Some(0) {
        record_console_line(ConsoleStream::Stdout, result)?;
        Ok(Value::output_list(Vec::new()))
    } else {
        Ok(Value::string(result))
    }
}

fn optional_location(
    rest: crate::call::FunctionArgumentView<'_>,
    builtin: &'static str,
) -> BuiltinResult<String> {
    match rest.len() {
        0 => Ok("/".to_string()),
        1 => hdf5_path(&rest[0], builtin, "location"),
        _ => Err(hdf5_error(
            builtin,
            &ERR_ARGUMENT,
            format!("{builtin}: expected at most one location argument"),
        )),
    }
}

const CREATE: &str = "h5create";
#[runtime_builtin(
    name = "h5create",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::io::hdf5"
)]
async fn h5create_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    filename: Value,
    dataset: Value,
    sz: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    admit_output_count(CREATE, &H5CREATE_DESCRIPTOR)?;
    let filename = resolve_path(&filename, CREATE)?;
    let dataset = hdf5_path(&dataset, CREATE, "dataset")?;
    if dataset[1..]
        .split('/')
        .any(|s| s.is_empty() || s == "." || s.contains(char::from(0)))
    {
        return Err(hdf5_error(
            CREATE,
            &ERR_ARGUMENT,
            "h5create: invalid dataset path",
        ));
    }
    let path = path::capture(filename, NativePathIntent::ReadWriteCreate, CREATE)?;
    let gather = async {
        let size = gather_if_needed_async(&sz)
            .await
            .map_err(|e| map_control_flow(CREATE, e))?;
        let options = rest
            .try_map_preserving_roots_async(rest.len(), runtime.as_ref(), async |i| {
                gather_if_needed_async(&rest[i])
                    .await
                    .map_err(|e| map_control_flow(CREATE, e))
            })
            .await?;
        Ok::<_, RuntimeError>((size, options))
    };
    let (size, options) = match runtime.as_ref() {
        Some(rt) => rt.scope(gather).await?,
        None => gather.await?,
    };
    path::check(&path, CREATE)?;
    imp::create_dataset(&path, &dataset, &size, options.view())?;
    path::finish(path, CREATE)?;
    Ok(Value::output_list(Vec::new()))
}

mod geometry;
use geometry::*;

#[cfg(target_arch = "wasm32")]
mod imp {
    use super::*;

    pub fn create_dataset(
        _: &Hdf5PathLease,
        _: &str,
        _: &Value,
        _: crate::call::FunctionArgumentView<'_>,
    ) -> BuiltinResult<()> {
        Err(hdf5_error(CREATE, &ERR_WASM, ERR_WASM.message))
    }
    pub fn read_dataset(
        builtin: &'static str,
        _path: &Hdf5PathLease,
        _dataset_path: String,
        _controls: SelectionControls,
    ) -> BuiltinResult<Value> {
        Err(hdf5_error(builtin, &ERR_WASM, ERR_WASM.message))
    }

    pub fn write_dataset(
        builtin: &'static str,
        _path: &Hdf5PathLease,
        _dataset_path: String,
        _data: Value,
        _controls: SelectionControls,
    ) -> BuiltinResult<()> {
        Err(hdf5_error(builtin, &ERR_WASM, ERR_WASM.message))
    }

    pub fn write_attribute(
        builtin: &'static str,
        _path: &Hdf5PathLease,
        _location: String,
        _attribute: String,
        _data: Value,
    ) -> BuiltinResult<()> {
        Err(hdf5_error(builtin, &ERR_WASM, ERR_WASM.message))
    }

    pub fn info(
        builtin: &'static str,
        _path: &Hdf5PathLease,
        _location: String,
    ) -> BuiltinResult<Value> {
        Err(hdf5_error(builtin, &ERR_WASM, ERR_WASM.message))
    }

    pub fn disp(
        builtin: &'static str,
        _path: &Hdf5PathLease,
        _controls: H5DispControls,
    ) -> BuiltinResult<String> {
        Err(hdf5_error(builtin, &ERR_WASM, ERR_WASM.message))
    }
}

/// MAT-file version 7.3 through this HDF5 owner. `save -v7.3` and `load`
/// call these with the MAT path they selected; the HDF5 library needs a
/// native file, so a virtual filesystem or the browser build refuses.
pub(in crate::builtins) mod mat_v73 {
    use crate::builtins::io::mat::format::MatArray;
    use crate::BuiltinResult;
    use std::path::PathBuf;

    /// Message for hosts without the HDF5 library (the browser build).
    #[cfg(target_arch = "wasm32")]
    const UNAVAILABLE: &str =
        "MAT-file version 7.3 is stored in HDF5, and this build has no HDF5 library; use -v7 or -v6";

    pub(in crate::builtins) fn is_header(bytes: &[u8]) -> bool {
        // Some writers retain the Level-5 description in the HDF5 user
        // block. The binary MAT version is 0x0200 in the declared endian.
        bytes.starts_with(b"MATLAB 7.3 MAT-file")
            || (bytes.starts_with(b"MATLAB ")
                && matches!(bytes.get(124..128), Some(b"\x00\x02IM" | b"\x02\x00MI")))
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn failed(builtin: &'static str, detail: String) -> crate::RuntimeError {
        super::hdf5_error(
            builtin,
            &super::ERR_IO,
            format!("{builtin}: MAT-file version 7.3: {detail}"),
        )
    }

    pub(in crate::builtins) fn write(
        builtin: &'static str,
        path: PathBuf,
        vars: &[(&str, &MatArray)],
    ) -> BuiltinResult<()> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let lease = super::path::capture(
                path,
                runmat_filesystem::NativePathIntent::ReadWriteCreate,
                builtin,
            )?;
            let platform = match (std::env::consts::OS, std::env::consts::ARCH) {
                ("windows", _) => "PCWIN64",
                ("macos", "aarch64") => "MACA64",
                ("macos", _) => "MACI64",
                _ => "GLNXA64",
            };
            let created = chrono::Local::now()
                .format("%a %b %e %H:%M:%S %Y")
                .to_string();
            let header = super::native::mat73::header(platform, &created);
            // HDF5 truncates on create. Publish only after every dataset and
            // the MATLAB user block have been flushed on the same filesystem.
            let destination = lease.path();
            let parent = destination
                .parent()
                .ok_or_else(|| failed(builtin, "invalid destination".into()))?;
            let io_error = |error: std::io::Error| failed(builtin, error.to_string());
            let permissions = match std::fs::symlink_metadata(destination) {
                Ok(metadata) if metadata.is_file() && !metadata.permissions().readonly() => {
                    Some(metadata.permissions())
                }
                Ok(_) => return Err(failed(builtin, "expected a writable regular file".into())),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
                Err(error) => return Err(io_error(error)),
            };
            let staged = tempfile::NamedTempFile::new_in(parent)
                .map_err(io_error)?
                .into_temp_path();
            super::native::mat73::write(&staged, vars, &header)
                .map_err(|detail| failed(builtin, detail))?;
            if let Some(permissions) = permissions {
                std::fs::set_permissions(&staged, permissions).map_err(io_error)?;
            }
            super::path::check(&lease, builtin)?;
            staged
                .persist(destination)
                .map_err(|error| io_error(error.error))?;
            super::path::finish(lease, builtin)
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = (path, vars);
            Err(super::hdf5_error(
                builtin,
                &super::ERR_WASM,
                format!("{builtin}: {UNAVAILABLE}"),
            ))
        }
    }

    pub(in crate::builtins) fn read(
        builtin: &'static str,
        path: PathBuf,
        include: impl Fn(&str) -> bool,
    ) -> BuiltinResult<Vec<(String, MatArray)>> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let lease =
                super::path::capture(path, runmat_filesystem::NativePathIntent::Read, builtin)?;
            let variables = super::native::mat73::read(lease.path(), include)
                .map_err(|detail| failed(builtin, detail))?;
            super::path::check(&lease, builtin)?;
            Ok(variables)
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = (path, include);
            Err(super::hdf5_error(
                builtin,
                &super::ERR_WASM,
                format!("{builtin}: {UNAVAILABLE}"),
            ))
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod native;
#[cfg(not(target_arch = "wasm32"))]
use native as imp;
#[cfg(all(test, not(target_arch = "wasm32")))]
pub(in crate::builtins) use native::descriptors as hdf5_descriptors;
/// Bounded pure-Rust archive reader shared by model importers on every target.
pub(in crate::builtins) mod bounded;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod h5disp_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod path_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod alias_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod failure_tests;
#[cfg(test)]
mod admission_tests;
#[cfg(test)]
mod test_arguments;
