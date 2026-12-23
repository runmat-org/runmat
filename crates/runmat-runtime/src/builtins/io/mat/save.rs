//! MATLAB-compatible `save` builtin for RunMat.

use std::collections::HashSet;
use std::path::PathBuf;

use regex::Regex;
use runmat_builtins::BuiltinErrorDescriptor;
use runmat_macros::runtime_builtin;
use runmat_value::{CharArray, StructValue, Value};

use super::authority::MatFsPath;
use super::cooperation::MatCodecCooperation;
use super::load::read_mat_file_on_with_resource_liveness;
use crate::builtins::introspection::object_serialization::MatDeferredPreflight;
use crate::context::host_effect::{
    HostEffectWorkload, MatEncodeMode, MatEncodeOutput, MatStructSelection,
};

use crate::{build_runtime_error, gather_if_needed_async, BuiltinResult, RuntimeError};
use workspace_io::WorkspaceReadSet;

use runmat_builtins::{
    SAVE_ERROR_FILENAME, SAVE_ERROR_INVALID_ARGUMENT, SAVE_ERROR_INVALID_OPTION, SAVE_ERROR_IO,
    SAVE_ERROR_SELECTION, SAVE_ERROR_WORKSPACE,
};

#[runtime_builtin(
    name = "save",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::io::mat::save"
)]
async fn save_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    let output_scope = crate::output_count::current_output_scope();
    let requested_outputs = match output_scope {
        crate::output_count::InvocationOutputScope::Requested(count) => Some(count),
        crate::output_count::InvocationOutputScope::Implicit
        | crate::output_count::InvocationOutputScope::Unscoped => None,
    };
    if requested_outputs.is_some_and(|count| count > 0) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &runmat_builtins::SAVE_STATUS_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    preflight_known_options(args.view())?;
    // Public arguments are filename, option, and workspace-selector text;
    // saved payloads come from the workspace only after these controls pass.
    if args.iter().any(crate::dispatcher::value_contains_gpu) {
        return Err(save_error_with(
            &SAVE_ERROR_INVALID_ARGUMENT,
            "save: filename, options, and variable selectors must be host text values",
        ));
    }
    let deferred_preflight = MatDeferredPreflight::capture(runtime.as_ref())?;
    let default_path = Value::from("matlab.mat");
    let (mut path_value, option_start, used_default) = match args.first() {
        Some(first) if option_token(first)?.is_some() => (default_path, 0usize, true),
        Some(first) => (first.clone(), 1usize, false),
        None => (default_path, 0usize, true),
    };

    if used_default {
        if let Some(override_path) =
            crate::builtins::common::env::optional_var("RUNMAT_SAVE_DEFAULT_PATH")?
        {
            path_value = Value::from(override_path);
        }
    }

    let request = parse_arguments(args.view().range(option_start..)?).await?;
    let format = selected_format(runtime.as_ref(), &request).await?;
    let regex_patterns: Vec<Regex> = request
        .regex_patterns
        .iter()
        .map(|pattern| {
            Regex::new(pattern).map_err(|error| {
                save_error_with_source(
                    &SAVE_ERROR_INVALID_OPTION,
                    format!("save: invalid regular expression '{pattern}': {error}"),
                    error,
                )
            })
        })
        .collect::<BuiltinResult<_>>()?;
    let path = normalise_path(&path_value, !request.ascii && !request.explicit_mat)?;
    let destination = MatFsPath::capture(path).map_err(|err| {
        save_error_with_source(
            &SAVE_ERROR_IO,
            format!("save: failed to resolve MAT path: {err}"),
            err,
        )
    })?;
    let struct_selections: Vec<_> = request
        .structs
        .iter()
        .map(|selection| MatStructSelection {
            source: &selection.source,
            fields: selection.fields.as_deref(),
        })
        .collect();
    let workload = HostEffectWorkload::MatEncode {
        destination: destination.path(),
        mode: MatEncodeMode::Save {
            append: request.append,
            names: &request.variables,
            structs: &struct_selections,
            patterns: &request.regex_patterns,
        },
        output: if requested_outputs == Some(0) {
            MatEncodeOutput::EffectOnly
        } else {
            MatEncodeOutput::Status
        },
    };
    let mut workspace_read = WorkspaceReadSet::capture(runtime.as_ref(), &deferred_preflight)?;
    let receipt = super::admission::select(runtime.as_ref(), &destination, BUILTIN_NAME, workload)?;
    let result = async {
        let mut cooperation = MatCodecCooperation::new(
            runtime.as_ref(),
            Some(&destination),
            BUILTIN_NAME,
            &SAVE_ERROR_IO,
        )
        .with_resource_liveness(
            receipt
                .as_ref()
                .map(|selected| selected.resource_liveness_lease()),
        )
        .with_allocation_liveness(&deferred_preflight)
        .with_workspace_liveness(workspace_read.liveness_service());
        cooperation.completed(0).await?;

        let entries = collect_selected_entries(
            &request,
            &regex_patterns,
            &mut workspace_read,
            &mut cooperation,
        )
        .await?;
        let mut unique_entries = deduplicate_entries(entries);
        if request.append && !request.ascii {
            inspect_deferred_values(&unique_entries, &mut cooperation, &deferred_preflight).await?;
            unique_entries = append_existing_entries(
                &destination,
                unique_entries,
                runtime.as_ref(),
                &mut cooperation,
                &mut workspace_read,
            )
            .await?;
        }

        // `-append` without a version option keeps an existing file's version.
        let format = if !request.ascii
            && request.append
            && request.version.is_none()
            && existing_is_v73(&destination, &mut cooperation).await?
        {
            SaveFormat::V73
        } else {
            format
        };
        encode_selected_entries(
            unique_entries,
            &destination,
            &mut cooperation,
            &deferred_preflight,
            format,
        )
        .await?;
        Ok(Value::Num(0.0))
    }
    .await;
    super::admission::finish(receipt, &result);
    result
}

// Keep selection and encoding in separate poll frames. Both phases borrow the
// same rooted workspace and cooperation owner; no extra value snapshot is
// introduced by either phase.
async fn collect_selected_entries(
    request: &controls::SaveRequest,
    regex_patterns: &[Regex],
    workspace_read: &mut WorkspaceReadSet<'_>,
    cooperation: &mut MatCodecCooperation<'_>,
) -> BuiltinResult<Vec<(String, Value)>> {
    let mut workspace_entries: Option<Vec<(String, Value)>> = None;
    let mut entries: Vec<(String, Value)> = Vec::new();

    if request.variables.is_empty()
        && request.structs.is_empty()
        && request.regex_patterns.is_empty()
    {
        let snapshot =
            ensure_workspace_entries(&mut workspace_entries, workspace_read, cooperation).await?;
        entries.extend(snapshot.iter().cloned());
    } else {
        for name in &request.variables {
            if let Some(snapshot) = workspace_entries.as_ref() {
                if let Some(value) = find_in_entries(snapshot, name) {
                    entries.push((name.clone(), value));
                    continue;
                }
            }
            let value = cooperation
                .await_io(lookup_workspace(workspace_read, name))
                .await??;
            entries.push((name.clone(), value));
        }

        for struct_req in &request.structs {
            let value = if let Some(snapshot) = workspace_entries.as_ref() {
                find_in_entries(snapshot, &struct_req.source)
            } else {
                None
            };
            let value = match value {
                Some(val) => val,
                None => {
                    cooperation
                        .await_io(lookup_workspace(workspace_read, &struct_req.source))
                        .await??
                }
            };

            let struct_value = match value {
                Value::Struct(s) => s,
                _ => {
                    return Err(save_error_with(
                        &SAVE_ERROR_SELECTION,
                        format!("save: variable '{}' is not a struct", struct_req.source),
                    ));
                }
            };
            append_struct_fields(
                &struct_req.source,
                &struct_value,
                &struct_req.fields,
                &mut entries,
                cooperation,
                workspace_read,
            )
            .await?;
        }

        if !request.regex_patterns.is_empty() {
            let snapshot =
                ensure_workspace_entries(&mut workspace_entries, workspace_read, cooperation)
                    .await?;
            let mut matched = 0usize;
            for (name, value) in snapshot.iter() {
                if regex_patterns.iter().any(|regex| regex.is_match(name)) {
                    entries.push((name.clone(), value.clone()));
                    matched += 1;
                }
            }
            if matched == 0 {
                return Err(save_error_with(
                    &SAVE_ERROR_SELECTION,
                    "save: no variables matched '-regexp' patterns",
                ));
            }
        }
    }

    if entries.is_empty() {
        return Err(save_error_with(
            &SAVE_ERROR_SELECTION,
            "save: no variables selected",
        ));
    }
    Ok(entries)
}

mod table;

async fn categorical_array(
    object: &runmat_value::ObjectInstance,
    cooperation: &mut MatCodecCooperation<'_>,
) -> BuiltinResult<super::format::MatArray> {
    use super::format::{MatArray, MatClass, MatData};
    use runmat_value::NumericStorage;
    let view = crate::builtins::table::categorical_label_view(object)?;
    let dictionary = view.checked_dictionary(cooperation.runtime()).await?;
    let invalid = || {
        save_error_with(
            &SAVE_ERROR_IO,
            "save: invalid MAT categorical dictionary or flags",
        )
    };
    u32::try_from(dictionary.len()).map_err(|_| invalid())?;
    let protected = match object.property("Protected") {
        Some(Value::Bool(v)) if *v || !view.is_ordinal() => *v,
        None => view.is_ordinal(),
        _ => return Err(invalid()),
    };
    let mut elements = Vec::with_capacity(dictionary.len());
    for label in dictionary {
        let data: Vec<_> = label.as_str().ok_or_else(invalid)?.encode_utf16().collect();
        cooperation
            .completed(std::mem::size_of_val(data.as_slice()))
            .await?;
        elements.push(MatArray {
            class: MatClass::Char,
            dims: vec![1, data.len()],
            data: MatData::Char { data },
        });
    }
    // Codes are one-based with zero reserved for undefined observations.
    let mut codes = Vec::with_capacity(view.len());
    for start in (0..view.len()).step_by(2048) {
        let end = start.saturating_add(2048).min(view.len());
        for index in start..end {
            codes.push(
                view.observation_index_at(index)?
                    .map_or(0, |i| (i + 1) as u32),
            );
        }
        cooperation.completed((end - start) * 4).await?;
    }
    let flag = |value| MatArray {
        class: MatClass::Logical,
        dims: vec![1, 1],
        data: MatData::Logical {
            data: vec![u8::from(value)],
        },
    };
    let fields = vec![
        MatArray {
            class: MatClass::Cell,
            dims: vec![elements.len(), 1],
            data: MatData::Cell { elements },
        },
        MatArray {
            class: MatClass::UInt32,
            dims: view.shape().to_vec(),
            data: MatData::Numeric {
                real: NumericStorage::U32(codes),
                imag: None,
            },
        },
        flag(view.is_ordinal()),
        flag(protected),
    ];
    Ok(MatArray {
        class: MatClass::Object,
        dims: vec![1, 1],
        data: MatData::McosProperties {
            name: "categorical",
            fields,
        },
    })
}

async fn time_array(
    days: runmat_value::Tensor,
    format: String,
    datetime: bool,
    cooperation: &mut MatCodecCooperation<'_>,
) -> BuiltinResult<super::format::MatArray> {
    use super::format::{MatArray, MatClass, MatData};
    use runmat_value::NumericStorage;
    let dims = days.shape().to_vec();
    let storage = days
        .into_numeric_storage()
        .map_err(|e| save_error_with(&SAVE_ERROR_IO, e))?;
    let mut values = match storage {
        NumericStorage::F64(v) => v,
        NumericStorage::F32(v) => v.into_iter().map(f64::from).collect(),
        _ => {
            return Err(save_error_with(
                &SAVE_ERROR_IO,
                "save: time values require floating-point storage",
            ))
        }
    };
    for chunk in values.chunks_mut(2048) {
        for x in chunk.iter_mut() {
            let days = if datetime { *x - 719_529.0 } else { *x };
            *x = days * 86_400_000.0;
            if days.is_finite() && !x.is_finite() {
                return Err(save_error_with(
                    &SAVE_ERROR_IO,
                    "save: time exceeds the MAT millisecond range",
                ));
            }
        }
        cooperation.completed(std::mem::size_of_val(chunk)).await?;
    }
    let mut fields = vec![MatArray {
        class: MatClass::Double,
        dims,
        data: MatData::Numeric {
            real: NumericStorage::F64(values),
            imag: None,
        },
    }];
    if datetime {
        fields.push(MatArray {
            class: MatClass::Char,
            dims: vec![0, 0],
            data: MatData::Char { data: Vec::new() },
        });
    }
    let data: Vec<_> = format.encode_utf16().collect();
    fields.push(MatArray {
        class: MatClass::Char,
        dims: vec![1, data.len()],
        data: MatData::Char { data },
    });
    Ok(MatArray {
        class: MatClass::Object,
        dims: vec![1, 1],
        data: MatData::McosProperties {
            name: if datetime { "datetime" } else { "duration" },
            fields,
        },
    })
}

async fn encode_selected_entries(
    entries: Vec<(String, Value)>,
    destination: &MatFsPath,
    cooperation: &mut MatCodecCooperation<'_>,
    preflight: &MatDeferredPreflight,
    format: SaveFormat,
) -> BuiltinResult<()> {
    let roots = preflight.retain_batch(entries.iter().map(|(_, value)| value))?;
    inspect_deferred_values(&entries, cooperation, preflight).await?;
    let mut mat_vars = Vec::with_capacity(entries.len());
    let mut aliases = std::collections::HashMap::new();
    for (name, value) in entries {
        cooperation.completed(0).await?;
        use super::format::{MatArray, MatClass, MatData};
        use crate::builtins::{datetime, duration};
        let ordinary = |item: &Value| -> BuiltinResult<bool> {
            if !matches!(item, Value::Object(_) | Value::HandleObject(_)) {
                return Ok(false);
            }
            use crate::builtins::introspection::object_serialization::SAVEOBJ_METHOD;
            let facts = crate::object::protocol::selected_graph_receiver_facts(item)?;
            Ok(facts.is_some_and(|f| f.method(&SAVEOBJ_METHOD.owned()).is_none()))
        };
        let items = match &value {
            Value::ObjectArray(a) => a.data(),
            _ => std::slice::from_ref(&value),
        };
        let mut project = !items.is_empty();
        for item in items {
            if !ordinary(item)? {
                project = false;
                break;
            }
        }
        let mut ids = Vec::new();
        let mut fresh = Vec::new();
        if project {
            for item in items {
                if let Value::HandleObject(handle) = item {
                    let next = u32::try_from(aliases.len() + 1).map_err(|_| {
                        save_error_with(&SAVE_ERROR_IO, "save: too many object identities")
                    })?;
                    let id = *aliases.entry(handle.target).or_insert(next);
                    ids.push(id);
                    fresh.push(id == next);
                } else {
                    ids.push(0);
                    fresh.push(true);
                }
            }
        }
        let mut array = match value {
            ref v if crate::builtins::containers::map::map_length(v).is_some() => {
                table::encode_map(v, cooperation, preflight, &roots).await?
            }
            Value::Object(ref obj)
                if obj.is_class(runmat_types::standard::DICTIONARY)
                    && obj.selected_class().is_none()
                    && !obj.has_native_payload() =>
            {
                match table::encode_dictionary(obj, cooperation, preflight, &roots).await? {
                    Some(array) => array,
                    None => {
                        convert_preflighted_value(
                            value,
                            MatEncodingOwner::Save,
                            Some(&mut *cooperation),
                            preflight,
                            &roots,
                        )
                        .await?
                    }
                }
            }
            Value::Object(ref obj)
                if (obj.is_class(crate::builtins::table::TABLE_CLASS)
                    || obj.is_class(crate::builtins::table::TIMETABLE_CLASS))
                    && !obj.has_native_payload()
                    && obj.selected_class().is_none() =>
            {
                match table::encode(obj, cooperation, preflight, &roots).await? {
                    Some(array) => array,
                    None => {
                        convert_preflighted_value(
                            value,
                            MatEncodingOwner::Save,
                            Some(&mut *cooperation),
                            preflight,
                            &roots,
                        )
                        .await?
                    }
                }
            }
            Value::Object(ref obj)
                if obj.is_class(runmat_types::standard::CATEGORICAL)
                    && obj.properties().len() == 4
                    && obj.selected_class().is_none()
                    && !obj.has_native_payload() =>
            {
                categorical_array(obj, cooperation).await?
            }
            ref v if duration::is_duration_object(v) => {
                time_array(
                    duration::duration_tensor_from_duration_value(v)?,
                    duration::duration_format_from_value(v)?,
                    false,
                    cooperation,
                )
                .await?
            }
            Value::Object(ref obj)
                if datetime::is_datetime_object(&value)
                    && !datetime::is_zoned_datetime(&value)? =>
            {
                time_array(
                    datetime::serial_tensor_for_object(obj)?,
                    datetime::datetime_format_from_value(&value)?,
                    true,
                    cooperation,
                )
                .await?
            }
            ref callable @ (Value::Closure(_) | Value::BoundFunctionHandle(_)) => {
                let unsupported = || {
                    save_error_with(&SAVE_ERROR_IO, "save: expected an anonymous function with a single by-value workspace and available source")
                };
                let (binding, captures): (_, &[Value]) = match callable {
                    Value::Closure(c) if c.lexical_environment.is_none() => {
                        (c.binding.clone().ok_or_else(unsupported)?, &c.captures)
                    }
                    Value::BoundFunctionHandle(h) => (
                        runmat_value::BoundFunctionBinding {
                            function: h.function,
                            authority: h.authority.clone(),
                        },
                        &[],
                    ),
                    _ => return Err(unsupported()),
                };
                let (source, names) =
                    crate::user_functions::anonymous_frame(&binding).ok_or_else(unsupported)?;
                if names.len() != captures.len() {
                    return Err(unsupported());
                }
                let mut values = Vec::with_capacity(names.len());
                for capture in captures {
                    values.push(
                        convert_preflighted_value(
                            capture.clone(),
                            MatEncodingOwner::Save,
                            Some(&mut *cooperation),
                            preflight,
                            &roots,
                        )
                        .await?,
                    );
                }
                super::function::encode_anonymous(&source, &names, values)
                    .ok_or_else(unsupported)?
            }
            Value::FunctionHandle(name) => super::function::encode(&name).ok_or_else(|| {
                save_error_with(
                    &SAVE_ERROR_IO,
                    "save: expected a simple named function handle",
                )
            })?,
            Value::String(s) => MatArray {
                class: MatClass::Object,
                dims: vec![1, 1],
                data: MatData::Strings { values: vec![s] },
            },
            Value::StringArray(a) => MatArray {
                class: MatClass::Object,
                dims: a.shape.to_vec(),
                data: MatData::Strings {
                    values: a.data().to_vec(),
                },
            },
            value => {
                convert_preflighted_value(
                    value,
                    MatEncodingOwner::Save,
                    Some(&mut *cooperation),
                    preflight,
                    &roots,
                )
                .await?
            }
        };
        if project {
            super::strings::prepare_project(&mut array, ids, fresh).ok_or_else(|| {
                save_error_with(&SAVE_ERROR_IO, "save: invalid class property payload")
            })?;
        }
        mat_vars.push(MatVar { name, array });
        cooperation.completed(0).await?;
    }
    super::strings::bind_references(&mut mat_vars).ok_or_else(|| {
        save_error_with(&SAVE_ERROR_IO, "save: invalid nested MAT object directory")
    })?;
    preflight.check_current()?;
    match format {
        SaveFormat::Ascii {
            tabs,
            double,
            append,
        } => ascii::write(destination, &mat_vars, cooperation, tabs, double, append).await,
        SaveFormat::V5 { compress } => {
            write_mat_file_with(
                destination,
                &mat_vars,
                MatEncodingOwner::Save,
                cooperation,
                compress,
            )
            .await
        }
        SaveFormat::V73 => {
            let vars = mat_vars
                .iter()
                .map(|var| (var.name.as_str(), &var.array))
                .collect::<Vec<_>>();
            crate::builtins::io::hdf5::mat_v73::write(
                BUILTIN_NAME,
                destination.path().to_path_buf(),
                &vars,
            )
        }
    }
}

async fn existing_is_v73(
    destination: &MatFsPath,
    cooperation: &mut MatCodecCooperation<'_>,
) -> BuiltinResult<bool> {
    use std::io::Read;
    let Ok(file) = cooperation.await_io(destination.open()).await? else {
        return Ok(false);
    };
    let mut head = Vec::with_capacity(128);
    let _ = file.take(128).read_to_end(&mut head);
    Ok(crate::builtins::io::hdf5::mat_v73::is_header(&head))
}

/// The MAT-file layout `save` writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SaveFormat {
    /// Level 5 (`-v6` uncompressed, `-v7` optionally compressed).
    V5 { compress: bool },
    /// HDF5-based version 7.3, written through the HDF5 owner.
    V73,
    Ascii {
        tabs: bool,
        double: bool,
        append: bool,
    },
}

/// Version and compression: explicit `-v6`/`-v7`/`-v7.3` and
/// `-nocompression` first, else `matlab.general.matfile.SaveFormat` and
/// `EnableCompression` (factory "v7", compressed). Version 6 is never
/// compressed; version 7.3 is written uncompressed.
async fn selected_format(
    runtime: Option<&crate::context::RuntimeContext>,
    request: &controls::SaveRequest,
) -> BuiltinResult<SaveFormat> {
    if request.ascii {
        return Ok(SaveFormat::Ascii {
            tabs: request.tabs,
            double: request.double,
            append: request.append,
        });
    }
    let (version, compression) = match request.version {
        Some(version) => (version.to_owned(), !request.nocompression),
        None => {
            let defaults = match runtime {
                Some(runtime) => crate::context::settings::factory::matfile_defaults(runtime)
                    .await
                    .map_err(crate::context::settings::language::service_error)?,
                None => None,
            };
            let (version, compression) = defaults.unwrap_or_else(|| ("v7".into(), true));
            (version, compression && !request.nocompression)
        }
    };
    match version.as_str() {
        "v6" => Ok(SaveFormat::V5 { compress: false }),
        "v7" => Ok(SaveFormat::V5 {
            compress: compression,
        }),
        "v7.3" => Ok(SaveFormat::V73),
        other => Err(save_error_with(
            &SAVE_ERROR_INVALID_OPTION,
            format!("save: unknown MAT-file version '{other}'"),
        )),
    }
}

async fn inspect_deferred_values(
    entries: &[(String, Value)],
    cooperation: &mut MatCodecCooperation<'_>,
    preflight: &MatDeferredPreflight,
) -> BuiltinResult<()> {
    for (_, value) in entries {
        preflight
            .inspect_with(value, async |work| cooperation.completed(work).await)
            .await?;
    }
    Ok(())
}

mod ascii;
mod controls;
use controls::{normalise_path, option_token, parse_arguments, preflight_known_options};

const BUILTIN_NAME: &str = "save";

fn save_error_with(
    error: &'static BuiltinErrorDescriptor,
    message: impl Into<String>,
) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn save_error_with_source(
    error: &'static BuiltinErrorDescriptor,
    message: impl Into<String>,
    source: impl crate::runtime_error::RuntimeErrorSourceBound,
) -> RuntimeError {
    let mut builder = build_runtime_error(message)
        .with_builtin(BUILTIN_NAME)
        .with_source(source);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn save_workspace_flow(mut error: RuntimeError) -> RuntimeError {
    error.context = error.context.with_builtin(BUILTIN_NAME);
    error
}

#[path = "save/workspace.rs"]
mod workspace_io;
use workspace_io::{
    append_existing_entries, append_struct_fields, deduplicate_entries, ensure_workspace_entries,
    find_in_entries, lookup_workspace,
};

pub use super::encoding::encode_workspace_to_mat_bytes;
use super::encoding::{convert_preflighted_value, write_mat_file_with, MatEncodingOwner, MatVar};

#[cfg(test)]
#[path = "save/tests.rs"]
pub(crate) mod tests;
