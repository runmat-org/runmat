use super::*;
mod table;
use crate::builtins::introspection::object_serialization::{
    self as object_serialization, MatDatetimeReadAuthority,
};
use crate::builtins::io::mat::format::{MatArray, MatClass, MatData};
use futures::future::LocalBoxFuture;

pub(crate) async fn read_mat_file_for_builtin(
    path: &Path,
    builtin: &str,
    runtime: Option<&crate::context::RuntimeContext>,
) -> crate::BuiltinResult<RootedMatEntries> {
    let source = capture_file(path, builtin)?;
    read_mat_file_for_builtin_on_with_resource_liveness(&source, builtin, runtime, None).await
}

pub(super) fn capture_file(path: &Path, builtin: &str) -> BuiltinResult<MatFsPath> {
    MatFsPath::capture(path.to_path_buf()).map_err(|err| {
        load_error_with_source(
            &LOAD_ERROR_IO,
            format!("{builtin}: failed to resolve MAT path: {err}"),
            err,
        )
    })
}

/// Keep handle metadata separate from values. A workspace listing never needs
/// to interpret a saved closure or bind a callable to its saved source path.
pub(crate) async fn read_file_inventory(
    path: &Path,
    builtin: &str,
    runtime: Option<&crate::context::RuntimeContext>,
    functions: &mut Vec<String>,
) -> BuiltinResult<RootedMatEntries> {
    let source = capture_file(path, builtin)?;
    for_builtin(
        builtin,
        read_selection(None, Some(functions), &source, runtime, None).await,
    )
}

pub(crate) async fn read_mat_file_for_builtin_on_with_resource_liveness(
    source: &MatFsPath,
    builtin: &str,
    runtime: Option<&crate::context::RuntimeContext>,
    resource_liveness: Option<std::sync::Arc<dyn HostEffectResourceLivenessLease>>,
) -> crate::BuiltinResult<RootedMatEntries> {
    for_builtin(
        builtin,
        read_mat_file_on_with_resource_liveness(source, runtime, resource_liveness).await,
    )
}

fn for_builtin(
    builtin: &str,
    entries: BuiltinResult<RootedMatEntries>,
) -> BuiltinResult<RootedMatEntries> {
    match entries {
        Ok(entries) => Ok(entries),
        Err(err) => {
            let message = err.message().replacen("load:", &format!("{builtin}:"), 1);
            let mut builder = build_runtime_error(message).with_builtin(builtin);
            if let Some(identifier) = err.identifier() {
                builder = builder.with_identifier(identifier);
            }
            Err(builder.with_source(err).build())
        }
    }
}

#[cfg(test)]
pub(crate) async fn read_mat_file(path: &Path) -> BuiltinResult<RootedMatEntries> {
    read_mat_file_for_builtin(path, "load", None).await
}

pub(crate) async fn read_mat_file_on_with_resource_liveness(
    source: &MatFsPath,
    runtime: Option<&crate::context::RuntimeContext>,
    resource_liveness: Option<std::sync::Arc<dyn HostEffectResourceLivenessLease>>,
) -> BuiltinResult<RootedMatEntries> {
    read_selection(None, None, source, runtime, resource_liveness).await
}

pub(super) async fn read_selection(
    selection: Option<&LoadRequest>,
    mut functions: Option<&mut Vec<String>>,
    source: &MatFsPath,
    runtime: Option<&crate::context::RuntimeContext>,
    resource_liveness: Option<std::sync::Arc<dyn HostEffectResourceLivenessLease>>,
) -> BuiltinResult<RootedMatEntries> {
    let datetime_authority = MatDatetimeReadAuthority::capture(runtime);
    let mut cooperation =
        decoder::MatCodecCooperation::new(runtime, Some(source), "load", &LOAD_ERROR_IO)
            .with_resource_liveness(resource_liveness);
    let file = cooperation.await_io(source.open()).await?.map_err(|err| {
        load_error_with_source(
            &LOAD_ERROR_IO,
            format!("load: failed to open '{}': {err}", source.path().display()),
            err,
        )
    })?;
    let mut reader = BufReader::new(file);
    let version_73 = {
        use std::io::BufRead;
        let head = reader.fill_buf().map_err(|err| {
            load_error_with_source(
                &LOAD_ERROR_IO,
                format!("load: failed to read MAT-file header: {err}"),
                err,
            )
        })?;
        crate::builtins::io::hdf5::mat_v73::is_header(head)
    };
    let mut arrays = if version_73 {
        drop(reader);
        crate::builtins::io::hdf5::mat_v73::read("load", source.path().to_path_buf(), |name| {
            selection.is_none_or(|request| request.includes(name))
        })?
    } else {
        decoder::read_selected_arrays(
            &mut reader,
            &mut cooperation,
            selection,
            functions.as_deref_mut(),
        )
        .await?
    };
    check_source_current(source)?;
    if let Some(handles) = functions {
        arrays.retain(|(name, array)| {
            if array.class == MatClass::Function {
                handles.push(name.clone());
                return false;
            }
            // An unnamed subsystem can also hold serialized workspaces.
            !name.is_empty()
        });
    }
    // Apply selection before loadobj or any other class-specific restoration.
    // The final selection still enforces missing names and output order.
    if let Some(request) = selection {
        arrays.retain(|(name, _)| request.includes(name));
    }
    let entries = restore_mat_arrays(arrays, cooperation.runtime(), &datetime_authority).await?;
    restore_loaded_entries(entries, Some(source), Some(&mut cooperation)).await
}

pub fn decode_workspace_from_mat_bytes(bytes: &[u8]) -> BuiltinResult<RootedMatEntries> {
    let datetime_authority = MatDatetimeReadAuthority::capture(None);
    let mut cursor = Cursor::new(bytes);
    let arrays = decoder::read_mat_arrays(&mut cursor)?;
    let entries =
        futures::executor::block_on(restore_mat_arrays(arrays, None, &datetime_authority))?;
    futures::executor::block_on(restore_loaded_entries(entries, None, None))
}

fn contains_mat_object(array: &MatArray) -> bool {
    if array.class == MatClass::Function {
        return matches!(&array.data,MatData::Cell{elements} if super::super::function::decode(elements).is_none());
    }
    match &array.data {
        MatData::McosProject { .. } | MatData::Object { .. } | MatData::McosProperties { .. } => {
            true
        }
        MatData::Cell { elements } => elements.iter().any(contains_mat_object),
        MatData::Struct { field_values, .. } => field_values.iter().any(contains_mat_object),
        _ => false,
    }
}

// MAT character cells are normally promoted to string arrays. A built-in
// dictionary stores each key and value in its own cell, even for pure text.
fn restore_dictionary_storage(
    mut payload: Value,
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<RootedValue> {
    if let Value::Struct(fields) = &mut payload {
        for field in ["Keys", "Values"] {
            let Some(Value::StringArray(strings)) = fields.fields.get(field) else {
                continue;
            };
            let values = strings.data().iter().cloned().map(Value::String).collect();
            let cells = runmat_value::CellArray::from_column_major(values, strings.shape.clone())
                .map_err(load_error)?;
            fields
                .try_replace_unique(field, Value::Cell(cells))
                .map_err(|_| load_error("load: dictionary storage is shared during restoration"))?;
        }
    }
    RootedValue::in_optional_context(payload, runtime)
}

// Level-5 mxOBJECT_CLASS records store ordinary properties field-major in
// the decoder. Only the selected class can supply the handle/value distinction.
// Never grant a built-in class identity based on a property list from disk.
fn named_object_payloads(
    count: usize,
    names: Vec<String>,
    fields: Vec<MatArray>,
    product: &crate::context::CurrentClassProductResolution,
) -> BuiltinResult<Vec<MatArray>> {
    let crate::context::CurrentClassProductResolution::Selected(facts) = product else {
        return Err(load_error("load: unsupported object MAT field layout"));
    };
    let declarations = facts.declarations();
    let mut expected = std::collections::BTreeSet::new();
    for owner in declarations.ancestry() {
        if let Some(class) = declarations.class_declarations().get(owner) {
            for (name, property) in &class.properties {
                if !property.is_static
                    && !property.is_dependent
                    && !property.display.is_some_and(|d| d.is_transient)
                {
                    expected.insert(name.display_name());
                }
            }
        }
    }
    if names.is_empty()
        || names.len() != expected.len()
        || names.iter().any(|name| !expected.remove(name.as_str()))
    {
        return Err(load_error(
            "load: MAT properties do not match the selected class",
        ));
    }
    let mut values = Vec::new();
    values
        .try_reserve_exact(
            count
                .checked_mul(2)
                .ok_or_else(|| load_error("load: too many object elements"))?,
        )
        .map_err(|_| load_error("load: object storage unavailable"))?;
    let mut columns = Vec::with_capacity(names.len());
    let mut fields = fields.into_iter();
    for _ in &names {
        columns.push(fields.by_ref().take(count).collect::<Vec<_>>().into_iter());
    }
    for _ in 0..count {
        values.push(MatArray {
            class: MatClass::Logical,
            dims: vec![1, 1],
            data: MatData::Logical {
                data: vec![u8::from(facts.is_handle_class())],
            },
        });
    }
    for _ in 0..count {
        let field_values = columns
            .iter_mut()
            .map(|column| {
                column
                    .next()
                    .ok_or_else(|| load_error("load: incomplete object fields"))
            })
            .collect::<BuiltinResult<_>>()?;
        values.push(MatArray {
            class: MatClass::Struct,
            dims: vec![1, 1],
            data: MatData::Struct {
                field_names: names.clone(),
                field_values,
            },
        });
    }
    Ok(values)
}

fn restore_category_fields(
    fields: Vec<MatArray>,
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<RootedValue> {
    use runmat_value::{NumericStorage, UnboundedStructValueBuilder};
    let invalid = || load_error("load: invalid MCOS categorical properties");
    crate::context::host_allocation::require_unbounded_workspace(
        runtime,
        "load",
        "categorical MAT restoration requires an owned dictionary",
    )?;
    let [names, codes, ordinal, protected]: [MatArray; 4] =
        fields.try_into().map_err(|_| invalid())?;
    let MatData::Cell { elements } = &names.data else {
        return Err(invalid());
    };
    if elements.iter().any(|a| !matches!(&a.data,MatData::Char {data} if a.dims == [1,data.len()] && !data.is_empty() && String::from_utf16(data).is_ok())) {
        return Err(invalid());
    }
    let flag = |a: MatArray| match a.data {
        MatData::Logical { data } if a.dims == [1, 1] && matches!(data.as_slice(), [0] | [1]) => {
            Ok(Value::Bool(data[0] == 1))
        }
        _ => Err(invalid()),
    };
    // MCOS uses zero for undefined entries. Runtime codes use NaN.
    let convert = |n: u32| if n == 0 { f64::NAN } else { f64::from(n) };
    let MatData::Numeric { real, imag: None } = codes.data else {
        return Err(invalid());
    };
    let values = match real {
        NumericStorage::U8(v) => v.into_iter().map(|n| convert(n.into())).collect(),
        NumericStorage::U16(v) => v.into_iter().map(|n| convert(n.into())).collect(),
        NumericStorage::U32(v) => v.into_iter().map(convert).collect(),
        _ => return Err(invalid()),
    };
    let codes = runmat_value::Tensor::new(values, codes.dims).map_err(load_error)?;
    let mut properties = UnboundedStructValueBuilder::new();
    properties.insert("Categories", decoder::mat_array_to_value(names)?);
    properties.insert("Codes", Value::Tensor(codes));
    properties.insert("Ordinal", flag(ordinal)?);
    properties.insert("Protected", flag(protected)?);
    crate::builtins::table::restore_categorical_mat(
        runtime,
        &properties.finish(),
        runmat_types::standard::CATEGORICAL,
    )
}

// MCOS stores durations and civil timestamps as milliseconds. Never
// dispatch a project loadobj based on an external MCOS class name.
async fn restore_time_fields(
    name: &str,
    mut fields: Vec<MatArray>,
    runtime: Option<&crate::context::RuntimeContext>,
    authority: &MatDatetimeReadAuthority,
) -> BuiltinResult<RootedValue> {
    let invalid = || load_error("load: invalid MCOS time properties");
    let datetime = name == "datetime";
    if fields.len() != if datetime { 3 } else { 2 } {
        return Err(invalid());
    }
    let text = |field: MatArray| -> BuiltinResult<String> {
        let MatData::Char { data } = field.data else {
            return Err(invalid());
        };
        if !(field.dims == [1, data.len()] || (data.is_empty() && field.dims == [0, 0])) {
            return Err(invalid());
        }
        String::from_utf16(&data).map_err(|_| invalid())
    };
    let format = text(fields.pop().ok_or_else(invalid)?)?;
    if datetime && !text(fields.pop().ok_or_else(invalid)?)?.is_empty() {
        return Err(load_error(
            "load: zoned MCOS timestamps require instant metadata",
        ));
    }
    let mut values = fields.pop().ok_or_else(invalid)?;
    let MatData::Numeric {
        real: runmat_value::NumericStorage::F64(millis),
        imag: None,
    } = &mut values.data
    else {
        return Err(invalid());
    };
    if values.class != MatClass::Double
        || values
            .dims
            .iter()
            .try_fold(1usize, |n, d| n.checked_mul(*d))
            != Some(millis.len())
    {
        return Err(invalid());
    }
    if !datetime {
        crate::context::host_allocation::require_unbounded_workspace(
            runtime,
            "load",
            "duration MAT restoration requires owned fields",
        )?;
        crate::builtins::duration::validate_duration_format(&format)?;
        for x in millis.iter_mut() {
            *x /= 86_400_000.0;
        }
        let days =
            runmat_value::Tensor::new(std::mem::take(millis), values.dims).map_err(load_error)?;
        return RootedValue::in_optional_context(
            crate::builtins::duration::duration_object_from_days_tensor(runtime, days, format)?,
            runtime,
        );
    }
    authority.check()?;
    for x in millis.iter_mut() {
        *x = *x / 86_400_000.0 + 719_529.0;
    }
    let (class, product) =
        object_serialization::resolve_mat_object_class("datetime", runtime).await?;
    if !object_serialization::builtin_mat_datetime(&class, &product) {
        return Err(invalid());
    }
    let mut names = vec![runmat_types::standard::DATETIME_SERIAL_PROPERTY.to_string()];
    let mut fields = vec![values];
    if !format.is_empty() {
        names.push("Format".to_string());
        let data: Vec<_> = format.encode_utf16().collect();
        fields.push(MatArray {
            class: MatClass::Char,
            dims: vec![1, data.len()],
            data: MatData::Char { data },
        });
    }
    let payload = MatArray {
        class: MatClass::Struct,
        dims: vec![1, 1],
        data: MatData::Struct {
            field_names: names,
            field_values: fields,
        },
    };
    object_serialization::preflight_builtin_mat_object_payload(&class, &product, false, &payload)?;
    let decoded = authority.decode_primitives(|| decoder::mat_array_to_value(payload))?;
    object_serialization::restore_mat_object_element(
        &class, &product, false, decoded, runtime, authority,
    )
    .await
}

fn restore_dictionary(
    fields: Vec<MatArray>,
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<RootedValue> {
    use crate::builtins::table::{dictionary_entries, dictionary_from_args};
    let invalid = || load_error("load: malformed or unsupported dictionary serialization");
    let [record]: [MatArray; 1] = fields.try_into().map_err(|_| invalid())?;
    let MatData::Struct {
        field_names,
        field_values,
    } = record.data
    else {
        return Err(invalid());
    };
    if record.dims != [1, 1]
        || field_names.len() != field_values.len()
        || !matches!(field_names.len(), 2 | 5)
    {
        return Err(invalid());
    }
    let n = field_names.len();
    let mut fields: std::collections::HashMap<_, _> =
        field_names.into_iter().zip(field_values).collect();
    if fields.len() != n {
        return Err(invalid());
    }
    let version = fields.remove("Version").ok_or_else(invalid)?;
    if version.dims != [1, 1]
        || !matches!(version.data,MatData::Numeric{real:runmat_value::NumericStorage::U64(v),imag:None} if v==[1])
    {
        return Err(invalid());
    }
    let flag = |key: &str| matches!(fields.get(key),Some(MatArray{dims,data:MatData::Logical{data},..}) if dims==&[1,1] && data==&[1]);
    crate::context::host_allocation::require_unbounded_workspace(
        runtime,
        "load",
        "dictionary MAT restoration requires owned entries",
    )?;
    let mut args = Vec::new();
    let mut count = 0;
    if n == 2 {
        if !flag("Unconfigured") {
            return Err(invalid());
        }
    } else {
        if !flag("IsKeyCombined") || !flag("IsValueCombined") {
            return Err(invalid());
        }
        for key in ["Key", "Value"] {
            let column = fields.remove(key).ok_or_else(invalid)?;
            let [len, 1] = column.dims.as_slice() else {
                return Err(invalid());
            };
            if key == "Key" {
                count = *len
            } else if count != *len {
                return Err(invalid());
            }
            args.push(if let MatData::Cell { elements } = column.data {
                let values = elements
                    .into_iter()
                    .map(decoder::mat_array_to_value)
                    .collect::<BuiltinResult<Vec<_>>>()?;
                Value::Cell(
                    runmat_value::CellArray::from_column_major(values, column.dims)
                        .map_err(load_error)?,
                )
            } else {
                decoder::mat_array_to_value(column)?
            });
        }
    }
    let arguments = crate::call::BuiltinArguments::from_borrowed(&args, runtime)?;
    let value = dictionary_from_args(arguments.view())?;
    if dictionary_entries(&value).ok_or_else(invalid)?.0.len() != count {
        return Err(invalid());
    }
    RootedValue::in_optional_context(value, runtime)
}

fn restore_map(fields: Vec<MatArray>) -> BuiltinResult<RootedValue> {
    let invalid = || load_error("load: malformed containers.Map serialization");
    let [record]: [MatArray; 1] = fields.try_into().map_err(|_| invalid())?;
    let MatData::Struct {
        field_names,
        field_values,
    } = record.data
    else {
        return Err(invalid());
    };
    if record.dims != [1, 1] || field_names.len() != 5 || field_values.len() != 5 {
        return Err(invalid());
    }
    let mut fields: std::collections::HashMap<_, _> =
        field_names.into_iter().zip(field_values).collect();
    let mut take = |key: &str| fields.remove(key).ok_or_else(invalid);
    let key_type = decoder::mat_array_to_value(take("keyType")?)?;
    let value_type = decoder::mat_array_to_value(take("valueType")?)?;
    let uniform = match take("uniformity")?.data {
        MatData::Logical { data } if data.len() == 1 => data[0] != 0,
        _ => return Err(invalid()),
    };
    let row = |a: MatArray| match a.data {
        MatData::Cell { elements }
            if a.dims == [1, elements.len()] || (elements.is_empty() && a.dims == [0, 0]) =>
        {
            Ok(elements)
        }
        _ => Err(invalid()),
    };
    let keys = row(take("keys")?)?;
    let values = row(take("values")?)?;
    if keys.len() != values.len() {
        return Err(invalid());
    }
    let entries = keys
        .into_iter()
        .zip(values)
        .map(|(key, value)| {
            Ok((
                decoder::mat_array_to_value(key)?,
                decoder::mat_array_to_value(value)?,
            ))
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    RootedValue::new(crate::builtins::containers::map::restore_mat_entries(
        &key_type,
        &value_type,
        uniform,
        entries,
    )?)
    .map_err(|e| e.into_runtime_error())
}

// Keep one GC root for each scalar project object in a workspace. A child
// can be reached through a property, a cell and a separate variable.
type ProjectRoots = std::collections::HashMap<u32, RootedValue>;

fn restore_mat_array<'a>(
    identities: &'a mut ProjectRoots,
    array: MatArray,
    runtime: Option<&'a crate::context::RuntimeContext>,
    datetime_authority: &'a MatDatetimeReadAuthority,
) -> LocalBoxFuture<'a, BuiltinResult<RootedValue>> {
    Box::pin(async move {
        if !contains_mat_object(&array) {
            return RootedValue::new(decoder::mat_array_to_value(array)?)
                .map_err(|error| error.into_runtime_error());
        }
        let MatArray { class, dims, data } = array;
        if class == MatClass::Function {
            let MatData::Cell { elements } = data else {
                return Err(load_error("load: invalid function envelope"));
            };
            let (expression,bindings)=super::super::function::anonymous(&elements)
                .ok_or_else(||load_error("load: expected a simple named function handle or a supported anonymous workspace"))?;
            let runtime =
                runtime.ok_or_else(|| load_error("load: anonymous functions require a session"))?;
            let mut captures = Vec::with_capacity(bindings.len());
            for (name, array) in bindings {
                let value = RootedValue::in_optional_context(
                    decoder::mat_array_to_value(array)?,
                    Some(runtime),
                )?;
                captures.push((name, value));
            }
            let request = crate::context::SessionSourceEvaluation::prepare_saved_function(
                runtime, expression, captures,
            )?;
            return request.evaluate(runtime.clone()).await?.try_map_owned(
                |sequence| match sequence.as_slice() {
                    [handle @ Value::Closure(_)] => Ok(handle.clone()),
                    _ => Err(load_error("load: invalid anonymous function")),
                },
                |error| error.into_runtime_error(),
            );
        }
        // MCOS restoration builds values directly. Install the same method
        // family as the constructors, even in a fresh session where no
        // tabular constructor has run. Builtin records never select a project class.
        if matches!(
            &data,
            MatData::McosProperties {
                name: "dictionary" | "table" | "timetable" | "categorical" | "graph" | "digraph",
                ..
            }
        ) {
            let _scope = runtime.map(crate::context::RuntimeContext::enter);
            crate::builtins::table::ensure_table_class_registered();
        }
        match data {
            MatData::McosProject { payload: None, .. } => {
                Err(load_error("load: unresolved project object"))
            }
            MatData::McosProject {
                objects,
                payload: Some(value),
                ..
            } => {
                if let [id] = objects.as_slice() {
                    if let Some(existing) = identities.get(id) {
                        return RootedValue::new(existing.value().clone())
                            .map_err(|e| e.into_runtime_error());
                    }
                }
                let result = restore_mat_array(
                    identities,
                    std::sync::Arc::unwrap_or_clone(value),
                    runtime,
                    datetime_authority,
                )
                .await?;
                if let [id] = objects.as_slice() {
                    identities.insert(
                        *id,
                        RootedValue::new(result.value().clone())
                            .map_err(|e| e.into_runtime_error())?,
                    );
                }
                Ok(result)
            }
            MatData::McosProperties {
                name: "containers.Map",
                fields,
            } => restore_map(fields),
            MatData::McosProperties {
                name: "dictionary",
                fields,
            } => restore_dictionary(fields, runtime),
            MatData::McosProperties {
                name: "timetable",
                fields,
            } => table::restore_timetable(fields, runtime, datetime_authority).await,
            MatData::McosProperties {
                name: "table",
                fields,
            } => table::restore(fields, runtime),
            MatData::McosProperties {
                name: "categorical",
                fields,
            } => restore_category_fields(fields, runtime),
            MatData::McosProperties {
                name: name @ ("graph" | "digraph"),
                fields,
            } => {
                let [ends, edges, nodes]: [MatArray; 3] = fields
                    .try_into()
                    .map_err(|_| load_error("load: invalid graph layout"))?;
                let table_fields = |table: MatArray| match table.data {
                    MatData::McosProperties {
                        name: "table",
                        fields,
                    } => Ok(fields),
                    _ => Err(load_error("load: missing graph properties")),
                };
                let edges =
                    table::restore_with_endpoints(table_fields(edges)?, runtime, Some(ends))?;
                let nodes = table::restore(table_fields(nodes)?, runtime)?;
                let args = [edges.value().clone(), nodes.value().clone()];
                match runtime {
                    Some(runtime) => {
                        crate::dispatcher::call_builtin_async_in_context(runtime, name, &args).await
                    }
                    None => crate::dispatcher::call_builtin_async(name, &args).await,
                }
            }
            MatData::McosProperties { name, fields } => {
                restore_time_fields(name, fields, runtime, datetime_authority).await
            }
            MatData::Object {
                class_name,
                field_names,
                mut field_values,
            } => {
                let count = dims
                    .iter()
                    .try_fold(1usize, |count, extent| count.checked_mul(*extent))
                    .ok_or_else(|| load_error("load: object shape exceeds platform limits"))?;
                let envelope = field_names == ["__runmat_saved_kind", "__runmat_saved_payload"];
                if class != MatClass::Object
                    || (!envelope
                        && (field_names.is_empty()
                            || field_names.iter().any(|name| name.starts_with("__runmat_"))))
                    || count.checked_mul(field_names.len()) != Some(field_values.len())
                {
                    return Err(load_error("load: unsupported object MAT field layout"));
                }
                // The name is a lookup request. Remember a failed checkpoint
                // before invoking the resolver, but apply it only if the
                // resolver selects the registered builtin, not a project class.
                let before_resolution = class_name
                    .eq_ignore_ascii_case("datetime")
                    .then(|| datetime_authority.check());
                if class_name == "dictionary" || class_name == "timetable" {
                    let _entry = runtime.map(crate::context::RuntimeContext::enter);
                    crate::builtins::table::ensure_table_class_registered();
                }
                let (class, product) =
                    object_serialization::resolve_mat_object_class(&class_name, runtime).await?;
                let builtin_datetime = object_serialization::builtin_mat_datetime(&class, &product);
                if builtin_datetime {
                    if let Some(check) = before_resolution {
                        check?;
                    }
                    datetime_authority.check()?;
                }
                if !envelope {
                    field_values =
                        named_object_payloads(count, field_names, field_values, &product)?;
                }
                let payloads = field_values.split_off(count);
                let mut restored = Vec::with_capacity(count);
                for (kind, payload) in field_values.into_iter().zip(payloads) {
                    if kind.class != MatClass::Logical {
                        return Err(load_error("load: object element kind is not logical"));
                    }
                    let MatData::Logical { data } = kind.data else {
                        return Err(load_error("load: object element kind is not logical"));
                    };
                    if kind.dims != [1, 1] || data.len() != 1 || data[0] > 1 {
                        return Err(load_error("load: object element kind is invalid"));
                    }
                    if let crate::context::CurrentClassProductResolution::Selected(facts) = &product
                    {
                        if facts.is_handle_class() != (data[0] != 0) {
                            return Err(load_error(
                                "load: object element kind differs from the current selected class",
                            ));
                        }
                    }
                    if builtin_datetime {
                        datetime_authority.check()?;
                    }
                    object_serialization::preflight_builtin_mat_object_payload(
                        &class,
                        &product,
                        data[0] != 0,
                        &payload,
                    )?;
                    let payload = if builtin_datetime {
                        // The preflight already authenticated every field as
                        // primitive, so no child class resolution is needed.
                        datetime_authority.decode_primitives(|| {
                            RootedValue::new(decoder::mat_array_to_value(payload)?)
                                .map_err(|error| error.into_runtime_error())
                        })?
                    } else {
                        restore_mat_array(identities, payload, runtime, datetime_authority).await?
                    };
                    crate::builtins::introspection::object_serialization::validate_mat_object_product_current(
                        &product, runtime,
                    )?;
                    let payload = if class.is(runmat_types::standard::DICTIONARY)
                        && matches!(
                            &product,
                            crate::context::CurrentClassProductResolution::RegisteredBuiltin(_)
                        ) {
                        payload.with_owned(|value| restore_dictionary_storage(value, runtime))?
                    } else {
                        payload
                    };
                    let object = payload
                        .with_owned_async(|value| {
                            crate::builtins::introspection::object_serialization::restore_mat_object_element(
                                &class,
                                &product,
                                data[0] != 0,
                                value,
                                runtime,
                                datetime_authority,
                            )
                        })
                        .await?;
                    if builtin_datetime {
                        datetime_authority.check()?;
                    }
                    crate::builtins::introspection::object_serialization::validate_mat_object_product_current(
                        &product, runtime,
                    )?;
                    restored.push(
                        crate::builtins::introspection::object_serialization::reconcile_mat_object_product(
                            object, &class, &product, data[0] != 0, runtime,
                        )?,
                    );
                }
                let result = if count == 1 && dims == [1, 1] {
                    restored.pop().expect("one object element")
                } else {
                    let provenance = match &product {
                        crate::context::CurrentClassProductResolution::Selected(facts) => {
                            Some(facts)
                        }
                        crate::context::CurrentClassProductResolution::RegisteredBuiltin(_) => None,
                    };
                    let mut output = crate::execution::object_array::ObjectArrayConstruction::new(
                        runtime,
                        crate::execution::object_array::Class::Name(class.display_name()),
                        count,
                        &dims,
                        provenance.into_iter(),
                        provenance.is_none(),
                    )?;
                    for child in &restored {
                        output.push(child.value().clone())?;
                    }
                    output.finish()?
                };
                if builtin_datetime {
                    datetime_authority.check()?;
                }
                crate::builtins::introspection::object_serialization::validate_mat_object_product_current(
                    &product,runtime)?;
                Ok(result)
            }
            MatData::Cell { elements } => {
                let mut restored = Vec::with_capacity(elements.len());
                for element in elements {
                    restored.push(
                        restore_mat_array(identities, element, runtime, datetime_authority).await?,
                    );
                }
                let values = restored
                    .into_iter()
                    .map(|value| value.with_owned(std::convert::identity))
                    .collect();
                let cell =
                    runmat_value::CellArray::from_column_major(values, dims).map_err(load_error)?;
                RootedValue::new(Value::Cell(cell)).map_err(|error| error.into_runtime_error())
            }
            MatData::Struct {
                field_names,
                field_values,
            } => {
                let mut restored = Vec::with_capacity(field_values.len());
                for field in field_values {
                    restored.push(
                        restore_mat_array(identities, field, runtime, datetime_authority).await?,
                    );
                }
                let values = restored
                    .into_iter()
                    .map(|value| value.with_owned(std::convert::identity))
                    .collect();
                let value =
                    runmat_value::StructArray::normalize_field_major(field_names, values, dims)
                        .map_err(load_error)?;
                RootedValue::new(value).map_err(|error| error.into_runtime_error())
            }
            _ => unreachable!("object descendant requires aggregate MAT node"),
        }
    })
}

#[cfg(test)]
pub(crate) fn restore_typed_mat_array_for_test<'a>(
    array: MatArray,
    runtime: &'a crate::context::RuntimeContext,
) -> LocalBoxFuture<'a, BuiltinResult<RootedValue>> {
    let datetime_authority = MatDatetimeReadAuthority::capture(Some(runtime));
    Box::pin(async move {
        restore_mat_array(
            &mut ProjectRoots::new(),
            array,
            Some(runtime),
            &datetime_authority,
        )
        .await
    })
}

#[cfg(test)]
pub(crate) fn restore_typed_mat_entry_for_test<'a>(
    array: MatArray,
    runtime: &'a crate::context::RuntimeContext,
) -> LocalBoxFuture<'a, BuiltinResult<RootedValue>> {
    let datetime_authority = MatDatetimeReadAuthority::capture(Some(runtime));
    Box::pin(async move {
        let decoded = restore_mat_array(
            &mut ProjectRoots::new(),
            array,
            Some(runtime),
            &datetime_authority,
        )
        .await?;
        decoded
            .with_owned_async(|value| restore_value_from_mat_load_in_context(value, Some(runtime)))
            .await
    })
}

async fn restore_mat_arrays(
    arrays: Vec<(String, MatArray)>,
    runtime: Option<&crate::context::RuntimeContext>,
    datetime_authority: &MatDatetimeReadAuthority,
) -> BuiltinResult<Vec<(String, Value)>> {
    let mut restored: Vec<(String, RootedValue)> = Vec::with_capacity(arrays.len());
    let mut identities = ProjectRoots::new();
    for (name, array) in arrays {
        restored.push((
            name,
            restore_mat_array(&mut identities, array, runtime, datetime_authority).await?,
        ));
    }
    Ok(restored
        .into_iter()
        .map(|(name, value)| (name, value.with_owned(std::convert::identity)))
        .collect())
}

pub(super) async fn restore_loaded_entries(
    entries: Vec<(String, Value)>,
    source: Option<&MatFsPath>,
    mut cooperation: Option<&mut decoder::MatCodecCooperation<'_>>,
) -> BuiltinResult<RootedMatEntries> {
    let _decoded_roots =
        crate::execution::RootedValueLease::for_values(entries.iter().map(|(_, value)| value))
            .map_err(|error| error.into_runtime_error())?;
    let mut restored: Vec<(String, Value)> = Vec::new();
    let mut retained = Vec::new();
    restored.try_reserve_exact(entries.len()).map_err(|error| {
        load_error_with_source(
            &LOAD_ERROR_IO,
            "load: restored values cannot be allocated",
            error,
        )
    })?;
    for (name, value) in entries {
        if let Some(cooperation) = cooperation.as_deref_mut() {
            cooperation.completed(0).await?;
        }
        if let Some(source) = source {
            check_source_current(source)?;
        }
        let value = match classify_mat_load_restoration(value) {
            MatLoadRestoration::Ready(leaf) => {
                if let Some(cooperation) = cooperation.as_deref_mut() {
                    cooperation.completed(0).await?;
                }
                let rooted = leaf.into_rooted()?;
                if let Some(cooperation) = cooperation.as_deref_mut() {
                    cooperation.completed(0).await?;
                }
                rooted
            }
            MatLoadRestoration::Recursive(value) => match cooperation.as_deref_mut() {
                Some(cooperation) => {
                    let runtime = cooperation.runtime();
                    cooperation
                        .await_io(restore_value_from_mat_load_in_context(value, runtime))
                        .await??
                }
                None => restore_value_from_mat_load(value).await?,
            },
        };
        value.with_owned(|value| {
            let roots = crate::execution::RootedValueLease::for_values(std::iter::once(&value))
                .map_err(|error| error.into_runtime_error())?;
            restored.push((name, value));
            retained.push(roots);
            Ok::<_, crate::RuntimeError>(())
        })?;
        if let Some(source) = source {
            check_source_current(source)?;
        }
        if let Some(cooperation) = cooperation.as_deref_mut() {
            cooperation.completed(1).await?;
        }
    }
    if let Some(cooperation) = cooperation {
        cooperation.completed(0).await?;
    }
    let entries =
        RootedMatEntries::new(MatEntries(restored)).map_err(|error| error.into_runtime_error())?;
    drop(retained);
    Ok(entries)
}

fn check_source_current(source: &MatFsPath) -> BuiltinResult<()> {
    source.check_current().map_err(|err| {
        load_error_with_source(
            &LOAD_ERROR_IO,
            format!(
                "load: MAT source authority for '{}' changed: {err}",
                source.path().display()
            ),
            err,
        )
    })
}
