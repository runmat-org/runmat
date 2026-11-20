use crate::{
    DirEntry, FsFileType, FsMetadata, OpenFileDialogRequest, OpenFileDialogSelection,
    SaveFileDialogRequest, SaveFileDialogSelection,
};
use js_sys::{Array, ArrayBuffer, Function, Object, Reflect, Uint8Array};
use std::ffi::OsString;
use std::io::{self, ErrorKind};
use std::path::{Path, PathBuf};
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;

pub(super) fn js_error(msg: &str) -> JsValue {
    JsValue::from_str(msg)
}

pub(super) fn map_js_error(op: &str, err: JsValue) -> io::Error {
    if is_not_found_error(&err) {
        return io::Error::new(ErrorKind::NotFound, format!("{op}: not found"));
    }
    let message = err.as_string().unwrap_or_else(|| format!("{:?}", err));
    io::Error::other(format!("{op}: {message}"))
}

fn is_not_found_error(err: &JsValue) -> bool {
    if let Some(text) = err.as_string() {
        if text.to_ascii_lowercase().contains("notfound") {
            return true;
        }
    }
    if err.is_object() {
        if let Ok(code) = js_sys::Reflect::get(err, &JsValue::from_str("code")) {
            if let Some(text) = code.as_string() {
                if text.eq_ignore_ascii_case("notfound") {
                    return true;
                }
            }
        }
        if let Ok(name) = js_sys::Reflect::get(err, &JsValue::from_str("name")) {
            if let Some(text) = name.as_string() {
                if text.eq_ignore_ascii_case("notfounderror") {
                    return true;
                }
            }
        }
    }
    false
}

pub(super) fn js_value_to_bytes(value: JsValue, op: &str) -> io::Result<Vec<u8>> {
    if let Some(array) = value.dyn_ref::<Uint8Array>() {
        let mut buffer = vec![0u8; array.length() as usize];
        array.copy_to(&mut buffer);
        Ok(buffer)
    } else if let Some(buffer) = value.dyn_ref::<ArrayBuffer>() {
        let view = Uint8Array::new(buffer);
        let mut data = vec![0u8; view.length() as usize];
        view.copy_to(&mut data);
        Ok(data)
    } else {
        Err(io::Error::new(
            ErrorKind::InvalidData,
            format!("{op} must return a Uint8Array or ArrayBuffer"),
        ))
    }
}

/// Check the real JS extent before allocating or copying any Wasm bytes.
/// Inspect the engine's accessors, not a subclass/property override or a
/// length coerced to u32. The final view is fixed to the checked byte span.
pub(super) fn js_value_to_exact_bytes(
    value: JsValue,
    length: usize,
    op: &str,
) -> io::Result<Vec<u8>> {
    let invalid =
        |message: &str| io::Error::new(ErrorKind::InvalidData, format!("{op}: {message}"));
    let uint8_prototype = Object::get_prototype_of(Uint8Array::new_with_length(0).as_ref());
    let property = |prototype: &Object, name: &str| {
        let descriptor = Object::get_own_property_descriptor(prototype, &JsValue::from_str(name));
        Reflect::get(&descriptor, &JsValue::from_str("get"))
            .and_then(JsValue::dyn_into::<Function>)
            .and_then(|get| get.call0(&value))
            .map_err(|_| invalid("invalid byte view"))
    };
    let (buffer, offset) = if value.is_instance_of::<Uint8Array>() {
        let typed_array_prototype = Object::get_prototype_of(uint8_prototype.as_ref());
        if property(&typed_array_prototype, "byteLength")?.as_f64() != Some(length as f64) {
            return Err(invalid("returned length does not match the pinned range"));
        }
        (
            property(&typed_array_prototype, "buffer")?,
            property(&typed_array_prototype, "byteOffset")?,
        )
    } else if value.is_instance_of::<ArrayBuffer>() {
        let buffer_prototype = Object::get_prototype_of(ArrayBuffer::new(0).as_ref());
        if property(&buffer_prototype, "byteLength")?.as_f64() != Some(length as f64) {
            return Err(invalid("returned length does not match the pinned range"));
        }
        (value, JsValue::from(0))
    } else {
        return Err(invalid("expected a Uint8Array or ArrayBuffer"));
    };
    let constructor = Reflect::get(uint8_prototype.as_ref(), &JsValue::from_str("constructor"))
        .and_then(JsValue::dyn_into::<Function>)
        .map_err(|_| invalid("invalid byte view constructor"))?;
    let view = Reflect::construct(
        &constructor,
        &Array::of3(&buffer, &offset, &JsValue::from_f64(length as f64)),
    )
    .and_then(JsValue::dyn_into::<Uint8Array>)
    .map_err(|_| invalid("invalid byte view"))?;
    Ok(view.to_vec())
}

pub(super) fn parse_metadata(value: JsValue) -> Option<FsMetadata> {
    if !value.is_object() {
        return None;
    }
    let file_type = js_sys::Reflect::get(&value, &JsValue::from_str("fileType"))
        .ok()
        .and_then(|v| v.as_string())
        .and_then(map_file_type)?;
    let len = js_sys::Reflect::get(&value, &JsValue::from_str("len"))
        .ok()?
        .as_f64()? as u64;
    let modified = js_sys::Reflect::get(&value, &JsValue::from_str("modified"))
        .ok()
        .and_then(|v| v.as_f64())
        .map(|millis| {
            let secs = (millis / 1000.0) as u64;
            let nanos = ((millis % 1000.0) * 1_000_000.0) as u32;
            std::time::UNIX_EPOCH + std::time::Duration::new(secs, nanos)
        });
    let readonly = js_sys::Reflect::get(&value, &JsValue::from_str("readonly"))
        .ok()
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    Some(FsMetadata::new(file_type, len, modified, readonly))
}

pub(super) fn parse_dir_entries(value: JsValue) -> io::Result<Vec<DirEntry>> {
    if !value.is_object() {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            "readDir must return an array",
        ));
    }
    let array = Array::from(&value);
    let mut entries = Vec::with_capacity(array.length() as usize);
    for item in array.iter() {
        if !item.is_object() {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "Invalid directory entry",
            ));
        }
        let path = js_sys::Reflect::get(&item, &JsValue::from_str("path"))
            .ok()
            .and_then(|v| v.as_string())
            .ok_or_else(|| io::Error::new(ErrorKind::InvalidData, "dir entry missing path"))?;
        let file_name = js_sys::Reflect::get(&item, &JsValue::from_str("fileName"))
            .ok()
            .and_then(|v| v.as_string())
            .ok_or_else(|| io::Error::new(ErrorKind::InvalidData, "dir entry missing fileName"))?;
        let file_type = js_sys::Reflect::get(&item, &JsValue::from_str("fileType"))
            .ok()
            .and_then(|v| v.as_string())
            .and_then(map_file_type)
            .unwrap_or(FsFileType::Unknown);
        entries.push(DirEntry::new(
            PathBuf::from(path),
            OsString::from(file_name),
            file_type,
        ));
    }
    Ok(entries)
}

pub(super) fn open_file_request_to_js(request: &OpenFileDialogRequest) -> io::Result<JsValue> {
    let object = Object::new();
    if let Some(title) = &request.title {
        set_js_prop(
            "selectFileOpen",
            &object,
            "title",
            &JsValue::from_str(title),
        )?;
    }
    if let Some(default_path) = &request.default_path {
        set_js_prop(
            "selectFileOpen",
            &object,
            "defaultPath",
            &JsValue::from_str(&path_to_string(default_path)),
        )?;
    }
    set_js_prop(
        "selectFileOpen",
        &object,
        "multiselect",
        &JsValue::from_bool(request.multiselect),
    )?;
    set_js_prop(
        "selectFileOpen",
        &object,
        "filters",
        &filters_to_js("selectFileOpen", &request.filters)?,
    )?;
    Ok(object.into())
}

pub(super) fn save_file_request_to_js(request: &SaveFileDialogRequest) -> io::Result<JsValue> {
    let object = Object::new();
    if let Some(title) = &request.title {
        set_js_prop(
            "selectFileSave",
            &object,
            "title",
            &JsValue::from_str(title),
        )?;
    }
    if let Some(default_path) = &request.default_path {
        set_js_prop(
            "selectFileSave",
            &object,
            "defaultPath",
            &JsValue::from_str(&path_to_string(default_path)),
        )?;
    }
    set_js_prop(
        "selectFileSave",
        &object,
        "filters",
        &filters_to_js("selectFileSave", &request.filters)?,
    )?;
    Ok(object.into())
}

pub(super) fn parse_open_file_selection(
    value: JsValue,
) -> io::Result<Option<OpenFileDialogSelection>> {
    if value.is_null() || value.is_undefined() || value.as_bool() == Some(false) {
        return Ok(None);
    }
    if let Some(path) = value.as_string() {
        return Ok(Some(selection_from_paths(vec![path], None)?));
    }
    if Array::is_array(&value) {
        let paths = parse_string_array(&value, "selectFileOpen")?;
        return Ok(Some(selection_from_paths(paths, None)?));
    }
    if value.is_object() {
        let filter_index = optional_number_property("selectFileOpen", &value, "filterIndex")?;
        let paths = Reflect::get(&value, &JsValue::from_str("paths"))
            .ok()
            .filter(|paths| !paths.is_undefined() && !paths.is_null());
        if let Some(paths) = paths {
            if Array::is_array(&paths) {
                return Ok(Some(selection_from_paths(
                    parse_string_array(&paths, "selectFileOpen.paths")?,
                    filter_index,
                )?));
            }
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "selectFileOpen.paths must be an array of strings",
            ));
        }
        let path = Reflect::get(&value, &JsValue::from_str("path"))
            .ok()
            .and_then(|path| path.as_string());
        if let Some(path) = path {
            return Ok(Some(selection_from_paths(vec![path], filter_index)?));
        }
    }
    Err(io::Error::new(
        ErrorKind::InvalidData,
        "selectFileOpen must return null, false, a string path, an array of paths, or a selection object",
    ))
}

pub(super) fn parse_save_file_selection(
    value: JsValue,
) -> io::Result<Option<SaveFileDialogSelection>> {
    if value.is_null() || value.is_undefined() || value.as_bool() == Some(false) {
        return Ok(None);
    }
    if let Some(path) = value.as_string() {
        return Ok(Some(SaveFileDialogSelection {
            path: PathBuf::from(path),
            filter_index: None,
        }));
    }
    if value.is_object() {
        let filter_index = optional_number_property("selectFileSave", &value, "filterIndex")?;
        let path = Reflect::get(&value, &JsValue::from_str("path"))
            .ok()
            .and_then(|path| path.as_string());
        if let Some(path) = path {
            return Ok(Some(SaveFileDialogSelection {
                path: PathBuf::from(path),
                filter_index,
            }));
        }
    }
    Err(io::Error::new(
        ErrorKind::InvalidData,
        "selectFileSave must return null, false, a string path, or a selection object",
    ))
}

fn map_file_type(text: String) -> Option<FsFileType> {
    match text.as_str() {
        "file" => Some(FsFileType::File),
        "dir" | "directory" => Some(FsFileType::Directory),
        "symlink" => Some(FsFileType::Symlink),
        "other" => Some(FsFileType::Other),
        _ => Some(FsFileType::Unknown),
    }
}

pub(super) fn path_to_string(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

fn filters_to_js(op: &'static str, filters: &[crate::OpenFileDialogFilter]) -> io::Result<JsValue> {
    let js_filters = Array::new();
    for filter in filters {
        let filter_object = Object::new();
        let patterns = Array::new();
        for pattern in &filter.patterns {
            patterns.push(&JsValue::from_str(pattern));
        }
        set_js_prop(op, &filter_object, "patterns", &patterns.into())?;
        if let Some(description) = &filter.description {
            set_js_prop(
                op,
                &filter_object,
                "description",
                &JsValue::from_str(description),
            )?;
        }
        js_filters.push(&filter_object.into());
    }
    Ok(js_filters.into())
}

fn set_js_prop(op: &'static str, object: &Object, key: &str, value: &JsValue) -> io::Result<()> {
    let did_set = Reflect::set(object, &JsValue::from_str(key), value)
        .map_err(|err| map_js_error(op, err))?;
    if did_set {
        Ok(())
    } else {
        Err(io::Error::other(format!(
            "{op}: failed to set request property {key}"
        )))
    }
}

fn parse_string_array(value: &JsValue, context: &str) -> io::Result<Vec<String>> {
    let array = Array::from(value);
    let mut paths = Vec::with_capacity(array.length() as usize);
    for item in array.iter() {
        let Some(path) = item.as_string() else {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                format!("{context} must contain only strings"),
            ));
        };
        paths.push(path);
    }
    Ok(paths)
}

fn optional_number_property(
    op: &'static str,
    value: &JsValue,
    key: &str,
) -> io::Result<Option<usize>> {
    let property =
        Reflect::get(value, &JsValue::from_str(key)).map_err(|err| map_js_error(op, err))?;
    if property.is_undefined() || property.is_null() {
        return Ok(None);
    }
    let Some(number) = property.as_f64() else {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            format!("{op}.{key} must be a positive integer"),
        ));
    };
    if !number.is_finite() || number.fract() != 0.0 || number < 1.0 {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            format!("{op}.{key} must be a positive integer"),
        ));
    }
    Ok(Some(number as usize))
}

fn selection_from_paths(
    paths: Vec<String>,
    filter_index: Option<usize>,
) -> io::Result<OpenFileDialogSelection> {
    if paths.is_empty() {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            "selectFileOpen selection must include at least one path",
        ));
    }
    Ok(OpenFileDialogSelection {
        paths: paths.into_iter().map(PathBuf::from).collect(),
        filter_index,
    })
}
