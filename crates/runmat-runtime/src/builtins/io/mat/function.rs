//! Simple function references are data. Resolve the name only on a later call.
//! Neither the saved machine path nor serialized code can select a source file.
use super::format::{MatArray, MatClass, MatData};

fn valid(name: &str) -> bool {
    name.split('.').all(|part| {
        let mut chars = part.chars();
        chars.next().is_some_and(char::is_alphabetic)
            && chars.all(|c| c == '_' || c.is_alphanumeric())
    })
}

pub(super) fn encode(name: &str) -> Option<MatArray> {
    if !valid(name) {
        return None;
    }
    let handle = record([
        ("function", chars(name)),
        ("type", chars("simple")),
        ("file", chars("")),
    ]);
    Some(envelope(handle))
}

fn chars(s: &str) -> MatArray {
    let data: Vec<_> = s.encode_utf16().collect();
    MatArray {
        class: MatClass::Char,
        dims: vec![usize::from(!data.is_empty()), data.len()],
        data: MatData::Char { data },
    }
}
fn record<'a>(fields: impl IntoIterator<Item = (&'a str, MatArray)>) -> MatArray {
    let (field_names, field_values) = fields.into_iter().map(|(n, v)| (n.to_owned(), v)).unzip();
    MatArray {
        class: MatClass::Struct,
        dims: vec![1, 1],
        data: MatData::Struct {
            field_names,
            field_values,
        },
    }
}

fn envelope(handle: MatArray) -> MatArray {
    let envelope = record([
        ("matlabroot", chars("")),
        ("separator", chars("/")),
        ("sentinel", chars("@")),
        ("function_handle", handle),
    ]);
    MatArray {
        class: MatClass::Function,
        dims: vec![1, 1],
        data: MatData::Cell {
            elements: vec![envelope],
        },
    }
}

pub(super) fn encode_anonymous(
    source: &str,
    names: &[String],
    values: Vec<MatArray>,
) -> Option<MatArray> {
    if !source.starts_with("@(")
        || names.len() != values.len()
        || names.iter().any(|n| n.contains('.') || !valid(n))
        || !values.iter().all(plain)
    {
        return None;
    }
    let bindings = record(names.iter().map(String::as_str).zip(values));
    let frame = MatArray {
        class: MatClass::Cell,
        dims: vec![2, 1],
        data: MatData::Cell {
            elements: vec![super::strings::reference(0, 1), bindings],
        },
    };
    let workspace = MatArray {
        class: MatClass::Object,
        dims: vec![1, 1],
        data: MatData::McosProperties {
            name: "function_handle_workspace",
            fields: vec![frame],
        },
    };
    Some(envelope(record([
        ("function", chars(&format!("sf%0{source}"))),
        ("type", chars("anonymous")),
        ("file", chars("")),
        ("workspace", workspace),
    ])))
}

pub(crate) fn workspace(array: &MatArray) -> Option<&MatArray> {
    if array.class != MatClass::Function {
        return None;
    }
    let MatData::Cell { elements } = &array.data else {
        return None;
    };
    let [envelope] = elements.as_slice() else {
        return None;
    };
    field(field(envelope, "function_handle")?, "workspace")
}

pub(crate) fn workspace_mut(array: &mut MatArray) -> Option<&mut MatArray> {
    if array.class != MatClass::Function {
        return None;
    }
    let MatData::Cell { elements } = &mut array.data else {
        return None;
    };
    let [mut_ref] = elements.as_mut_slice() else {
        return None;
    };
    let mut target = mut_ref;
    for key in ["function_handle", "workspace"] {
        let MatData::Struct {
            field_names,
            field_values,
        } = &mut target.data
        else {
            return None;
        };
        target = field_values.get_mut(field_names.iter().position(|s| s == key)?)?;
    }
    Some(target)
}
fn field<'a>(a: &'a MatArray, key: &str) -> Option<&'a MatArray> {
    let MatData::Struct {
        field_names,
        field_values,
    } = &a.data
    else {
        return None;
    };
    if a.dims != [1, 1] || field_names.len() != field_values.len() {
        return None;
    }
    let mut matches = field_names
        .iter()
        .enumerate()
        .filter(|(_, name)| name.as_str() == key);
    let (i, _) = matches.next()?;
    if matches.next().is_some() {
        return None;
    }
    field_values.get(i)
}
fn text(a: &MatArray, key: &str) -> Option<String> {
    let v = field(a, key)?;
    let MatData::Char { data } = &v.data else {
        return None;
    };
    if v.dims != [1, data.len()] {
        return None;
    }
    String::from_utf16(data).ok()
}
pub(super) fn decode(elements: &[MatArray]) -> Option<String> {
    let [record] = elements else { return None };
    let handle = field(record, "function_handle")?;
    if text(record, "sentinel")? != "@" || text(handle, "type")? != "simple" {
        return None;
    }
    let name = text(handle, "function")?;
    valid(&name).then_some(name)
}

/// Read only a single lexical frame. The leading zero object ID terminates
/// the parent chain. A nonzero ID requires resolving another workspace.
pub(super) fn anonymous(elements: &[MatArray]) -> Option<(String, Vec<(String, MatArray)>)> {
    let (expression, names, values) = anonymous_parts(elements)?;
    Some((
        expression,
        names.iter().cloned().zip(values.iter().cloned()).collect(),
    ))
}

pub(super) fn anonymous_parts(elements: &[MatArray]) -> Option<(String, &[String], &[MatArray])> {
    let [record] = elements else { return None };
    let handle = field(record, "function_handle")?;
    if text(record, "sentinel")? != "@" || text(handle, "type")? != "anonymous" {
        return None;
    }
    let source = text(handle, "function")?;
    let expression = source.strip_prefix("sf%0").unwrap_or(&source);
    if !expression.starts_with("@(") {
        return None;
    }
    let MatData::McosProperties {
        name: "function_handle_workspace",
        fields,
    } = &field(handle, "workspace")?.data
    else {
        return None;
    };
    let [frame] = fields.as_slice() else {
        return None;
    };
    let MatData::Cell { elements } = &frame.data else {
        return None;
    };
    let [parent, bindings] = elements.as_slice() else {
        return None;
    };
    let MatData::Numeric {
        real: runmat_value::NumericStorage::U32(words),
        imag: None,
    } = &parent.data
    else {
        return None;
    };
    if frame.dims != [2, 1]
        || parent.dims != [6, 1]
        || words.as_slice() != [0xdd000000, 2, 1, 1, 0, 1]
        || bindings.dims != [1, 1]
    {
        return None;
    }
    let MatData::Struct {
        field_names,
        field_values,
    } = &bindings.data
    else {
        return None;
    };
    let mut seen = std::collections::HashSet::new();
    if field_names.len() != field_values.len()
        || field_names
            .iter()
            .any(|name| name.contains('.') || !valid(name) || !seen.insert(name))
    {
        return None;
    }
    // Reject objects and nested functions before invoking any restoration hooks.
    if !field_values.iter().all(plain) {
        return None;
    }
    Some((expression.to_owned(), field_names, field_values))
}

fn plain(a: &MatArray) -> bool {
    match &a.data {
        MatData::Numeric { .. } | MatData::Logical { .. } | MatData::Char { .. } => true,
        MatData::Cell { elements } => a.class == MatClass::Cell && elements.iter().all(plain),
        MatData::Struct { field_values, .. } => field_values.iter().all(plain),
        _ => false,
    }
}
