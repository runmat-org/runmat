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
    fn text(s: &str) -> MatArray {
        let data: Vec<_> = s.encode_utf16().collect();
        MatArray {
            class: MatClass::Char,
            dims: vec![usize::from(!data.is_empty()), data.len()],
            data: MatData::Char { data },
        }
    }
    fn record<const N: usize>(fields: [(&str, MatArray); N]) -> MatArray {
        let (field_names, field_values) =
            fields.into_iter().map(|(n, v)| (n.to_owned(), v)).unzip();
        MatArray {
            class: MatClass::Struct,
            dims: vec![1, 1],
            data: MatData::Struct {
                field_names,
                field_values,
            },
        }
    }
    let handle = record([
        ("function", text(name)),
        ("type", text("simple")),
        ("file", text("")),
    ]);
    let envelope = record([
        ("matlabroot", text("")),
        ("separator", text("/")),
        ("sentinel", text("@")),
        ("function_handle", handle),
    ]);
    Some(MatArray {
        class: MatClass::Function,
        dims: vec![1, 1],
        data: MatData::Cell {
            elements: vec![envelope],
        },
    })
}

pub(super) fn decode(elements: &[MatArray]) -> Option<String> {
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
    let [record] = elements else { return None };
    let handle = field(record, "function_handle")?;
    if text(record, "sentinel")? != "@" || text(handle, "type")? != "simple" {
        return None;
    }
    let name = text(handle, "function")?;
    valid(&name).then_some(name)
}
