//! Shared MCOS class directory and string payloads for both MAT containers.
use super::format::{MatArray, MatClass, MatData};
use runmat_value::StringElement;

pub(crate) fn schema(name: &str) -> Option<&'static [&'static str]> {
    Some(match name {
        "string" | "timetable" => &["any"],
        "dictionary" => &["data"],
        "containers.Map" => &["serialization"],
        "table" => &[
            "data", "varnames", "nrows", "nvars", "rownames", "ndims", "props",
        ],
        "categorical" => &["categoryNames", "codes", "isOrdinal", "isProtected"],
        "duration" => &["millis", "fmt"],
        "datetime" => &["data", "tz", "fmt"],
        _ => return None,
    })
}
pub(crate) fn class(data: &MatData) -> Option<&'static str> {
    match data {
        MatData::Strings { .. } => Some("string"),
        MatData::McosProperties { name, .. } => Some(name),
        _ => None,
    }
}

// Both writers traverse objects in workspace order. Resolve nested
// references only after the directory has assigned global class IDs.
fn reference(id: u32, cid: u32) -> MatArray {
    MatArray {
        class: MatClass::UInt32,
        dims: vec![6, 1],
        data: MatData::Numeric {
            real: runmat_value::NumericStorage::U32(vec![0xdd000000, 2, 1, 1, id, cid]),
            imag: None,
        },
    }
}
pub(super) fn bind_references(vars: &mut [super::encoding::MatVar]) -> Option<()> {
    if !vars
        .iter()
        .any(|v| matches!(class(&v.array.data), Some("timetable" | "dictionary")))
    {
        return Some(());
    }
    let mut directory = Directory::default();
    for var in vars {
        let data = &mut var.array.data;
        if class(data).is_none() {
            continue;
        }
        let (id, _) = directory.add(data)?;
        if let MatData::McosProperties {
            name: "timetable",
            fields,
        } = data
        {
            let [axis, record] = fields.as_mut_slice() else {
                return None;
            };
            let cid = directory
                .classes
                .iter()
                .position(|&name| Some(name) == class(&axis.data))? as u32
                + 1;
            let MatData::Struct {
                field_names,
                field_values,
            } = &mut record.data
            else {
                return None;
            };
            let i = field_names.iter().position(|name| name == "rowTimes")?;
            *field_values.get_mut(i)? = reference(id.checked_sub(1)?, cid);
        } else if let MatData::McosProperties {
            name: "dictionary",
            fields,
        } = data
        {
            let (record, nested) = fields.split_last_mut()?;
            if nested.is_empty() {
                continue;
            }
            let cid = directory.classes.iter().position(|&n| n == "string")? as u32 + 1;
            let mut next = id.checked_sub(u32::try_from(nested.len()).ok()?)?;
            let mut bind = |a: &mut MatArray| -> Option<()> {
                if matches!(a.data, MatData::McosReference { name: "string", .. }) {
                    *a = reference(next, cid);
                    next = next.checked_add(1)?;
                }
                Some(())
            };
            let MatData::Struct { field_values, .. } = &mut record.data else {
                return None;
            };
            for column in field_values {
                if let MatData::Cell { elements } = &mut column.data {
                    for item in elements {
                        bind(item)?;
                    }
                } else {
                    bind(column)?;
                }
            }
            if next != id {
                return None;
            }
        }
    }
    Some(())
}

pub(crate) fn payload_fields(fields: &[MatArray]) -> impl Iterator<Item = &MatArray> {
    fields.iter().flat_map(|field| match &field.data {
        MatData::McosProperties { fields, .. } => fields.as_slice(),
        _ => std::slice::from_ref(field),
    })
}

#[derive(Default)]
pub(crate) struct Directory {
    classes: Vec<&'static str>,
    names: Vec<&'static str>,
    objects: Vec<u32>,
    saved: Vec<u32>,
    regular: Vec<u32>,
    counts: [u32; 2],
    pub payloads: u32,
}

impl Directory {
    pub fn width(&self) -> u32 {
        self.classes.len() as u32 + 1
    }

    // Tokens and IDs start at one. Payload references start at zero.
    fn intern(names: &mut Vec<&'static str>, key: &'static str) -> u32 {
        if let Some(pos) = names.iter().position(|s| *s == key) {
            return pos as u32 + 1;
        }
        names.push(key);
        names.len() as u32
    }

    pub fn add(&mut self, data: &MatData) -> Option<(u32, u32)> {
        let name = class(data)?;
        let keys = schema(name)?;
        if let MatData::McosProperties { fields, .. } = data {
            if name == "dictionary" {
                let (_, children) = fields.split_last()?;
                for child in children {
                    if !matches!(&child.data,MatData::McosProperties{name:"string",fields} if fields.len()==1)
                    {
                        return None;
                    }
                    self.add(&child.data)?;
                }
            } else if name == "timetable" {
                let [axis, _] = fields.as_slice() else {
                    return None;
                };
                if !matches!(class(&axis.data)?, "datetime" | "duration") {
                    return None;
                }
                self.add(&axis.data)?;
            } else if fields.len() != keys.len() {
                return None;
            }
        }
        let cid = Self::intern(&mut self.classes, name);
        let id = u32::try_from(self.objects.len() / 6).ok()?.checked_add(1)?;
        let regular = usize::from(!matches!(name, "string" | "timetable"));
        let record = if regular == 1 {
            &mut self.regular
        } else {
            &mut self.saved
        };
        self.counts[regular] = self.counts[regular].checked_add(1)?;
        record.push(keys.len() as u32);
        for &key in keys {
            record.extend([Self::intern(&mut self.names, key), 1, self.payloads]);
            self.payloads = self.payloads.checked_add(1)?;
        }
        if record.len() % 2 != 0 {
            record.push(0)
        }
        if let Some((namespace, class)) = name.rsplit_once('.') {
            Self::intern(&mut self.names, class);
            Self::intern(&mut self.names, namespace);
        } else {
            Self::intern(&mut self.names, name);
        }
        let mut object = [cid, 0, 0, 0, 0, id];
        object[3 + regular] = self.counts[regular];
        self.objects.extend(object);
        Some((id, cid))
    }

    pub fn metadata(&self) -> Option<Vec<u8>> {
        let mut bytes = vec![0u8; 40];
        for name in &self.names {
            bytes.extend(name.as_bytes());
            bytes.push(0);
        }
        while bytes.len() % 8 != 0 {
            bytes.push(0);
        }
        let mut offsets = vec![4, self.names.len() as u32];
        fn section(bytes: &mut Vec<u8>, offsets: &mut Vec<u32>, words: &[u32]) -> Option<()> {
            offsets.push(u32::try_from(bytes.len()).ok()?);
            bytes.extend(words.iter().flat_map(|w| w.to_le_bytes()));
            Some(())
        }
        section(&mut bytes, &mut offsets, &[0; 4])?;
        for name in &self.classes {
            let token = |field: &str| {
                self.names
                    .iter()
                    .position(|v| *v == field)
                    .map(|i| i as u32 + 1)
            };
            let (namespace, token) = if let Some((namespace, class)) = name.rsplit_once('.') {
                (token(namespace)?, token(class)?)
            } else {
                (0, token(name)?)
            };
            bytes.extend(
                [namespace, token, 0, 0]
                    .into_iter()
                    .flat_map(u32::to_le_bytes),
            );
        }
        section(&mut bytes, &mut offsets, &[])?;
        if !self.saved.is_empty() {
            bytes.extend([0; 8]);
            bytes.extend(self.saved.iter().flat_map(|x| x.to_le_bytes()));
        }
        section(&mut bytes, &mut offsets, &[0; 6])?;
        bytes.extend(self.objects.iter().flat_map(|x| x.to_le_bytes()));
        section(&mut bytes, &mut offsets, &[0; 2])?;
        bytes.extend(self.regular.iter().flat_map(|x| x.to_le_bytes()));
        section(&mut bytes, &mut offsets, &[0; 2])?;
        bytes.resize(bytes.len().checked_add(self.objects.len() / 6 * 8)?, 0);
        section(&mut bytes, &mut offsets, &[])?;
        section(&mut bytes, &mut offsets, &[0; 2])?;
        section(&mut bytes, &mut offsets, &[])?;
        for (target, word) in bytes[..40].chunks_exact_mut(4).zip(offsets) {
            target.copy_from_slice(&word.to_le_bytes());
        }
        Some(bytes)
    }
}
pub(crate) fn payload<'a>(
    dims: &'a [usize],
    values: &'a [StringElement],
) -> impl Iterator<Item = u64> + 'a {
    let lengths = values.iter().map(|value| {
        value
            .as_str()
            .map_or(u64::MAX, |s| s.encode_utf16().count() as u64)
    });
    let mut units = values
        .iter()
        .filter_map(StringElement::as_str)
        .flat_map(str::encode_utf16);
    let packed = std::iter::from_fn(move || {
        let mut word = u64::from(units.next()?);
        for shift in [16, 32, 48] {
            word |= u64::from(units.next().unwrap_or(0)) << shift
        }
        Some(word)
    });
    [1, dims.len() as u64]
        .into_iter()
        .chain(dims.iter().map(|d| *d as u64))
        .chain(lengths)
        .chain(packed)
}
