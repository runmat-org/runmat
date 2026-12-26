//! Shared MCOS class directory and string payloads for both MAT containers.
use super::format::{MatArray, MatClass, MatData};
use runmat_value::StringElement;

pub(crate) fn schema(name: &str) -> Option<&'static [&'static str]> {
    Some(match name {
        "string" | "timetable" | "function_handle_workspace" => &["any"],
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
pub(crate) fn class(data: &MatData) -> Option<&str> {
    match data {
        MatData::Strings { .. } => Some("string"),
        MatData::McosProject { name, class: 0, .. } => Some(name.as_str()),
        MatData::McosProperties { name, .. } => Some(name),
        _ => None,
    }
}

// Both writers traverse objects in workspace order. Resolve nested
// references only after the directory has assigned global class IDs.
pub(super) fn reference(id: u32, cid: u32) -> MatArray {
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
    let mut directory = Directory::default();
    let mut pending: Vec<_> = vars.iter_mut().rev().map(|v| &mut v.array).collect();
    while let Some(array) = pending.pop() {
        if matches!(&array.data, MatData::McosProject { .. }) {
            directory.marker(array)?;
            continue;
        }
        let data = &mut array.data;
        if let MatData::Cell { elements }
        | MatData::Struct {
            field_values: elements,
            ..
        } = data
        {
            pending.extend(elements.iter_mut().rev());
            continue;
        }
        if class(data).is_none() {
            continue;
        }
        let (id, _) = directory.add(data)?;
        let MatData::McosProperties { name, fields } = data else {
            continue;
        };
        let (nested, columns, end) = match *name {
            "table" => {
                let offset = fields.len().checked_sub(schema("table")?.len())?;
                let (nested, properties) = fields.split_at_mut(offset);
                (nested, std::slice::from_mut(properties.first_mut()?), id)
            }
            "timetable" => {
                let [nested @ .., axis, record] = fields.as_mut_slice() else {
                    return None;
                };
                let cid = directory
                    .classes
                    .iter()
                    .position(|n| Some(n.as_str()) == class(&axis.data))?
                    as u32
                    + 1;
                let MatData::Struct {
                    field_names,
                    field_values,
                } = &mut record.data
                else {
                    return None;
                };
                let i = field_names.iter().position(|n| n == "rowTimes")?;
                let axis_id = id.checked_sub(1)?;
                *field_values.get_mut(i)? = reference(axis_id, cid);
                let i = field_names.iter().position(|n| n == "data")?;
                (
                    nested,
                    std::slice::from_mut(field_values.get_mut(i)?),
                    axis_id,
                )
            }
            "dictionary" => {
                let (record, nested) = fields.split_last_mut()?;
                let MatData::Struct { field_values, .. } = &mut record.data else {
                    return None;
                };
                (nested, field_values.as_mut_slice(), id)
            }
            _ => continue,
        };
        if nested.is_empty() {
            continue;
        }
        let cid = directory.classes.iter().position(|n| n == "string")? as u32 + 1;
        let mut next = end.checked_sub(u32::try_from(nested.len()).ok()?)?;
        for column in columns {
            let items = match &mut column.data {
                MatData::Cell { elements } => elements.as_mut_slice(),
                _ => std::slice::from_mut(column),
            };
            for item in items {
                if matches!(item.data, MatData::McosReference { name: "string", .. }) {
                    *item = reference(next, cid);
                    next = next.checked_add(1)?;
                }
            }
        }
        if next != end {
            return None;
        }
    }
    Some(())
}

/// Preserve only property snapshots. A custom saveobj payload has its
/// own restoration protocol and must never be interpreted as properties.
pub(super) fn prepare_project(
    array: &mut MatArray,
    objects: Vec<u32>,
    fresh: Vec<bool>,
) -> Option<()> {
    let MatData::Object {
        class_name,
        field_values,
        ..
    } = &mut array.data
    else {
        return None;
    };
    let n = objects.len();
    if field_values.len() != n.checked_mul(2)? || fresh.len() != n {
        return None;
    }
    // Leave empty classes on the legacy writer until their defaults can
    // be represented without inventing a property.
    if field_values[n..]
        .iter()
        .any(|item| matches!(&item.data,MatData::Struct{field_names,..} if field_names.is_empty()))
    {
        return Some(());
    }
    let mut elements = Vec::new();
    for (item, keep) in field_values.drain(n..).zip(fresh) {
        if !matches!(item.data, MatData::Struct { .. }) {
            return None;
        }
        if keep {
            elements.push(item);
        }
    }
    array.data = MatData::McosProject {
        name: std::mem::take(class_name),
        class: 0,
        objects,
        payload: Some(std::sync::Arc::new(MatArray {
            class: MatClass::Cell,
            dims: vec![elements.len(), 1],
            data: MatData::Cell { elements },
        })),
    };
    Some(())
}

fn project_fields(data: Option<&MatArray>) -> Option<&[MatArray]> {
    match &data?.data {
        MatData::Cell { elements } => Some(elements),
        _ => None,
    }
}

pub(crate) fn fields(data: &MatData) -> Option<impl Iterator<Item = &MatArray>> {
    let fields = match data {
        MatData::McosProperties { fields, .. } => fields.as_slice(),
        MatData::McosProject { payload, .. } => project_fields(payload.as_deref())?,
        _ => return None,
    };
    Some(
        fields
            .iter()
            .flat_map(move |field| match (&field.data, data) {
                (MatData::Struct { field_values, .. }, MatData::McosProject { .. }) => {
                    field_values.as_slice()
                }
                (MatData::McosProperties { fields, .. }, _) => fields.as_slice(),
                _ => std::slice::from_ref(field),
            }),
    )
}

#[derive(Default)]
pub(crate) struct Directory {
    classes: Vec<String>,
    names: Vec<String>,
    aliases: std::collections::HashMap<u32, (u32, u32)>,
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
    fn intern(names: &mut Vec<String>, key: &str) -> u32 {
        if let Some(pos) = names.iter().position(|s| *s == key) {
            return pos as u32 + 1;
        }
        names.push(key.to_owned());
        names.len() as u32
    }

    pub fn add(&mut self, data: &MatData) -> Option<(u32, u32)> {
        let name = class(data)?;
        let keys = schema(name)?;
        if let MatData::McosProperties { fields, .. } = data {
            if matches!(name, "dictionary" | "table" | "timetable") {
                let tail = keys.len() + usize::from(name == "timetable");
                let children = fields.get(..fields.len().checked_sub(tail)?)?;
                for child in children {
                    if !matches!(&child.data,MatData::McosProperties{name:"string",fields} if fields.len()==1)
                    {
                        return None;
                    }
                    self.add(&child.data)?;
                }
                if name == "timetable" {
                    let [.., axis, _] = fields.as_slice() else {
                        return None;
                    };
                    if !matches!(class(&axis.data)?, "datetime" | "duration") {
                        return None;
                    }
                    self.add(&axis.data)?;
                }
            } else if fields.len() != keys.len() {
                return None;
            }
        }
        self.record(name, keys.iter().copied())
    }

    fn record<'a>(
        &mut self,
        name: &str,
        keys: impl ExactSizeIterator<Item = &'a str>,
    ) -> Option<(u32, u32)> {
        let cid = Self::intern(&mut self.classes, name);
        let id = u32::try_from(self.objects.len() / 6).ok()?.checked_add(1)?;
        let regular = usize::from(!matches!(
            name,
            "string" | "timetable" | "function_handle_workspace"
        ));
        let record = if regular == 1 {
            &mut self.regular
        } else {
            &mut self.saved
        };
        self.counts[regular] = self.counts[regular].checked_add(1)?;
        record.push(keys.len() as u32);
        for key in keys {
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

    /// Allocate one global ID per object. Local alias numbers are scoped
    /// to one save and never contain a process address or GC identifier.
    pub fn marker(&mut self, array: &MatArray) -> Option<Vec<u32>> {
        let MatData::McosProject {
            name,
            class: 0,
            objects,
            payload,
        } = &array.data
        else {
            let (id, cid) = self.add(&array.data)?;
            return Some(vec![0xdd000000, 2, 1, 1, id, cid]);
        };
        if objects.is_empty()
            || !(2..=32).contains(&array.dims.len())
            || array
                .dims
                .iter()
                .try_fold(1usize, |a, b| a.checked_mul(*b))?
                != objects.len()
        {
            return None;
        }
        let mut words = vec![0xdd000000, array.dims.len() as u32];
        for dim in &array.dims {
            words.push(u32::try_from(*dim).ok()?);
        }
        let mut class = None;
        let mut entries = project_fields(payload.as_deref())?.iter();
        for &alias in objects {
            let (id, cid) = if let Some(&prior) = self.aliases.get(&alias) {
                prior
            } else {
                let MatData::Struct {
                    field_names,
                    field_values,
                } = &entries.next()?.data
                else {
                    return None;
                };
                if field_names.is_empty() || field_names.len() != field_values.len() {
                    return None;
                }
                let pair = self.record(name, field_names.iter().map(String::as_str))?;
                if alias != 0 {
                    self.aliases.insert(alias, pair);
                }
                pair
            };
            if self.classes.get(cid as usize - 1)? != name || class.is_some_and(|n| n != cid) {
                return None;
            }
            class = Some(cid);
            words.push(id);
        }
        if entries.next().is_some() {
            return None;
        }
        words.push(class?);
        Some(words)
    }

    pub fn metadata(&self) -> Option<Vec<u8>> {
        let mut bytes = vec![0u8; 40];
        for name in &self.names {
            bytes.extend(name.as_bytes());
            bytes.push(0);
        }
        while !bytes.len().is_multiple_of(8) {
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

// Assign IDs in the same field-major order as bind_references. Level-5
// emits structure arrays element-first, so look up each immutable node by
// identity. The workspace remains borrowed for the lifetime of this plan.
pub(crate) struct ObjectDirectory<'a> {
    pub directory: Directory,
    pub objects: Vec<&'a MatArray>,
    markers: std::collections::HashMap<*const MatArray, Vec<u32>>,
}

impl<'a> ObjectDirectory<'a> {
    pub fn plan(vars: impl DoubleEndedIterator<Item = &'a MatArray>) -> Option<Self> {
        let mut directory = Directory::default();
        let mut markers = std::collections::HashMap::new();
        let mut objects = Vec::new();
        let mut pending: Vec<_> = vars.rev().collect();
        while let Some(array) = pending.pop() {
            if let MatData::Cell { elements }
            | MatData::Struct {
                field_values: elements,
                ..
            } = &array.data
            {
                pending.extend(elements.iter().rev());
            } else if class(&array.data).is_some() {
                markers.insert(std::ptr::from_ref(array), directory.marker(array)?);
                objects.push(array);
            }
        }
        Some(Self {
            directory,
            objects,
            markers,
        })
    }

    pub fn words(&self, array: &MatArray) -> Option<&[u32]> {
        self.markers
            .get(&std::ptr::from_ref(array))
            .map(Vec::as_slice)
    }
}
