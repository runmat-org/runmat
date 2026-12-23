//! MAT-file version 7.3: MATLAB arrays stored in an HDF5 file.
//!
//! Layout written and read here:
//! - a 512-byte user block whose first 128 bytes are the MAT text header
//!   (`MATLAB 7.3 MAT-file ...`, version 0x0200, `IM` endian marker);
//! - one root member per variable, with a `MATLAB_class` attribute;
//! - arrays stored with their dimensions reversed, so MATLAB's column-major
//!   data is HDF5's row-major data unchanged;
//! - `char` as uint16 and `logical` as uint8 with `MATLAB_int_decode`;
//! - empty arrays as a uint64 vector of their dimensions with `MATLAB_empty`;
//! - complex numbers as a compound of `real` and `imag`;
//! - cells, and the fields of struct arrays, as object references into the
//!   `#refs#` group; scalar structs as groups with `MATLAB_fields`;
//! - sparse matrices as groups with `MATLAB_sparse` and `data`, `ir`, `jc`.

use crate::builtins::io::mat::format::{MatArray, MatClass, MatData};
use hdf5::types::{FixedAscii, TypeDescriptor, VarLenArray};
use hdf5::{Dataset, File, Group, Location, ObjectReference1, ReferencedObject};
use runmat_value::NumericStorage;
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;

const USER_BLOCK: u64 = 512;
// Bound the in-memory conversion buffer for qualified class names. The
// on-disk attribute has exactly the width of the unpadded ASCII name.
type ClassName = FixedAscii<1024>;
const REFS: &str = "#refs#";

type Result<T> = std::result::Result<T, String>;

fn h5(context: &str) -> impl Fn(hdf5::Error) -> String + '_ {
    move |error| format!("{context}: {error}")
}

#[derive(hdf5::H5Type, Clone, Copy)]
#[repr(C)]
struct Complex64 {
    real: f64,
    imag: f64,
}

#[derive(hdf5::H5Type, Clone, Copy)]
#[repr(C)]
struct Complex32 {
    real: f32,
    imag: f32,
}

/// The MAT text header placed at the start of the user block.
pub(crate) fn header(platform: &str, created: &str) -> [u8; 128] {
    let mut header = [b' '; 128];
    let text = format!(
        "MATLAB 7.3 MAT-file, Platform: {platform}, Created on: {created} HDF5 schema 1.00 ."
    );
    let length = text.len().min(116);
    header[..length].copy_from_slice(&text.as_bytes()[..length]);
    header[116..124].fill(0);
    header[124..126].copy_from_slice(&0x0200u16.to_le_bytes());
    header[126..128].copy_from_slice(b"IM");
    header
}

fn class_name(class: MatClass) -> Result<&'static str> {
    Ok(match class {
        MatClass::Double => "double",
        MatClass::Single => "single",
        MatClass::Int8 => "int8",
        MatClass::UInt8 => "uint8",
        MatClass::Int16 => "int16",
        MatClass::UInt16 => "uint16",
        MatClass::Int32 => "int32",
        MatClass::UInt32 => "uint32",
        MatClass::Int64 => "int64",
        MatClass::UInt64 => "uint64",
        MatClass::Logical => "logical",
        MatClass::Char => "char",
        MatClass::Cell => "cell",
        MatClass::Function => "function_handle",
        MatClass::Struct => "struct",
        MatClass::Object | MatClass::Sparse => {
            return Err("objects are not written to version 7.3 MAT-files".into())
        }
    })
}

fn class_from_name(name: &str) -> Result<MatClass> {
    Ok(match name {
        "double" => MatClass::Double,
        "single" => MatClass::Single,
        "int8" => MatClass::Int8,
        "uint8" => MatClass::UInt8,
        "int16" => MatClass::Int16,
        "uint16" => MatClass::UInt16,
        "int32" => MatClass::Int32,
        "uint32" => MatClass::UInt32,
        "int64" => MatClass::Int64,
        "uint64" => MatClass::UInt64,
        "logical" => MatClass::Logical,
        "char" => MatClass::Char,
        "cell" => MatClass::Cell,
        "struct" => MatClass::Struct,
        other => {
            return Err(format!(
                "MATLAB class '{other}' is not supported in version 7.3 files"
            ))
        }
    })
}

fn write_class(location: &Location, name: &str) -> Result<()> {
    if name.is_empty() || name.as_bytes().contains(&0) {
        return Err("invalid MATLAB_class name".into());
    }
    let value =
        ClassName::from_ascii(name.as_bytes()).map_err(|error| format!("MATLAB_class: {error}"))?;
    location
        .new_attr_builder()
        .empty_as(&TypeDescriptor::FixedAscii(name.len()))
        .create("MATLAB_class")
        .and_then(|attribute| attribute.write_scalar(&value))
        .map_err(h5("MATLAB_class"))
}

fn write_scalar_attr<T: hdf5::H5Type>(location: &Location, name: &str, value: T) -> Result<()> {
    location
        .new_attr::<T>()
        .create(name)
        .and_then(|attribute| attribute.write_scalar(&value))
        .map_err(h5(name))
}

fn write_fields(location: &Location, names: &[String]) -> Result<()> {
    let values = names
        .iter()
        .map(|name| {
            let letters = name
                .bytes()
                .map(|byte| FixedAscii::<1>::from_ascii(&[byte]))
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(|error| format!("MATLAB_fields: {error}"))?;
            Ok(VarLenArray::from_slice(&letters))
        })
        .collect::<Result<Vec<_>>>()?;
    location
        .new_attr::<VarLenArray<FixedAscii<1>>>()
        .shape([values.len()])
        .create("MATLAB_fields")
        .and_then(|attribute| attribute.write_raw(&values))
        .map_err(h5("MATLAB_fields"))
}

fn hdf5_shape(dims: &[usize]) -> Vec<usize> {
    dims.iter().rev().copied().collect()
}

fn matlab_dims(shape: &[usize]) -> Vec<usize> {
    let mut dims: Vec<usize> = shape.iter().rev().copied().collect();
    while dims.len() < 2 {
        dims.push(1);
    }
    dims
}

struct Writer {
    file: File,
    refs: Option<Group>,
    next_ref: usize,
    workspace_parent: Option<Group>,
}

impl Writer {
    fn refs(&mut self) -> Result<Group> {
        if self.refs.is_none() {
            self.refs = Some(self.file.create_group(REFS).map_err(h5(REFS))?);
        }
        Ok(self.refs.clone().expect("created #refs# group"))
    }

    /// Write `array` into `#refs#` and return an object reference to it.
    fn reference(&mut self, array: &MatArray) -> Result<ObjectReference1> {
        let refs = self.refs()?;
        let mut index = self.next_ref;
        self.next_ref += 1;
        let mut name = String::new();
        loop {
            name.insert(0, char::from(b'a' + (index % 26) as u8));
            index /= 26;
            if index == 0 {
                break;
            }
            index -= 1;
        }
        self.array(&refs, &name, array)?;
        refs.reference::<ObjectReference1>(&name)
            .map_err(h5("object reference"))
    }

    fn references(
        &mut self,
        parent: &Group,
        name: &str,
        dims: &[usize],
        elements: &[&MatArray],
    ) -> Result<Dataset> {
        let references = elements
            .iter()
            .map(|element| self.reference(element))
            .collect::<Result<Vec<_>>>()?;
        let dataset = parent
            .new_dataset::<ObjectReference1>()
            .shape(hdf5_shape(dims))
            .create(name)
            .map_err(h5(name))?;
        dataset.write_raw(&references).map_err(h5(name))?;
        Ok(dataset)
    }

    fn empty(&self, parent: &Group, name: &str, dims: &[usize], class: &str) -> Result<Dataset> {
        let values = dims.iter().map(|&dim| dim as u64).collect::<Vec<_>>();
        let dataset = parent
            .new_dataset::<u64>()
            .shape([values.len()])
            .create(name)
            .map_err(h5(name))?;
        dataset.write_raw(&values).map_err(h5(name))?;
        write_class(&dataset, class)?;
        write_scalar_attr(&dataset, "MATLAB_empty", 1u8)?;
        Ok(dataset)
    }

    fn array(&mut self, parent: &Group, name: &str, array: &MatArray) -> Result<()> {
        let count = array.dims.iter().product::<usize>();
        let is_handle = array.class == MatClass::Function;
        let array = if is_handle {
            let MatData::Cell { elements } = &array.data else {
                return Err("invalid function record".into());
            };
            let [record] = elements.as_slice() else {
                return Err("expected one function record".into());
            };
            record
        } else {
            array
        };
        match &array.data {
            MatData::Numeric { real, imag } => {
                let class = class_name(array.class)?;
                if count == 0 {
                    self.empty(parent, name, &array.dims, class)?;
                    return Ok(());
                }
                let dataset = numeric_dataset(parent, name, &array.dims, real, imag.as_ref())?;
                write_class(&dataset, class)
            }
            MatData::Logical { data } => {
                if count == 0 {
                    let dataset = self.empty(parent, name, &array.dims, "logical")?;
                    return write_scalar_attr(&dataset, "MATLAB_int_decode", 1i32);
                }
                let dataset = typed(parent, name, &array.dims, data)?;
                write_class(&dataset, "logical")?;
                write_scalar_attr(&dataset, "MATLAB_int_decode", 1i32)
            }
            MatData::Char { data } | MatData::StringRow { data } => {
                let dataset = if count == 0 {
                    self.empty(parent, name, &array.dims, "char")?
                } else {
                    let dataset = typed(parent, name, &array.dims, data)?;
                    write_class(&dataset, "char")?;
                    dataset
                };
                if matches!(array.data, MatData::StringRow { .. }) {
                    write_scalar_attr(&dataset, "RunMat_string_row", 1u8)?;
                }
                write_scalar_attr(&dataset, "MATLAB_int_decode", 2i32)
            }
            MatData::Cell { elements } => {
                if count == 0 {
                    self.empty(parent, name, &array.dims, "cell")?;
                    return Ok(());
                }
                let elements = elements.iter().collect::<Vec<_>>();
                let dataset = self.references(parent, name, &array.dims, &elements)?;
                write_class(&dataset, "cell")
            }
            MatData::Struct {
                field_names,
                field_values,
            } => {
                // A fieldless group has no member from which a reader can
                // recover the array dimensions, even for a scalar struct.
                if field_names.is_empty() {
                    self.empty(parent, name, &array.dims, "struct")?;
                    return Ok(());
                }
                if count == 0 {
                    let dataset = self.empty(parent, name, &array.dims, "struct")?;
                    return write_fields(&dataset, field_names);
                }
                let group = parent.create_group(name).map_err(h5(name))?;
                if is_handle {
                    write_class(&group, "function_handle")?;
                    write_scalar_attr(&group, "MATLAB_object_decode", 1i32)?;
                } else {
                    write_class(&group, "struct")?;
                }
                write_fields(&group, field_names)?;
                let scalar = array.dims.iter().all(|&dim| dim == 1);
                for (field_index, field) in field_names.iter().enumerate() {
                    // Struct values are field-major: field f, element e at f * count + e.
                    let values = &field_values[field_index * count..(field_index + 1) * count];
                    if scalar
                        && field == "workspace"
                        && matches!(
                            &values[0].data,
                            MatData::McosProperties {
                                name: "function_handle_workspace",
                                ..
                            }
                        )
                    {
                        if self.workspace_parent.replace(group.clone()).is_some() {
                            return Err("duplicate function workspace".into());
                        }
                    } else if scalar {
                        self.array(&group, field, &values[0])?;
                    } else {
                        let values = values.iter().collect::<Vec<_>>();
                        self.references(&group, field, &array.dims, &values)?;
                    }
                }
                Ok(())
            }
            MatData::Sparse {
                rows,
                col_ptrs,
                row_indices,
                values,
                logical,
                ..
            } => {
                let group = parent.create_group(name).map_err(h5(name))?;
                write_class(&group, if *logical { "logical" } else { "double" })?;
                write_scalar_attr(&group, "MATLAB_sparse", *rows as u64)?;
                let jc = col_ptrs
                    .iter()
                    .map(|&value| value as u64)
                    .collect::<Vec<_>>();
                typed(&group, "jc", &[jc.len()], &jc)?;
                if !row_indices.is_empty() {
                    let ir = row_indices
                        .iter()
                        .map(|&value| value as u64)
                        .collect::<Vec<_>>();
                    typed(&group, "ir", &[ir.len()], &ir)?;
                    numeric_dataset(&group, "data", &[values.len()], values, None)?;
                }
                Ok(())
            }
            MatData::Object { .. }
            | MatData::Strings { .. }
            | MatData::McosProject { .. }
            | MatData::McosReference { .. }
            | MatData::McosProperties { .. } => {
                Err("objects are not written to version 7.3 MAT-files".into())
            }
        }
    }
}

fn typed<T: hdf5::H5Type>(
    parent: &Group,
    name: &str,
    dims: &[usize],
    data: &[T],
) -> Result<Dataset> {
    let shape = hdf5_shape(dims);
    let mut builder = parent.new_dataset::<T>().shape(shape.clone());
    // MATLAB compresses version 7.3 variables by default: chunked datasets
    // with the deflate filter at level 3. Empty data has no chunk to write.
    if !data.is_empty() && hdf5::filters::deflate_available() {
        builder = builder
            .chunk(compression_chunk(&shape, std::mem::size_of::<T>()))
            .deflate(3);
    }
    let dataset = builder.create(name).map_err(h5(name))?;
    dataset.write_raw(data).map_err(h5(name))?;
    Ok(dataset)
}

/// A chunk of at most 1 MiB: whole fastest-varying rows, trimming the
/// slowest-varying HDF5 dimensions first.
fn compression_chunk(shape: &[usize], element_bytes: usize) -> Vec<usize> {
    const LIMIT: usize = 1 << 20;
    let mut chunk = shape
        .iter()
        .map(|&extent| extent.max(1))
        .collect::<Vec<_>>();
    let element_bytes = element_bytes.max(1);
    for axis in 0..chunk.len() {
        let rest = chunk[axis + 1..]
            .iter()
            .fold(element_bytes, |bytes, &extent| bytes.saturating_mul(extent));
        if rest.saturating_mul(chunk[axis]) <= LIMIT {
            break;
        }
        chunk[axis] = (LIMIT / rest).max(1);
    }
    chunk
}

fn numeric_dataset(
    parent: &Group,
    name: &str,
    dims: &[usize],
    real: &NumericStorage,
    imag: Option<&NumericStorage>,
) -> Result<Dataset> {
    match (real, imag) {
        (_, None) => match real {
            NumericStorage::F64(values) => typed(parent, name, dims, values),
            NumericStorage::F32(values) => typed(parent, name, dims, values),
            NumericStorage::I8(values) => typed(parent, name, dims, values),
            NumericStorage::I16(values) => typed(parent, name, dims, values),
            NumericStorage::I32(values) => typed(parent, name, dims, values),
            NumericStorage::I64(values) => typed(parent, name, dims, values),
            NumericStorage::U8(values) => typed(parent, name, dims, values),
            NumericStorage::U16(values) => typed(parent, name, dims, values),
            NumericStorage::U32(values) => typed(parent, name, dims, values),
            NumericStorage::U64(values) => typed(parent, name, dims, values),
        },
        (NumericStorage::F64(real), Some(NumericStorage::F64(imag))) => {
            let values = real
                .iter()
                .zip(imag)
                .map(|(&real, &imag)| Complex64 { real, imag })
                .collect::<Vec<_>>();
            typed(parent, name, dims, &values)
        }
        (NumericStorage::F32(real), Some(NumericStorage::F32(imag))) => {
            let values = real
                .iter()
                .zip(imag)
                .map(|(&real, &imag)| Complex32 { real, imag })
                .collect::<Vec<_>>();
            typed(parent, name, dims, &values)
        }
        _ => Err("complex integer arrays are not written to version 7.3 MAT-files".into()),
    }
}

fn write_objects(
    writer: &mut Writer,
    root: &Group,
    strings: &[(Group, &str, &MatArray)],
) -> Result<()> {
    use crate::builtins::io::mat::strings;
    if strings.is_empty() {
        return Ok(());
    }
    let mut directory = strings::Directory::default();
    let mut ids = Vec::with_capacity(strings.len());
    for (_, _, array) in strings {
        ids.push(
            directory
                .marker(array)
                .ok_or("invalid MAT object directory")?,
        );
    }
    let width = directory.width() as usize;
    let meta = directory
        .metadata()
        .ok_or("MAT object metadata exceeds format limits")?;
    let subsystem = root.create_group("#subsystem#").map_err(h5("subsystem"))?;
    write_class(&subsystem, "struct")?;
    write_fields(&subsystem, &["MCOS".to_owned()])?;
    let header = MatArray {
        dims: vec![meta.len(), 1],
        class: MatClass::UInt8,
        data: MatData::Numeric {
            real: NumericStorage::U8(meta),
            imag: None,
        },
    };
    let mut refs = vec![writer.reference(&header)?];
    let group = writer.refs()?;
    writer.empty(&group, "empty", &[0, 0], "canonical empty")?;
    refs.push(
        group
            .reference::<ObjectReference1>("empty")
            .map_err(h5("empty reference"))?,
    );
    for (words, (parent, name, array)) in ids.into_iter().zip(strings) {
        let class = strings::class(&array.data).ok_or("expected MAT object")?;
        let marker = typed(parent, name, &[words.len(), 1], &words)?;
        write_class(&marker, class)?;
        write_scalar_attr(&marker, "MATLAB_object_decode", 3i32)?;
        if let Some(fields) = strings::fields(&array.data) {
            for field in fields {
                refs.push(writer.reference(field)?);
            }
            continue;
        }
        let MatData::Strings { values } = &array.data else {
            return Err("expected string array".into());
        };
        let data: Vec<_> = strings::payload(&array.dims, values).collect();
        let payload = MatArray {
            class: MatClass::UInt64,
            dims: vec![1, data.len()],
            data: MatData::Numeric {
                real: NumericStorage::U64(data),
                imag: None,
            },
        };
        refs.push(writer.reference(&payload)?);
    }
    let defaults = MatArray {
        class: MatClass::Cell,
        dims: vec![width, 1],
        data: MatData::Cell {
            elements: (0..width)
                .map(|_| MatArray {
                    class: MatClass::Struct,
                    dims: vec![1, 0],
                    data: MatData::Struct {
                        field_names: vec![],
                        field_values: vec![],
                    },
                })
                .collect(),
        },
    };
    let aliases = MatArray {
        class: MatClass::UInt32,
        dims: vec![width, 1],
        data: MatData::Numeric {
            real: NumericStorage::U32(vec![0; width]),
            imag: None,
        },
    };
    for part in [&defaults, &aliases, &defaults] {
        refs.push(writer.reference(part)?);
    }
    let wrapper = subsystem
        .new_dataset::<ObjectReference1>()
        .shape([1, refs.len()])
        .create("MCOS")
        .map_err(h5("MCOS"))?;
    wrapper.write_raw(&refs).map_err(h5("MCOS"))?;
    write_class(&wrapper, "FileWrapper__")?;
    write_scalar_attr(&wrapper, "MATLAB_object_decode", 3i32)
}

fn read_objects(file: &File, vars: &mut [(String, MatArray)]) -> Result<()> {
    if !vars.iter().any(|(_, a)| {
        crate::builtins::io::mat::function::workspace(a).is_some()
            || matches!(
                a.data,
                MatData::McosReference { .. } | MatData::McosProject { .. }
            )
    }) {
        return Ok(());
    }
    let wrapper = file
        .dataset("#subsystem#/MCOS")
        .map_err(h5("MAT string table"))?;
    if read_class(&wrapper)?.as_deref() != Some("FileWrapper__") {
        return Err("unexpected MAT string table class".into());
    }
    let refs = wrapper
        .read_raw::<ObjectReference1>()
        .map_err(h5("MAT string table"))?;
    let field = |i: usize, class: &str| -> Result<Dataset> {
        let reference = refs.get(i).ok_or("missing MAT string payload")?;
        let ReferencedObject::Dataset(d) = file
            .dereference(reference)
            .map_err(h5("string reference"))?
        else {
            return Err("MAT string reference must point to a dataset".into());
        };
        if read_class(&d)?.as_deref() != Some(class) {
            return Err("wrong MAT string data type".into());
        }
        Ok(d)
    };
    let meta = field(0, "uint8")?
        .read_raw::<u8>()
        .map_err(h5("string metadata"))?;
    let read_string = |index: usize| -> Result<MatArray> {
        let words = field(2 + index, "uint64")?
            .read_raw::<u64>()
            .map_err(h5("string data"))?;
        let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        crate::builtins::io::mat::load::string_payload(&bytes).map_err(|e| e.to_string())
    };
    let mut seen = std::collections::HashSet::new();
    let mut reader = Reader { file, depth: 0 };
    crate::builtins::io::mat::load::resolve_hdf_project(vars, &meta, |index, text| {
        let Some(index) = index else {
            return reader.dereference(refs.last().ok_or("missing MAT class default table")?);
        };
        if index >= refs.len().saturating_sub(5) || !seen.insert(index) {
            return Err("invalid MAT object payload index".into());
        }
        if text {
            read_string(index)
        } else {
            reader.dereference(&refs[2 + index])
        }
    })?;
    for (_, array) in vars {
        let array = if array.class == MatClass::Function {
            let Some(frame) = crate::builtins::io::mat::function::workspace_mut(array) else {
                continue;
            };
            frame
        } else {
            array
        };
        if let MatData::McosReference {
            name,
            object,
            class,
        } = array.data
        {
            let indices =
                crate::builtins::io::mat::load::object_payload_indices(&meta, object, class, name)
                    .map_err(|e| e.to_string())?;
            let mut fields = Vec::new();
            for index in indices {
                if index >= refs.len().saturating_sub(5) || !seen.insert(index) {
                    return Err("invalid MAT object payload index".into());
                }
                if name == "string" {
                    *array = read_string(index)?;
                } else {
                    fields.push(reader.dereference(&refs[2 + index])?);
                }
            }
            if name == "dictionary" {
                crate::builtins::io::mat::load::resolve_hdf_dictionary(
                    &meta,
                    &mut fields,
                    |index| {
                        if index >= refs.len().saturating_sub(5) || !seen.insert(index) {
                            return Err("invalid dictionary payload index".into());
                        }
                        read_string(index)
                    },
                )?;
            }
            if name == "timetable" {
                crate::builtins::io::mat::load::resolve_hdf_row_times(
                    &meta,
                    &mut fields,
                    |index| {
                        if index >= refs.len().saturating_sub(5) || !seen.insert(index) {
                            return Err("invalid timetable row time index".into());
                        }
                        reader.dereference(&refs[2 + index])
                    },
                )?;
            }
            if name != "string" {
                array.data = MatData::McosProperties { name, fields };
            }
        }
    }
    Ok(())
}

/// Write `vars` as a version 7.3 MAT-file at a native path.
pub(crate) fn write(path: &Path, vars: &[(&str, &MatArray)], header: &[u8; 128]) -> Result<()> {
    {
        let file = super::descriptors::with_close_on_exec(path, |path| {
            File::with_options()
                .with_fcpl(|fcpl| fcpl.userblock(USER_BLOCK))
                .create(path)
        })
        .map_err(h5("create"))?;
        let root = file.as_group().map_err(h5("root group"))?;
        let mut writer = Writer {
            file,
            refs: None,
            next_ref: 0,
            workspace_parent: None,
        };
        let mut strings = Vec::new();
        for &(name, array) in vars {
            if crate::builtins::io::mat::strings::class(&array.data).is_some() {
                strings.push((root.clone(), name, array));
            } else {
                writer.array(&root, name, array)?;
                if let Some(parent) = writer.workspace_parent.take() {
                    let workspace = crate::builtins::io::mat::function::workspace(array)
                        .ok_or("unexpected nested workspace")?;
                    strings.push((parent, "workspace", workspace));
                }
            }
        }
        write_objects(&mut writer, &root, &strings)?;
        writer.file.flush().map_err(h5("flush"))?;
    }
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .open(path)
        .map_err(|error| format!("header: {error}"))?;
    file.seek(SeekFrom::Start(0))
        .and_then(|_| file.write_all(header))
        .and_then(|_| file.sync_all())
        .map_err(|error| format!("header: {error}"))
}

fn read_class(location: &Location) -> Result<Option<String>> {
    if !location
        .attr_names()
        .map_err(h5("attributes"))?
        .iter()
        .any(|name| name == "MATLAB_class")
    {
        return Ok(None);
    }
    let attribute = location.attr("MATLAB_class").map_err(h5("MATLAB_class"))?;
    if attribute.dtype().map_err(h5("MATLAB_class"))?.size() > std::mem::size_of::<ClassName>() {
        return Err("MATLAB_class exceeds the supported name length".into());
    }
    let value = attribute
        .read_scalar::<ClassName>()
        .map_err(h5("MATLAB_class"))?;
    Ok(Some(value.as_str().trim_end_matches('\0').to_owned()))
}

fn has_attr(location: &Location, name: &str) -> Result<bool> {
    Ok(location
        .attr_names()
        .map_err(h5("attributes"))?
        .iter()
        .any(|item| item == name))
}

fn read_fields(location: &Location) -> Result<Option<Vec<String>>> {
    if !has_attr(location, "MATLAB_fields")? {
        return Ok(None);
    }
    let values = location
        .attr("MATLAB_fields")
        .and_then(|attribute| attribute.read_raw::<VarLenArray<FixedAscii<1>>>())
        .map_err(h5("MATLAB_fields"))?;
    Ok(Some(
        values
            .iter()
            .map(|letters| letters.iter().map(|letter| letter.as_str()).collect())
            .collect(),
    ))
}

fn numeric_storage(
    dataset: &Dataset,
    class: MatClass,
) -> Result<(NumericStorage, Option<NumericStorage>)> {
    let descriptor = dataset
        .dtype()
        .and_then(|dtype| dtype.to_descriptor())
        .map_err(h5("datatype"))?;
    if let TypeDescriptor::Compound(_) = descriptor {
        return match class {
            MatClass::Single => {
                let values = dataset
                    .read_raw::<Complex32>()
                    .map_err(h5("complex data"))?;
                Ok((
                    NumericStorage::F32(values.iter().map(|value| value.real).collect()),
                    Some(NumericStorage::F32(
                        values.iter().map(|value| value.imag).collect(),
                    )),
                ))
            }
            MatClass::Double => {
                let values = dataset
                    .read_raw::<Complex64>()
                    .map_err(h5("complex data"))?;
                Ok((
                    NumericStorage::F64(values.iter().map(|value| value.real).collect()),
                    Some(NumericStorage::F64(
                        values.iter().map(|value| value.imag).collect(),
                    )),
                ))
            }
            _ => Err("complex integer arrays in version 7.3 files are not supported".into()),
        };
    }
    let read = |context| h5(context);
    Ok((
        match class {
            MatClass::Double => NumericStorage::F64(dataset.read_raw().map_err(read("data"))?),
            MatClass::Single => NumericStorage::F32(dataset.read_raw().map_err(read("data"))?),
            MatClass::Int8 => NumericStorage::I8(dataset.read_raw().map_err(read("data"))?),
            MatClass::Int16 => NumericStorage::I16(dataset.read_raw().map_err(read("data"))?),
            MatClass::Int32 => NumericStorage::I32(dataset.read_raw().map_err(read("data"))?),
            MatClass::Int64 => NumericStorage::I64(dataset.read_raw().map_err(read("data"))?),
            MatClass::UInt8 => NumericStorage::U8(dataset.read_raw().map_err(read("data"))?),
            MatClass::UInt16 => NumericStorage::U16(dataset.read_raw().map_err(read("data"))?),
            MatClass::UInt32 => NumericStorage::U32(dataset.read_raw().map_err(read("data"))?),
            MatClass::UInt64 => NumericStorage::U64(dataset.read_raw().map_err(read("data"))?),
            _ => return Err("expected a numeric class".into()),
        },
        None,
    ))
}

fn empty_array(class: MatClass, dims: Vec<usize>, fields: Option<Vec<String>>) -> Result<MatArray> {
    let data = match class {
        MatClass::Logical => MatData::Logical { data: Vec::new() },
        MatClass::Char => MatData::Char { data: Vec::new() },
        MatClass::Cell => MatData::Cell {
            elements: Vec::new(),
        },
        MatClass::Struct => MatData::Struct {
            field_names: fields.unwrap_or_default(),
            field_values: Vec::new(),
        },
        MatClass::Double => MatData::Numeric {
            real: NumericStorage::F64(Vec::new()),
            imag: None,
        },
        MatClass::Single => MatData::Numeric {
            real: NumericStorage::F32(Vec::new()),
            imag: None,
        },
        MatClass::Int8 => MatData::Numeric {
            real: NumericStorage::I8(Vec::new()),
            imag: None,
        },
        MatClass::Int16 => MatData::Numeric {
            real: NumericStorage::I16(Vec::new()),
            imag: None,
        },
        MatClass::Int32 => MatData::Numeric {
            real: NumericStorage::I32(Vec::new()),
            imag: None,
        },
        MatClass::Int64 => MatData::Numeric {
            real: NumericStorage::I64(Vec::new()),
            imag: None,
        },
        MatClass::UInt8 => MatData::Numeric {
            real: NumericStorage::U8(Vec::new()),
            imag: None,
        },
        MatClass::UInt16 => MatData::Numeric {
            real: NumericStorage::U16(Vec::new()),
            imag: None,
        },
        MatClass::UInt32 => MatData::Numeric {
            real: NumericStorage::U32(Vec::new()),
            imag: None,
        },
        MatClass::UInt64 => MatData::Numeric {
            real: NumericStorage::U64(Vec::new()),
            imag: None,
        },
        MatClass::Function | MatClass::Object | MatClass::Sparse => {
            return Err("unsupported empty class".into())
        }
    };
    Ok(MatArray { class, dims, data })
}

struct Reader<'a> {
    file: &'a File,
    depth: usize,
}

impl Reader<'_> {
    fn dereference(&mut self, reference: &ObjectReference1) -> Result<MatArray> {
        match self
            .file
            .dereference(reference)
            .map_err(h5("dereference"))?
        {
            ReferencedObject::Dataset(dataset) => self.dataset(&dataset),
            ReferencedObject::Group(group) => self.group(&group),
            _ => Err("a reference names neither a dataset nor a group".into()),
        }
    }

    fn references(&mut self, dataset: &Dataset) -> Result<(Vec<usize>, Vec<MatArray>)> {
        let dims = matlab_dims(&dataset.shape());
        let references = dataset
            .read_raw::<ObjectReference1>()
            .map_err(h5("references"))?;
        self.depth += 1;
        if self.depth > 64 {
            return Err("references nest more than 64 levels".into());
        }
        let elements = references
            .iter()
            .map(|reference| self.dereference(reference))
            .collect::<Result<Vec<_>>>()?;
        self.depth -= 1;
        Ok((dims, elements))
    }

    fn dataset(&mut self, dataset: &Dataset) -> Result<MatArray> {
        let class_text = read_class(dataset)?.ok_or("a dataset has no MATLAB_class attribute")?;
        if let Some(name) = match class_text.as_str() {
            "function_handle_workspace" => Some("function_handle_workspace"),
            "string" => Some("string"),
            "datetime" => Some("datetime"),
            "table" => Some("table"),
            "dictionary" => Some("dictionary"),
            "timetable" => Some("timetable"),
            "containers.Map" => Some("containers.Map"),
            "categorical" => Some("categorical"),
            "duration" => Some("duration"),
            _ => None,
        } {
            if dataset.shape() != [1, 6]
                || dataset
                    .attr("MATLAB_object_decode")
                    .and_then(|a| a.read_scalar::<i32>())
                    .map_err(h5("MATLAB_object_decode"))?
                    != 3
            {
                return Err("invalid string marker".into());
            }
            let words = dataset.read_raw::<u32>().map_err(h5("string object"))?;
            if words.get(..4) != Some(&[0xdd000000, 2, 1, 1][..]) || words.len() != 6 {
                return Err("invalid string reference".into());
            }
            return Ok(MatArray {
                class: MatClass::Object,
                dims: vec![1, 1],
                data: MatData::McosReference {
                    name,
                    object: words[4],
                    class: words[5],
                },
            });
        }
        if has_attr(dataset, "MATLAB_object_decode")?
            && dataset
                .attr("MATLAB_object_decode")
                .and_then(|a| a.read_scalar::<i32>())
                .map_err(h5("MATLAB_object_decode"))?
                == 3
        {
            let words = dataset
                .read_raw::<u32>()
                .map_err(h5("MAT object reference"))?;
            if dataset.shape() != [1, words.len()] {
                return Err("invalid MAT object reference dimensions".into());
            }
            return crate::builtins::io::mat::load::project_reference(&class_text, &words)
                .map_err(|err| err.to_string());
        }
        let class = class_from_name(&class_text)?;
        if has_attr(dataset, "MATLAB_empty")? {
            let stored = dataset.read_raw::<u64>().map_err(h5("empty dimensions"))?;
            let mut dims = stored.iter().map(|&dim| dim as usize).collect::<Vec<_>>();
            while dims.len() < 2 {
                dims.push(0);
            }
            let mut empty = empty_array(class, dims, read_fields(dataset)?)?;
            if class == MatClass::Char && has_attr(dataset, "RunMat_string_row")? {
                empty.data = MatData::StringRow { data: Vec::new() };
            }
            return Ok(empty);
        }
        let dims = matlab_dims(&dataset.shape());
        let data = match class {
            MatClass::Logical => MatData::Logical {
                data: dataset.read_raw::<u8>().map_err(h5("logical data"))?,
            },
            MatClass::Char if has_attr(dataset, "RunMat_string_row")? => MatData::StringRow {
                data: dataset.read_raw::<u16>().map_err(h5("string data"))?,
            },
            MatClass::Char => MatData::Char {
                data: dataset.read_raw::<u16>().map_err(h5("char data"))?,
            },
            MatClass::Cell => {
                let (_, elements) = self.references(dataset)?;
                MatData::Cell { elements }
            }
            MatClass::Struct => return Err("a struct is stored as a group".into()),
            _ => {
                let (real, imag) = numeric_storage(dataset, class)?;
                MatData::Numeric { real, imag }
            }
        };
        Ok(MatArray { class, dims, data })
    }

    fn group(&mut self, group: &Group) -> Result<MatArray> {
        let class_text = read_class(group)?.unwrap_or_else(|| "struct".into());
        if has_attr(group, "MATLAB_sparse")? {
            let rows = group
                .attr("MATLAB_sparse")
                .and_then(|attribute| attribute.read_scalar::<u64>())
                .map_err(h5("MATLAB_sparse"))? as usize;
            let jc = group
                .dataset("jc")
                .and_then(|dataset| dataset.read_raw::<u64>())
                .map_err(h5("jc"))?
                .into_iter()
                .map(|value| value as usize)
                .collect::<Vec<_>>();
            let cols = jc.len().saturating_sub(1);
            let logical = class_text == "logical";
            let (row_indices, values) = if group.link_exists("ir") {
                let ir = group
                    .dataset("ir")
                    .and_then(|dataset| dataset.read_raw::<u64>())
                    .map_err(h5("ir"))?
                    .into_iter()
                    .map(|value| value as usize)
                    .collect::<Vec<_>>();
                let data = group.dataset("data").map_err(h5("data"))?;
                let values = if logical {
                    NumericStorage::U8(data.read_raw().map_err(h5("data"))?)
                } else {
                    numeric_storage(&data, MatClass::Double)?.0
                };
                (ir, values)
            } else if logical {
                (Vec::new(), NumericStorage::U8(Vec::new()))
            } else {
                (Vec::new(), NumericStorage::F64(Vec::new()))
            };
            return Ok(MatArray {
                class: MatClass::Sparse,
                dims: vec![rows, cols],
                data: MatData::Sparse {
                    rows,
                    cols,
                    col_ptrs: jc,
                    row_indices,
                    values,
                    logical,
                },
            });
        }
        let is_handle = class_text == "function_handle";
        if is_handle
            && group
                .attr("MATLAB_object_decode")
                .and_then(|a| a.read_scalar::<i32>())
                .map_err(h5("MATLAB_object_decode"))?
                != 1
        {
            return Err("invalid function handle decoding hint".into());
        }
        if !is_handle && class_text != "struct" {
            return Err(format!(
                "MATLAB class '{class_text}' is not supported in version 7.3 files"
            ));
        }
        let names = match read_fields(group)? {
            Some(names) => names,
            None => group.member_names().map_err(h5("fields"))?,
        };
        let mut dims = vec![1, 1];
        let mut columns = Vec::with_capacity(names.len());
        let mut array_dims: Option<Vec<usize>> = None;
        for name in &names {
            if let Ok(dataset) = group.dataset(name) {
                let is_reference = matches!(
                    dataset.dtype().and_then(|dtype| dtype.to_descriptor()),
                    Ok(TypeDescriptor::Reference(_))
                );
                if is_reference && read_class(&dataset)?.is_none() {
                    let (field_dims, elements) = self.references(&dataset)?;
                    if array_dims
                        .as_ref()
                        .is_some_and(|prior| *prior != field_dims)
                    {
                        return Err("struct array fields disagree on dimensions".into());
                    }
                    array_dims = Some(field_dims);
                    columns.push(elements);
                    continue;
                }
                columns.push(vec![self.dataset(&dataset)?]);
            } else {
                let member = group.group(name).map_err(h5("field"))?;
                columns.push(vec![self.group(&member)?]);
            }
        }
        if let Some(array_dims) = array_dims {
            if columns
                .iter()
                .any(|column| column.len() != array_dims.iter().product::<usize>())
            {
                return Err("struct fields mix scalar and array storage".into());
            }
            dims = array_dims;
        }
        let record = MatArray {
            class: MatClass::Struct,
            dims,
            data: MatData::Struct {
                field_names: names,
                field_values: columns.into_iter().flatten().collect(),
            },
        };
        if is_handle {
            if record.dims != [1, 1] {
                return Err("expected scalar function handle".into());
            }
            Ok(MatArray {
                class: MatClass::Function,
                dims: vec![1, 1],
                data: MatData::Cell {
                    elements: vec![record],
                },
            })
        } else {
            Ok(record)
        }
    }
}

/// Read selected variables of a version 7.3 MAT-file at a native path, in the
/// file's member order (`#refs#` and `#subsystem#` are internal).
pub(crate) fn read(path: &Path, include: impl Fn(&str) -> bool) -> Result<Vec<(String, MatArray)>> {
    let file = super::descriptors::with_close_on_exec(path, File::open).map_err(h5("open"))?;
    let mut reader = Reader {
        file: &file,
        depth: 0,
    };
    let mut variables = Vec::new();
    for name in file.member_names().map_err(h5("variables"))? {
        if name.starts_with('#') || !include(&name) {
            continue;
        }
        let array = if let Ok(dataset) = file.dataset(&name) {
            reader.dataset(&dataset)
        } else {
            let group = file.group(&name).map_err(h5(&name))?;
            reader.group(&group)
        }
        .map_err(|error| format!("variable '{name}': {error}"))?;
        variables.push((name, array));
    }
    read_objects(&file, &mut variables)?;
    Ok(variables)
}
