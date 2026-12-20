use super::*;

pub(super) fn group_info(
    builtin: &'static str,
    group: &Group,
    name: &str,
    filename: Option<&Path>,
) -> BuiltinResult<StructValue> {
    let mut info = runmat_value::UnboundedStructValueBuilder::new();
    if let Some(path) = filename {
        info.insert("Filename", Value::string(path.display().to_string()));
    }
    info.insert("Name", Value::string(name.to_string()));
    info.insert("Attributes", attributes_info(builtin, group)?);

    let mut groups = Vec::new();
    let mut datasets = Vec::new();
    for member in group.member_names().map_err(|err| {
        io_error(
            builtin,
            format!("{builtin}: unable to list group {name}"),
            err,
        )
    })? {
        let child_path = join_hdf5_path(name, &member);
        if let Ok(child) = group.group(&member) {
            groups.push(group_info(builtin, &child, &child_path, None)?);
        } else if let Ok(ds) = group.dataset(&member) {
            datasets.push(dataset_info(builtin, &ds, &member, None)?);
        }
    }
    info.insert("Groups", records(groups, builtin)?);
    info.insert("Datasets", records(datasets, builtin)?);
    info.insert("Datatypes", records(Vec::new(), builtin)?);
    info.insert("Links", records(Vec::new(), builtin)?);
    Ok(info.finish())
}

pub(super) fn dataset_info(
    builtin: &'static str,
    ds: &Dataset,
    name: &str,
    filename: Option<&Path>,
) -> BuiltinResult<StructValue> {
    let shape = ds.shape();
    let dtype = ds
        .dtype()
        .and_then(|dt| dt.to_descriptor())
        .map_err(|err| {
            io_error(
                builtin,
                format!("{builtin}: unable to inspect dataset type"),
                err,
            )
        })?;
    let mut info = runmat_value::UnboundedStructValueBuilder::new();
    if let Some(filename) = filename {
        info.insert("Filename", Value::string(filename.display().to_string()));
    }
    info.insert(
        "Name",
        Value::string(name.rsplit('/').next().unwrap_or(name).to_string()),
    );
    info.insert("Datatype", datatype_info(&dtype));
    info.insert("Class", Value::string(matlab_class_for_type(&dtype)));
    let mut space = runmat_value::UnboundedStructValueBuilder::new();
    let native = ds
        .space()
        .map_err(|err| io_error(builtin, "unable to inspect dataspace", err))?;
    space.insert(
        "Type",
        Value::string(
            if native.is_null() {
                "null"
            } else if shape.is_empty() {
                "scalar"
            } else {
                "simple"
            }
            .to_string(),
        ),
    );
    space.insert("Size", shape_value(shape.clone())?);
    let maxima = native
        .maxdims()
        .into_iter()
        .map(|v| v.map_or(f64::INFINITY, |n| n as f64))
        .collect::<Vec<_>>();
    space.insert(
        "MaxSize",
        if maxima.is_empty() {
            shape_value(shape.clone())?
        } else {
            let n = maxima.len();
            Value::Tensor(
                Tensor::new(maxima, vec![1, n]).map_err(|msg| hdf5_error(builtin, &ERR_IO, msg))?,
            )
        },
    );
    info.insert("Dataspace", Value::Struct(space.finish()));
    info.insert(
        "ChunkSize",
        match ds.chunk() {
            Some(dims) => shape_value(dims)?,
            None => empty_metadata(builtin)?,
        },
    );
    info.insert("FillValue", numeric_fill(builtin, ds, &dtype)?);
    let mut filters = Vec::new();
    for filter in ds.filters() {
        let mut record = runmat_value::UnboundedStructValueBuilder::new();
        record.insert("ID", Value::Num(filter.id() as f64));
        use hdf5::filters::Filter;
        let (name, params) = match filter {
            Filter::Deflate(level) => ("deflate".to_owned(), Value::Num(level as f64)),
            Filter::Shuffle => ("shuffle".to_owned(), Value::Num(dtype.size() as f64)),
            Filter::Fletcher32 => ("fletcher32".to_owned(), empty_metadata(builtin)?),
            _ => (format!("{filter:?}"), empty_metadata(builtin)?),
        };
        record.insert("Name", Value::string(name));
        record.insert("Parameters", params);
        filters.push(record.finish());
    }
    info.insert("Filters", records(filters, builtin)?);
    info.insert("Size", shape_value(shape)?);
    info.insert("Attributes", attributes_info(builtin, ds)?);
    Ok(info.finish())
}

pub(super) fn attributes_info(builtin: &'static str, location: &Location) -> BuiltinResult<Value> {
    let mut values = Vec::new();
    for name in location.attr_names().map_err(|err| {
        io_error(
            builtin,
            format!("{builtin}: unable to list attributes"),
            err,
        )
    })? {
        let attr = location.attr(&name).map_err(|err| {
            io_error(
                builtin,
                format!("{builtin}: unable to open attribute {name}"),
                err,
            )
        })?;
        values.push(attribute_info(builtin, &attr, &name)?);
    }
    records(values, builtin)
}

pub(super) fn attribute_info(
    builtin: &'static str,
    attr: &Attribute,
    name: &str,
) -> BuiltinResult<StructValue> {
    let dtype = attr
        .dtype()
        .and_then(|dt| dt.to_descriptor())
        .map_err(|err| {
            io_error(
                builtin,
                format!("{builtin}: unable to inspect attribute type"),
                err,
            )
        })?;
    let mut info = runmat_value::UnboundedStructValueBuilder::new();
    info.insert("Name", Value::string(name.to_string()));
    info.insert("Datatype", datatype_info(&dtype));
    info.insert("Class", Value::string(matlab_class_for_type(&dtype)));
    info.insert("Size", shape_value(attr.shape())?);
    Ok(info.finish())
}

pub(super) fn render_group(
    builtin: &'static str,
    group: &Group,
    name: &str,
    indent: usize,
    mode: h5disp_controls::H5DispMode,
    out: &mut String,
) -> BuiltinResult<()> {
    out.push_str(&format!("{}Group: {name}\n", " ".repeat(indent)));
    if mode == h5disp_controls::H5DispMode::Simple {
        render_attributes(builtin, group, indent + 2, out)?;
    }
    for member in group.member_names().map_err(|err| {
        io_error(
            builtin,
            format!("{builtin}: unable to list group {name}"),
            err,
        )
    })? {
        let child_path = join_hdf5_path(name, &member);
        if let Ok(child) = group.group(&member) {
            render_group(builtin, &child, &child_path, indent + 2, mode, out)?;
        } else if let Ok(ds) = group.dataset(&member) {
            render_dataset(builtin, &ds, &child_path, indent + 2, mode, out)?;
        }
    }
    Ok(())
}

pub(super) fn render_dataset(
    builtin: &'static str,
    ds: &Dataset,
    name: &str,
    indent: usize,
    mode: h5disp_controls::H5DispMode,
    out: &mut String,
) -> BuiltinResult<()> {
    if mode == h5disp_controls::H5DispMode::Min {
        out.push_str(&format!("{}Dataset: {name}\n", " ".repeat(indent)));
        return Ok(());
    }
    let dtype = ds
        .dtype()
        .and_then(|dt| dt.to_descriptor())
        .map_err(|err| {
            io_error(
                builtin,
                format!("{builtin}: unable to inspect dataset type"),
                err,
            )
        })?;
    out.push_str(&format!(
        "{}Dataset: {name} [{}] {}\n",
        " ".repeat(indent),
        ds.shape()
            .iter()
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join("x"),
        type_name(&dtype)
    ));
    render_attributes(builtin, ds, indent + 2, out)
}

pub(super) fn render_attributes(
    builtin: &'static str,
    location: &Location,
    indent: usize,
    out: &mut String,
) -> BuiltinResult<()> {
    for name in location.attr_names().map_err(|err| {
        io_error(
            builtin,
            format!("{builtin}: unable to list attributes"),
            err,
        )
    })? {
        let attr = location.attr(&name).map_err(|err| {
            io_error(
                builtin,
                format!("{builtin}: unable to open attribute {name}"),
                err,
            )
        })?;
        let dtype = attr
            .dtype()
            .and_then(|dt| dt.to_descriptor())
            .map_err(|err| {
                io_error(
                    builtin,
                    format!("{builtin}: unable to inspect attribute type"),
                    err,
                )
            })?;
        out.push_str(&format!(
            "{}Attribute: {name} [{}] {}",
            " ".repeat(indent),
            attr.shape()
                .iter()
                .map(|v| v.to_string())
                .collect::<Vec<_>>()
                .join("x"),
            type_name(&dtype)
        ));
        if let Some(value) = scalar_attribute_text(builtin, &attr, &dtype)? {
            out.push_str(&format!(" Value: {value}"));
        }
        out.push('\n');
    }
    Ok(())
}

fn datatype_info(dtype: &TypeDescriptor) -> Value {
    let mut kind = runmat_value::UnboundedStructValueBuilder::new();
    let class = match dtype {
        TypeDescriptor::Float(_) => "H5T_FLOAT",
        TypeDescriptor::Integer(_) | TypeDescriptor::Unsigned(_) => "H5T_INTEGER",
        TypeDescriptor::VarLenUnicode
        | TypeDescriptor::VarLenAscii
        | TypeDescriptor::FixedAscii(_)
        | TypeDescriptor::FixedUnicode(_) => "H5T_STRING",
        TypeDescriptor::Enum(_) | TypeDescriptor::Boolean => "H5T_ENUM",
        TypeDescriptor::Compound(_) => "H5T_COMPOUND",
        TypeDescriptor::FixedArray(_, _) => "H5T_ARRAY",
        TypeDescriptor::VarLenArray(_) => "H5T_VLEN",
        TypeDescriptor::Reference(_) => "H5T_REFERENCE",
    };
    kind.insert("Class", Value::string(class.to_owned()));
    kind.insert("Type", Value::string(type_name(dtype)));
    kind.insert("Size", Value::Num(dtype.size() as f64));
    Value::Struct(kind.finish())
}

fn numeric_fill(
    builtin: &'static str,
    ds: &Dataset,
    dtype: &TypeDescriptor,
) -> BuiltinResult<Value> {
    if !matches!(
        dtype,
        TypeDescriptor::Float(_) | TypeDescriptor::Integer(_) | TypeDescriptor::Unsigned(_)
    ) {
        return empty_metadata(builtin);
    }
    let Some(fill) = ds
        .fill_value()
        .map_err(|err| io_error(builtin, "unable to inspect fill value", err))?
    else {
        return empty_metadata(builtin);
    };
    macro_rules! take {
        ($t:ty) => {
            fill.cast::<$t>()
                .map_err(|_| hdf5_error(builtin, &ERR_IO, "unexpected fill value type"))?
        };
    }
    Ok(match dtype {
        TypeDescriptor::Float(FloatSize::U8) => Value::Num(take!(f64)),
        TypeDescriptor::Float(FloatSize::U4) => Value::Num(f64::from(take!(f32))),
        TypeDescriptor::Integer(IntSize::U1) => Value::Int(IntValue::I8(take!(i8))),
        TypeDescriptor::Integer(IntSize::U2) => Value::Int(IntValue::I16(take!(i16))),
        TypeDescriptor::Integer(IntSize::U4) => Value::Int(IntValue::I32(take!(i32))),
        TypeDescriptor::Integer(IntSize::U8) => Value::Int(IntValue::I64(take!(i64))),
        TypeDescriptor::Unsigned(IntSize::U1) => Value::Int(IntValue::U8(take!(u8))),
        TypeDescriptor::Unsigned(IntSize::U2) => Value::Int(IntValue::U16(take!(u16))),
        TypeDescriptor::Unsigned(IntSize::U4) => Value::Int(IntValue::U32(take!(u32))),
        TypeDescriptor::Unsigned(IntSize::U8) => Value::Int(IntValue::U64(take!(u64))),

        _ => unreachable!(),
    })
}
