use super::*;

fn invalid(msg: &str) -> RuntimeError {
    hdf5_error(CREATE, &ERR_ARGUMENT, format!("h5create: {msg}"))
}

fn dimensions(v: &Value, label: &str) -> BuiltinResult<Vec<usize>> {
    if let Value::Tensor(t) = v {
        if t.shape().len() > 2 || t.shape().iter().filter(|&&n| n != 1).count() > 1 {
            return Err(invalid("expected a size vector"));
        }
    }
    let dims = numeric_vector_usize(v, CREATE, label)?;
    if dims.is_empty() || dims.len() > 32 {
        return Err(invalid("expected between 1 and 32 dimensions"));
    }
    checked_shape_len(&dims, CREATE)?;
    Ok(dims)
}

fn scalar(v: &Value) -> BuiltinResult<NumericScalar> {
    match v {
        Value::Num(x) => Ok(NumericScalar::F64(*x)),
        Value::Int(x) => Ok(match x {
            IntValue::U64(n) => NumericScalar::U64(*n),
            _ => NumericScalar::I64(x.to_i64()),
        }),
        Value::Tensor(t) if t.shape().iter().all(|&n| n == 1) => t
            .numeric_value_at(0)
            .ok_or_else(|| invalid("expected a numeric scalar")),
        _ => Err(invalid("expected a real numeric scalar")),
    }
}
fn flag(v: &Value) -> BuiltinResult<bool> {
    if let Value::Bool(x) = v {
        return Ok(*x);
    }
    match scalar(v)?.materialize_f64() {
        0.0 => Ok(false),
        1.0 => Ok(true),
        _ => Err(invalid("expected a logical scalar")),
    }
}

pub fn create_dataset(
    lease: &Hdf5PathLease,
    name: &str,
    size: &Value,
    options: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<()> {
    let dims = dimensions(size, "size")?;
    let names = runmat_builtins::H5CREATE_DESCRIPTOR
        .option_names(3, 3 + options.len())
        .ok_or_else(|| invalid("expected name-value pairs"))?;
    let mut datatype = "double".to_owned();
    let mut chunk = None;
    let mut deflate = None;
    let mut shuffle = false;
    let mut checksum = false;
    let mut fill = NumericScalar::F64(0.0);
    let mut seen = std::collections::BTreeSet::new();
    for i in names.map(|index| index - 3) {
        let key = string_scalar(&options[i], CREATE, "option")?.to_ascii_lowercase();
        if !seen.insert(key.clone()) {
            return Err(invalid("duplicate option"));
        }
        let value = &options[i + 1];
        match key.as_str() {
            "datatype" => datatype = string_scalar(value, CREATE, "Datatype")?.to_ascii_lowercase(),
            "chunksize" => {
                let shape = dimensions(value, "ChunkSize")?;
                if shape.len() != dims.len() || shape.iter().zip(&dims).any(|(c, d)| c > d) {
                    return Err(invalid("ChunkSize must fit the dataset in every dimension"));
                }
                chunk = Some(shape);
            }
            "deflate" => {
                let n = scalar(value)?.materialize_f64();
                if !(0.0..=9.0).contains(&n) || n.fract() != 0.0 {
                    return Err(invalid("Deflate must be an integer from 0 to 9"));
                }
                deflate = Some(n as u8);
            }
            "shuffle" => shuffle = flag(value)?,
            "fletcher32" => checksum = flag(value)?,
            "fillvalue" => fill = scalar(value)?,
            _ => return Err(invalid(&format!("unsupported option {key}"))),
        }
    }
    if chunk.is_none() && (deflate.is_some() || shuffle || checksum) {
        return Err(invalid("filters require ChunkSize"));
    }
    let path = lease.path();
    macro_rules! create {
        ($ty:ty,$value:expr) => {{
            let initial: $ty = $value;
            let bytes = std::mem::size_of::<$ty>();
            if checked_shape_len(&dims, CREATE)?
                .checked_mul(bytes)
                .is_none_or(|n| n > isize::MAX as usize)
            {
                return Err(invalid("dataset size overflow"));
            }
            if let Some(shape) = &chunk {
                if checked_shape_len(shape, CREATE)? > u32::MAX as usize / bytes {
                    return Err(invalid("chunk exceeds the HDF5 size limit"));
                }
            }
            let file = super::descriptors::with_close_on_exec(path, File::append)
                .map_err(|err| io_error(CREATE, "h5create: cannot open file", err))?;
            if file.link_exists(name) {
                return Err(invalid("dataset already exists"));
            }
            let mut builder = file
                .new_dataset::<$ty>()
                .shape(dims.as_slice())
                .create_intermediate_group(true)
                .fill_value(initial);
            if let Some(shape) = &chunk {
                builder = builder.chunk(shape.as_slice());
            }
            if shuffle {
                builder = builder.shuffle();
            }
            if let Some(level) = deflate {
                builder = builder.deflate(level);
            }
            if checksum {
                builder = builder.fletcher32();
            }
            builder
                .create(name)
                .map_err(|err| io_error(CREATE, format!("h5create: cannot create {name}"), err))?;
            file.flush()
                .map_err(|err| io_error(CREATE, "h5create: cannot flush file", err))
        }};
    }
    macro_rules! integer {
        ($ty:ty) => {{
            let exact = match fill {
                NumericScalar::U64(v) => i128::from(v),
                NumericScalar::I64(v) => i128::from(v),
                _ => {
                    let x = fill.materialize_f64();
                    if x.fract() != 0.0 {
                        return Err(invalid("expected an integral FillValue"));
                    }
                    x as i128
                }
            };
            create!(
                $ty,
                <$ty>::try_from(exact).map_err(|_| invalid("FillValue outside datatype range"))?
            )
        }};
    }
    match datatype.as_str() {
        "double" => create!(f64, fill.materialize_f64()),
        "single" => create!(f32, fill.materialize_f64() as f32),
        "int8" => integer!(i8),
        "int16" => integer!(i16),
        "int32" => integer!(i32),
        "int64" => integer!(i64),
        "uint8" => integer!(u8),
        "uint16" => integer!(u16),
        "uint32" => integer!(u32),
        "uint64" => integer!(u64),
        _ => Err(invalid("unsupported Datatype")),
    }
}
