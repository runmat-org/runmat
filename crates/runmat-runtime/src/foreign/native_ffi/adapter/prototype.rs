//! Numeric signatures returned by loadlibrary prototype functions.
//! Bind the original exported C symbol through the ordinary native adapter.
//! MATLAB thunk names describe its stack unpacker, not the library export.
use super::*;
use crate::builtins::common::validation::value_is_empty;
use runmat_native_ffi::{CallingConvention, NativeLibrary, Parameter, PointerMutability};
use sha2::{Digest, Sha256};

fn cells<'a>(value: &'a Value, field: &str) -> Result<&'a CellArray, RuntimeError> {
    match value {
        Value::Cell(c) => Ok(c),
        _ => Err(invalid_call(format!(
            "prototype {field} must be a cell array"
        ))),
    }
}

fn text(value: &Value) -> Result<String, RuntimeError> {
    match value {
        Value::CharArray(_) | Value::String(_) | Value::StringArray(_) => {
            String::try_from(value).map_err(|_| invalid_call("expected prototype text"))
        }
        _ => Err(invalid_call("expected prototype text")),
    }
}

fn numeric_type(name: &str) -> Result<NativeType, RuntimeError> {
    let raw = name.strip_suffix("Ptr");
    let scalar = match raw.unwrap_or(name) {
        "long" => NativeType::Scalar {
            scalar: NativeScalar::Long,
        },
        "ulong" => NativeType::Scalar {
            scalar: NativeScalar::UnsignedLong,
        },
        "void" if raw.is_some() => NativeType::Void,
        "" | "void" | "string" => return Err(invalid_call("invalid numeric prototype type")),
        ty => legacy_pointer_type(&format!("{ty}Ptr"))?,
    };
    Ok(if raw.is_some() {
        NativeType::Pointer {
            pointee: Box::new(scalar),
            mutability: PointerMutability::Mutable,
        }
    } else {
        scalar
    })
}

pub(super) fn metadata(
    info: &runmat_value::StructValue,
    alias: &str,
    path: &str,
) -> Result<NativeLibraryMetadata, RuntimeError> {
    let column = |key: &str| {
        cells(
            info.fields
                .get(key)
                .ok_or_else(|| invalid_call(format!("missing prototype {key}")))?,
            key,
        )
    };
    let names = column("name")?;
    let conventions = column("calltype")?;
    let inputs = column("RHS")?;
    let outputs = column("LHS")?;
    let aliases = info
        .fields
        .get("alias")
        .map(|v| cells(v, "alias"))
        .transpose()?;
    let count = names.data().len();
    if count == 0
        || [conventions, inputs, outputs]
            .iter()
            .any(|c| c.data().len() != count)
        || aliases.is_some_and(|c| c.data().len() > count)
    {
        return Err(invalid_call("inconsistent prototype column lengths"));
    }
    let mut symbols = Vec::with_capacity(count);
    for (i, export) in names.iter_column_major().enumerate() {
        let exported_name = text(export)?;
        let name = match aliases
            .and_then(|c| c.get_column_major(i))
            .filter(|v| !value_is_empty(v))
        {
            Some(v) => text(v)?,
            None => exported_name.clone(),
        };
        let row = |c: &CellArray| {
            c.get_column_major(i)
                .cloned()
                .ok_or_else(|| invalid_call("missing prototype row"))
        };
        let convention = text(&row(conventions)?)?;
        let calling_convention = match convention.to_ascii_lowercase().as_str() {
            "cdecl" => CallingConvention::C,
            "thunk"
                if cfg!(all(
                    target_pointer_width = "64",
                    any(target_arch = "x86_64", target_arch = "aarch64")
                )) =>
            {
                CallingConvention::C
            }
            _ => {
                return Err(invalid_call(format!(
                    "unsupported prototype calling convention {convention}"
                )))
            }
        };
        let ret = row(outputs)?;
        let return_type = if value_is_empty(&ret) {
            NativeType::Void
        } else {
            let token = match &ret {
                Value::Cell(c) if c.data().len() == 1 => text(&c.data()[0])?,
                _ => text(&ret)?,
            };
            if token == "void" {
                NativeType::Void
            } else {
                numeric_type(&token)?
            }
        };
        if matches!(return_type, NativeType::Pointer { .. }) {
            return Err(invalid_call(
                "pointer returns require header ownership metadata",
            ));
        }
        let args = row(inputs)?;
        let mut parameters = Vec::new();
        if !value_is_empty(&args) {
            for (j, value) in cells(&args, "RHS entry")?.iter_column_major().enumerate() {
                let ty = numeric_type(&text(value)?)?;
                let direction = if matches!(ty, NativeType::Pointer { .. }) {
                    ParameterDirection::InputOutput
                } else {
                    ParameterDirection::Input
                };
                parameters.push(Parameter {
                    name: format!("arg{j}"),
                    ty,
                    direction,
                    ownership: PointerOwnership::Borrowed,
                    nullable: false,
                });
            }
        }
        symbols.push(SymbolPrototype {
            name,
            exported_name,
            calling_convention,
            return_type,
            return_ownership: None,
            return_nullable: false,
            parameters,
            variadic: false,
        });
    }
    // The function supplies declarations at runtime. Hash the actual signature
    // set, since one callable can return different definitions across loads.
    let mut digest = Sha256::new();
    serde_json::to_writer(&mut digest, &symbols)
        .map_err(|error| foreign_error_with_source(ForeignErrorKind::LoadFailed, error))?;
    Ok(NativeLibraryMetadata {
        schema_version: NATIVE_FFI_METADATA_SCHEMA_VERSION,
        target_triple: target_lexicon::HOST.to_string(),
        source_digest: hex::encode(digest.finalize()),
        libraries: vec![NativeLibrary {
            name: alias.to_owned(),
            path: path.to_owned(),
            dependencies: vec![],
            symbols,
        }],
        structures: vec![],
        enumerations: vec![],
        aliases: vec![],
    })
}
