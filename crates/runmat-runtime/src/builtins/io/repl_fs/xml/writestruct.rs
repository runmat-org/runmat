use super::*;
use crate::context::host_allocation::require_unbounded_workspace;
use runmat_builtins::WriteStructOption;
use std::path::Path;

const OPERATION: XmlOperation = XmlOperation::WriteStruct;

#[derive(Clone, Copy)]
enum FileType {
    Xml,
    Json,
}

impl FileType {
    fn from_name(name: &str) -> Option<Self> {
        if name.eq_ignore_ascii_case("json") {
            Some(Self::Json)
        } else if name.eq_ignore_ascii_case("xml") {
            Some(Self::Xml)
        } else {
            None
        }
    }
}

struct Options {
    file_type: FileType,
    pretty: bool,
    root: String,
    attribute_suffix: String,
    preserve_nonfinite: bool,
}

fn invalid_option(message: impl Into<String>) -> RuntimeError {
    xml_error(OPERATION, XmlDiagnosticKind::InvalidOption, message)
}

impl Options {
    fn parse(args: &crate::call::BuiltinArguments, path: &Path) -> BuiltinResult<Self> {
        let mut file_type = path
            .extension()
            .and_then(|s| s.to_str())
            .and_then(FileType::from_name);
        let mut pretty = true;
        let mut root = None;
        let mut attribute_suffix = None;
        let mut preserve_nonfinite = None;
        for index in (2..args.len()).step_by(2) {
            let text = |value: &Value, name| {
                scalar_text(value, OPERATION.name(), name).map_err(|err| {
                    xml_error_with_source(OPERATION, XmlDiagnosticKind::InvalidOption, err)
                })
            };
            let name = text(&args[index], "option name")?;
            let value = &args[index + 1];
            match WriteStructOption::from_name(&name) {
                Some(WriteStructOption::FileType) => {
                    let format = text(value, "FileType")?;
                    file_type = Some(FileType::from_name(&format).ok_or_else(|| {
                        invalid_option("writestruct: FileType must be 'xml' or 'json'")
                    })?);
                }
                Some(WriteStructOption::PrettyPrint) => pretty = bool_option(value, "PrettyPrint")?,
                Some(WriteStructOption::StructNodeName) => {
                    root = Some(text(value, "StructNodeName")?)
                }
                Some(WriteStructOption::AttributeSuffix) => {
                    attribute_suffix = Some(text(value, "AttributeSuffix")?)
                }
                Some(WriteStructOption::PreserveInfAndNaN) => {
                    preserve_nonfinite = Some(bool_option(value, "PreserveInfAndNaN")?);
                }
                None => {
                    return Err(invalid_option(format!(
                        "writestruct: unknown option '{name}'"
                    )))
                }
            }
        }
        let file_type = file_type.ok_or_else(|| {
            invalid_option(
                "writestruct: use a .xml or .json filename, or select FileType explicitly",
            )
        })?;
        match file_type {
            FileType::Xml if preserve_nonfinite.is_some() => {
                return Err(invalid_option(
                    "writestruct: PreserveInfAndNaN applies to JSON files",
                ))
            }
            FileType::Json if root.is_some() || attribute_suffix.is_some() => {
                return Err(invalid_option(
                    "writestruct: StructNodeName and AttributeSuffix apply to XML files",
                ))
            }
            _ => {}
        }
        let root = root.unwrap_or_else(|| "struct".into());
        if matches!(file_type, FileType::Xml) {
            names::XmlName::parse(&root).map_err(|err| {
                xml_error_with_source(OPERATION, XmlDiagnosticKind::InvalidOption, err)
            })?;
        }
        Ok(Self {
            file_type,
            pretty,
            root,
            attribute_suffix: attribute_suffix.unwrap_or_else(|| "Attribute".into()),
            preserve_nonfinite: preserve_nonfinite.unwrap_or(true),
        })
    }
}

fn bool_option(value: &Value, name: &str) -> BuiltinResult<bool> {
    match value {
        Value::Bool(value) => Ok(*value),
        Value::Num(number) if *number == 0.0 || *number == 1.0 => Ok(*number == 1.0),
        Value::Int(number) if number.try_to_u64().is_some_and(|n| n <= 1) => {
            Ok(number.try_to_u64() == Some(1))
        }
        _ => Err(invalid_option(format!(
            "writestruct: {name} must be true, false, 0, or 1"
        ))),
    }
}

#[runtime_builtin(
    name = "writestruct",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::io::repl_fs::xml::writestruct"
)]
async fn writestruct_builtin(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    if args.len() < 2
        || !args.len().is_multiple_of(2)
        || crate::output_count::current_output_count_in(runtime.as_ref())
            .is_some_and(|count| count != 0)
    {
        return Err(xml_error(OPERATION, XmlDiagnosticKind::InvalidArgument,
            "writestruct: expected a structure, a filename, and complete name-value pairs with no outputs"));
    }
    require_unbounded_workspace(
        runtime.as_ref(),
        OPERATION.name(),
        "structure-file serialization needs an unbounded workspace",
    )?;
    let structure = &args[0];
    if !matches!(structure, Value::Struct(_) | Value::StructArray(_)) {
        return Err(xml_error(
            OPERATION,
            XmlDiagnosticKind::InvalidArgument,
            "writestruct: input must be a structure",
        ));
    }
    let path = value_to_path(&args[1], OPERATION.name(), "filename")
        .map_err(|err| xml_error_with_source(OPERATION, XmlDiagnosticKind::InvalidArgument, err))?;
    let options = Options::parse(&args, &path)?;
    let destination = XmlFsPath::capture(path).map_err(|err| xml_io_error(OPERATION, err))?;
    let mut cooperation = XmlCooperation::new(runtime.as_ref(), OPERATION);
    cooperation.completed(0).await?;
    let output = serialize(structure, &options, &mut cooperation)
        .await
        .map_err(|err| {
            if cooperation.is_execution_error(&err) {
                err
            } else {
                xml_error_with_source(OPERATION, XmlDiagnosticKind::Projection, err)
            }
        })?;
    cooperation.completed(output.len()).await?;
    cooperation
        .await_io(destination.write(output.as_bytes()))
        .await?
        .map_err(|err| xml_io_error(OPERATION, err))?;
    Ok(Value::output_list(Vec::new()))
}

async fn serialize(
    structure: &Value,
    options: &Options,
    cooperation: &mut XmlCooperation,
) -> BuiltinResult<String> {
    match options.file_type {
        FileType::Json => crate::builtins::io::json::jsonencode::encode_host_value(
            structure,
            options.pretty,
            !options.preserve_nonfinite,
        ),
        FileType::Xml => {
            let Value::Struct(st) = structure else {
                return Err(xml_error(
                    OPERATION,
                    XmlDiagnosticKind::Projection,
                    "writestruct: an XML document needs a scalar root structure",
                ));
            };
            let style = serialize::StructXmlStyle {
                pretty: options.pretty,
                attribute_suffix: Some(&options.attribute_suffix),
            };
            let mut output = String::from("<?xml version=\"1.0\" encoding=\"UTF-8\"?>");
            if options.pretty {
                output.push('\n');
            }
            style
                .write_struct(&options.root, st.fields.iter(), 0, &mut output, cooperation)
                .await?;
            Ok(output)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_filesystem::{self as fs, FsProvider, MemoryFsProvider};
    use std::sync::Arc;

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn writestruct_uses_selected_provider_for_xml_and_json() {
        let _lock = fs::provider_override_lock();
        let provider = Arc::new(MemoryFsProvider::new());
        let _selected = fs::replace_provider(provider.clone());
        let write = |filename: &str, tail: Vec<Value>| {
            let structure = Value::Struct(StructValue::from_fields_unbounded([
                ("idAtt".into(), Value::string("<&\"")),
                ("n".into(), Value::Num(f64::NAN)),
            ]));
            let mut args = vec![structure, Value::string(filename)];
            args.extend(tail);
            let args = crate::execution::RootedValues::new(args).unwrap().into();
            futures::executor::block_on(writestruct_builtin(None, args))
        };
        let read = |filename| {
            let path = fs::current_dir().unwrap().join(filename);
            let bytes = futures::executor::block_on(provider.read(&path)).unwrap();
            String::from_utf8(bytes).unwrap()
        };

        write("data.json", vec![]).unwrap();
        assert!(read("data.json").contains("\n    \"n\": NaN"));
        write(
            "data.json",
            vec![Value::string("PreserveInfAndNaN"), Value::Bool(false)],
        )
        .unwrap();
        assert!(read("data.json").contains("\n    \"n\": null"));
        write(
            "data.txt",
            vec![
                Value::string("FileType"),
                Value::string("xml"),
                Value::string("StructNodeName"),
                Value::string("Model"),
                Value::string("AttributeSuffix"),
                Value::string("Att"),
                Value::string("PrettyPrint"),
                Value::Num(0.0),
            ],
        )
        .unwrap();
        let xml = read("data.txt");
        assert!(xml.ends_with("<Model id=\"&lt;&amp;&quot;\"><n></n></Model>"));
        let error = write(
            "data.txt",
            vec![
                Value::string("FileType"),
                Value::string("xml"),
                Value::string("StructNodeName"),
                Value::string("not a name"),
            ],
        )
        .unwrap_err();
        assert_eq!(error.identifier(), Some("RunMat:writestruct:InvalidOption"));
        assert_eq!(read("data.txt"), xml);
    }
}
