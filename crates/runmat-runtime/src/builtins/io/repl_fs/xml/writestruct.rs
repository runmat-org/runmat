use super::output::{JsonText, StructFileStage, XmlSink};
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
    let from_double = |number: f64| (number == 0.0 || number == 1.0).then_some(number == 1.0);
    let flag = match value {
        Value::Bool(value) => Some(*value),
        Value::LogicalArray(array) if array.data.len() == 1 => Some(array.data[0] != 0),
        Value::Num(number) => from_double(*number),
        Value::Int(number) => number.try_to_u64().filter(|&n| n <= 1).map(|n| n == 1),
        Value::Tensor(tensor) if tensor.len() == 1 => tensor
            .numeric_value_at(0)
            .and_then(|number| from_double(number.materialize_f64())),
        _ => None,
    };
    flag.ok_or_else(|| invalid_option(format!("writestruct: {name} must be true, false, 0, or 1")))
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
    match StructFileStage::begin(runtime.as_ref(), OPERATION, &destination, &mut cooperation)
        .await?
    {
        Some(mut stage) => {
            let mut out = XmlSink::staged(&mut stage);
            serialize(structure, &options, &mut out, &mut cooperation)
                .await
                .map_err(|err| projection_error(&cooperation, err))?;
            out.finish(&mut cooperation).await?;
            stage.finish(&mut cooperation).await?;
        }
        None => {
            // A provider without staged replacement takes the document in one
            // write, so it is built whole first.
            require_unbounded_workspace(
                runtime.as_ref(),
                OPERATION.name(),
                "the selected filesystem cannot stage a replacement, so the structure file must be built whole before it is written",
            )?;
            let mut out = XmlSink::buffer();
            serialize(structure, &options, &mut out, &mut cooperation)
                .await
                .map_err(|err| projection_error(&cooperation, err))?;
            let output = out.into_string();
            cooperation.completed(output.len()).await?;
            cooperation
                .await_io(destination.write(output.as_bytes()))
                .await?
                .map_err(|err| xml_io_error(OPERATION, err))?;
        }
    }
    Ok(Value::output_list(Vec::new()))
}

/// Serializer failures report as projection errors; cancellation and staged
/// I/O failures keep their own identifiers.
fn projection_error(cooperation: &XmlCooperation, err: RuntimeError) -> RuntimeError {
    if cooperation.is_execution_error(&err)
        || err.identifier() == Some(OPERATION.identifier(XmlDiagnosticKind::Io))
        || err.identifier() == Some(OPERATION.identifier(XmlDiagnosticKind::Cancelled))
    {
        err
    } else {
        xml_error_with_source(OPERATION, XmlDiagnosticKind::Projection, err)
    }
}

async fn serialize(
    structure: &Value,
    options: &Options,
    out: &mut XmlSink<'_, '_>,
    cooperation: &mut XmlCooperation,
) -> BuiltinResult<()> {
    match options.file_type {
        FileType::Json => {
            let mut text = JsonText { out, cooperation };
            crate::builtins::io::json::jsonencode::stream_structure_file(
                structure,
                options.pretty,
                !options.preserve_nonfinite,
                &mut text,
            )
            .await
        }
        FileType::Xml => {
            let style = serialize::StructXmlStyle {
                pretty: options.pretty,
                attribute_suffix: Some(&options.attribute_suffix),
            };
            out.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>");
            if options.pretty {
                out.push('\n');
            }
            match structure {
                Value::Struct(st) => {
                    style
                        .write_struct(&options.root, st.fields.iter(), 0, out, cooperation)
                        .await
                }
                Value::StructArray(array) if array.len() == 1 => {
                    let element = array.get_linear(0).expect("scalar structure array");
                    style
                        .write_struct(&options.root, element.fields.iter(), 0, out, cooperation)
                        .await
                }
                _ => Err(xml_error(
                    OPERATION,
                    XmlDiagnosticKind::Projection,
                    "writestruct: an XML document needs a scalar root structure",
                )),
            }
        }
    }
}

#[cfg(test)]
#[path = "writestruct_tests.rs"]
mod tests;
