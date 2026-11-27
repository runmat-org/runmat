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
    if path
        .to_str()
        .and_then(|text| text.split_once("://"))
        .is_some_and(|(scheme, _)| {
            ["s3", "wasb", "wasbs", "hdfs"]
                .iter()
                .any(|known| scheme.eq_ignore_ascii_case(known))
        })
    {
        return Err(xml_error(
            OPERATION,
            XmlDiagnosticKind::InvalidArgument,
            "writestruct: use a path in the selected filesystem; direct cloud URLs are not supported",
        ));
    }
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
        let write_value = |structure: Value, filename: &str, tail: Vec<Value>| {
            let mut args = vec![structure, Value::string(filename)];
            args.extend(tail);
            let args = crate::execution::RootedValues::new(args).unwrap().into();
            futures::executor::block_on(writestruct_builtin(None, args))
        };
        let write = |filename: &str, tail: Vec<Value>| {
            write_value(
                Value::Struct(StructValue::from_fields_unbounded([
                    ("idAtt".into(), Value::string("<&\"")),
                    ("n".into(), Value::Num(f64::NAN)),
                ])),
                filename,
                tail,
            )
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

        let item = |name: &str, count: f64| {
            StructValue::from_fields_unbounded([
                ("Name".into(), Value::string(name)),
                ("Count".into(), Value::Num(count)),
            ])
        };
        let json = |value: Value| {
            write_value(
                value,
                "items.json",
                vec![
                    Value::string("PrettyPrint"),
                    Value::Tensor(runmat_value::Tensor::new(vec![0.0], vec![1, 1]).unwrap()),
                    Value::string("PreserveInfAndNaN"),
                    Value::Bool(false),
                ],
            )
            .unwrap();
            let text = read("items.json");
            assert!(!text.contains('\n'));
            serde_json::from_str::<serde_json::Value>(&text).unwrap()
        };
        let expected = serde_json::json!([
            {"Name": "first", "Count": 7.0},
            {"Name": "second", "Count": null},
        ]);
        assert_eq!(
            json(Value::Struct(item("one", 3.0))),
            serde_json::json!({"Name": "one", "Count": 3.0})
        );
        for shape in [vec![1, 2], vec![2, 1, 1]] {
            let items = Value::StructArray(
                runmat_value::StructArray::new(
                    vec![item("first", 7.0), item("second", f64::NAN)],
                    shape,
                )
                .unwrap(),
            );
            assert_eq!(json(items.clone()), expected);
            let nested = Value::Struct(StructValue::from_fields_unbounded([(
                "Items".into(),
                items,
            )]));
            assert_eq!(json(nested)["Items"], expected);
        }
        let grid = Value::StructArray(
            runmat_value::StructArray::new(
                vec![
                    item("A", 1.0),
                    item("B", 2.0),
                    item("C", 3.0),
                    item("D", 4.0),
                ],
                vec![2, 2],
            )
            .unwrap(),
        );
        let grid = json(grid);
        assert_eq!(grid[0][1]["Name"].as_str(), Some("C"));
        assert_eq!(grid[1][0]["Name"].as_str(), Some("B"));

        for shape in [vec![1, 3], vec![3, 1]] {
            let tags = Value::StringArray(
                runmat_value::StringArray::from_elements_unbounded(
                    vec![
                        "a<&".into(),
                        runmat_value::StringElement::Missing,
                        "c".into(),
                    ],
                    shape,
                )
                .unwrap(),
            );
            let record = StructValue::from_fields_unbounded([
                ("idAttribute".into(), Value::string("r\"")),
                ("Tag".into(), tags),
                (
                    "Exact".into(),
                    Value::Tensor(
                        runmat_value::Tensor::new_integer(
                            runmat_value::IntegerStorage::U64(vec![u64::MAX]),
                            vec![1, 1],
                        )
                        .unwrap(),
                    ),
                ),
            ]);
            write_value(Value::Struct(record), "items.xml", vec![]).unwrap();
            assert_eq!(
                read("items.xml"),
                concat!(
                    "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<struct id=\"r&quot;\">\n",
                    "    <Tag>a&lt;&amp;</Tag>\n    <Tag></Tag>\n    <Tag>c</Tag>\n",
                    "    <Exact>18446744073709551615</Exact>\n</struct>\n",
                )
            );
        }
        let entry = |name: &str, shape: Vec<usize>| {
            let counts = runmat_value::Tensor::new_integer(
                runmat_value::IntegerStorage::U64(vec![u64::MAX, u64::MAX - 1]),
                shape.clone(),
            )
            .unwrap();
            let weights = runmat_value::Tensor::new(vec![0.125, f64::NAN], shape.clone()).unwrap();
            let flags = runmat_value::LogicalArray::new(vec![0, 1], shape).unwrap();
            StructValue::from_fields_unbounded([
                ("idAtt".into(), Value::string(name)),
                ("Count".into(), Value::Tensor(counts)),
                ("Weight".into(), Value::Tensor(weights)),
                ("Flag".into(), Value::LogicalArray(flags)),
                ("Text".into(), Value::string("before\rafter")),
            ])
        };
        let entries = runmat_value::StructArray::new(
            vec![
                entry("first\t\n\r<&\"", vec![1, 2]),
                entry("second", vec![2, 1]),
            ],
            vec![1, 2],
        )
        .unwrap();
        let record = Value::Struct(StructValue::from_fields_unbounded([(
            "Record".into(),
            Value::StructArray(entries),
        )]));
        let attribute_suffix = || vec![Value::string("AttributeSuffix"), Value::string("Att")];
        write_value(record, "siblings.xml", attribute_suffix()).unwrap();
        let siblings = read("siblings.xml");
        assert!(siblings.contains("<Record id=\"first&#x9;&#xA;&#xD;&lt;&amp;&quot;\">"));
        assert_eq!(siblings.matches("<Record id=").count(), 2);
        assert_eq!(
            siblings
                .matches("<Count>18446744073709551615</Count>")
                .count(),
            2
        );
        assert_eq!(siblings.matches("<Text>before&#xD;after</Text>").count(), 2);

        // The existing reader projects repeated leaves to a cell of char vectors.
        // Compare their exact text rather than coercing wide integers to double.
        let mut args = vec![Value::string("siblings.xml")];
        args.extend(attribute_suffix());
        let read_args = crate::execution::RootedValues::new(args).unwrap().into();
        let Value::Struct(reader) =
            futures::executor::block_on(super::super::readstruct_builtin(None, read_args)).unwrap()
        else {
            panic!("expected root structure");
        };
        // readstruct.html: repeated elements are a structure array, numeric
        // text is a double and other text a string scalar.
        let Some(Value::StructArray(entries)) = reader.fields.get("Record") else {
            panic!("expected repeated Record elements");
        };
        assert_eq!(entries.len(), 2);
        let attrs = ["first\t\n\r<&\"", "second"];
        for (index, expected_id) in attrs.into_iter().enumerate() {
            let entry = entries.get_linear(index).expect("Record element");
            assert_eq!(entry.fields.get("idAtt"), Some(&Value::string(expected_id)));
            assert_eq!(
                entry.fields.get("Text"),
                Some(&Value::string("before\rafter"))
            );
            for (name, expected) in [
                (
                    "Count",
                    [
                        Value::Num(18446744073709551615.0),
                        Value::Num(18446744073709551614.0),
                    ],
                ),
                ("Weight", [Value::Num(0.125), Value::string("")]),
                ("Flag", [Value::string("false"), Value::string("true")]),
            ] {
                let Some(Value::Cell(values)) = entry.fields.get(name) else {
                    panic!("expected repeated {name} elements");
                };
                assert_eq!(values.data(), expected.as_slice());
            }
        }

        let nonscalar_attribute = Value::Struct(StructValue::from_fields_unbounded([(
            "idAtt".into(),
            Value::Tensor(runmat_value::Tensor::new(vec![0.0, 1.0], vec![1, 2]).unwrap()),
        )]));
        let error =
            write_value(nonscalar_attribute, "siblings.xml", attribute_suffix()).unwrap_err();
        assert_eq!(
            error.identifier(),
            Some("RunMat:writestruct:ProjectionFailed")
        );
        assert_eq!(read("siblings.xml"), siblings);
        let numeric_matrix = Value::Struct(StructValue::from_fields_unbounded([(
            "Count".into(),
            Value::Tensor(runmat_value::Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap()),
        )]));
        // A matrix field becomes sibling elements in column-major order.
        write_value(numeric_matrix, "matrix.xml", vec![]).unwrap();
        let matrix = read("matrix.xml");
        let counts: Vec<&str> = matrix
            .split("<Count>")
            .skip(1)
            .map(|rest| rest.split("</Count>").next().unwrap())
            .collect();
        assert_eq!(counts, ["1", "2", "3", "4"]);
        let before = read("items.xml");
        let nonscalar = Value::StructArray(
            runmat_value::StructArray::new(vec![item("A", 1.0), item("B", 2.0)], vec![1, 2])
                .unwrap(),
        );
        let error = write_value(nonscalar, "items.xml", vec![]).unwrap_err();
        assert_eq!(
            error.identifier(),
            Some("RunMat:writestruct:ProjectionFailed")
        );
        assert_eq!(read("items.xml"), before);
        for uri in [
            "s3://bucket/a.xml",
            "wasb://bucket/a.json",
            "hdfs://store/a.xml",
        ] {
            let error = write(uri, vec![]).unwrap_err();
            assert_eq!(
                error.identifier(),
                Some("RunMat:writestruct:InvalidArgument")
            );
        }
    }

    struct ManagedParallel(crate::context::host_effect::ManagedHostEffectLedger);

    impl crate::context::RuntimeParallelService for ManagedParallel {
        fn supports(&self, _: crate::context::ParallelCapability) -> bool {
            false
        }
        fn placement_resources(&self) -> crate::context::RuntimeParallelResources {
            let snapshot = self.0.snapshot();
            crate::context::RuntimeParallelResources {
                memory_available_bytes: Some(snapshot.free_bytes()),
                epoch: snapshot.epoch,
                ..crate::context::RuntimeParallelResources::default()
            }
        }
        fn managed_host_effect_ledger(
            &self,
        ) -> Option<crate::context::host_effect::ManagedHostEffectLedger> {
            Some(self.0.clone())
        }
    }

    /// A finite-memory session writes XML and JSON through the staged
    /// replacement, in pieces, with the same bytes as an unbounded session
    /// (www.mathworks.com/help/matlab/ref/writestruct.html).
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn writestruct_streams_in_a_finite_memory_session() {
        let _lock = fs::provider_override_lock();
        let provider = Arc::new(MemoryFsProvider::new());
        let _selected = fs::replace_provider(provider.clone());
        let ledger = crate::context::host_effect::ManagedHostEffectLedger::new(1 << 30);
        let managed = RuntimeContext::new(std::rc::Rc::new(
            crate::execution::RuntimeExecutionService::new(),
        ))
        .with_service_ports(
            crate::context::RuntimeServicePorts::default()
                .with_parallel(std::rc::Rc::new(ManagedParallel(ledger))),
        );
        assert!(matches!(
            crate::context::host_allocation::HostAllocationReceipt::policy(Some(&managed)),
            Ok(crate::context::host_allocation::HostAllocationPolicy::Managed)
        ));
        let measurements = runmat_value::Tensor::new(
            (0..30_000).map(|i| f64::from(i) / 8.0).collect(),
            vec![1, 30_000],
        )
        .unwrap();
        let long_text = "<a & b>\r".repeat(20_000);
        let document = Value::Struct(StructValue::from_fields_unbounded([
            ("idAttr".into(), Value::string("x&\"y")),
            ("Measurement".into(), Value::Tensor(measurements)),
            ("Notes".into(), Value::string(&long_text)),
        ]));
        let write = |runtime: Option<RuntimeContext>, filename: &str| {
            let mut args = vec![document.clone(), Value::string(filename)];
            if filename.ends_with(".xml") {
                args.extend([Value::string("AttributeSuffix"), Value::string("Attr")]);
            }
            let args = crate::execution::RootedValues::new(args).unwrap().into();
            futures::executor::block_on(writestruct_builtin(runtime, args))
        };
        let read = |filename: &str| {
            let path = fs::current_dir().unwrap().join(filename);
            futures::executor::block_on(provider.read(&path)).unwrap()
        };
        for extension in ["xml", "json"] {
            let streamed = format!("managed.{extension}");
            let whole = format!("unbounded.{extension}");
            write(Some(managed.clone()), &streamed).unwrap();
            write(None, &whole).unwrap();
            let bytes = read(&streamed);
            assert!(bytes.len() > 4 * super::super::output::FLUSH_BYTES);
            assert_eq!(bytes, read(&whole), "{extension}");
        }
        let xml = String::from_utf8(read("managed.xml")).unwrap();
        assert!(xml.starts_with(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<struct id=\"x&amp;&quot;y\">\n"
        ));
        assert!(xml.contains("<Notes>&lt;a &amp; b&gt;&#xD;&lt;a"));
        assert_eq!(xml.matches("<Measurement>").count(), 30_000);
    }
}
