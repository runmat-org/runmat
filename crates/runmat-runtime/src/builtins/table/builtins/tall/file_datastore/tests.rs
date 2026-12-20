use super::*;
use futures::executor::block_on;
use runmat_filesystem::{
    pinned::{InputManifest, PinnedContent, PinnedEntry, PinnedFsProvider},
    CapturedReadScope, FsProvider, MemoryFsProvider,
};
use runmat_value::StringArray;
use std::{cell::Cell, ops::ControlFlow, path::Path, rc::Rc, sync::Arc};

async fn call(runtime: &RuntimeContext, name: &str, args: &[Value]) -> BuiltinResult<RootedValue> {
    crate::call_builtin_async_in_context(runtime, name, args).await
}

// This fixture has no authored user functions. Like an actual selected source
// program, it can complete name lookup and select an exact catalog target. It
// issues no portable snapshot or worker authority.
struct DatastoreTestProgram;

impl crate::call::descriptor::FunctionNameResolver for DatastoreTestProgram {
    fn resolve_function(&self, _: &str) -> Option<runmat_types::FunctionId> {
        None
    }

    fn name_resolution_completeness(&self) -> crate::call::descriptor::NameResolutionCompleteness {
        crate::call::descriptor::NameResolutionCompleteness::Complete
    }
}

impl crate::execution::DeferredGraphSnapshot for DatastoreTestProgram {
    fn select_repeatable_callable(
        &self,
        runtime: &RuntimeContext,
        target: RootedValue,
    ) -> BuiltinResult<RepeatableCallable> {
        RepeatableCallable::select_rooted(Some(runtime), target, self)
    }

    fn snapshot(
        &self,
        _: &crate::execution::DeferredInvocation,
        _: runmat_execution::value::ValueLimits,
        _: Option<&crate::execution::value_codec::ValidationWorkspaceOwner>,
    ) -> Result<
        crate::execution::DeferredGraphCapture,
        crate::execution::value_codec::ValueCodecError,
    > {
        Err(
            crate::execution::value_codec::ValueCodecError::Unsupported {
                path: "$".into(),
                rule: "datastore fixture has no portable program".into(),
            },
        )
    }
}

async fn verify_pinned_folders(runtime: &RuntimeContext) {
    for (location, recurse, extension, expected) in [
        (
            "folder",
            false,
            None,
            &["direct file", "different extension"][..],
        ),
        (
            "folder",
            true,
            Some(".txt"),
            &["direct file", "nested file"][..],
        ),
        ("folder/*.txt", false, None, &["direct file"][..]),
        (
            "fold*",
            false,
            None,
            &["direct file", "different extension"][..],
        ),
    ] {
        let mut args = vec![
            Value::from(location),
            Value::from("ReadFcn"),
            Value::function_handle("fileread".into()),
            Value::from("IncludeSubfolders"),
            Value::Bool(recurse),
        ];
        if let Some(extension) = extension {
            args.extend([Value::from("FileExtensions"), Value::from(extension)]);
        }
        let descriptor = call(runtime, "fileDatastore", &args).await.unwrap();
        let tall = call(runtime, "tall", &[descriptor.value().clone()])
            .await
            .unwrap();
        let suffix = call(runtime, "tail", &[tall.value().clone(), Value::Num(2.0)])
            .await
            .unwrap();
        let gathered = call(runtime, "gather", &[suffix.value().clone()])
            .await
            .unwrap();
        let all = call(runtime, "readall", &[descriptor.value().clone()])
            .await
            .unwrap();
        assert_eq!(all.value(), gathered.value());
        let args = std::slice::from_ref(descriptor.value());
        for text in expected {
            assert_eq!(
                call(runtime, "datastore.hasdata", args)
                    .await
                    .unwrap()
                    .value(),
                &Value::Bool(true)
            );
            assert_eq!(
                call(runtime, "datastore.read", args).await.unwrap().value(),
                &Value::CharArray(CharArray::new_row(text))
            );
            assert_eq!(
                call(runtime, "readall", args).await.unwrap().value(),
                all.value()
            );
        }
        assert_eq!(
            call(runtime, "datastore.hasdata", args)
                .await
                .unwrap()
                .value(),
            &Value::Bool(false)
        );
        assert!(call(runtime, "datastore.read", args).await.is_err());
        crate::call_builtin_async_with_outputs_in_context(runtime, "datastore.reset", args, 0)
            .await
            .unwrap();
        let first = call(runtime, "datastore.preview", args).await.unwrap();
        assert_eq!(
            call(runtime, "datastore.read", args).await.unwrap().value(),
            first.value()
        );
        let Value::Cell(result) = gathered.value() else {
            panic!("folder reader returns nonuniform cells");
        };
        assert_eq!(result.shape(), [expected.len(), 1]);
        for (index, text) in expected.iter().enumerate() {
            assert_eq!(
                result.get_column_major(index),
                Some(&Value::CharArray(CharArray::new_row(text))),
            );
        }
    }

    let descriptor = call(
        runtime,
        "fileDatastore",
        &[
            Value::from("folder/**/*.txt"),
            Value::from("ReadFcn"),
            Value::function_handle("fileread".into()),
        ],
    )
    .await
    .unwrap();
    let failure = call(runtime, "tall", &[descriptor.value().clone()])
        .await
        .unwrap_err();
    assert_eq!(
        failure.identifier(),
        Some("RunMat:tall:FileDatastoreWildcard")
    );
}

#[derive(Clone, Copy)]
enum ReaderRows {
    Numeric,
    Table,
    Timetable,
    Categorical,
}

async fn verify_partial_readers(runtime: &RuntimeContext) {
    for rows in [
        ReaderRows::Numeric,
        ReaderRows::Table,
        ReaderRows::Timetable,
        ReaderRows::Categorical,
    ] {
        verify_partial_reader(runtime, rows).await;
    }
}

async fn verify_partial_reader(runtime: &RuntimeContext, rows: ReaderRows) {
    use crate::builtins::table::{
        categorical_categories, categorical_observation_labels,
        object::{replace_struct_fields, sync_table_properties, table_public_properties},
        prelude::{CATEGORICAL_CLASS, DESCRIPTION, TABLE_CLASS, TIMETABLE_CLASS, VARIABLE_UNITS},
        table_variable_names_from_object, table_variables_ref, timetable_row_times,
    };
    let original = runtime.cancellation();
    let mut reader =
        crate::execution::scoped_callable::Scope::new(Some(runtime), Some(&original)).unwrap();
    let visits = Cell::new(0usize);
    let observed = &visits;
    let result = reader
        .run(
            |handle, child| {
                Ok(async move {
                    let runtime = child.as_ref().unwrap();
                    let paths = Value::StringArray(
                        StringArray::new(
                            vec!["rows-a.txt".into(), "rows-b.txt".into()],
                            vec![2, 1],
                        )
                        .unwrap(),
                    );
                    let store = call(
                        runtime,
                        "fileDatastore",
                        &[
                            paths,
                            Value::from("ReadFcn"),
                            Value::ScopedFunctionHandle(handle),
                            Value::from("UniformRead"),
                            Value::Bool(true),
                            Value::from("ReadMode"),
                            Value::from("partialfile"),
                        ],
                    )
                    .await?;
                    let source = call(runtime, "tall", &[store.value().clone()]).await?;
                    let computed =
                        call(runtime, "tail", &[source.value().clone(), Value::Num(4.0)]).await?;
                    assert_eq!(observed.get(), 0);
                    call(runtime, "gather", &[computed.value().clone()]).await
                })
            },
            async |request| {
                assert_eq!(request.requested_outputs, 3);
                let args = request.arguments.view();
                let Some(Value::CharArray(path)) = args.get(0) else {
                    panic!("selected path argument")
                };
                let path = runmat_value::decode_utf16_code_units(path.data()).unwrap();
                let index = match args.get(1) {
                    Some(Value::Tensor(empty)) if empty.shape() == [0, 0] => None,
                    Some(Value::Int(runmat_value::IntValue::U32(index))) => Some(*index as usize),
                    _ => panic!("exact partial reader state"),
                };
                let (data, next, done) = if let Some(index) = index {
                    let content = runmat_filesystem::read_async(&path).await.unwrap();
                    let content = std::str::from_utf8(&content).unwrap();
                    let line = content.lines().nth(index).expect("partial record");
                    let mut numbers: Vec<f64> = line
                        .split_whitespace()
                        .map(|number| number.parse::<f64>().unwrap())
                        .collect();
                    let data = match rows {
                        ReaderRows::Numeric => {
                            Value::Tensor(Tensor::new(numbers, vec![1, 2]).unwrap())
                        }
                        ReaderRows::Categorical => {
                            let (label, categories) = match numbers[0] {
                                1.0 => (Value::string("first"), ["first", "shared"]),
                                2.0 => (
                                    Value::String(runmat_value::StringElement::Missing),
                                    ["shared", "first"],
                                ),
                                3.0 => (Value::string("shared"), ["shared", "first"]),
                                _ => (Value::string("last"), ["last", "shared"]),
                            };
                            let categories = Value::StringArray(
                                StringArray::new(
                                    categories.into_iter().map(str::to_owned).collect(),
                                    vec![1, 2],
                                )
                                .unwrap(),
                            );
                            call(runtime, "categorical", &[label, categories])
                                .await?
                                .value()
                                .clone()
                        }
                        ReaderRows::Table | ReaderRows::Timetable => {
                            let observation = numbers[0];
                            let names = if observation != 1.0 {
                                numbers.reverse();
                                ["B", "A"]
                            } else {
                                ["A", "B"]
                            };
                            let names = Value::StringArray(
                                StringArray::new(
                                    names.into_iter().map(str::to_owned).collect(),
                                    vec![1, 2],
                                )
                                .unwrap(),
                            );
                            let mut args = numbers.into_iter().map(Value::Num).collect::<Vec<_>>();
                            args.extend([Value::from("VariableNames"), names]);
                            let name = if matches!(rows, ReaderRows::Timetable) {
                                let times =
                                    crate::builtins::duration::duration_object_from_days_tensor(
                                        Some(runtime),
                                        Tensor::new(vec![observation], vec![1, 1]).unwrap(),
                                        "d",
                                    )?;
                                args.extend([Value::from("RowTimes"), times]);
                                "timetable"
                            } else {
                                "table"
                            };
                            let value = call(runtime, name, &args).await?;
                            if observation == 1.0 || observation == 4.0 {
                                let Value::Object(mut table) = value.value().clone() else {
                                    panic!("tabular callback output");
                                };
                                let updates = if observation == 1.0 {
                                    vec![(DESCRIPTION, Value::string("first batch"))]
                                } else {
                                    let units = StringArray::new(
                                        vec!["s".to_owned(), "m".to_owned()],
                                        vec![1, 2],
                                    )
                                    .unwrap();
                                    vec![
                                        (DESCRIPTION, Value::string("later batch")),
                                        (VARIABLE_UNITS, Value::StringArray(units)),
                                    ]
                                };
                                let properties = table_public_properties(&table)?;
                                let (properties, _lease) =
                                    replace_struct_fields(Some(runtime), &properties, &updates)?;
                                sync_table_properties(Some(runtime), &mut table, properties)?;
                                Value::Object(table)
                            } else {
                                value.value().clone()
                            }
                        }
                    };
                    (data, index + 1, index + 1 == content.lines().count())
                } else {
                    // Explicit initialization can advance the reader
                    // without yielding a row or ending the file.
                    (Value::Tensor(Tensor::zeros(vec![0, 0])), 0, false)
                };
                observed.set(observed.get() + 1);
                let outputs = runmat_value::ValueSequence::comma_separated(vec![
                    data,
                    Value::Int(runmat_value::IntValue::U32(next as u32)),
                    Value::Bool(done),
                ])
                .unwrap();
                Ok(ControlFlow::<(), _>::Continue(
                    RootedValueSequence::in_context(outputs, runtime)?,
                ))
            },
        )
        .await
        .unwrap();
    let ControlFlow::Continue(result) = result else {
        panic!("partial reader completes normally")
    };
    assert_eq!(visits.get(), 7);
    match rows {
        ReaderRows::Numeric => {
            let Value::Tensor(result) = result.value() else {
                panic!("partial rows are concatenated")
            };
            assert_eq!(result.shape(), [4, 2]);
            assert_eq!(
                result.materialize_f64(),
                [2., 3., 4., 5., 12., 13., 14., 15.]
            );
        }
        ReaderRows::Categorical => {
            let Value::Object(result) = result.value() else {
                panic!("categorical callback classes are retained");
            };
            assert!(result.is_class(CATEGORICAL_CLASS));
            assert_eq!(
                categorical_categories(result).unwrap(),
                ["first", "shared", "last"]
            );
            assert_eq!(
                categorical_observation_labels(result).unwrap(),
                [
                    None,
                    Some("shared".to_owned()),
                    Some("last".to_owned()),
                    Some("last".to_owned())
                ],
            );
        }
        ReaderRows::Table | ReaderRows::Timetable => {
            let Value::Object(result) = result.value() else {
                panic!("partial tabular rows retain their class")
            };
            assert!(result.is_class(if matches!(rows, ReaderRows::Timetable) {
                TIMETABLE_CLASS
            } else {
                TABLE_CLASS
            }));
            assert_eq!(
                table_variable_names_from_object(result).unwrap(),
                ["A", "B"]
            );
            let columns = table_variables_ref(result).unwrap().unwrap();
            for (name, expected) in [("A", [2., 3., 4., 5.]), ("B", [12., 13., 14., 15.])] {
                let Some(Value::Tensor(values)) = columns.fields.get(name) else {
                    panic!("tabular numeric column")
                };
                assert_eq!(values.shape(), [4, 1]);
                assert_eq!(values.materialize_f64(), expected);
            }
            let metadata = table_public_properties(result).unwrap();
            assert_eq!(
                metadata.fields.get(DESCRIPTION),
                Some(&Value::string("first batch"))
            );
            let (units, _) = crate::builtins::table::text_list_strings(
                metadata
                    .fields
                    .get(VARIABLE_UNITS)
                    .expect("tabular variable units"),
            );
            assert_eq!(units[..2], ["m", "s"]);
            if matches!(rows, ReaderRows::Timetable) {
                let Some(Value::Object(times)) = timetable_row_times(result).unwrap() else {
                    panic!("timetable retains its typed row axis")
                };
                assert!(times.is_class(runmat_types::standard::DURATION));
                let Some(Value::Tensor(times)) =
                    times.property(runmat_builtins::DURATION_DAYS_PROPERTY)
                else {
                    panic!("duration payload")
                };
                assert_eq!(times.materialize_f64(), [2., 3., 4., 5.]);
            }
        }
    }
}

#[test]
fn pinned_file_datastore_tail_defers_reads_and_retains_only_trailing_cells() {
    let _lock = runmat_filesystem::provider_override_lock();
    let base = Arc::new(MemoryFsProvider::with_current_dir("/data"));
    let _provider = runmat_filesystem::replace_provider(base.clone());
    let (scope, _) = CapturedReadScope::capture(&[Path::new(".")], None).unwrap();
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_selected_graph_program(crate::execution::DeferredGraphProgram::new(Rc::new(
            DatastoreTestProgram,
        )));
    let (tail, extracted) = block_on(async {
        let mut entries = Vec::new();
        for (path, content) in [
            ("/data/first.txt", "first"),
            ("/data/second.txt", "second"),
            ("/data/last.txt", "last"),
            ("/data/matches-a.txt", "a12b3"),
            ("/data/matches-b.txt", "c7d89"),
            ("/data/matches-uneven.txt", "e5"),
            ("/data/rows-a.txt", "1 11\n2 12\n3 13\n"),
            ("/data/rows-b.txt", "4 14\n5 15\n"),
            ("/data/lines-a.txt", "a1 b22\nc3 d44"),
            ("/data/lines-b.txt", "e5 f66"),
            ("/data/folder/a.txt", "direct file"),
            ("/data/folder/b.log", "different extension"),
            ("/data/folder/sub/c.txt", "nested file"),
        ] {
            let version = base
                .publish_output(Path::new(path), content.as_bytes(), None)
                .await
                .unwrap();
            entries.push(PinnedEntry {
                path: path.to_owned(),
                content: PinnedContent::File {
                    version_id: version,
                    size: content.len() as u64,
                },
            });
        }
        let first_version = match &entries[0].content {
            PinnedContent::File { version_id, .. } => version_id.clone(),
            PinnedContent::Directory {} => unreachable!(),
        };
        let manifest = InputManifest {
            snapshot_id: "fixture".into(),
            entries,
        };
        let pinned = Arc::new(PinnedFsProvider::new(base.clone(), manifest.clone()).unwrap());
        pinned
            .write(
                Path::new("/data/folder/z-output.txt"),
                b"selected output only",
            )
            .await
            .unwrap();
        base.write(Path::new("/data/folder/zz-live.txt"), b"live provider only")
            .await
            .unwrap();
        let selected = scope.pinned(pinned).unwrap();
        let (tail, extracted) = selected
            .run(async {
                assert!(runmat_filesystem::LiveDatastoreScope::capture().is_err());
                let paths = Value::StringArray(
                    StringArray::new(
                        vec!["first.txt".into(), "second.txt".into(), "last.txt".into()],
                        vec![3, 1],
                    )
                    .unwrap(),
                );
                let store = call(
                    &runtime,
                    "fileDatastore",
                    &[
                        paths,
                        Value::from("ReadFcn"),
                        Value::function_handle("fileread".into()),
                    ],
                )
                .await
                .unwrap();
                let unselected = runtime.clone().without_selected_graph_program();
                let failure = call(&unselected, "tall", &[store.value().clone()])
                    .await
                    .unwrap_err();
                assert_eq!(failure.identifier(), Some("RunMat:tall:UnboundReader"));
                let source = call(&runtime, "tall", &[store.value().clone()])
                    .await
                    .unwrap();
                let unary = call(&runtime, "uminus", &[source.value().clone()])
                    .await
                    .unwrap_err();
                assert_eq!(unary.identifier(), Some("RunMat:tall:UnsupportedSource"));
                let tail = call(&runtime, "tail", &[source.value().clone(), Value::Num(2.0)])
                    .await
                    .unwrap();
                let result = call(&runtime, "gather", &[tail.value().clone()])
                    .await
                    .unwrap();
                let Value::Cell(result) = result.value() else {
                    panic!("tall cell result")
                };
                assert_eq!(result.shape(), [2, 1]);
                for (index, text) in ["second", "last"].into_iter().enumerate() {
                    assert_eq!(
                        result.get_column_major(index),
                        Some(&Value::CharArray(CharArray::new_row(text)))
                    );
                }
                let capture = {
                    let _scope = runtime.enter();
                    crate::console::begin_capture().unwrap()
                };
                let preview = crate::call_builtin_async_with_outputs_in_context(
                    &runtime,
                    "tail",
                    &[source.value().clone(), Value::Num(1.0)],
                    0,
                )
                .await
                .unwrap();
                assert!(matches!(preview.value(), Value::OutputList(values) if values.is_empty()));
                let text = capture.finish().unwrap();
                assert!(text.contains("last") && !text.contains("second"));
                let paths = Value::StringArray(
                    StringArray::new(vec!["rows-a.txt".into(), "rows-b.txt".into()], vec![2, 1])
                        .unwrap(),
                );
                let store = call(
                    &runtime,
                    "fileDatastore",
                    &[
                        paths,
                        Value::from("ReadFcn"),
                        Value::function_handle("readmatrix".into()),
                        Value::from("UniformRead"),
                        Value::Bool(true),
                    ],
                )
                .await
                .unwrap();
                let source = call(&runtime, "tall", &[store.value().clone()])
                    .await
                    .unwrap();
                let Value::Object(object) = source.value() else {
                    panic!("expected deferred uniform plan")
                };
                assert_eq!(object.deferred_tall().unwrap().underlying_class(), None);
                let suffix = call(&runtime, "tail", &[source.value().clone(), Value::Num(4.0)])
                    .await
                    .unwrap();
                let grouped = call(&runtime, "gather", &[suffix.value().clone()])
                    .await
                    .unwrap();
                let Value::Tensor(grouped) = grouped.value() else {
                    panic!("expected numeric batches in one array")
                };
                assert_eq!(grouped.shape(), [4, 2]);
                assert_eq!(
                    grouped.materialize_f64(),
                    [2., 3., 4., 5., 12., 13., 14., 15.]
                );
                verify_partial_readers(&runtime).await;
                verify_pinned_folders(&runtime).await;
                let extracted = verify_pinned_text_extraction(&runtime).await;
                (tail, extracted)
            })
            .await
            .unwrap();

        let replacement = scope
            .pinned(Arc::new(
                PinnedFsProvider::new(base.clone(), manifest).unwrap(),
            ))
            .unwrap();
        replacement
            .run(async {
                for value in [&tail, &extracted] {
                    let error = call(&runtime, "gather", &[value.value().clone()])
                        .await
                        .unwrap_err();
                    assert_eq!(error.identifier(), Some("RunMat:tall:StaleInput"));
                }
            })
            .await
            .unwrap();

        // This version is still selected by the manifest but can no
        // longer be read. Planning succeeds without inspecting bytes.
        // Gathering must read the first file despite requesting the last.
        base.remove_output(Path::new("/data/first.txt"), &first_version)
            .await
            .unwrap();
        base.write(Path::new("/data/first.txt"), b"newer")
            .await
            .unwrap();
        let tail = selected
            .run(async {
                let tail = call(&runtime, "tail", &[tail.value().clone(), Value::Num(1.0)])
                    .await
                    .unwrap();
                assert!(call(&runtime, "gather", &[tail.value().clone()])
                    .await
                    .is_err());
                let first = text_file_source(&runtime, &["first.txt"]).await;
                let extracted = call(
                    &runtime,
                    "extract",
                    &[first.value().clone(), Value::Num(1.0)],
                )
                .await
                .unwrap();
                assert!(call(&runtime, "gather", &[extracted.value().clone()])
                    .await
                    .is_err());
                tail
            })
            .await
            .unwrap();
        (tail, extracted)
    });
    let error = block_on(crate::call_builtin_async_in_context(
        &runtime,
        "gather",
        &[tail.value().clone()],
    ))
    .unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:tall:FileDatastoreInput"));
    let error = block_on(call(&runtime, "gather", &[extracted.value().clone()])).unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:tall:FileDatastoreInput"));
}

async fn text_file_source(runtime: &RuntimeContext, paths: &[&str]) -> RootedValue {
    let paths = Value::StringArray(
        StringArray::new(
            paths.iter().map(|path| (*path).into()).collect(),
            vec![paths.len(), 1],
        )
        .unwrap(),
    );
    let datastore = call(
        runtime,
        "fileDatastore",
        &[
            paths,
            Value::from("ReadFcn"),
            Value::function_handle("fileread".into()),
        ],
    )
    .await
    .unwrap();
    call(runtime, "tall", &[datastore.value().clone()])
        .await
        .unwrap()
}

async fn verify_pinned_text_extraction(runtime: &RuntimeContext) -> RootedValue {
    async fn verify(
        runtime: &RuntimeContext,
        plan: &RootedValue,
        shape: &[usize],
        expected: &[&str],
    ) {
        let result = call(runtime, "gather", &[plan.value().clone()])
            .await
            .unwrap();
        let Value::Cell(cells) = result.value() else {
            panic!("file-backed extraction must preserve the cell result");
        };
        assert_eq!(cells.shape(), shape);
        assert_eq!(cells.data().len(), expected.len());
        for (index, text) in expected.iter().enumerate() {
            assert_eq!(
                cells.get_column_major(index),
                Some(&Value::CharArray(CharArray::new_row(text)))
            );
        }
    }

    let pair = text_file_source(runtime, &["matches-a.txt", "matches-b.txt"]).await;
    let positions = Tensor::new(vec![5.0, 2.0], vec![2, 1]).unwrap();
    let selected = call(
        runtime,
        "extract",
        &[pair.value().clone(), Value::Tensor(positions)],
    )
    .await
    .unwrap();
    verify(runtime, &selected, &[2, 1], &["3", "7"]).await;

    let empty = call(
        runtime,
        "extract",
        &[pair.value().clone(), Value::from("z")],
    )
    .await
    .unwrap();
    verify(runtime, &empty, &[2, 0], &[]).await;

    let pattern = call(runtime, "digitsPattern", &[]).await.unwrap();
    let matches = call(
        runtime,
        "extract",
        &[pair.value().clone(), pattern.value().clone()],
    )
    .await
    .unwrap();
    verify(runtime, &matches, &[2, 2], &["12", "7", "3", "89"]).await;

    let single = text_file_source(runtime, &["matches-a.txt"]).await;
    let singleton = call(
        runtime,
        "extract",
        &[single.value().clone(), pattern.value().clone()],
    )
    .await
    .unwrap();
    verify(runtime, &singleton, &[2, 1], &["12", "3"]).await;

    let uneven = text_file_source(runtime, &["matches-a.txt", "matches-uneven.txt"]).await;
    let deferred = call(
        runtime,
        "extract",
        &[uneven.value().clone(), pattern.value().clone()],
    )
    .await
    .unwrap();
    let failure = call(runtime, "gather", &[deferred.value().clone()])
        .await
        .unwrap_err();
    assert_eq!(failure.identifier(), Some("RunMat:extract:InvalidArgument"));
    verify_uniform_text_extraction(runtime).await;
    matches
}

/// UniformRead=true: the reads concatenate into one text column, and extract
/// gives one result row per line.
async fn verify_uniform_text_extraction(runtime: &RuntimeContext) {
    let paths = Value::StringArray(
        StringArray::new(vec!["lines-a.txt".into(), "lines-b.txt".into()], vec![2, 1]).unwrap(),
    );
    let store = call(
        runtime,
        "fileDatastore",
        &[
            paths,
            Value::from("ReadFcn"),
            Value::function_handle("readlines".into()),
            Value::from("UniformRead"),
            Value::Bool(true),
        ],
    )
    .await
    .unwrap();
    let source = call(runtime, "tall", &[store.value().clone()])
        .await
        .unwrap();
    let pattern = call(runtime, "digitsPattern", &[]).await.unwrap();
    for (selector, shape, expected) in [
        (
            pattern.value().clone(),
            [3, 2],
            &["1", "3", "5", "22", "44", "66"][..],
        ),
        (Value::Num(1.0), [3, 1], &["a", "c", "e"][..]),
    ] {
        let extracted = call(runtime, "extract", &[source.value().clone(), selector])
            .await
            .unwrap();
        let gathered = call(runtime, "gather", &[extracted.value().clone()])
            .await
            .unwrap();
        let Value::StringArray(text) = gathered.value() else {
            panic!("uniform extraction returns a string array")
        };
        assert_eq!(text.shape(), shape);
        let values: Vec<_> = text.data().iter().map(|s| s.as_str().unwrap()).collect();
        assert_eq!(values, expected);
    }
}
