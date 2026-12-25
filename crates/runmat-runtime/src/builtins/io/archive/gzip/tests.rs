use super::*;

fn run(value: impl std::future::Future<Output = BuiltinResult<Value>>) -> BuiltinResult<Value> {
    futures::executor::block_on(value)
}

#[test]
fn gzip_and_gunzip_round_trip_file() {
    let _guard = runmat_filesystem::provider_override_lock();
    let dir = std::env::temp_dir().join("runmat_gzip_test");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("data.txt");
    std::fs::write(&input, "hello").unwrap();
    run(gzip_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![Value::String(
            path_to_string(&input).into(),
        )]),
    ))
    .unwrap();
    let gz = dir.join("data.txt.gz");
    assert!(gz.exists());
    std::fs::remove_file(&input).unwrap();
    run(gunzip_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![Value::String(
            path_to_string(&gz).into(),
        )]),
    ))
    .unwrap();
    assert_eq!(std::fs::read_to_string(&input).unwrap(), "hello");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn gzip_accepts_string_array_inputs() {
    let _guard = runmat_filesystem::provider_override_lock();
    let dir = std::env::temp_dir().join("runmat_gzip_array_test");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let a = dir.join("a.txt");
    let b = dir.join("b.txt");
    std::fs::write(&a, "a").unwrap();
    std::fs::write(&b, "b").unwrap();
    let inputs =
        runmat_value::StringArray::new(vec![path_to_string(&a), path_to_string(&b)], vec![2, 1])
            .unwrap();
    let value = run(gzip_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![Value::StringArray(inputs)]),
    ))
    .unwrap();
    let Value::Cell(files) = value else {
        panic!("expected cell output");
    };
    assert_eq!(files.data().len(), 2);
    assert!(dir.join("a.txt.gz").exists());
    assert!(dir.join("b.txt.gz").exists());
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn wildcard_round_trip_uses_active_memory_filesystem_and_sorted_paths() {
    let _guard = runmat_filesystem::provider_override_lock();
    let filesystem = vfs::MemoryFsProvider::with_current_dir("/workspace");
    filesystem
        .write_project_path("/workspace/in/b.txt", b"second")
        .unwrap();
    filesystem
        .write_project_path("/workspace/in/a.txt", b"first")
        .unwrap();
    vfs::with_provider_override(std::sync::Arc::new(filesystem), || {
        let output = run(gzip_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::String("in/*.txt".into()),
                Value::String("compressed".into()),
            ]),
        ))
        .unwrap();
        let Value::Cell(files) = output else {
            panic!("expected cell paths")
        };
        let names: Vec<_> = files
            .data()
            .iter()
            .map(|value| scalar_text(value, "gzip", "output").unwrap())
            .collect();
        let expected: Vec<_> = ["a.txt.gz", "b.txt.gz"]
            .into_iter()
            .map(|name| {
                std::path::Path::new("compressed")
                    .join(name)
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        assert_eq!(names, expected);
        run(gunzip_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::Cell(files),
                Value::String("restored".into()),
            ]),
        ))
        .unwrap();
        assert_eq!(
            futures::executor::block_on(vfs::read_async("restored/a.txt")).unwrap(),
            b"first"
        );
        assert_eq!(
            futures::executor::block_on(vfs::read_async("restored/b.txt")).unwrap(),
            b"second"
        );
    });
}

#[test]
fn invalid_output_folder_is_admitted_before_wildcard_filesystem_access() {
    let error = run(gzip_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::String("/missing/gzip-admission/*.txt".into()),
            Value::Num(1.0),
        ]),
    ))
    .unwrap_err();
    assert!(error.message().contains("outputfolder must be"), "{error}");
}

#[test]
fn requested_outputs_reject_before_invalid_input_or_provider_access() {
    let _outputs = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
    for (name, result) in [
        (
            "gzip",
            run(gzip_builtin(
                None,
                crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(1.0)]),
            )),
        ),
        (
            "gunzip",
            run(gunzip_builtin(
                None,
                crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(1.0)]),
            )),
        ),
    ] {
        assert_eq!(
            result.unwrap_err().identifier(),
            Some(format!("RunMat:{name}:TooManyOutputs").as_str())
        );
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn decompression_rejects_non_basename_destinations_before_decode_or_write() {
    let _guard = runmat_filesystem::provider_override_lock();
    let filesystem = std::sync::Arc::new(vfs::MemoryFsProvider::with_current_dir("/workspace"));
    let mut owner = vfs::with_provider_override(filesystem, || {
        filesystem::ArchiveFilesystem::capture(codec::Operation::Decompress, None)
            .expect("archive owner")
    });
    for name in [".gz", "..gz", "...gz", "../escape.gz", "nested\\escape.gz"] {
        let error =
            futures::executor::block_on(gunzip_bytes(&mut owner, b"not a gzip stream", name, None))
                .unwrap_err();
        assert!(
            error.message().contains("invalid output filename"),
            "{name}: {error}"
        );
    }
}
