#![cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]

use std::path::{Path, PathBuf};
use std::process::Command;

use runmat_core::RunMatSession;
use runmat_native_ffi::NativeInterfaceArtifactManifest;
use runmat_value::{IntValue, Value};

fn compile_fixture(directory: &Path) -> Option<PathBuf> {
    let source = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../runmat-runtime/tests/fixtures/native_ffi/interface.c");
    let output = directory.join(if cfg!(target_os = "macos") {
        "libcore_fixture.dylib"
    } else if cfg!(target_os = "windows") {
        "core_fixture.dll"
    } else {
        "libcore_fixture.so"
    });
    let mut command = Command::new(if cfg!(target_os = "windows") {
        "gcc"
    } else {
        "clang"
    });
    if cfg!(target_os = "macos") {
        command.arg("-dynamiclib");
    } else if cfg!(target_os = "windows") {
        command.arg("-shared");
    } else {
        command.args(["-shared", "-fPIC"]);
    }
    let status = command.arg(source).arg("-o").arg(&output).status().ok()?;
    status.success().then_some(output)
}

#[test]
fn legacy_shared_library_calls_use_the_session_foreign_runtime() {
    if Command::new("clang").arg("--version").output().is_err() {
        eprintln!("skipping native FFI integration test because clang is unavailable");
        return;
    }
    let temporary = tempfile::tempdir().unwrap();
    let Some(library_path) = compile_fixture(temporary.path()) else {
        eprintln!("skipping native FFI integration test because the C compiler is unavailable");
        return;
    };
    let header_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../runmat-runtime/tests/fixtures/native_ffi/interface.h");
    let source = format!(
        "[notfound, header_warnings] = loadlibrary('{}', '{}', 'alias', 'core_fixture');\n\
         total = calllib('core_fixture', 'fixture_add', int32(19), int32(23));\n\
         clibgen.buildInterface('{}', 'Libraries', '{}', 'InterfaceName', 'modern_fixture');\n\
         modern_total = clib.modern_fixture.fixture_add(int32(20), int32(22));\n\
         pointer = libpointer('int32Ptr', int32(40));\n\
         pointer.Value = int32(50);\n\
         pointer_type = pointer.DataType;\n\
         pointer = calllib('core_fixture', 'fixture_increment', pointer);\n\
         pointer_value = pointer.Value;\n\
         opaque = calllib('core_fixture', 'fixture_borrowed_value', int32(1));\n\
         setdatatype(opaque, 'int32Ptr', 1, 1);\n\
         opaque_value = opaque.Value;\n\
         opaque_method = calllib('core_fixture', 'fixture_borrowed_value', int32(1));\n\
         opaque_method.setdatatype('int32Ptr', 1, 1);\n\
         opaque_method_value = opaque_method.Value;\n\
         record = libstruct('fixture_record');\n\
         record.left = int32(19);\n\
         record.right = int32(23);\n\
         record_total = calllib('core_fixture', 'fixture_record_sum', record);\n\
         loaded = libisloaded('core_fixture');\n\
         loadlibrary('{}', @fixture_prototype, 'alias', 'from_proto');\n\
         assert(calllib('from_proto','plus_two',int32(19),int32(23))==42);\n\
         ptr=libpointer('int32Ptr',[41;9]);\n\
         calllib('from_proto','fixture_increment',ptr);\n\
         assert(isequal(ptr.Value,int32([42;9])));\n\
         tail=ptr+1;\n\
         tail.setdatatype(ptr.DataType,1);\n\
         calllib('from_proto','fixture_increment',tail);\n\
         assert(isequal(ptr.Value,int32([42;10])));\n\
         rejected=false;\n\
         try, tail.setdatatype(ptr.DataType,2); catch, rejected=true; end\n\
         assert(rejected && isequal(tail.Value,int32(10)));\n\
         unloadlibrary('from_proto');\n\
         assert(~libisloaded('from_proto'));\n\
         record_total\n\
         function [m,s,e,t]=fixture_prototype()\n\
         s=[]; e=[]; t='';\n\
         m.name={{'fixture_add','fixture_increment'}};\n\
         m.calltype={{'cdecl','cdecl'}};\n\
         m.LHS={{'int32',[]}};\n\
         m.RHS={{{{'int32','int32'}},{{'int32Ptr'}}}};\n\
         m.alias={{'plus_two',[]}};\n\
         end",
        library_path.display(),
        header_path.display(),
        header_path.display(),
        library_path.display(),
        library_path.display()
    );
    let mut session = RunMatSession::with_options(false, false).unwrap();
    let result = runmat_core::execute_text_request_for_testing(&mut session, &source).unwrap();
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_eq!(result.value, Some(Value::Int(IntValue::I32(42))));
    assert!(result
        .workspace
        .values
        .iter()
        .any(|entry| entry.name == "pointer" && entry.class_name == "lib.pointer"));
    assert!(result
        .workspace
        .values
        .iter()
        .any(|entry| entry.name == "record" && entry.class_name == "lib.fixture_record"));
    assert!(result
        .workspace
        .values
        .iter()
        .any(|entry| entry.name == "loaded" && entry.class_name == "logical"));
    assert!(result
        .workspace
        .values
        .iter()
        .any(|entry| entry.name == "pointer_type" && entry.class_name == "string"));
    assert!(result
        .workspace
        .values
        .iter()
        .any(|entry| entry.name == "notfound" && entry.class_name == "cell"));
    assert!(result
        .workspace
        .values
        .iter()
        .any(|entry| entry.name == "header_warnings" && entry.class_name == "string"));
    assert!(result.workspace.values.iter().any(|entry| {
        entry.name == "opaque_value" && entry.class_name == "int32" && entry.shape == vec![1, 1]
    }));
    assert!(result.workspace.values.iter().any(|entry| {
        entry.name == "opaque_method_value"
            && entry.class_name == "int32"
            && entry.shape == vec![1, 1]
    }));
    assert!(library_path
        .with_extension(format!(
            "{}.runmat.json",
            library_path.extension().unwrap().to_string_lossy()
        ))
        .is_file());
}

#[test]
fn prepared_interface_is_installed_and_admitted_before_session_execution() {
    if Command::new("clang").arg("--version").output().is_err() {
        eprintln!("skipping native FFI integration test because clang is unavailable");
        return;
    }
    let temporary = tempfile::tempdir().unwrap();
    let Some(library_path) = compile_fixture(temporary.path()) else {
        eprintln!("skipping native FFI integration test because the C compiler is unavailable");
        return;
    };
    let header_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../runmat-runtime/tests/fixtures/native_ffi/interface.h");
    let preparation = format!(
        "clibgen.buildInterface('{}', 'Libraries', '{}', 'InterfaceName', 'prepared_fixture');",
        header_path.display(),
        library_path.display()
    );
    let mut preparing_session = RunMatSession::with_options(false, false).unwrap();
    let result =
        runmat_core::execute_text_request_for_testing(&mut preparing_session, &preparation)
            .unwrap();
    assert!(result.error.is_none(), "{:?}", result.error);

    let manifest_path = NativeInterfaceArtifactManifest::path_for_library(&library_path);
    let manifest = NativeInterfaceArtifactManifest::read(&manifest_path).unwrap();
    let mut execution_session = RunMatSession::with_options(false, false).unwrap();
    assert_eq!(
        execution_session
            .install_native_interface_artifact(&library_path, &manifest_path)
            .unwrap(),
        "prepared_fixture"
    );
    execution_session
        .admit_interop_manifest(&manifest.interop_manifest())
        .unwrap();
    // This independent selected unit receives the exact prepared closure from
    // its frozen declaration, not from an ambient adapter installed earlier.
    std::fs::create_dir(temporary.path().join("src")).unwrap();
    let project_manifest = temporary.path().join("runmat.toml");
    std::fs::write(&project_manifest, format!(
        "[package]\nname = \"prepared-native-interface\"\n[sources]\nroots = [\"src\"]\n[native-interfaces.prepared_fixture]\nmanifest = \"{}\"\nlibrary = \"{}\"\n",
        manifest_path.file_name().unwrap().to_str().unwrap(),
        library_path.file_name().unwrap().to_str().unwrap(),
    )).unwrap();
    let frozen = runmat_package::build_frozen_project(
        &project_manifest,
        std::collections::BTreeSet::from([runmat_package::HostCapability::NativeLibrary]),
    )
    .unwrap();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime
        .block_on(
            execution_session
                .install_project_handoff(runmat_package::FrozenProjectHandoff::new(frozen)),
        )
        .unwrap();
    let _entered = runtime.enter();
    let result = runmat_core::execute_text_request_for_testing(
        &mut execution_session,
        "total = clib.prepared_fixture.fixture_add(int32(20), int32(22)); total",
    )
    .unwrap();
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_eq!(result.value, Some(Value::Int(IntValue::I32(42))));
}

#[test]
fn retained_methods_share_native_pointers_only_within_the_issuing_class() {
    let temporary = tempfile::tempdir().unwrap();
    std::fs::write(
        temporary.path().join("PointerBox.m"),
        r#"classdef PointerBox < handle
properties (Access=private)
    ptr
end
methods
    function obj=PointerBox()
        obj.ptr=libpointer('int32Ptr',int32(42));
    end
    function value=read(obj)
        value=obj.ptr.Value;
    end
    function value=probe(obj,p)
        value=p.Value;
    end
end
end
"#,
    )
    .unwrap();
    let directory = temporary.path().to_string_lossy().replace('\'', "''");
    let source = format!(
        r#"
        addpath('{directory}');
        local=libpointer('int32Ptr',int32(17));
        box=PointerBox();
        assert(isequal(box.read(),int32(42)));
        identifier='';
        try
            box.probe(local);
        catch err
            identifier=err.identifier;
        end
        assert(strcmp(identifier,'RunMat:Foreign:StaleHandle'));
        assert(isequal(box.read(),int32(42)));
        assert(isequal(local.Value,int32(17)));
    "#
    );
    let mut session = RunMatSession::with_options(false, false).unwrap();
    let result = runmat_core::execute_text_request_for_testing(&mut session, &source).unwrap();
    assert!(result.error.is_none(), "{:?}", result.error);
}
