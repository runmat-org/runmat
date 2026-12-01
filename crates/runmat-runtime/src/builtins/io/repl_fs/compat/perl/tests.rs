use super::*;
use crate::context::{RuntimeProcessService, RuntimeServiceFuture, RuntimeServicePorts};
use runmat_process_host::{CompleteProcessOutput, HostCommand, ProcessExit, ProcessHostResult};
use std::{cell::Cell, rc::Rc, sync::Arc};

struct RecordingInterpreter {
    script: std::path::PathBuf,
    calls: Rc<Cell<usize>>,
}

impl RuntimeProcessService for RecordingInterpreter {
    fn output_complete(
        &self,
        command: HostCommand,
    ) -> RuntimeServiceFuture<ProcessHostResult<CompleteProcessOutput>> {
        let path = self.script.clone();
        let calls = self.calls.clone();
        Box::pin(async move {
            calls.set(calls.get() + 1);
            let interpreter = if cfg!(windows) { "perl.exe" } else { "perl" };
            assert_eq!(
                command.executable.as_os_str(),
                std::ffi::OsStr::new(interpreter)
            );
            assert_eq!(
                command.arguments,
                ["--", path.to_str().unwrap(), "two words", "-literal", ""]
            );
            assert!(command.working_directory.unwrap().is_absolute());
            Ok(CompleteProcessOutput {
                exit: ProcessExit {
                    code: Some(7),
                    signal: None,
                    success: false,
                },
                stdout: b"output\n".to_vec(),
                stderr: b"diagnostic\n".to_vec(),
            })
        })
    }

    fn output_complete_with_input(
        &self,
        _: HostCommand,
        _: Vec<u8>,
    ) -> RuntimeServiceFuture<ProcessHostResult<CompleteProcessOutput>> {
        Box::pin(async { panic!("the selected script is a named file, not standard input") })
    }
}

#[test]
fn perl_binds_literal_script_arguments_and_returns_output_then_status() {
    let _serial = runmat_filesystem::provider_override_lock();
    let _provider =
        runmat_filesystem::replace_provider(Arc::new(runmat_filesystem::NativeFsProvider));
    let directory = tempfile::tempdir().unwrap();
    let script = directory.path().join("with spaces.pl");
    std::fs::write(&script, b"exit 7;\n").unwrap();
    let calls = Rc::new(Cell::new(0));
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(RuntimeServicePorts::default().with_process(Rc::new(
            RecordingInterpreter {
                script: script.clone(),
                calls: calls.clone(),
            },
        )));
    let args = [
        Value::string(script.to_str().unwrap()),
        Value::string("two words"),
        Value::string("-literal"),
        Value::string(""),
    ];
    let invoke = |count| {
        futures::executor::block_on(crate::call_builtin_sequence_async_with_outputs_in_context(
            &runtime, "perl", &args, count,
        ))
    };
    // MATLAB R2026a perl page: `result = perl(...)` "returns the script output"; the exit
    // status is reported only through the second output. The script above exits with 7, so a
    // single-output call returns the captured text and raises no error.
    let one = invoke(1).expect("one output with a nonzero exit status returns the output");
    let two = invoke(2).unwrap();
    let expected = super::super::char_value("output\ndiagnostic\n");
    assert_eq!(one.as_slice(), std::slice::from_ref(&expected));
    assert_eq!(two.as_slice(), &[expected, Value::Num(7.0)]);
    assert_eq!(calls.get(), 2);
    let error = invoke(3).unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:perl:InvalidInput"));
    assert_eq!(calls.get(), 2);
}
