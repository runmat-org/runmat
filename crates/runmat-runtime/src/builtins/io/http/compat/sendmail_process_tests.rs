use std::cell::Cell;
use std::rc::Rc;
use std::sync::Arc;

use runmat_process_host::{CompleteProcessOutput, ProcessExit, ProcessHostResult};

use super::*;
use crate::context::{RuntimeProcessService, RuntimeServiceFuture, RuntimeServicePorts};

struct RecordingProcess {
    calls: Rc<Cell<usize>>,
    success: bool,
}

impl RuntimeProcessService for RecordingProcess {
    fn output_complete(
        &self,
        _command: HostCommand,
    ) -> RuntimeServiceFuture<ProcessHostResult<CompleteProcessOutput>> {
        Box::pin(async { panic!("sendmail must use the owned-input operation") })
    }

    fn output_complete_with_input(
        &self,
        command: HostCommand,
        input: Vec<u8>,
    ) -> RuntimeServiceFuture<ProcessHostResult<CompleteProcessOutput>> {
        let calls = self.calls.clone();
        let success = self.success;
        Box::pin(async move {
            calls.set(calls.get() + 1);
            assert_eq!(command.arguments, ["-t", "-oi"]);
            assert_eq!(command.environment_policy, EnvironmentPolicy::Clear);
            assert!(command.working_directory.unwrap().is_absolute());
            assert_eq!(input, b"mail body");
            Ok(CompleteProcessOutput {
                exit: ProcessExit {
                    code: Some(if success { 0 } else { 7 }),
                    signal: None,
                    success,
                },
                stdout: Vec::new(),
                stderr: if success {
                    Vec::new()
                } else {
                    b"failed".to_vec()
                },
            })
        })
    }
}

fn context(calls: Rc<Cell<usize>>, success: bool) -> RuntimeContext {
    RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(
            RuntimeServicePorts::default()
                .with_process(Rc::new(RecordingProcess { calls, success })),
        )
}

#[test]
fn command_uses_one_installed_owned_input_call_and_preserves_exit() {
    // The call captures the working directory through the filesystem
    // provider before it checks the process port; hold the provider lock
    // so another test cannot swap the provider or directory meanwhile.
    let _provider_lock = runmat_filesystem::provider_override_lock();
    let _serial = runmat_filesystem::provider_override_lock();
    let _native =
        runmat_filesystem::replace_provider(Arc::new(runmat_filesystem::NativeFsProvider));
    let calls = Rc::new(Cell::new(0));
    let runtime = context(calls.clone(), true);
    futures::executor::block_on(run(
        Some(&runtime),
        PathBuf::from("/usr/sbin/sendmail"),
        None,
        &["a@example.test".into()],
        "mail body".into(),
    ))
    .expect("successful owned command");
    assert_eq!(calls.get(), 1);

    let runtime = context(calls.clone(), false);
    let error = futures::executor::block_on(run(
        Some(&runtime),
        PathBuf::from("/usr/sbin/sendmail"),
        None,
        &["a@example.test".into()],
        "mail body".into(),
    ))
    .expect_err("nonzero command exit");
    assert_eq!(
        error.identifier(),
        Some(SendmailFailure::Command.identifier())
    );
    assert!(error.message().contains("failed"));
    assert_eq!(calls.get(), 2);
}

#[test]
fn unpolled_command_and_missing_service_have_no_process_effect() {
    // The call captures the working directory through the filesystem
    // provider before it checks the process port; hold the provider lock
    // so another test cannot swap the provider or directory meanwhile.
    let _provider_lock = runmat_filesystem::provider_override_lock();
    let calls = Rc::new(Cell::new(0));
    let runtime = context(calls.clone(), true);
    drop(run(
        Some(&runtime),
        PathBuf::from("/usr/sbin/sendmail"),
        None,
        &[],
        "mail body".into(),
    ));
    assert_eq!(calls.get(), 0);
    let missing = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
    let error = futures::executor::block_on(run(
        Some(&missing),
        PathBuf::from("/usr/sbin/sendmail"),
        None,
        &[],
        "mail body".into(),
    ))
    .expect_err("missing process capability");
    assert_eq!(
        error.identifier(),
        Some("RunMat:RuntimeContext:CapabilityUnavailable")
    );
    assert_eq!(calls.get(), 0);
}
