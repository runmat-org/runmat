use super::*;
use async_trait::async_trait;
use futures::executor::block_on;
use runmat_execution::cancellation::CancellationSource;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

struct ReadyCooperation;
impl StagedWriteCooperation for ReadyCooperation {
    async fn completed(&mut self, _work: usize) -> BuiltinResult<()> {
        Ok(())
    }
}

struct ScriptedStage {
    outcomes: Arc<Mutex<Vec<io::Result<usize>>>>,
    written: Arc<Mutex<Vec<u8>>>,
}

#[async_trait(?Send)]
impl FsStagedOutput for ScriptedStage {
    async fn write_chunk(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let outcome = self.outcomes.lock().unwrap().remove(0)?;
        if outcome <= bytes.len() {
            self.written
                .lock()
                .unwrap()
                .extend_from_slice(&bytes[..outcome]);
        }
        Ok(outcome)
    }
    async fn flush_and_sync(&mut self) -> io::Result<()> {
        Ok(())
    }
    async fn publish(self: Box<Self>) -> Result<(), FsPublicationFailure> {
        Ok(())
    }
}

#[test]
fn partial_interrupted_writes_recover_without_duplication() {
    let written = Arc::new(Mutex::new(Vec::new()));
    let mut stage = ScriptedStage {
        outcomes: Arc::new(Mutex::new(vec![
            Err(io::Error::new(io::ErrorKind::Interrupted, "signal")),
            Ok(2),
            Ok(3),
        ])),
        written: written.clone(),
    };
    block_on(write_stage_bytes(
        None,
        &mut ReadyCooperation,
        "print",
        || Ok(()),
        &mut stage,
        b"hello",
        StagedWriteMessages {
            no_progress: "zero",
            excess_progress: "excess",
        },
    ))
    .expect("interrupted partial write resumes");
    assert_eq!(&*written.lock().unwrap(), b"hello");
    assert!(stage.outcomes.lock().unwrap().is_empty());
}

#[test]
fn zero_and_excess_progress_fail_before_publication() {
    for outcome in [0, 4] {
        let mut stage = ScriptedStage {
            outcomes: Arc::new(Mutex::new(vec![Ok(outcome)])),
            written: Arc::new(Mutex::new(Vec::new())),
        };
        let error = block_on(write_stage_bytes(
            None,
            &mut ReadyCooperation,
            "print",
            || Ok(()),
            &mut stage,
            b"abc",
            StagedWriteMessages {
                no_progress: "zero",
                excess_progress: "excess",
            },
        ))
        .expect_err("invalid progress");
        assert!(matches!(error, StagedFileError::Io(_)));
    }
}

#[test]
fn pre_cancelled_stage_does_not_invoke_provider() {
    let source = CancellationSource::new();
    source.cancel(runmat_execution::CancellationReason::User);
    let runtime = RuntimeContext::with_cancellation(
        Rc::new(super::super::RuntimeExecutionService::new()),
        source.token(),
    );
    let mut cooperation = StagedCpuCooperation::new(Some(&runtime), "print");
    let mut invoked = false;
    let result = block_on(begin_stage(
        &mut cooperation,
        || Ok(()),
        || {
            invoked = true;
            Ok(None)
        },
        "unsupported",
    ));
    assert!(matches!(result, Err(StagedFileError::Control(_))));
    assert!(!invoked);
}
