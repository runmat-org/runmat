use super::*;

struct IssuingReceipt {
    scope: runmat_execution::ExecutionScopeId,
    reject_decode: bool,
}
impl GraphResultReceipt for IssuingReceipt {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn same_selected_admission(&self, other: &dyn GraphResultReceipt) -> bool {
        other.as_any().downcast_ref::<Self>().is_some_and(|other| {
            other.scope == self.scope && other.reject_decode == self.reject_decode
        })
    }
    fn check_issuing_context(&self, runtime: &RuntimeContext) -> Result<(), ExecutionServiceError> {
        if runtime.execution().scope_id() == self.scope {
            Ok(())
        } else {
            Err(ExecutionServiceError::ForeignScope)
        }
    }
    fn decode_in_context(
        &self,
        runtime: &RuntimeContext,
        _graph: &runmat_execution::value::PayloadGraph,
    ) -> Result<RootedValueSequence, ExecutionServiceError> {
        self.check_issuing_context(runtime)?;
        if self.reject_decode {
            return Err(ExecutionServiceError::InvalidOutputContract);
        }
        Ok(RootedValueSequence::empty())
    }
    fn decode_failure_in_context(
        &self,
        runtime: &RuntimeContext,
        failure: &runmat_execution::ProgramRuntimeFailure,
    ) -> Result<runmat_runtime::RuntimeError, ExecutionServiceError> {
        self.check_issuing_context(runtime)?;
        if self.reject_decode {
            return Err(ExecutionServiceError::InvalidOutputContract);
        }
        runmat_runtime::execution::decode_runtime_failure(failure.clone()).map_err(protocol)
    }
}

#[derive(Default)]
struct Transport {
    calls: Cell<u32>,
    refuse_next_read: Cell<bool>,
    terminal_failure: Cell<bool>,
    outputs: RefCell<Option<ProgramExecutionOutputs>>,
}
impl RemoteJobTransport for Transport {
    fn install_project_policy(
        &self,
        _revision: ProgramRevision,
        _policy: Arc<[u8]>,
    ) -> Result<(), ExecutionServiceError> {
        Ok(())
    }
    fn resolve_cluster<'a>(
        &'a self,
        _profile: &'a str,
        _runtime: &'a RuntimeContext,
    ) -> Result<
        AdmittedExecutionSupervisor<'a, RemoteJobCluster, ExecutionServiceError>,
        ExecutionServiceError,
    > {
        Err(ExecutionServiceError::UnknownHandle)
    }
    fn submit<'a>(
        &'a self,
        _cluster: &'a str,
        _request: GraphExecutionRequest,
        _runtime: &'a RuntimeContext,
    ) -> Result<
        AdmittedExecutionSupervisor<'a, RemoteJobSubmission, ExecutionServiceError>,
        ExecutionServiceError,
    > {
        Err(ExecutionServiceError::UnknownHandle)
    }
    fn inspect<'a>(
        &'a self,
        _run: &'a str,
        runtime: &'a RuntimeContext,
    ) -> Result<
        AdmittedExecutionSupervisor<'a, ExecutionHandleState, ExecutionServiceError>,
        ExecutionServiceError,
    > {
        admit_execution_supervisor_with(runtime, || async { Ok(ExecutionHandleState::Queued) })
    }
    fn outputs<'a>(
        &'a self,
        _run: &'a str,
        runtime: &'a RuntimeContext,
    ) -> Result<
        AdmittedExecutionSupervisor<'a, ProgramExecutionOutputs, ExecutionServiceError>,
        ExecutionServiceError,
    > {
        admit_execution_supervisor_with(runtime, || async {
            self.calls.set(self.calls.get() + 1);
            if self.refuse_next_read.replace(false) {
                return Err(ExecutionServiceError::Infrastructure(
                    "transient read failure".into(),
                ));
            }
            if let Some(outputs) = self.outputs.borrow_mut().take() {
                return Ok(outputs);
            }
            let response = if self.terminal_failure.get() {
                ProgramExecutionResponse::Failure {
                    message: "original selected run scheduler detail".into(),
                }
            } else {
                ProgramExecutionResponse::GraphSuccess {
                    graph: runmat_execution::value::PayloadGraph {
                        roots: vec![],
                        nodes: vec![],
                    },
                }
            };
            ProgramExecutionOutputs::new(response, vec![]).map_err(protocol)
        })
    }
    fn cancel<'a>(
        &'a self,
        _run: &'a str,
        runtime: &'a RuntimeContext,
    ) -> Result<AdmittedExecutionSupervisor<'a, (), ExecutionServiceError>, ExecutionServiceError>
    {
        admit_execution_supervisor_with(runtime, || async { Ok(()) })
    }
}

fn runtime() -> RuntimeContext {
    RuntimeContext::new(Rc::new(
        runmat_runtime::execution::RuntimeExecutionService::new(),
    ))
}
fn record(runtime: &RuntimeContext) -> Rc<RemoteJobReceipt> {
    Rc::new(RemoteJobReceipt {
        handle: JobHandle {
            id: JobId::derive(&[b"remote-test"]),
            run_id: RunId::derive(&[b"remote-test-run"]),
            generation: 1,
            outputs: OutputContract {
                requested_outputs: 0,
                owned_work: None,
            },
        },
        run: "test-run".into(),
        authority: Rc::new(IssuingReceipt {
            scope: runtime.execution().scope_id(),
            reject_decode: false,
        }),
        state: Cell::new(ExecutionHandleState::Queued),
        terminal: RefCell::new(None),
        publishing: Cell::new(false),
    })
}

#[test]
fn remote_result_wait_retains_issuing_authority_and_refetches_one_completion() {
    futures::executor::block_on(async {
        let runtime = runtime();
        let foreign = self::runtime();
        let transport = Rc::new(Transport::default());
        let jobs = RemoteJobs::new(transport.clone());
        let record = record(&runtime);
        jobs.jobs
            .borrow_mut()
            .insert(record.handle.id, record.clone());
        assert!(matches!(
            jobs.wait(record.clone(), &foreign),
            Err(ExecutionServiceError::ForeignScope)
        ));
        assert_eq!(transport.calls.get(), 0);
        jobs.wait(record.clone(), &runtime).unwrap().await.unwrap();
        jobs.wait(record.clone(), &runtime).unwrap().await.unwrap();
        assert_eq!(transport.calls.get(), 1);
        assert_eq!(record.snapshot().state, ExecutionHandleState::Finished);
        assert!(
            matches!(record.begin_await(&runtime, Value::Job(record.handle.clone().into())).unwrap(), runmat_runtime::execution::AwaitAction::Completed(outputs) if outputs.is_empty())
        );
        let mut forged = record.handle.clone();
        forged.generation += 1;
        assert!(matches!(
            jobs.receipt(&forged.into()),
            Err(ExecutionServiceError::UnknownHandle)
        ));
    });
}

#[test]
fn a_transport_read_failure_does_not_invent_a_failed_scheduler_state() {
    futures::executor::block_on(async {
        let runtime = runtime();
        let transport = Rc::new(Transport::default());
        transport.refuse_next_read.set(true);
        let jobs = RemoteJobs::new(transport.clone());
        let record = record(&runtime);
        assert!(jobs.wait(record.clone(), &runtime).unwrap().await.is_err());
        assert_eq!(record.snapshot().state, ExecutionHandleState::Queued);
        assert!(record.terminal.borrow().is_none());
        jobs.wait(record.clone(), &runtime).unwrap().await.unwrap();
        assert_eq!(transport.calls.get(), 2);
        assert_eq!(record.snapshot().state, ExecutionHandleState::Finished);

        // A real terminal error from the transport remains on its issuing
        // result receipt; neither another context nor a repeat fetch owns a
        // new read or permission to disclose it.
        let record = self::record(&runtime);
        transport.terminal_failure.set(true);
        let original = jobs
            .wait(record.clone(), &runtime)
            .unwrap()
            .await
            .unwrap_err();
        assert_eq!(
            original,
            ExecutionServiceError::Failed("original selected run scheduler detail".into())
        );
        assert_eq!(record.snapshot().state, ExecutionHandleState::Failed);
        let reads = transport.calls.get();
        let foreign = self::runtime();
        assert!(matches!(
            jobs.wait(record.clone(), &foreign),
            Err(ExecutionServiceError::ForeignScope)
        ));
        for _ in 0..2 {
            let value = Value::Job(record.handle.clone().into());
            assert!(matches!(
                record.begin_await(&foreign, value.clone()),
                Err(ExecutionServiceError::ForeignScope)
            ));
            assert_eq!(record.begin_await(&runtime, value).unwrap_err(), original);
        }
        assert_eq!(transport.calls.get(), reads);
    });
}

#[test]
fn remote_console_waits_for_selected_result_acceptance_and_is_delivered_once() {
    use runmat_execution::console::{ConsoleCapture, ConsoleLimits, ConsoleStream};
    use runmat_runtime::context::{PortableConsoleHost, RuntimeServicePorts};

    futures::executor::block_on(async {
        let success = ProgramExecutionResponse::GraphSuccess {
            graph: runmat_execution::value::PayloadGraph {
                roots: vec![],
                nodes: vec![],
            },
        };
        let worker_error =
            runmat_runtime::runtime_error::build_runtime_error("original worker failure")
                .with_identifier("Cluster:TestFailure")
                .build();
        let failure = ProgramExecutionResponse::RuntimeFailure {
            failure: runmat_runtime::execution::encode_runtime_failure(&worker_error).unwrap(),
        };
        // Simulate the selected receipt and transport with a source-free worker
        // failure; the fixture exercises acceptance and console ordering.
        for (case, response, reject_decode, requested_outputs, expected_records) in [
            ("accepted values", success.clone(), false, 0, 1),
            ("refused values", success.clone(), true, 0, 0),
            ("wrong output count", success, false, 1, 0),
            ("accepted failure", failure.clone(), false, 0, 1),
            ("refused failure source", failure, true, 0, 0),
            (
                "scheduler failure",
                ProgramExecutionResponse::Failure {
                    message: "scheduler detail".into(),
                },
                false,
                0,
                1,
            ),
            (
                "incompatible representation",
                ProgramExecutionResponse::Success { outputs: vec![] },
                false,
                0,
                0,
            ),
        ] {
            let limits = ConsoleLimits {
                max_records: 4,
                max_text_bytes: 128,
            };
            let host = Rc::new(PortableConsoleHost::new(limits).unwrap());
            let runtime = runtime()
                .with_service_ports(RuntimeServicePorts::default().with_host(host.clone()));
            let mut capture = ConsoleCapture::new(limits).unwrap();
            capture
                .push(ConsoleStream::Stdout, "original worker console".into())
                .unwrap();
            let transport = Rc::new(Transport::default());
            *transport.outputs.borrow_mut() = Some(
                ProgramExecutionOutputs::with_console(
                    response,
                    vec![],
                    Some(Box::new(capture.finish(true))),
                )
                .unwrap(),
            );
            let jobs = RemoteJobs::new(transport.clone());
            let mut record = record(&runtime);
            let receipt = Rc::get_mut(&mut record).unwrap();
            receipt.handle.outputs.requested_outputs = requested_outputs;
            receipt.authority = Rc::new(IssuingReceipt {
                scope: runtime.execution().scope_id(),
                reject_decode,
            });
            let foreign = self::runtime();
            assert!(
                matches!(
                    jobs.wait(record.clone(), &foreign),
                    Err(ExecutionServiceError::ForeignScope)
                ),
                "{case}"
            );
            assert_eq!(transport.calls.get(), 0, "{case}");
            let observed = jobs.wait(record.clone(), &runtime).unwrap().await;
            if case == "accepted values" {
                observed.unwrap();
            } else if case == "accepted failure" {
                let original = observed.unwrap_err().into_runtime_error();
                assert_eq!(original.identifier(), Some("Cluster:TestFailure"));
                assert_eq!(original.message(), "original worker failure");
            } else {
                assert!(observed.is_err(), "{case}");
            }
            // Cached wait/fetch cannot publish the same console again, even
            // when the accepted worker result itself is an exception.
            jobs.wait(record.clone(), &runtime).unwrap().await.unwrap();
            let cached = record.begin_await(&runtime, Value::Job(record.handle.clone().into()));
            if case == "accepted failure" {
                let original = cached.unwrap_err().into_runtime_error();
                assert_eq!(original.identifier(), Some("Cluster:TestFailure"));
                assert_eq!(original.message(), "original worker failure");
            }
            assert!(
                matches!(
                    record.begin_await(&foreign, Value::Job(record.handle.clone().into())),
                    Err(ExecutionServiceError::ForeignScope)
                ),
                "{case}"
            );
            assert_eq!(transport.calls.get(), 1, "{case}");
            let published = host.finish(true).unwrap();
            assert_eq!(published.records().len(), expected_records, "{case}");
            if expected_records != 0 {
                assert_eq!(
                    published.records()[0].text.as_ref(),
                    "original worker console",
                    "{case}"
                );
            }
        }
    });
}
