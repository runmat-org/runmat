use super::*;
use runmat_accelerate_api::{
    test_support::TestAllocationOwner, AccelDownloadFuture, AccelNumericDownloadFuture,
    AccelProvider, GpuTensorHandle, GpuTensorStorage, HostNumericDataOwned, HostNumericTensorOwned,
    HostTensorView,
};
use runmat_value::{CellArray, IntegerStorage};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

#[derive(Default)]
struct LexiconScoreProvider {
    owner: TestAllocationOwner,
    selected_score: AtomicU64,
    downloads: AtomicUsize,
}

impl AccelProvider for LexiconScoreProvider {
    fn device_id(&self) -> u32 {
        self.owner.device_id()
    }

    fn device_info(&self) -> String {
        "VADER selected native integer score fixture".into()
    }

    fn upload(&self, _: &HostTensorView<'_>) -> anyhow::Result<GpuTensorHandle> {
        panic!("VADER does not upload a lexicon")
    }

    fn download<'a>(&'a self, _: &'a GpuTensorHandle) -> AccelDownloadFuture<'a> {
        panic!("VADER must use the native numeric download")
    }

    fn download_numeric<'a>(
        &'a self,
        handle: &'a GpuTensorHandle,
    ) -> AccelNumericDownloadFuture<'a> {
        assert_eq!(
            handle.buffer_id(),
            self.selected_score.load(Ordering::SeqCst),
            "only SentimentScore may be downloaded"
        );
        self.downloads.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move {
            Ok(HostNumericTensorOwned {
                data: HostNumericDataOwned::I8(vec![4, -3]),
                shape: handle.shape().to_vec(),
                storage: GpuTensorStorage::Real,
            })
        })
    }
}

fn integer_scalar(storage: IntegerStorage) -> Value {
    let tensor = Tensor::new_integer(storage, vec![1, 1]).expect("integer tensor");
    Value::Tensor(tensor)
}

fn run(args: Vec<Value>) -> BuiltinResult<Value> {
    futures::executor::block_on(vader_sentiment_scores_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(args),
    ))
}

#[test]
fn numeric_scalar_reads_typed_integer_storage_exactly() {
    assert_eq!(
        numeric_scalar(&integer_scalar(IntegerStorage::I16(vec![-3])), "Positive")
            .expect("numeric"),
        -3.0
    );
}

#[test]
fn numeric_vector_reads_typed_integer_storage_exactly() {
    let tensor =
        Tensor::new_integer(IntegerStorage::U16(vec![2, 4]), vec![1, 2]).expect("integer tensor");

    assert_eq!(
        numeric_vector(&Value::Tensor(tensor), "SentimentScore").expect("numeric"),
        vec![2.0, 4.0]
    );
}

#[test]
fn sentiment_scores_accept_all_documented_integer_classes_exactly() {
    let storages = [
        IntegerStorage::I8(vec![-4]),
        IntegerStorage::I16(vec![-3]),
        IntegerStorage::I32(vec![-2]),
        IntegerStorage::I64(vec![-1]),
        IntegerStorage::U8(vec![0]),
        IntegerStorage::U16(vec![1]),
        IntegerStorage::U32(vec![2]),
        IntegerStorage::U64(vec![4]),
    ];
    for storage in storages {
        assert!(numeric_vector(
            &Value::Tensor(Tensor::new_integer(storage, vec![1, 1]).unwrap()),
            "SentimentScore"
        )
        .is_ok());
    }
    assert!(numeric_vector(
        &Value::Tensor(
            Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX]), vec![1, 1]).unwrap()
        ),
        "SentimentScore"
    )
    .is_err());
}

fn documents(docs: Vec<Vec<&str>>) -> Value {
    let values = docs
        .iter()
        .map(|doc| {
            Value::StringArray(
                StringArray::new(
                    doc.iter().map(|token| (*token).to_string()).collect(),
                    vec![1, doc.len()],
                )
                .unwrap(),
            )
        })
        .collect::<Vec<_>>();
    let mut object = ObjectInstance::new(TOKENIZED_DOCUMENT_CLASS.to_string());
    object.replace_property_unbounded(
        "Documents".to_string(),
        Value::Cell(CellArray::new(values, docs.len(), 1).unwrap()),
    );
    object.replace_property_unbounded("NumDocuments".to_string(), Value::Num(docs.len() as f64));
    object.replace_property_unbounded(
        "Shape".to_string(),
        Value::Tensor(Tensor::new(vec![docs.len() as f64, 1.0], vec![1, 2]).unwrap()),
    );
    object.replace_property_unbounded(
        "Language".to_string(),
        Value::String("en".to_string().into()),
    );
    Value::Object(object)
}

fn compound(value: Value) -> Vec<f64> {
    let Value::Tensor(tensor) = value else {
        panic!("expected tensor");
    };
    tensor.materialize_f64()
}

fn outputs(value: Value) -> Vec<Value> {
    let Value::OutputList(values) = value else {
        panic!("expected output list");
    };
    values
        .try_into_owned()
        .expect("unique sentiment outputs")
        .try_into_unbounded_vec()
        .expect("ordinary unbounded sentiment outputs")
}

#[test]
fn vader_scores_positive_negative_and_neutral_documents() {
    let out = compound(
        run(vec![documents(vec![
            vec!["The", "book", "was", "VERY", "good", "!", "!", "!", "!"],
            vec!["The", "book", "was", "not", "very", "good", "."],
            vec!["plain", "reference", "text"],
        ])])
        .unwrap(),
    );
    assert_eq!(out.len(), 3);
    assert!(out[0] > 0.60, "positive score was {}", out[0]);
    assert!(out[1] < -0.20, "negated score was {}", out[1]);
    assert_eq!(out[2], 0.0);
}

#[test]
fn vader_returns_four_requested_score_vectors() {
    let _guard = crate::output_count::push_output_count(Some(4)).expect("output-count scope");
    let values = outputs(run(vec![documents(vec![vec!["good"], vec!["bad"]])]).unwrap());
    assert_eq!(values.len(), 4);
    let compound_scores = compound(values[0].clone());
    let positive_scores = compound(values[1].clone());
    let negative_scores = compound(values[2].clone());
    let neutral_scores = compound(values[3].clone());
    assert!(compound_scores[0] > 0.0);
    assert!(compound_scores[1] < 0.0);
    assert!(positive_scores[0] > negative_scores[0]);
    assert!(negative_scores[1] > positive_scores[1]);
    assert_eq!(neutral_scores, vec![0.0, 0.0]);
}

#[test]
fn ratio_sentiment_scores_use_default_and_custom_lexicons_and_exact_thresholds() {
    let input = documents(vec![
        vec!["DELICIOUS", "awful"],
        vec!["heartbreaking"],
        vec!["unlistedword"],
        vec!["delicious"],
    ]);
    let run_ratio = |args: Vec<Value>| {
        futures::executor::block_on(ratio::ratio_sentiment_scores_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(args),
        ))
        .map(|result| result.value().clone())
    };
    assert_eq!(
        compound(run_ratio(vec![input.clone()]).unwrap()),
        [1.0, -1.0, 0.0, 1.0]
    );
    let guard = crate::output_count::push_output_count(Some(3)).unwrap();
    let out =
        outputs(run_ratio(vec![input, Value::string("Threshold"), Value::Num(1.35)]).unwrap());
    assert_eq!(compound(out[0].clone()), [0.0, -1.0, 0.0, 1.0]);
    assert_eq!(compound(out[1].clone()), [2.7, 0.0, 0.0, 2.7]);
    assert_eq!(compound(out[2].clone()), [-2.0, -2.0, 0.0, 0.0]);
    drop(guard);

    let custom = table_value(
        vec!["Token".into(), "SentimentScore".into()],
        vec![
            Value::StringArray(
                StringArray::new(vec!["pass".into(), "fail".into()], vec![2, 1]).unwrap(),
            ),
            Value::Tensor(
                Tensor::new_integer(IntegerStorage::I16(vec![2, -2]), vec![2, 1]).unwrap(),
            ),
        ],
    );
    let args = vec![
        documents(vec![vec!["pass", "fail"], vec!["fail", "delicious"]]),
        Value::string("SentimentLexicon"),
        custom,
    ];
    let guard = crate::output_count::push_output_count(Some(2)).unwrap();
    let out = outputs(run_ratio(args.clone()).unwrap());
    assert_eq!(out.len(), 2);
    assert_eq!(compound(out[0].clone()), [0.0, -1.0]);
    assert_eq!(compound(out[1].clone()), [2.0, 0.0]);
    drop(guard);
    let guard = crate::output_count::push_output_count(Some(0)).unwrap();
    assert!(outputs(run_ratio(args.clone()).unwrap()).is_empty());
    drop(guard);
    let guard = crate::output_count::push_output_count(Some(4)).unwrap();
    let failure = run_ratio(args).expect_err("an extra output is invalid");
    assert_eq!(
        failure.identifier(),
        Some("RunMat:ratioSentimentScores:InvalidInput")
    );
    drop(guard);
    let failure = run_ratio(vec![
        documents(vec![vec!["pass"]]),
        Value::string("Threshold"),
        Value::Num(-1.0),
    ])
    .expect_err("a negative threshold is invalid");
    assert_eq!(
        failure.identifier(),
        Some("RunMat:ratioSentimentScores:InvalidInput")
    );

    use crate::context::host_effect::ManagedHostEffectLedger;
    use crate::context::{
        ParallelCapability, RuntimeContext, RuntimeParallelResources, RuntimeParallelService,
        RuntimeServicePorts,
    };
    use std::rc::Rc;

    struct ScoringLedger(ManagedHostEffectLedger);
    impl RuntimeParallelService for ScoringLedger {
        fn supports(&self, _: ParallelCapability) -> bool {
            false
        }
        fn placement_resources(&self) -> RuntimeParallelResources {
            let snapshot = self.0.snapshot();
            RuntimeParallelResources {
                memory_available_bytes: Some(snapshot.free_bytes()),
                epoch: snapshot.epoch,
                ..RuntimeParallelResources::default()
            }
        }
        fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
            Some(self.0.clone())
        }
    }
    let runtime = |ledger: &ManagedHostEffectLedger| {
        RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
            .with_service_ports(
                RuntimeServicePorts::default()
                    .with_parallel(Rc::new(ScoringLedger(ledger.clone()))),
            )
    };
    let finite = ManagedHostEffectLedger::new(1 << 20);
    let context = runtime(&finite);
    let finite_documents = documents(vec![vec!["DELICIOUS", "awful", "ΑΣ"], vec![]]);
    let finite_lexicon = table_value(
        vec!["Token".into(), "SentimentScore".into()],
        vec![
            Value::StringArray(
                StringArray::new(vec!["ας".into(), " awful ".into(), "ας".into()], vec![3, 1])
                    .unwrap(),
            ),
            Value::Tensor(
                Tensor::new_integer(IntegerStorage::I16(vec![2, -4, 6]), vec![3, 1]).unwrap(),
            ),
        ],
    );
    let custom = [
        finite_documents.clone(),
        Value::string("SentimentLexicon"),
        finite_lexicon,
    ];
    let default = [finite_documents];
    for (input, expected) in [
        (&default[..], [[1.0, 0.0], [2.7, 0.0], [-2.0, 0.0]]),
        (&custom[..], [[1.0, 0.0], [6.0, 0.0], [-4.0, 0.0]]),
    ] {
        let mut last_nonzero_prefix = 0;
        for count in 0..=3 {
            let _count = {
                let _scope = context.enter();
                crate::output_count::push_output_count(Some(count)).unwrap()
            };
            let args = crate::call::BuiltinArguments::from_borrowed(input, Some(&context))
                .expect("admitted input owners");
            let before = finite.snapshot().live_reserved_bytes;
            let result = futures::executor::block_on(ratio::ratio_sentiment_scores_builtin(
                Some(context.clone()),
                args.fork(),
            ))
            .unwrap();
            let Value::OutputList(columns) = result.value() else {
                panic!("explicit count must return its exact output prefix");
            };
            assert_eq!(columns.len(), count);
            for (column, expected) in columns.iter().zip(expected) {
                let Value::Tensor(column) = column else {
                    panic!("expected score tensor")
                };
                assert_eq!(column.shape(), &[2, 1]);
                assert_eq!(column.materialize_f64(), expected);
            }
            let retained = finite.snapshot().live_reserved_bytes - before;
            if count == 0 {
                assert_eq!(retained, 0);
            } else {
                assert!(retained > last_nonzero_prefix);
                last_nonzero_prefix = retained;
            }
            drop(result);
            assert_eq!(finite.snapshot().live_reserved_bytes, before);
        }
    }
    let insufficient = ManagedHostEffectLedger::new(1);
    let context = runtime(&insufficient);
    for input in [&default[..], &custom[..]] {
        // Existing caller roots allow this low-budget case to reach scoring admission.
        let args = crate::call::BuiltinArguments::from_borrowed(input, None).unwrap();
        let failure = futures::executor::block_on(ratio::ratio_sentiment_scores_builtin(
            Some(context.clone()),
            args,
        ))
        .expect_err("the available bytes cannot own the scoring allocation");
        assert_eq!(
            failure.identifier(),
            Some("RunMat:ratioSentimentScores:HostAllocation")
        );
        assert_eq!(insufficient.snapshot().live_reserved_bytes, 0);
    }
}

#[test]
fn ratio_sentiment_refuses_to_publish_after_invocation_replacement() {
    use crate::context::{RuntimeContext, RuntimeServiceFuture};
    use crate::execution::{CpuCooperationPolicy, ExecutionServiceError, RuntimeExecutionService};
    use runmat_execution::cancellation::CancellationSource;
    use std::{
        future::Future,
        num::NonZeroU64,
        rc::Rc,
        task::{Context, Poll},
    };

    fn later_turn() -> RuntimeServiceFuture<Result<(), ExecutionServiceError>> {
        let mut yielded = false;
        Box::pin(std::future::poll_fn(move |cx| {
            if std::mem::replace(&mut yielded, true) {
                Poll::Ready(Ok(()))
            } else {
                cx.waker().wake_by_ref();
                Poll::Pending
            }
        }))
    }

    let original = CancellationSource::new();
    let replacement = CancellationSource::new();
    let execution = RuntimeExecutionService::new().with_cpu_task_turn(
        CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(1).unwrap()),
        later_turn,
    );
    let runtime = RuntimeContext::with_cancellation(Rc::new(execution), original.token());
    let args = crate::builtins::common::test_support::builtin_arguments(vec![documents(vec![
        vec!["delicious", "awful"],
    ])]);
    let mut call = std::pin::pin!(ratio::ratio_sentiment_scores_builtin(
        Some(runtime.clone()),
        args
    ));
    let waker = futures::task::noop_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(call.as_mut().poll(&mut cx).is_pending());
    runtime.replace_cancellation_token(replacement.token());
    let Poll::Ready(Err(error)) = call.as_mut().poll(&mut cx) else {
        panic!("an old scoring invocation cannot publish into its replacement");
    };
    assert!(!original.token().is_cancelled());
    assert_eq!(
        error.identifier(),
        Some("RunMat:parallel:InfrastructureFailure")
    );
    assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
}

#[test]
fn vader_accepts_custom_sentiment_lexicon_table() {
    let table = table_value(
        vec!["Token".to_string(), "SentimentScore".to_string()],
        vec![
            Value::StringArray(
                StringArray::new(vec!["innovative".into(), "risk".into()], vec![2, 1]).unwrap(),
            ),
            Value::Tensor(Tensor::new(vec![4.0, -3.0], vec![2, 1]).unwrap()),
        ],
    );
    let out = compound(
        run(vec![
            documents(vec![vec!["innovative"], vec!["risk"]]),
            Value::String("SentimentLexicon".to_string().into()),
            table,
        ])
        .unwrap(),
    );
    assert!(out[0] > 0.70);
    assert!(out[1] < -0.60);

    let _serial = crate::builtins::common::test_support::accel_test_lock();
    let provider = Box::leak(Box::new(LexiconScoreProvider::default()));
    unsafe { runmat_accelerate_api::register_device_provider(provider) };
    let _selected = runmat_accelerate_api::ThreadProviderGuard::set(Some(provider));
    let score = provider
        .owner
        .allocate_numeric(HostNumericTensorOwned {
            data: HostNumericDataOwned::I8(vec![4, -3]),
            shape: vec![2, 1],
            storage: GpuTensorStorage::Real,
        })
        .expect("native integer score column");
    let unrelated = provider
        .owner
        .allocate_numeric(HostNumericTensorOwned {
            data: HostNumericDataOwned::I8(vec![1, 1]),
            shape: vec![2, 1],
            storage: GpuTensorStorage::Real,
        })
        .expect("unselected resident table column");
    provider
        .selected_score
        .store(score.handle.buffer_id(), Ordering::SeqCst);
    let table = table_value(
        vec!["Token".into(), "SentimentScore".into(), "Unused".into()],
        vec![
            Value::StringArray(
                StringArray::new(vec!["innovative".into(), "risk".into()], vec![2, 1]).unwrap(),
            ),
            Value::GpuTensor(score.handle.clone()),
            Value::GpuTensor(unrelated.handle.clone()),
        ],
    );
    let resident = compound(
        run(vec![
            documents(vec![vec!["innovative"], vec!["risk"]]),
            Value::String("SentimentLexicon".into()),
            table,
        ])
        .expect("resident score column"),
    );
    assert_eq!(resident, out);
    assert_eq!(provider.downloads.load(Ordering::SeqCst), 1);
    score.handle.allocation_lease().validate_live().unwrap();
    unrelated.handle.allocation_lease().validate_live().unwrap();
}

#[test]
fn vader_accepts_custom_boosters_dampeners_and_negations() {
    let out = compound(
        run(vec![
            documents(vec![
                vec!["exceptionally", "good"],
                vec!["kinda", "good"],
                vec!["never", "good"],
            ]),
            Value::String("Boosters".to_string().into()),
            Value::StringArray(StringArray::new(vec!["exceptionally".into()], vec![1, 1]).unwrap()),
            Value::String("Dampeners".to_string().into()),
            Value::StringArray(StringArray::new(vec!["kinda".into()], vec![1, 1]).unwrap()),
            Value::String("Negations".to_string().into()),
            Value::StringArray(StringArray::new(vec!["never".into()], vec![1, 1]).unwrap()),
        ])
        .unwrap(),
    );
    assert!(out[0] > out[1]);
    assert!(out[2] < 0.0);
}

#[test]
fn vader_accepts_modifier_ngram_rows() {
    let out = compound(
        run(vec![
            documents(vec![vec!["kind", "of", "good"], vec!["good"]]),
            Value::String("Dampeners".to_string().into()),
            Value::StringArray(
                StringArray::new(
                    vec!["kind".into(), "unused".into(), "of".into(), "".into()],
                    vec![2, 2],
                )
                .unwrap(),
            ),
        ])
        .unwrap(),
    );
    assert!(out[0] < out[1]);
}

#[test]
fn vader_rejects_invalid_custom_lexicon_scores() {
    let table = table_value(
        vec!["Token".to_string(), "SentimentScore".to_string()],
        vec![
            Value::StringArray(StringArray::new(vec!["strong".into()], vec![1, 1]).unwrap()),
            Value::Tensor(Tensor::new(vec![5.0], vec![1, 1]).unwrap()),
        ],
    );
    let err = run(vec![
        documents(vec![vec!["strong"]]),
        Value::String("SentimentLexicon".to_string().into()),
        table,
    ])
    .unwrap_err();
    assert!(err.to_string().contains("[-4, 4]"));
}

#[test]
fn vader_rejects_empty_custom_negations() {
    let err = run(vec![
        documents(vec![vec!["good"]]),
        Value::String("Negations".to_string().into()),
        Value::StringArray(StringArray::new(Vec::new(), vec![0, 1]).unwrap()),
    ])
    .unwrap_err();
    assert!(err.to_string().contains("Negations"));
}

fn table_value(names: Vec<String>, columns: Vec<Value>) -> Value {
    let mut variables = runmat_value::UnboundedStructValueBuilder::new();
    for (name, column) in names.into_iter().zip(columns) {
        variables.insert(name, column);
    }
    let mut object = ObjectInstance::new(TABLE_CLASS.to_string());
    object.replace_property_unbounded(
        "__table_variables".to_string(),
        Value::Struct(variables.finish()),
    );
    Value::Object(object)
}
