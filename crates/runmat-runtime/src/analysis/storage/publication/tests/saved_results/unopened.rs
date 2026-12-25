//! What a refused request says, by the state of the record it asks for.
use super::*;

/// The code, message and `record_format` of the refusal of a field of `run_id`.
fn refusal(run_id: &str, field_id: &str) -> (String, String, Option<String>) {
    let error = analysis_field_page_by_run_id_op(
        run_id,
        AnalysisFieldSelection::new(field_id, None),
        AnalysisFieldRequestOptions {
            offset: Some(0),
            limit: Some(1),
        },
        context(),
    )
    .unwrap_err();
    assert_eq!(error.context.get("run_id").unwrap(), run_id);
    let format = error.context.get("record_format").cloned();
    (error.error_code, error.message, format)
}

#[test]
fn a_refusal_names_the_format_of_a_record_only_when_it_does_not_open() {
    let _guard = tests::analysis_test_guard();
    let study = studies().remove(0);
    with_copy(&study, |root, store| {
        let write = |run_id: &str, change: &dyn Fn(String) -> String| {
            store.persist_run(&run_with_id(run_id)).unwrap();
            let record = root.join(format!("runs/{run_id}.json"));
            let text = fs::read_to_string(&record).unwrap();
            let changed = change(text.clone());
            assert_ne!(changed, text);
            fs::write(&record, changed).unwrap();
        };
        let named = |format: &'static str| {
            move |text: String| text.replace(ARTIFACT_SCHEMA_VERSION, format)
        };
        store.persist_run(&run_with_id("good")).unwrap();
        write("older", &named("analysis_run_artifact/2026-11-002"));
        write("unknown", &named("analysis_run_artifact/unknown"));
        // A new store holds nothing read before the change.
        let reopen = || {
            set_artifact_store_for_tests(Arc::new(FilesystemAnalysisArtifactStore::new(
                root.to_path_buf(),
            )));
        };
        let failed = "RM.FEA.RESULTS.FIELD_ARTIFACT_FAILED";
        let prefix = "failed to load FEA field artifact: ";
        let check_readable_and_missing = || {
            reopen();
            assert_eq!(
                refusal("good", "absent.field"),
                (
                    "RM.FEA.RESULTS.FIELD_NOT_FOUND".into(),
                    "requested FEA field 'absent.field' was not produced by run".into(),
                    None
                )
            );
            assert_eq!(
                refusal("absent", "absent.field"),
                (
                    "RM.FEA.RESULTS.RUN_NOT_FOUND".into(),
                    "FEA run_id 'absent' was not found".into(),
                    None
                )
            );
        };
        check_readable_and_missing();
        assert_eq!(
            refusal("older", "absent.field"),
            (
                failed.into(),
                format!(
                    "{prefix}This result was saved by RunMat 0.7.2, 0.7.3 or 0.7.4, and this \
                     version can't open it. Run the study again, or open the result in the \
                     version that saved it."
                ),
                Some("analysis_run_artifact/2026-11-002".into())
            )
        );
        let (code, message, format) = refusal("unknown", "absent.field");
        assert_eq!(code, failed);
        let sentence = "This result was saved in a format that this version doesn't know \
                        (analysis_run_artifact/unknown). Run the study again";
        assert!(
            message.starts_with(&format!("{prefix}{sentence}")),
            "{message}"
        );
        assert_eq!(format.as_deref(), Some("analysis_run_artifact/unknown"));

        // A record cut short has no format to name, and hides nothing about the others.
        write("damaged", &|text| text[..text.len() / 2].to_owned());
        check_readable_and_missing();
        let (code, message, format) = refusal("damaged", "absent.field");
        assert_eq!(code, failed);
        let reason = result_origin("damaged").unwrap_err();
        assert_eq!(message, format!("{prefix}{reason}"));
        assert!(reason.contains("EOF while parsing"), "{reason}");
        assert_eq!(format, None);
    });
}
