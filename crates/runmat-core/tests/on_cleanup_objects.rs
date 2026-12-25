//! An `onCleanup` object belongs to its session: a `parfor` body without a pool runs on the
//! session's own thread, and cleans up once an iteration.
#![cfg(not(target_arch = "wasm32"))]

use runmat_core::RunMatSession;

#[test]
fn a_parfor_body_cleans_up_once_an_iteration() {
    let folder = tempfile::tempdir().unwrap();
    let marks = folder.path().join("marks.txt");
    let script = format!(
        "file = '{}';\nparfor k = 1:3\nwork(file);\nend\n\
         function work(file)\nc = onCleanup(@() mark(file));\nx = 1;\nend\n\
         function mark(file)\nf = fopen(file, 'a'); fprintf(f, 'x'); fclose(f);\nend\n",
        marks.to_string_lossy().replace('\'', "''")
    );
    let mut session = RunMatSession::with_options(false, false).unwrap();
    let outcome = runmat_core::execute_text_request_for_testing(&mut session, &script).unwrap();
    let error = outcome.error.as_ref().map(ToString::to_string);
    assert_eq!(error, None);
    assert_eq!(std::fs::read_to_string(&marks).unwrap(), "xxx");
}
