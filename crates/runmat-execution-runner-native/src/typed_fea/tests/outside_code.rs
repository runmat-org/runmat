//! A study is prepared for another computer only when its load signals need no permission there.
use crate::{AllowedProject, LocalFeaExecutionOptions, StudyOutsideCode};
use runmat_runtime::analysis::{FeaRootSelector, ResolvedFeaRoot};
use std::path::PathBuf;

const PLAIN: &str = "300";
const PYTHON: &str = "double(py.oven.level())";

/// Prepares the study whose starting temperature is `start`, with `decision`.
async fn prepare(
    start: &str,
    decision: impl FnOnce(PathBuf) -> StudyOutsideCode,
) -> Result<(), String> {
    let place = tempfile::tempdir().unwrap();
    let project = place.path().canonicalize().unwrap();
    std::fs::create_dir_all(project.join("src")).unwrap();
    let function = |name: &str, value: &str| {
        format!("function y = {name}(t)\narguments\n    t (:,1) double\nend\ny = t * 0 + {value};\nend\n")
    };
    for (name, text) in [
        (
            "runmat.toml",
            "[package]\nname = \"oven\"\n[sources]\nroots = [\"src\"]\n".to_owned(),
        ),
        ("src/heating.m", function("heating", "12")),
        (
            "src/initialTemperature.m",
            function("initialTemperature", start),
        ),
        ("src/oven.py", "def level():\n    return 300.0\n".to_owned()),
        ("src/study.fea", super::thermal_signals::SOURCE.to_owned()),
    ] {
        std::fs::write(project.join(name), text).unwrap();
    }
    let mut session = runmat_core::RunMatSession::with_options(false, false).unwrap();
    let frozen =
        runmat_package::build_frozen_project(&project.join("runmat.toml"), Default::default())
            .unwrap();
    session
        .install_project_handoff(runmat_package::FrozenProjectHandoff::new(frozen))
        .await
        .unwrap();
    let checked = session
        .load_and_check_fea_source_path(&project.join("src/study.fea"))
        .await
        .unwrap();
    let selected = FeaRootSelector::Study {
        id: "heating".into(),
    };
    let ResolvedFeaRoot::Study(study) = checked.resolve_root(Some(&selected)).unwrap() else {
        panic!("expected a study")
    };
    let options = LocalFeaExecutionOptions {
        outside_code: decision(project),
        ..Default::default()
    };
    crate::typed_fea::preparation::prepare_study(&checked, study, &[], "test", &options)
        .await
        .map(|_| ())
}

#[tokio::test]
async fn a_study_that_needs_a_permission_is_not_prepared_without_one() {
    let _gc = runmat_gc::gc_test_guard();
    prepare(PLAIN, |_| StudyOutsideCode::default())
        .await
        .unwrap();
    prepare(PYTHON, |project| {
        StudyOutsideCode::Allowed(AllowedProject::on_disk(project))
    })
    .await
    .unwrap();
    let refused = prepare(PYTHON, |_| StudyOutsideCode::default())
        .await
        .unwrap_err();
    for part in [
        "initialTemperature.m:5: the load signal 'start' uses Python.",
        "Run the study on your own computer, in a project with",
        "Allow running Python and external programs",
    ] {
        assert!(refused.contains(part), "{part}: {refused}");
    }
}
