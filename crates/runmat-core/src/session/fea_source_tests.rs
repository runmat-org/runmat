//! Studies whose geometry is a RunMat MCAD part: the check reads the design through the async
//! provider API and regenerates on the installed study-geometry provider, and without one it
//! reports the reason at once instead of waiting.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

use runmat_filesystem::{FsProvider, MemoryFsProvider};
use runmat_runtime::analysis::{FeaCheckStatus, FeaSourceCheckResult, LogicalSourcePath};
use runmat_runtime::geometry::design_source::{
    set_study_geometry_provider, StudyGeometryFuture, StudyGeometryProvider,
};

use crate::{FeaWorkingCheckRequest, RunMatSession};

/// A project in the browser's shape: one in-memory provider rooted at `/project`.
fn project(files: &[(&str, &[u8])]) -> Arc<MemoryFsProvider> {
    let provider = Arc::new(MemoryFsProvider::with_current_dir("/project"));
    for (path, bytes) in files {
        let path = Path::new(path);
        futures::executor::block_on(provider.create_dir_all(path.parent().unwrap())).unwrap();
        futures::executor::block_on(provider.write(path, bytes)).unwrap();
    }
    provider
}

fn full_check(provider: Arc<MemoryFsProvider>, study: &str) -> FeaSourceCheckResult {
    runmat_filesystem::with_provider_override(provider, || {
        let mut session = RunMatSession::with_options(false, false).unwrap();
        futures::executor::block_on(session.check_fea_source_path(Path::new(study))).unwrap()
    })
}

fn working_check(provider: Arc<MemoryFsProvider>, root: &str) -> FeaSourceCheckResult {
    runmat_filesystem::with_provider_override(provider, || {
        let mut session = RunMatSession::with_options(false, false).unwrap();
        futures::executor::block_on(session.check_fea_working_source(FeaWorkingCheckRequest {
            root: LogicalSourcePath::new(root).unwrap(),
            overlays: vec![],
        }))
        .unwrap()
    })
}

fn messages(result: &FeaSourceCheckResult) -> Vec<String> {
    result
        .diagnostics
        .iter()
        .map(|diagnostic| format!("{}: {}", diagnostic.code, diagnostic.message))
        .collect()
}

/// Installs a provider for one test and removes it afterwards.
struct Installed;

impl Installed {
    fn new(provider: Rc<dyn StudyGeometryProvider>) -> Self {
        set_study_geometry_provider(Some(provider));
        Self
    }
}

impl Drop for Installed {
    fn drop(&mut self) {
        set_study_geometry_provider(None);
    }
}

/// Answers every regeneration with fixed STEP bytes and records what it was sent.
struct Stub {
    step: Vec<u8>,
    calls: RefCell<Vec<(String, Vec<String>)>>,
}

impl StudyGeometryProvider for Stub {
    fn study_geometry(&self, root: &str, files: &BTreeMap<String, String>) -> StudyGeometryFuture {
        self.calls
            .borrow_mut()
            .push((root.to_owned(), files.keys().cloned().collect()));
        let step = self.step.clone();
        Box::pin(async move { Ok(step) })
    }
}

const MISSING_PART_STUDY: &str = r#"import { does_not_exist } from "./does_not_exist.part"

geometry skid {
    design = does_not_exist
    region body : solid { select name "landing_skid"; expect exactly_one }
}
"#;

#[test]
fn a_study_on_a_missing_part_is_reported_at_once() {
    let _guard = runmat_filesystem::provider_override_lock();
    let study = "/project/simulation/landing_skid.fea";
    for installed in [false, true] {
        let _provider = installed.then(|| {
            Installed::new(Rc::new(Stub {
                step: Vec::new(),
                calls: RefCell::default(),
            }))
        });
        let started = Instant::now();
        let full = full_check(project(&[(study, MISSING_PART_STUDY.as_bytes())]), study);
        let working = working_check(
            project(&[(study, MISSING_PART_STUDY.as_bytes())]),
            "simulation/landing_skid.fea",
        );
        assert!(started.elapsed() < Duration::from_secs(30));
        for result in [&full, &working] {
            assert_ne!(result.status, FeaCheckStatus::Valid);
            let messages = messages(result);
            assert!(
                messages
                    .iter()
                    .any(|message| message.contains("does_not_exist.part")
                        && (message.contains("cannot read design file")
                            || message.contains("cannot evaluate design"))),
                "provider installed: {installed}; {messages:#?}"
            );
        }
    }
}

/// Without an in-process kernel and without a provider, the reason names the missing host.
#[cfg(not(feature = "occt-native"))]
#[test]
fn without_a_kernel_or_provider_the_reason_is_given_before_any_read() {
    let _guard = runmat_filesystem::provider_override_lock();
    let study = "/project/simulation/landing_skid.fea";
    let part_study = MISSING_PART_STUDY.replace("does_not_exist", "skid");
    let provider = project(&[
        (study, part_study.as_bytes()),
        ("/project/simulation/skid.part", b"part skid {}\n"),
    ]);
    let result = full_check(provider, study);
    let messages = messages(&result);
    assert!(
        messages
            .iter()
            .any(|message| message.contains("no OCCT design kernel")),
        "{messages:#?}"
    );
}

/// The STEP the provider returns stands for the part: the study checks valid in the full and
/// the working check, and the provider receives the part's whole closure.
#[cfg(feature = "occt-native")]
#[test]
fn a_part_study_checks_valid_on_an_installed_study_geometry_provider() {
    let _guard = runmat_filesystem::provider_override_lock();
    let step = include_bytes!("../../../../docs/simulation/examples/geometry/square-plate.step");
    // The plate study, reading the part in place of the STEP file; the part carries its units.
    let study = format!(
        "import {{ plate }} from \"./plate.part\"\n\n{}",
        include_str!("../../../../docs/simulation/examples/square-plate.fea").replace(
            "    file = \"./geometry/square-plate.step\"\n    units = mm\n",
            "    design = plate\n"
        )
    );
    assert!(study.contains("design = plate"));
    let files: [(&str, &[u8]); 4] = [
        ("/project/plate.fea", study.as_bytes()),
        (
            "/project/square-plate.materials.module",
            include_bytes!("../../../../docs/simulation/examples/square-plate.materials.module"),
        ),
        (
            "/project/plate.part",
            b"part plate {\n    feature s = import(source = \"./plate.step\", digest = plate_step)\n}\n",
        ),
        ("/project/plate.step", step),
    ];
    let stub = Rc::new(Stub {
        step: step.to_vec(),
        calls: RefCell::default(),
    });
    let _installed = Installed::new(stub.clone());
    let full = full_check(project(&files), "/project/plate.fea");
    assert_eq!(full.status, FeaCheckStatus::Valid, "{:#?}", messages(&full));
    let working = working_check(project(&files), "plate.fea");
    assert_eq!(
        working.status,
        FeaCheckStatus::Valid,
        "{:#?}",
        messages(&working)
    );
    let calls = stub.calls.borrow();
    assert!(!calls.is_empty());
    for (root, closure) in calls.iter() {
        assert_eq!(root, "/project/plate.part");
        assert!(
            closure.contains(&"/project/plate.step".to_string()),
            "the imported STEP travels with the part: {closure:?}"
        );
    }
}

/// G104 side finding: the editor's working check and the full check parse a study the same
/// way. This study (from the browser report) starts with a design file's version header, which
/// `.fea` has none of; both checks report those two lines and nothing else as syntax.
#[test]
fn the_working_and_full_checks_report_the_same_syntax() {
    let _guard = runmat_filesystem::provider_override_lock();
    // The part sits beside the study, so the full check (rooted at the study's folder) and the
    // working check (rooted at the project) resolve it alike.
    let text = include_str!("fea_source_tests/skr5_landing_skid.fea").replace(
        "../mechanical/body/landing_skid.part",
        "./landing_skid.part",
    );
    let study = "/project/simulation/landing_skid.fea";
    let syntax = |result: &FeaSourceCheckResult| {
        result
            .diagnostics
            .iter()
            .filter(|diagnostic| diagnostic.code.starts_with("fea.syntax."))
            .map(|diagnostic| {
                let span = diagnostic.location.as_ref().map(|location| location.span);
                (diagnostic.code.clone(), span, diagnostic.message.clone())
            })
            .collect::<Vec<_>>()
    };
    let full = syntax(&full_check(project(&[(study, text.as_bytes())]), study));
    let working = syntax(&working_check(
        project(&[(study, text.as_bytes())]),
        "simulation/landing_skid.fea",
    ));
    assert_eq!(full, working);
    let starts = full
        .iter()
        .map(|(_, span, _)| span.map(|span| span.start))
        .collect::<Vec<_>>();
    assert_eq!(starts, [Some(0), Some(11)], "{full:#?}");
    assert!(full.iter().all(
        |(code, _, message)| code == "fea.syntax.expecteddeclaration"
            && message.contains("no version header")
    ));
    // Without the header lines the study has no syntax diagnostics in either check.
    let body = text.split_once("std 1\n").unwrap().1;
    let full = syntax(&full_check(project(&[(study, body.as_bytes())]), study));
    assert!(full.is_empty(), "{full:#?}");
}

/// Fails reads of the named paths with the given error kind; everything else reaches the
/// in-memory project.
struct FailingReads {
    inner: Arc<MemoryFsProvider>,
    failures: Vec<(&'static str, std::io::ErrorKind)>,
}

#[async_trait::async_trait(?Send)]
impl FsProvider for FailingReads {
    fn path_namespace(&self) -> runmat_filesystem::FsPathNamespace {
        self.inner.path_namespace()
    }
    fn current_dir_override(&self) -> Option<std::path::PathBuf> {
        self.inner.current_dir_override()
    }
    fn open(
        &self,
        path: &Path,
        flags: &runmat_filesystem::OpenFlags,
    ) -> std::io::Result<Box<dyn runmat_filesystem::FileHandle>> {
        self.inner.open(path, flags)
    }
    async fn read(&self, path: &Path) -> std::io::Result<Vec<u8>> {
        match self
            .failures
            .iter()
            .find(|(failing, _)| path == Path::new(failing))
        {
            Some((_, kind)) => Err(std::io::Error::new(*kind, "the project service timed out")),
            None => self.inner.read(path).await,
        }
    }
    async fn write(&self, path: &Path, data: &[u8]) -> std::io::Result<()> {
        self.inner.write(path, data).await
    }
    async fn remove_file(&self, path: &Path) -> std::io::Result<()> {
        self.inner.remove_file(path).await
    }
    async fn metadata(&self, path: &Path) -> std::io::Result<runmat_filesystem::FsMetadata> {
        self.inner.metadata(path).await
    }
    async fn symlink_metadata(
        &self,
        path: &Path,
    ) -> std::io::Result<runmat_filesystem::FsMetadata> {
        self.inner.symlink_metadata(path).await
    }
    async fn read_dir(&self, path: &Path) -> std::io::Result<Vec<runmat_filesystem::DirEntry>> {
        self.inner.read_dir(path).await
    }
    async fn canonicalize(&self, path: &Path) -> std::io::Result<std::path::PathBuf> {
        self.inner.canonicalize(path).await
    }
    async fn create_dir(&self, path: &Path) -> std::io::Result<()> {
        self.inner.create_dir(path).await
    }
    async fn create_dir_all(&self, path: &Path) -> std::io::Result<()> {
        self.inner.create_dir_all(path).await
    }
    async fn remove_dir(&self, path: &Path) -> std::io::Result<()> {
        self.inner.remove_dir(path).await
    }
    async fn remove_dir_all(&self, path: &Path) -> std::io::Result<()> {
        self.inner.remove_dir_all(path).await
    }
    async fn rename(&self, from: &Path, to: &Path) -> std::io::Result<()> {
        self.inner.rename(from, to).await
    }
    async fn set_readonly(&self, path: &Path, readonly: bool) -> std::io::Result<()> {
        self.inner.set_readonly(path, readonly).await
    }
}

const READ_ERROR_STUDY: &str = r#"import { steel } from "./materials.module"

geometry plate {
    file = "./plate.step"
    region body : solid { select name "plate"; expect exactly_one }
}
"#;

/// Checks `READ_ERROR_STUDY` with reads of `materials.module` and `plate.step` failing with
/// `kind`, and returns each diagnostic's code, message and the study text it points at.
fn check_with_failing_reads(kind: std::io::ErrorKind) -> Vec<(String, String, Option<String>)> {
    let study = "/project/simulation/study.fea";
    let provider = Arc::new(FailingReads {
        inner: project(&[
            (study, READ_ERROR_STUDY.as_bytes()),
            (
                "/project/simulation/materials.module",
                b"material steel = {}\n",
            ),
            ("/project/simulation/plate.step", b"ISO-10303-21;\n"),
        ]),
        failures: vec![
            ("/project/simulation/materials.module", kind),
            ("/project/simulation/plate.step", kind),
        ],
    });
    let result = runmat_filesystem::with_provider_override(provider, || {
        let mut session = RunMatSession::with_options(false, false).unwrap();
        futures::executor::block_on(session.check_fea_source_path(Path::new(study))).unwrap()
    });
    result
        .diagnostics
        .iter()
        .map(|diagnostic| {
            let at = diagnostic.location.as_ref().map(|location| {
                READ_ERROR_STUDY[location.span.start..location.span.end].to_string()
            });
            (diagnostic.code.clone(), diagnostic.message.clone(), at)
        })
        .collect()
}

/// G106: a provider read error reaches the user at the import or `file =` that asked for the
/// file, with the provider's own text. The file is named by its path from the provider's root,
/// the authorized project's boundary.
#[test]
fn a_failed_read_reports_the_provider_error_where_the_file_is_named() {
    let _guard = runmat_filesystem::provider_override_lock();
    let diagnostics = check_with_failing_reads(std::io::ErrorKind::TimedOut);
    let at = |needle: &str| {
        diagnostics
            .iter()
            .find(|(_, message, _)| message.contains(needle))
            .unwrap_or_else(|| panic!("no diagnostic mentions {needle}: {diagnostics:#?}"))
    };
    let (code, message, location) = at("cannot read FEA module");
    assert_eq!(code, "fea.host.module_unavailable");
    assert_eq!(
        message,
        "cannot read FEA module `project/simulation/materials.module`: the project service timed out"
    );
    assert!(
        location
            .as_deref()
            .is_some_and(|text| text.contains("./materials.module")),
        "{diagnostics:#?}"
    );
    let (code, message, location) = at("cannot read geometry");
    assert_eq!(code, "fea.host.geometry_unavailable");
    assert_eq!(
        message,
        "cannot read geometry `project/simulation/plate.step`: the project service timed out"
    );
    assert!(
        location
            .as_deref()
            .is_some_and(|text| text.contains("./plate.step")),
        "{diagnostics:#?}"
    );
    assert!(
        diagnostics
            .iter()
            .all(|(_, message, _)| !message.contains("immutable source snapshot")),
        "{diagnostics:#?}"
    );
}

/// A file that does not exist still reads as absent.
#[test]
fn a_missing_file_still_reads_as_absent() {
    let _guard = runmat_filesystem::provider_override_lock();
    let diagnostics = check_with_failing_reads(std::io::ErrorKind::NotFound);
    for absent in [
        "FEA module `project/simulation/materials.module` is absent from the immutable source snapshot",
        "geometry `project/simulation/plate.step` is absent from the immutable source snapshot",
    ] {
        assert!(
            diagnostics
                .iter()
                .any(|(_, message, _)| message.contains(absent)),
            "{absent}: {diagnostics:#?}"
        );
    }
    assert!(
        diagnostics
            .iter()
            .all(|(_, message, _)| !message.contains("cannot read")),
        "{diagnostics:#?}"
    );
}

/// A study outside a `runmat.toml` project imports a `.m` generator from its own folder, as
/// MATLAB finds functions in the current folder: the check compiles the function's facts from
/// that file and admits the signal.
#[test]
fn a_study_outside_a_project_imports_a_function_from_its_folder() {
    let _guard = runmat_filesystem::provider_override_lock();
    let study = "/project/shaker/shaker.fea";
    let source = r#"import { shakerForce } from "./shakerForce.m"

model shaker_test {
    signal shaker : force over time {
        generated by shakerForce {
            arguments {
                peak = 2 kN
            }
            sample from 0 s to 1 s at 1 kHz
            interpolation = linear
            extrapolation = reject
            tolerance = 1e-3 N
        }
    }
}
"#;
    let function = "function force = shakerForce(time, peak)
  arguments
      time (:,1) double
      peak (1,1) double
  end
  force = peak .* sin(2 * pi * 5 .* time);
end
";
    let result = full_check(
        project(&[
            (study, source.as_bytes()),
            ("/project/shaker/shakerForce.m", function.as_bytes()),
        ]),
        study,
    );
    let messages = messages(&result);
    assert!(
        !messages
            .iter()
            .any(|message| message.contains("function_analysis_unavailable")),
        "{messages:?}"
    );
    assert!(result.status.is_valid(), "{messages:?}");
}

/// An imported generator that calls a MEX function takes the binary's digest into its facts, so
/// the generator identity, and with it every cached realization, changes when the binary is
/// rebuilt. A function without interop files has none.
#[test]
fn rebuilding_a_mex_binary_changes_the_imported_function_facts() {
    let _guard = runmat_filesystem::provider_override_lock();
    let wrapper = "function force = shakerForce(time, peak)
  arguments
      time (:,1) double
      peak (1,1) double
  end
  force = peak .* times_two(sin(2 * pi * 5 .* time)) ./ 2;
end
";
    let facts = |binary: Option<&[u8]>| {
        let mut files: Vec<(&str, &[u8])> =
            vec![("/project/shaker/shakerForce.m", wrapper.as_bytes())];
        if let Some(binary) = binary {
            files.push(("/project/shaker/times_two.mexa64", binary));
        }
        runmat_filesystem::with_provider_override(project(&files), || {
            let mut session = RunMatSession::with_options(false, false).unwrap();
            let request = runmat_runtime::analysis::FunctionRequest {
                module_path: LogicalSourcePath::new("shakerForce.m").unwrap(),
                symbol: runmat_language::semantic::SourceSymbol::new("shakerForce").unwrap(),
            };
            let mut facts = futures::executor::block_on(session.compile_fea_folder_function_facts(
                Path::new("/project/shaker"),
                vec![request],
                None,
            ))
            .unwrap();
            facts.pop().unwrap()
        })
    };
    let without = facts(None);
    assert_eq!(without.interop_digest, None);
    let first = facts(Some(b"build 1"));
    let rebuilt = facts(Some(b"build 2"));
    assert!(first.interop_digest.is_some());
    assert_ne!(first.interop_digest, rebuilt.interop_digest);
    // The wrapper's own text is unchanged.
    assert_eq!(first.source_digest, rebuilt.source_digest);
}

/// A study opened by a relative path, with no `runmat.toml`, on a provider shaped like
/// Desktop's cloud project: a sandbox over the project's cache folder, rooted at `/`. Its
/// assembly sits beside it and places a part from a sibling folder (`../mechanical/…`), and
/// the part imports its material from the project root (`../../materials.module`). The design
/// files resolve from the rooted study path, so the assembly places its part and the regions
/// resolve.
#[cfg(feature = "occt-native")]
#[test]
fn a_relative_study_reads_an_assembly_whose_parts_sit_in_a_sibling_folder() {
    let cache = tempfile::tempdir().unwrap();
    let files: [(&str, &str); 4] = [
        (
            "materials.module",
            "material aluminum_6061 = { mass_density = 2700 kg/m^3 }\n",
        ),
        (
            "mechanical/puck/puck.part",
            "import { aluminum_6061 } from \"../../materials.module\"\n\npart puck {\n    feature base = plane.offset(base = origin.xy, distance = 0 mm)\n    sketch s on plane.base {\n        c = circle(center = [0 mm, 0 mm], radius = 7 mm)\n    }\n    feature puck = extrude(profile = sketch.s, distance = 5 mm)\n    region top : face = { select = [feature.puck.face.end], expect = exactly_one }\n    output puck = { body = feature.puck.body, material = aluminum_6061 }\n}\n",
        ),
        (
            "simulation/puck_study.assembly",
            "import { puck } from \"../mechanical/puck/puck.part\"\n\nassembly puck_study {\n    instance puck : puck\n}\n",
        ),
        (
            "simulation/pressed.fea",
            "import { puck_study } from \"./puck_study.assembly\"\n\ngeometry puck {\n    design = puck_study\n    region body : solid { select name \"puck\"; expect exactly_one }\n    region top : face { select name \"top\"; expect exactly_one }\n}\n",
        ),
    ];
    for (path, text) in files {
        let path = cache.path().join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }
    let provider =
        Arc::new(runmat_filesystem::SandboxFsProvider::new(cache.path().to_path_buf()).unwrap());
    assert_eq!(
        provider.path_namespace(),
        runmat_filesystem::FsPathNamespace::VirtualRooted
    );
    for study in ["simulation/pressed.fea", "/simulation/pressed.fea"] {
        // Pinned to this thread, so tests running beside this one keep the process provider.
        let result = {
            let _pinned = runmat_filesystem::pin_thread_provider(provider.clone());
            let mut session = RunMatSession::with_options(false, false).unwrap();
            futures::executor::block_on(session.check_fea_source_path(Path::new(study))).unwrap()
        };
        let messages = messages(&result);
        assert!(
            !messages
                .iter()
                .any(|message| message.contains("design_geometry_failed")),
            "{study}: {messages:#?}"
        );
        assert_eq!(
            result.status,
            FeaCheckStatus::Valid,
            "{study}: {messages:#?}"
        );
    }
}

/// A project with `runmat.toml` at its root and a study in a subfolder, checked with no resolved
/// project handed over (Desktop opening a local folder): the study reads from the project
/// folder, so its `../materials.module` import resolves, by absolute and by relative path. An
/// import that climbs above the project folder is still refused.
#[test]
fn a_study_in_a_project_subfolder_imports_a_module_from_the_project_root() {
    let _guard = runmat_filesystem::provider_override_lock();
    let manifest =
        "[package]\nname = \"rack\"\nversion = \"0.1.0\"\n\n[sources]\nroots = [\".\"]\n";
    let materials = "material aluminum_6061 = { mass_density = 2700 kg/m^3 }\n";
    let inside = "import { aluminum_6061 } from \"../materials.module\"\n";
    let above = "import { aluminum_6061 } from \"../../outside.module\"\n";
    let files: [(&str, &[u8]); 5] = [
        ("/project/runmat.toml", manifest.as_bytes()),
        ("/project/materials.module", materials.as_bytes()),
        ("/project/bracket/load_check.fea", inside.as_bytes()),
        ("/project/bracket/above.fea", above.as_bytes()),
        ("/outside.module", materials.as_bytes()),
    ];
    let escapes = |result: &FeaSourceCheckResult| {
        result.diagnostics.iter().any(|diagnostic| {
            diagnostic.code == "fea.module.invalid_path"
                && diagnostic
                    .message
                    .contains("escapes the declared source root")
        })
    };
    for study in ["/project/bracket/load_check.fea", "bracket/load_check.fea"] {
        let result = full_check(project(&files), study);
        assert!(!escapes(&result), "{study}: {:?}", messages(&result));
        assert_eq!(result.root_module.as_str(), "bracket/load_check.fea");
        assert!(result.status.is_valid(), "{study}: {:?}", messages(&result));
    }
    let result = full_check(project(&files), "/project/bracket/above.fea");
    assert!(escapes(&result), "{:?}", messages(&result));
}

/// A Desktop project has no `runmat.toml`: its provider's `/` is the project folder. A study in
/// `analysis/V03/` imports a module from the sibling `mechanical/` folder by a relative path and
/// by a `//` project-root path, and both resolve. An import that climbs above the provider's root
/// is still refused.
#[test]
fn a_study_in_a_subfolder_of_a_project_without_a_manifest_imports_from_a_sibling_folder() {
    let _guard = runmat_filesystem::provider_override_lock();
    let materials = "material aluminum_6061 = { mass_density = 2700 kg/m^3 }\n";
    let relative = "import { aluminum_6061 } from \"../../mechanical/parts/materials.module\"\n";
    let rooted = "import { aluminum_6061 } from \"//mechanical/parts/materials.module\"\n";
    let above = "import { aluminum_6061 } from \"../../../../outside.module\"\n";
    let files: [(&str, &[u8]); 4] = [
        ("/mechanical/parts/materials.module", materials.as_bytes()),
        ("/analysis/V03/pad.fea", relative.as_bytes()),
        ("/analysis/V03/rooted.fea", rooted.as_bytes()),
        ("/analysis/V03/above.fea", above.as_bytes()),
    ];
    let escapes = |result: &FeaSourceCheckResult| {
        result.diagnostics.iter().any(|diagnostic| {
            diagnostic.code == "fea.module.invalid_path"
                && diagnostic
                    .message
                    .contains("escapes the declared source root")
        })
    };
    let provider = || {
        let provider = Arc::new(MemoryFsProvider::with_current_dir("/"));
        for (path, bytes) in files {
            let path = Path::new(path);
            futures::executor::block_on(provider.create_dir_all(path.parent().unwrap())).unwrap();
            futures::executor::block_on(provider.write(path, bytes)).unwrap();
        }
        provider
    };
    for study in [
        "/analysis/V03/pad.fea",
        "analysis/V03/pad.fea",
        "/analysis/V03/rooted.fea",
    ] {
        let result = full_check(provider(), study);
        assert!(!escapes(&result), "{study}: {:?}", messages(&result));
        assert!(
            result.root_module.as_str().starts_with("analysis/V03/"),
            "{study}: {}",
            result.root_module.as_str()
        );
        assert!(result.status.is_valid(), "{study}: {:?}", messages(&result));
    }
    let result = full_check(provider(), "/analysis/V03/above.fea");
    assert!(escapes(&result), "{:?}", messages(&result));
}
