//! RunMat MCAD parts and assemblies as geometry sources.
//!
//! A `.part` or `.assembly` path is read through runmat-cad: the host gathers the design file and
//! every file it reads (the parts and sub-assemblies an assembly places, the folders it names
//! designs in, the STEP files a part imports), regenerates it once on the OCCT kernel and gets
//! the exact STEP AP242 bytes of that regeneration
//! ([`runmat_cad_wasm::exchange::study::study_geometry`]). Those bytes stand in for the file
//! wherever a geometry source is read (inspection, the checked snapshot, the run and the
//! preview), so the study's geometry and its region names come from one evaluation. No file is
//! written to the project.
//!
//! The bytes are deterministic, and their header carries the digest of the design's source
//! closure, so the geometry identity changes exactly when the design or one of its dependencies
//! changes.
//!
//! Two hosts regenerate a design. Native builds with the `occt-native` feature run the OCCT
//! kernel in process. A browser session has no kernel; its geometry host installs a
//! [`StudyGeometryProvider`] that regenerates on its own OCCT build and returns the same bytes.
//! Async callers ([`read_design_geometry_async`], [`captured_design_geometry`],
//! [`design_geometry_async`]) read the design's files through the provider's async API and use
//! the installed provider when there is one. The synchronous functions serve native hosts only:
//! where no in-process kernel exists they fail at once, before any file is read.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use runmat_cad::value::m_functions::MRunner;
use runmat_cad_wasm::exchange::study;
use runmat_cad_wasm::runtime::Files;

mod closure;
#[cfg(all(test, not(target_arch = "wasm32"), feature = "occt-native"))]
mod fluid_volume_tests;
mod study_host;

#[cfg(target_arch = "wasm32")]
pub use study_host::install_js_study_geometry_provider;
pub use study_host::{
    installed_study_geometry_provider, set_study_geometry_provider, StudyGeometryFuture,
    StudyGeometryProvider,
};

/// The design files a dependency folder is listed for.
const FOLDER_EXTENSIONS: &[&str] = &[".part", ".assembly", ".m"];

/// Makes the runner of the `.m` functions that a design's values call.
pub type DesignValueRunner = fn() -> Box<dyn MRunner>;

static VALUE_RUNNER: std::sync::OnceLock<DesignValueRunner> = std::sync::OnceLock::new();

/// Gives this process a runner for design values, so a study can use a part whose dimensions `.m`
/// functions compute. A process without one reports such a part as an error.
pub fn install_design_value_runner(make: DesignValueRunner) {
    let _ = VALUE_RUNNER.set(make);
}

/// Whether `path` names a RunMat MCAD part or assembly.
pub fn is_design_geometry(path: &str) -> bool {
    study::is_study_design(path)
}

/// Where a design's files come from.
pub trait DesignFileSource {
    /// The text of the file at `path` (a normalized, slash-separated path), if present.
    fn read(&self, path: &str) -> Option<String>;
    /// The files directly in `folder` (no trailing slash).
    fn list(&self, folder: &str) -> Vec<String>;
}

/// The local filesystem.
pub struct DiskDesignFiles;

impl DesignFileSource for DiskDesignFiles {
    fn read(&self, path: &str) -> Option<String> {
        let bytes = runmat_filesystem::read(Path::new(path)).ok()?;
        String::from_utf8(bytes).ok()
    }

    fn list(&self, folder: &str) -> Vec<String> {
        let Ok(entries) = runmat_filesystem::read_dir(Path::new(folder)) else {
            return Vec::new();
        };
        entries
            .into_iter()
            .map(|entry| format!("{folder}/{}", entry.file_name().to_string_lossy()))
            .collect()
    }
}

/// An immutable captured view (a checked capture), with no fallback to live files.
pub struct CapturedDesignFiles<'a>(pub &'a BTreeMap<PathBuf, Vec<u8>>);

impl DesignFileSource for CapturedDesignFiles<'_> {
    fn read(&self, path: &str) -> Option<String> {
        let bytes = self.0.get(Path::new(path))?;
        String::from_utf8(bytes.clone()).ok()
    }

    fn list(&self, folder: &str) -> Vec<String> {
        self.0
            .keys()
            .filter(|path| path.parent() == Some(Path::new(folder)))
            .map(|path| design_path(path))
            .collect()
    }
}

/// The exact geometry bytes of the part or assembly at `path`, read synchronously from disk by a
/// native host. Without an in-process kernel it fails before reading.
pub fn read_design_geometry(path: &Path) -> Result<Vec<u8>, String> {
    design_geometry(path, None, &DiskDesignFiles)
}

/// [`read_design_geometry`] with the design's own text supplied (an editor buffer or a file the
/// caller already read); its dependencies come from `source`.
pub fn design_geometry(
    path: &Path,
    text: Option<&[u8]>,
    source: &dyn DesignFileSource,
) -> Result<Vec<u8>, String> {
    if let Some(reason) = kernel_unavailable() {
        return Err(evaluation_error(path, reason));
    }
    let root = design_path(path);
    let text = root_text(path, text, source)?;
    let files = gather(&root, text, source);
    evaluate(&root, &files).map_err(|message| evaluation_error(path, &message))
}

/// The exact geometry bytes of the part or assembly at `path`, its files read through the
/// filesystem provider's async API.
pub async fn read_design_geometry_async(path: &Path) -> Result<Vec<u8>, String> {
    design_geometry_async(path, None).await
}

/// [`read_design_geometry_async`] with the design's own text supplied; its dependencies are read
/// through the provider's async API.
pub async fn design_geometry_async(path: &Path, text: Option<&[u8]>) -> Result<Vec<u8>, String> {
    ensure_regeneration_available(path)?;
    let root = design_path(path);
    let text = match text {
        Some(bytes) => utf8_text(path, bytes)?,
        None => closure::read_text(&root)
            .await
            .ok_or_else(|| format!("cannot read design file `{}`", path.display()))?,
    };
    let files = closure::capture(&root, text).await;
    regenerate(path, &root, &files).await
}

/// The exact geometry bytes of the part or assembly at `path`, evaluated from a checked capture
/// alone (no fallback to live files).
pub async fn captured_design_geometry(
    path: &Path,
    captured: &BTreeMap<PathBuf, Vec<u8>>,
) -> Result<Vec<u8>, String> {
    ensure_regeneration_available(path)?;
    let root = design_path(path);
    let source = CapturedDesignFiles(captured);
    let text = root_text(path, None, &source)?;
    let files = gather(&root, text, &source);
    regenerate(path, &root, &files).await
}

/// Every file the part or assembly at `path` reads, its own text included, read through the
/// provider's async API. Keys are the design compilers' slash-separated paths. A host that
/// captures sources for a later check (the browser's working check) captures these too.
pub async fn design_closure_files(path: &Path) -> Result<Files, String> {
    let root = design_path(path);
    let text = closure::read_text(&root)
        .await
        .ok_or_else(|| format!("cannot read design file `{}`", path.display()))?;
    Ok(closure::capture(&root, text).await)
}

/// Fails at once when neither an installed provider nor an in-process kernel can regenerate a
/// design, before any file is read.
fn ensure_regeneration_available(path: &Path) -> Result<(), String> {
    if installed_study_geometry_provider().is_some() {
        return Ok(());
    }
    match kernel_unavailable() {
        Some(reason) => Err(evaluation_error(path, reason)),
        None => Ok(()),
    }
}

/// Regenerates on the installed provider, else on the in-process kernel.
async fn regenerate(path: &Path, root: &str, files: &Files) -> Result<Vec<u8>, String> {
    let pending = installed_study_geometry_provider().map(|host| host.study_geometry(root, files));
    let result = match pending {
        Some(pending) => pending.await,
        None => evaluate(root, files),
    };
    result.map_err(|message| evaluation_error(path, &message))
}

fn evaluation_error(path: &Path, message: &str) -> String {
    format!(
        "cannot evaluate design `{}` as study geometry: {message}",
        path.display()
    )
}

fn root_text(
    path: &Path,
    text: Option<&[u8]>,
    source: &dyn DesignFileSource,
) -> Result<String, String> {
    match text {
        Some(bytes) => utf8_text(path, bytes),
        None => source
            .read(&design_path(path))
            .ok_or_else(|| format!("cannot read design file `{}`", path.display())),
    }
}

fn utf8_text(path: &Path, bytes: &[u8]) -> Result<String, String> {
    String::from_utf8(bytes.to_vec())
        .map_err(|_| format!("design file `{}` is not UTF-8 text", path.display()))
}

/// A native path in the design compilers' slash-separated namespace.
fn design_path(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

/// The design at `root` and every file it reads, transitively.
fn gather(root: &str, text: String, source: &dyn DesignFileSource) -> Files {
    use runmat_cad_wasm::runtime::{dependencies, dependency_files};
    let mut files = Files::new();
    files.insert(root.to_owned(), text);
    let mut queue = vec![root.to_owned()];
    let mut visited = std::collections::BTreeSet::new();
    while let Some(path) = queue.pop() {
        if !visited.insert(path.clone()) || !is_design_geometry(&path) {
            continue;
        }
        let Some(text) = files.get(&path).cloned() else {
            continue;
        };
        for dependency in dependencies(&path, &text) {
            if let Some(folder) = dependency.strip_suffix('/') {
                for file in source.list(folder) {
                    if FOLDER_EXTENSIONS.iter().any(|x| file.ends_with(x))
                        && !files.contains_key(&file)
                    {
                        if let Some(text) = source.read(&file) {
                            files.insert(file, text);
                        }
                    }
                }
            } else if !files.contains_key(&dependency) {
                if let Some(text) = source.read(&dependency) {
                    files.insert(dependency.clone(), text);
                    queue.push(dependency);
                }
            }
        }
        for dependency in dependency_files(&path, &text, &files) {
            if !files.contains_key(&dependency) {
                let Some(text) = source.read(&dependency) else {
                    continue;
                };
                files.insert(dependency.clone(), text);
            }
            queue.push(dependency);
        }
    }
    files
}

#[cfg(all(not(target_arch = "wasm32"), feature = "occt-native"))]
fn evaluate(root: &str, files: &Files) -> Result<Vec<u8>, String> {
    kernel::evaluate(root, files)
}

#[cfg(not(all(not(target_arch = "wasm32"), feature = "occt-native")))]
fn evaluate(_root: &str, _files: &Files) -> Result<Vec<u8>, String> {
    Err(kernel_unavailable()
        .unwrap_or("this build has no OCCT design kernel")
        .to_string())
}

/// Why this process cannot regenerate a design in process, or `None` when it can.
fn kernel_unavailable() -> Option<&'static str> {
    if cfg!(all(not(target_arch = "wasm32"), feature = "occt-native")) {
        None
    } else if cfg!(target_arch = "wasm32") {
        Some(
            "this browser session can't regenerate RunMat MCAD geometry: its geometry host has \
not installed a study-geometry provider. Open the study in RunMat Desktop or the CLI, or point \
`file =` at a STEP export of the design",
        )
    } else {
        Some("this build has no OCCT design kernel; open the study in RunMat Desktop or the CLI")
    }
}

#[cfg(all(not(target_arch = "wasm32"), feature = "occt-native"))]
mod kernel {
    use std::cell::RefCell;
    use std::collections::VecDeque;
    use std::rc::Rc;
    use std::sync::{Mutex, MutexGuard, TryLockError};

    use runmat_cad::value::m_functions::MRunner;
    use runmat_cad_wasm::runtime::values_host::{with_value_host, ValueHost};

    use runmat_cad_wasm::exchange::study;
    use runmat_cad_wasm::runtime::Files;
    use runmat_geometry_io::OcctKernel;

    /// One evaluation at a time: OCCT keeps bodies in one process-wide store.
    static EVALUATION: Mutex<()> = Mutex::new(());
    /// Recent results by the design's source closure. Regeneration dominates a check, and a
    /// check, a snapshot and a run read the same design in turn.
    static RESULTS: Mutex<VecDeque<Evaluated>> = Mutex::new(VecDeque::new());
    const RESULT_CAPACITY: usize = 8;

    struct Evaluated {
        key: String,
        bytes: Vec<u8>,
        calls: Vec<ValueCall>,
    }

    /// One `.m` call a regeneration made. A function can read a data file of its project, so a
    /// kept result stands only while each call still gives its answer.
    #[derive(Clone)]
    struct ValueCall {
        sources: Vec<(String, String)>,
        function: String,
        arguments: Vec<f64>,
        answer: Result<Vec<f64>, String>,
    }

    /// Notes the calls it passes on.
    struct Noting {
        inner: Box<dyn MRunner>,
        calls: Rc<RefCell<Vec<ValueCall>>>,
    }

    impl MRunner for Noting {
        fn call(
            &self,
            sources: &[(String, String)],
            function: &str,
            arguments: &[f64],
        ) -> Result<Vec<f64>, String> {
            let answer = self.inner.call(sources, function, arguments);
            self.calls.borrow_mut().push(ValueCall {
                sources: sources.to_vec(),
                function: function.to_owned(),
                arguments: arguments.to_vec(),
                answer: answer.clone(),
            });
            answer
        }
        fn runtime_version(&self) -> String {
            self.inner.runtime_version()
        }
        fn file_digest(&self, path: &str) -> Option<String> {
            self.inner.file_digest(path)
        }

        fn outside_code_allowed(&self, file: &str) -> bool {
            self.inner.outside_code_allowed(file)
        }
    }

    fn still_holds(calls: &[ValueCall]) -> bool {
        calls.is_empty()
            || super::VALUE_RUNNER.get().is_some_and(|make| {
                let runner = make();
                calls.iter().all(|call| {
                    runner.call(&call.sources, &call.function, &call.arguments) == call.answer
                })
            })
    }

    /// Waits for the kernel. A design value that reads a part while a study is being built would
    /// wait for the study that waits for the value, so it gets an answer at once.
    fn kernel_turn() -> Result<MutexGuard<'static, ()>, String> {
        if !crate::context::computation_only::active() {
            return Ok(EVALUATION.lock().unwrap_or_else(|e| e.into_inner()));
        }
        match EVALUATION.try_lock() {
            Ok(turn) => Ok(turn),
            Err(TryLockError::Poisoned(turn)) => Ok(turn.into_inner()),
            Err(TryLockError::WouldBlock) => Err(
                "a design value can't read a part or assembly while a study's geometry is built. \
Pass the number to the function as an argument"
                    .into(),
            ),
        }
    }

    /// Installs OCCT as the design kernel (once per process). The kernels it makes read
    /// imported STEP files from the current evaluation's files ([`with_imports`]).
    fn install() {
        runmat_cad_wasm::kernel::install("occt", || Box::new(OcctKernel::new()));
    }

    pub(super) fn evaluate(root: &str, files: &Files) -> Result<Vec<u8>, String> {
        let _evaluation = kernel_turn()?;
        let key = format!("{root}\n{}", study::source_closure_digest(root, files));
        let kept = RESULTS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .find(|kept| kept.key == key)
            .map(|kept| (kept.bytes.clone(), kept.calls.clone()));
        if let Some((bytes, calls)) = kept {
            if still_holds(&calls) {
                return Ok(bytes);
            }
        }
        let (bytes, calls) = regenerate(root, files)?;
        let mut results = RESULTS.lock().unwrap_or_else(|e| e.into_inner());
        results.retain(|kept| kept.key != key);
        if results.len() == RESULT_CAPACITY {
            results.pop_front();
        }
        results.push_back(Evaluated {
            key,
            bytes: bytes.clone(),
            calls,
        });
        Ok(bytes)
    }

    /// One regeneration; the caller holds `EVALUATION`.
    #[cfg(test)]
    pub(super) fn evaluate_uncached(root: &str, files: &Files) -> Result<Vec<u8>, String> {
        regenerate(root, files).map(|(bytes, _)| bytes)
    }

    fn regenerate(root: &str, files: &Files) -> Result<(Vec<u8>, Vec<ValueCall>), String> {
        install();
        if runmat_cad_wasm::kernel::name() != "occt" {
            return Err(format!(
                "the design kernel installed in this process is `{}`, not OCCT",
                runmat_cad_wasm::kernel::name()
            ));
        }
        let calls = Rc::default();
        let bytes = with_imports(files, Rc::clone(&calls), || {
            study::study_geometry(root, files, None)
        })?;
        Ok((bytes, calls.take()))
    }

    /// Runs `f` with the STEP files `files` holds (`.step` or `.stp` in any letter case) as the
    /// kernel's imports, and `files` as the workspace its parts read their tables and library files
    /// from; the caller holds `EVALUATION`.
    /// The `.m` functions its values call run through the installed runner, noted in `calls`.
    fn with_imports<T>(
        files: &Files,
        calls: Rc<RefCell<Vec<ValueCall>>>,
        f: impl FnOnce() -> T,
    ) -> T {
        runmat_geometry_io::with_step_imports(runmat_geometry_io::step_imports(files), || {
            match super::VALUE_RUNNER.get() {
                Some(make) => with_value_host(
                    ValueHost {
                        files: files.clone(),
                        runner: Box::new(Noting {
                            inner: make(),
                            calls,
                        }),
                    },
                    f,
                ),
                None => runmat_cad_wasm::runtime::values_host::with_files(files, f),
            }
        })
    }

    pub(super) fn inspect<T>(
        files: &Files,
        read: impl FnOnce() -> Result<T, String>,
    ) -> Result<T, String> {
        let _evaluation = kernel_turn()?;
        install();
        if runmat_cad_wasm::kernel::name() != "occt" {
            return Err(format!(
                "the design kernel installed in this process is `{}`, not OCCT",
                runmat_cad_wasm::kernel::name()
            ));
        }
        with_imports(files, Rc::default(), read)
    }
}

/// The mass properties of the part or assembly at `path`, whose text is `text`, in its default
/// configuration; its dependencies are read through the provider's async API. Only a native
/// build with the OCCT kernel regenerates in process, so elsewhere this is an error.
pub async fn design_mass_async(
    path: &Path,
    text: String,
) -> Result<runmat_cad_wasm::mass::MassReport, String> {
    #[cfg(all(not(target_arch = "wasm32"), feature = "occt-native"))]
    {
        let root = design_path(path);
        let files = closure::capture(&root, text.clone()).await;
        kernel::inspect(&files, || {
            if root.ends_with(".assembly") {
                runmat_cad_wasm::mass::assembly_mass(&root, &text, &files, None)
            } else {
                runmat_cad_wasm::mass::part_mass(&root, &text, &files, None)
            }
        })
        .map_err(|message| evaluation_error(path, &message))
    }
    #[cfg(not(all(not(target_arch = "wasm32"), feature = "occt-native")))]
    {
        let _ = text;
        Err(evaluation_error(
            path,
            kernel_unavailable().unwrap_or("this build has no OCCT design kernel"),
        ))
    }
}

/// A script snapshot at default inputs. No snapshot means no in-process kernel.
pub(crate) async fn script_geometry(
    path: &Path,
    text: &str,
) -> Option<runmat_cad_wasm::mass::script::Geometry> {
    #[cfg(all(not(target_arch = "wasm32"), feature = "occt-native"))]
    {
        let root = design_path(path);
        let files = closure::capture(&root, text.to_owned()).await;
        kernel::inspect(&files, || {
            Ok(runmat_cad_wasm::mass::script::geometry(&root, text, &files))
        })
        .ok()
    }
    #[cfg(not(all(not(target_arch = "wasm32"), feature = "occt-native")))]
    {
        let _ = (path, text);
        None
    }
}

/// Regenerates without the result cache, so a test can compare a fresh write with a cached one.
#[cfg(all(test, not(target_arch = "wasm32"), feature = "occt-native"))]
fn kernel_free_bytes_for_test(path: &Path, view: &BTreeMap<PathBuf, Vec<u8>>) -> Vec<u8> {
    let root = design_path(path);
    let source = CapturedDesignFiles(view);
    let files = gather(&root, source.read(&root).unwrap(), &source);
    kernel::evaluate_uncached(&root, &files).unwrap()
}

#[cfg(test)]
mod tests;
