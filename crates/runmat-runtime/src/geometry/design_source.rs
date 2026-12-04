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

use runmat_cad_wasm::exchange::study;
use runmat_cad_wasm::runtime::Files;

mod closure;
mod study_host;

#[cfg(target_arch = "wasm32")]
pub use study_host::install_js_study_geometry_provider;
pub use study_host::{
    installed_study_geometry_provider, set_study_geometry_provider, StudyGeometryFuture,
    StudyGeometryProvider,
};

/// The design files a dependency folder is listed for.
const FOLDER_EXTENSIONS: &[&str] = &[".part", ".assembly"];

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
    use std::collections::{BTreeMap, VecDeque};
    use std::sync::{Arc, Mutex};

    use runmat_cad_wasm::exchange::study;
    use runmat_cad_wasm::mass::MassReport;
    use runmat_cad_wasm::runtime::Files;
    use runmat_geometry_io::{ImportSource, OcctKernel};

    /// The STEP files the current evaluation's parts import, by path and by every path tail.
    static IMPORTS: Mutex<BTreeMap<String, ImportSource>> = Mutex::new(BTreeMap::new());
    /// One evaluation at a time: the imports above belong to it, and OCCT keeps bodies in one
    /// process-wide store.
    static EVALUATION: Mutex<()> = Mutex::new(());
    /// Recent results by the design's source closure. Regeneration dominates a check, and a
    /// check, a snapshot and a run read the same design in turn.
    static RESULTS: Mutex<VecDeque<(String, Vec<u8>)>> = Mutex::new(VecDeque::new());
    const RESULT_CAPACITY: usize = 8;

    /// Installs OCCT as the design kernel (once per process). Each kernel it makes reads
    /// imported STEP files from the current evaluation's files.
    fn install() {
        runmat_cad_wasm::kernel::install("occt", || {
            let mut kernel = OcctKernel::new();
            kernel.imports = IMPORTS.lock().unwrap_or_else(|e| e.into_inner()).clone();
            Box::new(kernel)
        });
    }

    pub(super) fn evaluate(root: &str, files: &Files) -> Result<Vec<u8>, String> {
        let _evaluation = EVALUATION.lock().unwrap_or_else(|e| e.into_inner());
        let key = format!("{root}\n{}", study::source_closure_digest(root, files));
        if let Some((_, bytes)) = RESULTS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .find(|(candidate, _)| candidate == &key)
        {
            return Ok(bytes.clone());
        }
        let bytes = evaluate_uncached(root, files)?;
        let mut results = RESULTS.lock().unwrap_or_else(|e| e.into_inner());
        if results.len() == RESULT_CAPACITY {
            results.pop_front();
        }
        results.push_back((key, bytes.clone()));
        Ok(bytes)
    }

    /// One regeneration; the caller holds `EVALUATION`.
    pub(super) fn evaluate_uncached(root: &str, files: &Files) -> Result<Vec<u8>, String> {
        install();
        if runmat_cad_wasm::kernel::name() != "occt" {
            return Err(format!(
                "the design kernel installed in this process is `{}`, not OCCT",
                runmat_cad_wasm::kernel::name()
            ));
        }
        with_imports(files, || study::study_geometry(root, files, None))
    }

    /// Runs `f` with the STEP files `files` holds as the kernel's imports; the caller holds
    /// `EVALUATION`.
    fn with_imports<T>(files: &Files, f: impl FnOnce() -> T) -> T {
        let mut imports = BTreeMap::new();
        for (path, text) in files {
            if !(path.ends_with(".step") || path.ends_with(".stp")) {
                continue;
            }
            let source = ImportSource::StepText(Arc::from(text.as_str()));
            imports.insert(path.clone(), source.clone());
            for (i, _) in path.match_indices('/') {
                imports
                    .entry(path[i + 1..].to_string())
                    .or_insert_with(|| source.clone());
            }
        }
        *IMPORTS.lock().unwrap_or_else(|e| e.into_inner()) = imports;
        let out = f();
        IMPORTS.lock().unwrap_or_else(|e| e.into_inner()).clear();
        out
    }

    /// The mass properties of the part or assembly `root` (text `text`) in its default
    /// configuration.
    pub(super) fn mass(root: &str, text: &str, files: &Files) -> Result<MassReport, String> {
        let _evaluation = EVALUATION.lock().unwrap_or_else(|e| e.into_inner());
        install();
        if runmat_cad_wasm::kernel::name() != "occt" {
            return Err(format!(
                "the design kernel installed in this process is `{}`, not OCCT",
                runmat_cad_wasm::kernel::name()
            ));
        }
        with_imports(files, || {
            if root.ends_with(".assembly") {
                runmat_cad_wasm::mass::assembly_mass(root, text, files, None)
            } else {
                runmat_cad_wasm::mass::part_mass(root, text, files, None)
            }
        })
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
        kernel::mass(&root, &text, &files).map_err(|message| evaluation_error(path, &message))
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

/// Regenerates without the result cache, so a test can compare a fresh write with a cached one.
#[cfg(all(test, not(target_arch = "wasm32"), feature = "occt-native"))]
fn kernel_free_bytes_for_test(path: &Path, view: &BTreeMap<PathBuf, Vec<u8>>) -> Vec<u8> {
    let root = design_path(path);
    let source = CapturedDesignFiles(view);
    let files = gather(&root, source.read(&root).unwrap(), &source);
    kernel::evaluate_uncached(&root, &files).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Memory(BTreeMap<PathBuf, Vec<u8>>);

    #[test]
    fn gathering_follows_named_parts_and_their_imports_only() {
        let mut view = BTreeMap::new();
        let mut put = |path: &str, text: &str| {
            view.insert(PathBuf::from(path), text.as_bytes().to_vec());
        };
        put(
            "/p/sim/study.assembly",
            "import { arm } from \"../mech/arm\"\n\nassembly study {\n    instance arm : arm\n}\n",
        );
        put(
            "/p/mech/arm/arm.part",
            "part arm {\n    feature s = import(source = \"./arm.step\", digest = arm_step)\n}\n",
        );
        put("/p/mech/arm/arm.step", "ISO-10303-21;");
        put("/p/elsewhere/unrelated.part", "runmat 0.7\n");
        put("/p/mech/arm/notes.md", "not a design file");
        let memory = Memory(view);
        let files = gather(
            "/p/sim/study.assembly",
            CapturedDesignFiles(&memory.0)
                .read("/p/sim/study.assembly")
                .unwrap(),
            &CapturedDesignFiles(&memory.0),
        );
        assert!(
            files.contains_key("/p/mech/arm/arm.part"),
            "{:?}",
            files.keys()
        );
        assert!(
            files.contains_key("/p/mech/arm/arm.step"),
            "{:?}",
            files.keys()
        );
        assert!(!files.contains_key("/p/elsewhere/unrelated.part"));
        assert!(!files.contains_key("/p/mech/arm/notes.md"));
    }

    /// The project material module the fixture parts import their material from.
    #[cfg(all(not(target_arch = "wasm32"), feature = "occt-native"))]
    const MATERIALS: &str = "material aluminum_6061 = { mass_density = 2700 kg/m^3 }\n";

    #[cfg(all(not(target_arch = "wasm32"), feature = "occt-native"))]
    #[test]
    fn a_part_evaluates_once_into_deterministic_named_exact_geometry() {
        let part = |height: &str| {
            format!(
                "import {{ aluminum_6061 }} from \"./materials.module\"\n\npart puck {{\n    feature base = plane.offset(base = origin.xy, distance = 0 mm)\n    sketch s on plane.base {{\n        c = circle(center = [0 mm, 0 mm], radius = 7 mm)\n    }}\n    feature puck = extrude(profile = sketch.s, distance = {height})\n    region top : face = {{ select = [feature.puck.face.end], expect = exactly_one }}\n    output puck = {{ body = feature.puck.body, material = aluminum_6061 }}\n}}\n"
            )
        };
        let view = |height: &str| {
            BTreeMap::from([
                (PathBuf::from("/p/sim/puck.part"), part(height).into_bytes()),
                (
                    PathBuf::from("/p/sim/materials.module"),
                    MATERIALS.as_bytes().to_vec(),
                ),
            ])
        };
        let path = Path::new("/p/sim/puck.part");
        let first = design_geometry(path, None, &CapturedDesignFiles(&view("13 mm"))).unwrap();
        let text = String::from_utf8(first.clone()).unwrap();
        assert!(
            text.contains("ADVANCED_FACE('top'"),
            "the region names its face"
        );
        assert!(text.contains("PRODUCT('puck'"), "the output names its body");
        assert!(
            text.contains("sources sha256:"),
            "the header names the source closure"
        );
        // The same sources give the same bytes; a dimension edit gives different ones.
        let again = design_geometry(path, None, &CapturedDesignFiles(&view("13 mm"))).unwrap();
        assert_eq!(first, again);
        let taller = design_geometry(path, None, &CapturedDesignFiles(&view("14 mm"))).unwrap();
        assert_ne!(first, taller);
        // A different process-level cache entry still writes the same bytes.
        let fresh = super::kernel_free_bytes_for_test(path, &view("13 mm"));
        assert_eq!(first, fresh);
        let inspected = runmat_geometry_io::detect_geometry_format("puck.part", &first);
        assert_eq!(inspected, runmat_geometry_io::GeometryFormat::Step);
    }

    #[cfg(all(not(target_arch = "wasm32"), feature = "occt-native"))]
    #[test]
    fn an_assemblys_occurrences_qualify_their_published_region_names_by_path() {
        let puck = "import { aluminum_6061 } from \"./materials.module\"\n\npart puck {\n    feature base = plane.offset(base = origin.xy, distance = 0 mm)\n    sketch s on plane.base {\n        c = circle(center = [0 mm, 0 mm], radius = 7 mm)\n    }\n    feature puck = extrude(profile = sketch.s, distance = 5 mm)\n    region top : face = { select = [feature.puck.face.end], expect = exactly_one }\n    output puck = { body = feature.puck.body, material = aluminum_6061 }\n}\n";
        let stack = "import { puck } from \".\"\n\nassembly stack {\n    instance lower : puck\n    instance upper : puck = {\n        placement = offset(translation = [0 mm, 0 mm, 20 mm])\n    }\n}\n";
        let view = BTreeMap::from([
            (PathBuf::from("/p/sim/puck.part"), puck.as_bytes().to_vec()),
            (
                PathBuf::from("/p/sim/materials.module"),
                MATERIALS.as_bytes().to_vec(),
            ),
            (
                PathBuf::from("/p/sim/stack.assembly"),
                stack.as_bytes().to_vec(),
            ),
        ]);
        let path = Path::new("/p/sim/stack.assembly");
        let bytes = design_geometry(path, None, &CapturedDesignFiles(&view)).unwrap();
        // Both import routes qualify names: occurrence by occurrence, and joined into one shape
        // for `interfaces = shared`.
        for shared in [false, true] {
            let mut options = runmat_geometry_io::ExactCadImportOptions::default();
            options.analysis.healing.shared_interfaces = shared;
            let imported = runmat_geometry_io::import_exact_cad(
                "stack.assembly",
                &bytes,
                runmat_geometry_io::GeometryFormat::Step,
                &options,
                &runmat_geometry_io::GeometryImportContext::new(),
            )
            .unwrap();
            let face = runmat_geometry_core::GeometryRegionRole::Face;
            let both = imported.entities_named(face, "top").unwrap();
            let lower = imported.entities_named(face, "lower/top").unwrap();
            let upper = imported.entities_named(face, "upper/top").unwrap();
            assert_eq!(
                both.len(),
                2,
                "both occurrences publish `top` (shared {shared})"
            );
            assert_eq!((lower.len(), upper.len()), (1, 1), "shared {shared}");
            assert_ne!(lower, upper);
            assert!(
                imported.entities_named(face, "stack/lower/top").is_err()
                    || imported
                        .entities_named(face, "stack/lower/top")
                        .unwrap()
                        .is_empty(),
                "the top-level assembly is not part of the path"
            );
            // The authored name stays first, so displays keep showing it.
            assert_eq!(imported.entity_names[&lower[0]][0], "top");
        }
    }

    /// `simulate.region` writes the region into the part; the part's study geometry names the
    /// region's face, and a study that reads the part and selects the region by name checks.
    #[cfg(all(not(target_arch = "wasm32"), feature = "occt-native"))]
    #[test]
    fn a_region_the_region_command_writes_resolves_in_a_study_check() {
        let puck = "import { aluminum_6061 } from \"./materials.module\"\n\npart puck {\n    sketch s on origin.xy {\n        c = circle(center = [0 mm, 0 mm], radius = 7 mm)\n    }\n    feature puck = extrude(profile = sketch.s, distance = 5 mm)\n    output puck = { body = feature.puck.body, material = aluminum_6061 }\n}\n";
        let mut part = puck.to_string();
        for (name, face) in [("mount", "start"), ("top", "end")] {
            let request = serde_json::json!({ "command": "simulate.region", "values": { "name": name, "kind": "face", "select": [format!("feature.puck.face.{face}")], "expect": "exactly_one" } });
            let out: serde_json::Value = serde_json::from_str(&runmat_cad_wasm::edit::edit_json(
                "/p/puck.part",
                &part,
                &runmat_cad_wasm::runtime::Files::new(),
                &request.to_string(),
            ))
            .unwrap();
            assert_eq!(out["ok"], true, "{out}");
            part = out["files"][0]["text"].as_str().unwrap().to_owned();
        }
        let study = |mount: &str| {
            format!(
                "import {{ puck }} from \"./puck.part\"\n\ngeometry puck {{\n    design = puck\n    region body : solid {{ select name \"puck\"; expect exactly_one }}\n    region mount : face {{ select name \"{mount}\"; expect exactly_one }}\n    region top : face {{ select name \"top\"; expect exactly_one }}\n}}\n\nmesh puck on geometry.puck {{\n    tetrahedra {{\n        order = linear\n        target_size = 2 mm\n    }}\n}}\n\nmaterial aluminum {{\n    mass_density = 2700 kg/m^3\n    elastic {{\n        youngs_modulus = 69 GPa\n        poisson_ratio = 0.33\n    }}\n}}\n\nmodel pressed {{\n    assign material.aluminum to geometry.puck.region.body\n    constraint seat {{\n        structural.fixed {{ target = geometry.puck.region.mount }}\n    }}\n    load press {{\n        traction on geometry.puck.region.top = [0, 0, -1000000] Pa\n    }}\n    load_case service {{ include load.press }}\n}}\n\nstudy pressed {{\n    geometry = geometry.puck\n    mesh = mesh.puck\n    model = model.pressed\n    analysis static {{ structural static {{}} }}\n    output displacement = analysis.static.field.node.displacement\n}}\n"
            )
        };
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("puck.part"), &part).unwrap();
        std::fs::write(dir.path().join("materials.module"), MATERIALS).unwrap();
        std::fs::write(dir.path().join("pressed.fea"), study("mount")).unwrap();
        crate::analysis::check_fea_path(&dir.path().join("pressed.fea"))
            .expect("the authored regions resolve");
        // The study geometry carries each region as a named face, the name `select name` reads.
        let step = read_design_geometry(&dir.path().join("puck.part")).unwrap();
        let text = String::from_utf8_lossy(&step);
        assert!(
            text.contains("ADVANCED_FACE('mount'"),
            "the mount region names its face"
        );
        assert!(
            text.contains("ADVANCED_FACE('top'"),
            "the top region names its face"
        );
    }

    /// A study of a part checks `select name` against the regions the part publishes: a name
    /// the part does not carry is refused with the names it does carry.
    #[cfg(all(not(target_arch = "wasm32"), feature = "occt-native"))]
    #[test]
    fn a_study_refuses_a_region_name_the_part_does_not_publish() {
        let part = "import { aluminum_6061 } from \"./materials.module\"\n\npart puck {\n    feature base = plane.offset(base = origin.xy, distance = 0 mm)\n    sketch s on plane.base {\n        c = circle(center = [0 mm, 0 mm], radius = 7 mm)\n    }\n    feature puck = extrude(profile = sketch.s, distance = 5 mm)\n    region top : face = { select = [feature.puck.face.end], expect = exactly_one }\n    region mount : face = { select = [feature.puck.face.start], expect = exactly_one }\n    output puck = { body = feature.puck.body, material = aluminum_6061 }\n}\n";
        let _filesystem = runmat_filesystem::provider_override_lock();
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("puck.part"), part).unwrap();
        std::fs::write(dir.path().join("materials.module"), MATERIALS).unwrap();
        let check = |name: &str| {
            crate::analysis::check_fea_source_in_root(
                dir.path(),
                &dir.path().join("pressed.fea"),
                format!("import {{ puck }} from \"./puck.part\"\n\ngeometry puck {{ design = puck\n    region pressed : face {{ select name \"{name}\"; expect exactly_one }}\n}}\n"),
            )
            .unwrap()
        };
        let refused = check("mounting");
        let messages = refused
            .diagnostics
            .iter()
            .map(|diagnostic| diagnostic.message.as_str())
            .collect::<Vec<_>>();
        assert!(
            messages
                .iter()
                .any(|message| message.contains("selects face name \"mounting\"")
                    && message.contains("named faces: ")
                    && message.contains("\"mount\"")
                    && message.contains("\"top\"")
                    && !message.contains("feature.")),
            "{messages:#?}"
        );
        let admitted = check("mount");
        assert!(
            !admitted
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.message.contains("\"mount\"")),
            "{:#?}",
            admitted.diagnostics
        );
    }

    #[test]
    fn only_parts_and_assemblies_are_design_geometry() {
        assert!(is_design_geometry("sim/arm.part"));
        assert!(is_design_geometry("sim/arm_study.assembly"));
        assert!(!is_design_geometry("sim/geometry/arm_study.step"));
        assert!(!is_design_geometry("sim/board.circuit.layout"));
    }
}
