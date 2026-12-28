//! Load signals whose functions run outside code: Python, Java, MEX files, native libraries.
//!
//! A `.fea` function runs in a session that only calculates. A signal's function may also call
//! outside code when the person allowed the project ([`StudyOutsideCode::Allowed`]). The host
//! that starts a study states the decision with the run, [`admit_study`] checks it before any
//! geometry or meshing work, and each signal's worker gets the project and the function's folder
//! together with its program ([`OutsideCodeGrant`]).
//!
//! The check reads the function's file and the project's files it calls. A call it can't read
//! there, such as one through a name put together while the function runs, is refused by the
//! worker's own session, which runs no outside code without the grant.

use runmat_analysis_core::{GeneratorCallable, GeneratorEffectPolicy, PhysicalSignal};
use runmat_analysis_execution::PreparedInputMaterialization;
use runmat_execution_artifact::{OutsideCodeGrant, ProgramArtifactId};
use runmat_language::m_calls::{strip_comment_and_strings, MEX_EXTENSIONS};
use runmat_runtime::analysis::ResolvedFeaRoot;
use runmat_runtime::context::computation_only::OutsideCodeKind;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// The setting's name in the app.
const SETTING: &str = "Allow running Python and external programs";

/// What a session that only calculates says about a call to outside code.
const SESSION_REFUSAL: &str = "which design values can't do here";

/// What the host of a study run decided about its load signals.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub enum StudyOutsideCode {
    /// Refused, and nobody can allow it for this run.
    #[default]
    Never,
    /// Refused, and the person can allow it.
    Ask,
    /// The person allowed a project.
    Allowed(AllowedProject),
}

/// The project a person allowed to run outside code.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AllowedProject {
    /// The folder on this computer that holds the project's files.
    pub folder: PathBuf,
    /// What the study's own paths call that folder: `/` where the app shows a project's files
    /// under a path of their own, else the folder itself.
    pub mounted_at: PathBuf,
}

impl AllowedProject {
    /// A project whose files go by their real paths.
    pub fn on_disk(folder: PathBuf) -> Self {
        Self {
            mounted_at: folder.clone(),
            folder,
        }
    }

    /// The real folder of `file`, when it is in the project.
    fn folder_of(&self, file: &Path) -> Option<PathBuf> {
        let project = std::fs::canonicalize(&self.folder).ok()?;
        let on_disk = match file.strip_prefix(&self.mounted_at) {
            Ok(relative) => project.join(relative),
            Err(_) => file.to_path_buf(),
        };
        let folder = std::fs::canonicalize(on_disk).ok()?.parent()?.to_path_buf();
        folder.starts_with(&project).then_some(folder)
    }
}

/// A load signal that runs outside code.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SignalOutsideCode {
    pub signal: String,
    /// The `.m` function that computes the signal.
    pub function: String,
    /// The file that uses it: the function's own, or that of a function it calls.
    pub file: PathBuf,
    pub kind: OutsideCodeKind,
    /// The first line of the file that uses it. `None` when only the run showed the use.
    pub line: Option<usize>,
}

impl SignalOutsideCode {
    /// The file as people write its path. The path of a resolved project starts with `\\?\` on
    /// Windows.
    pub fn shown_file(&self) -> String {
        let file = runmat_filesystem::ordinary_host_path(&self.file);
        file.display().to_string()
    }
}

/// A study didn't start, or stopped: one of its load signals runs outside code that isn't
/// allowed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OutsideCodeNotAllowed {
    pub used: SignalOutsideCode,
    pub reason: OutsideCodeRefusal,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OutsideCodeRefusal {
    /// The person can allow the project and run the study again.
    Ask,
    /// Nobody can allow it where the study runs.
    Never,
    /// The project is allowed, and the function's file isn't in its folder on this computer.
    OtherFolder,
}

impl OutsideCodeNotAllowed {
    /// What the study would run, and where, without what to do about it.
    pub fn what(&self) -> String {
        let used = &self.used;
        let at = used.line.map(|line| format!(":{line}")).unwrap_or_default();
        format!(
            "{}{at}: the load signal '{}' uses {}.",
            used.shown_file(),
            used.signal,
            match used.kind {
                OutsideCodeKind::Python => "Python",
                OutsideCodeKind::Java => "Java",
                OutsideCodeKind::Mex => "a compiled MEX file",
                OutsideCodeKind::NativeLibrary => "a native library",
                OutsideCodeKind::Program => "an external program",
            }
        )
    }
}

impl std::fmt::Display for OutsideCodeNotAllowed {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{} ", self.what())?;
        match self.reason {
            OutsideCodeRefusal::Ask => write!(
                formatter,
                "The setting is \u{201c}{SETTING}\u{201d}. Allow Python and external programs for this project to continue."
            ),
            OutsideCodeRefusal::Never => write!(
                formatter,
                "Run the study on your own computer, in a project with \u{201c}{SETTING}\u{201d} turned on."
            ),
            OutsideCodeRefusal::OtherFolder => write!(
                formatter,
                "\u{201c}{SETTING}\u{201d} covers the files in the project's folder on this computer, and this file isn't there."
            ),
        }
    }
}

impl std::error::Error for OutsideCodeNotAllowed {}

/// The outside code one run's load signals may use. It is part of the run's configuration in
/// this process only.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct OutsideCodeAccess {
    study: Option<(StudyOutsideCode, StudyFolder)>,
    /// One entry per signal program that this process starts.
    programs: BTreeMap<ProgramArtifactId, OutsideCodeGrant>,
}

/// The folder a study's module paths start at.
type StudyFolder = PathBuf;

impl OutsideCodeAccess {
    pub(crate) fn for_study(decision: &StudyOutsideCode, source_root: &Path) -> Self {
        Self {
            study: Some((decision.clone(), source_root.to_path_buf())),
            programs: BTreeMap::new(),
        }
    }

    /// Lets the programs of the audited signals in `prepared` run outside code when their
    /// function is in the allowed project. Every other program runs in a session that only
    /// calculates.
    pub(crate) fn admit_signals(
        &mut self,
        prepared: &[PreparedInputMaterialization],
    ) -> Result<(), String> {
        self.programs.clear();
        let Some((StudyOutsideCode::Allowed(project), source_root)) = self.study.as_ref() else {
            return Ok(());
        };
        for prepared in prepared {
            let PreparedInputMaterialization::Signal(signal) = prepared else {
                continue;
            };
            if !audited(&signal.authored) {
                continue;
            }
            let (_, file) = function_of(&signal.authored, source_root)?;
            let Some(folder) = project.folder_of(&file) else {
                continue;
            };
            let text = |path: &Path| {
                path.to_str()
                    .map(str::to_owned)
                    .ok_or_else(|| format!("the folder {} has no Unicode name", path.display()))
            };
            let folder = OutsideCodeGrant {
                project: text(&project.folder)?,
                folder: text(&folder)?,
            };
            self.programs
                .insert(signal.program.descriptor.artifact.id, folder);
        }
        Ok(())
    }

    /// The refusal to report when the session of `signal` refused outside code, so that the
    /// person is asked as they are before a run.
    pub(crate) async fn refused_while_running(
        &self,
        signal: &PhysicalSignal,
        error: &str,
    ) -> Option<OutsideCodeNotAllowed> {
        let (decision, source_root) = self.study.as_ref()?;
        let (function, file) = function_of(signal, source_root).ok()?;
        let kind = match refused_kind(signal, error) {
            Some(kind) => kind,
            None if audited(signal) && names_mex_beside(&file, error).await => OutsideCodeKind::Mex,
            None => return None,
        };
        Some(OutsideCodeNotAllowed {
            used: SignalOutsideCode {
                signal: signal.signal_id().0.clone(),
                function,
                file,
                kind,
                line: None,
            },
            reason: match decision {
                StudyOutsideCode::Allowed(_) => OutsideCodeRefusal::OtherFolder,
                StudyOutsideCode::Ask => OutsideCodeRefusal::Ask,
                StudyOutsideCode::Never => OutsideCodeRefusal::Never,
            },
        })
    }

    pub(crate) fn of_program(&self, program: ProgramArtifactId) -> Option<&OutsideCodeGrant> {
        self.programs.get(&program)
    }
}

/// Refuses a study or sweep with a load signal whose outside code `decision` doesn't allow.
pub(crate) async fn admit_study(
    source: &runmat_core::CheckedFeaSessionSource,
    root: &ResolvedFeaRoot,
    decision: &StudyOutsideCode,
) -> Result<(), OutsideCodeNotAllowed> {
    let study = match root {
        ResolvedFeaRoot::Study(study) => study,
        ResolvedFeaRoot::Sweep(sweep) => &sweep.study,
    };
    let signals = study.models.values().flat_map(|model| &model.signals);
    admit_signals(source, signals, decision).await
}

pub(crate) async fn admit_signals<'a>(
    source: &runmat_core::CheckedFeaSessionSource,
    signals: impl IntoIterator<Item = &'a PhysicalSignal>,
    decision: &StudyOutsideCode,
) -> Result<(), OutsideCodeNotAllowed> {
    for signal in signals.into_iter().filter(|signal| audited(signal)) {
        let (function, file) = function_of(signal, &source.source_root)
            .unwrap_or_else(|_| (String::new(), source.physical_path().to_path_buf()));
        let Some(FirstUse {
            file: used_in,
            kind,
            line,
        }) = first_use(source, &file).await
        else {
            continue;
        };
        let reason = match decision {
            StudyOutsideCode::Allowed(project) if project.folder_of(&file).is_some() => continue,
            StudyOutsideCode::Allowed(_) => OutsideCodeRefusal::OtherFolder,
            StudyOutsideCode::Ask => OutsideCodeRefusal::Ask,
            StudyOutsideCode::Never => OutsideCodeRefusal::Never,
        };
        return Err(OutsideCodeNotAllowed {
            used: SignalOutsideCode {
                signal: signal.signal_id().0.clone(),
                function,
                file: used_in,
                kind,
                line: Some(line),
            },
            reason,
        });
    }
    Ok(())
}

/// Whether the function of `signal` calls code the analysis can't see through: outside code, or
/// a function it only knows when it runs, as in `arrayfun`. Its samples are then computed twice
/// and compared, which is what "audited" means here.
fn audited(signal: &PhysicalSignal) -> bool {
    signal.generator().is_some_and(|generator| {
        generator.invocation.effects == GeneratorEffectPolicy::OpaqueAudited
    })
}

/// The outside code the session of `signal` refused, when that is why its function failed.
fn refused_kind(signal: &PhysicalSignal, error: &str) -> Option<OutsideCodeKind> {
    if !audited(signal) {
        return None;
    }
    [
        ("runs Python", OutsideCodeKind::Python),
        ("runs Java", OutsideCodeKind::Java),
        ("runs a compiled MEX file", OutsideCodeKind::Mex),
        ("runs a native library", OutsideCodeKind::NativeLibrary),
        ("runs another program", OutsideCodeKind::Program),
    ]
    .into_iter()
    .find(|(runs, _)| error.contains(&format!("{runs}, {SESSION_REFUSAL}")))
    .map(|(_, kind)| kind)
}

/// The message for a signal whose session refused outside code while its function ran.
pub fn explain_refused_signal(signal: &PhysicalSignal, error: String) -> String {
    if refused_kind(signal, &error).is_none() {
        return error;
    }
    format!(
        "the load signal '{}' uses Python or an external program. Run the study on your own \
computer, in a project with \u{201c}{SETTING}\u{201d} turned on.",
        signal.signal_id().0
    )
}

/// The function that computes the audited `signal`, and its file.
fn function_of(signal: &PhysicalSignal, source_root: &Path) -> Result<(String, PathBuf), String> {
    let imported = signal
        .generator()
        .map(|generator| &generator.invocation.callable);
    let Some(GeneratorCallable::ImportedFunction(identity)) = imported else {
        return Err(format!(
            "the load signal '{}' uses outside code, and its function isn't in a file of the project",
            signal.signal_id().0
        ));
    };
    let module = runmat_analysis_language::LogicalSourcePath::new(identity.module_path.clone())
        .map_err(|error| error.to_string())?;
    let file = runmat_runtime::analysis::physical_source_path(source_root, &module)
        .map_err(|error| error.to_string())?;
    Ok((identity.symbol.clone(), file))
}

/// Where a function first uses outside code.
struct FirstUse {
    file: PathBuf,
    kind: OutsideCodeKind,
    line: usize,
}

/// The first use of outside code in `function` or in the project's `.m` files it calls.
async fn first_use(
    source: &runmat_core::CheckedFeaSessionSource,
    function: &Path,
) -> Option<FirstUse> {
    let mut files = vec![function.to_path_buf()];
    let mut next = 0;
    while let Some(file) = files.get(next).cloned() {
        next += 1;
        let Ok(text) = source.read_source(&file).await else {
            continue;
        };
        let text = String::from_utf8_lossy(&text);
        if let Some((kind, line)) = first_use_in(&text, &file).await {
            return Some(FirstUse { file, kind, line });
        }
        for name in text.lines().flat_map(words_of).collect::<BTreeSet<_>>() {
            for called in files_of(source, &file, &name) {
                if !files.contains(&called) {
                    files.push(called);
                }
            }
        }
    }
    None
}

/// The files that can define `name` for the code in `caller`: beside it, in its `private`
/// folder, and in the project. A name is only a candidate, so a file here may not exist.
fn files_of(
    source: &runmat_core::CheckedFeaSessionSource,
    caller: &Path,
    name: &str,
) -> Vec<PathBuf> {
    let folder = caller.parent().unwrap_or(caller);
    let mut files = Vec::new();
    if !name.contains('.') {
        files.push(folder.join("private").join(format!("{name}.m")));
        files.push(folder.join(format!("{name}.m")));
    }
    let leaf = name.rsplit('.').next().unwrap_or(name);
    if let Some(project) = source.frozen_project() {
        files.extend(
            project
                .all_sources()
                .filter(|(_, path)| {
                    path.extension().is_some_and(|extension| extension == "m")
                        && path.file_stem().is_some_and(|stem| stem == leaf)
                })
                .map(|(_, path)| path.clone()),
        );
    }
    files
}

/// Functions that call the function a text names.
const CALLS_BY_NAME: &[&str] = &["feval", "str2func", "arrayfun", "cellfun", "structfun"];

/// The names in a line's code, `pkg.fn` as one, with the names it gives to [`CALLS_BY_NAME`].
fn words_of(line: &str) -> Vec<String> {
    let part_of_name = |c: char| c.is_alphanumeric() || c == '_' || c == '.';
    let mut words = strip_comment_and_strings(line)
        .split(|c: char| !part_of_name(c))
        .filter(|word| !word.is_empty())
        .map(str::to_owned)
        .collect::<Vec<_>>();
    if words
        .iter()
        .any(|word| CALLS_BY_NAME.contains(&word.as_str()))
    {
        words.extend(
            line.split(['\'', '"'])
                .filter(|text| {
                    text.starts_with(|c: char| c.is_alphabetic()) && text.chars().all(part_of_name)
                })
                .map(str::to_owned),
        );
    }
    words
}

/// What a function file uses, as far as its own text shows, and the first line that does.
async fn first_use_in(text: &str, file: &Path) -> Option<(OutsideCodeKind, usize)> {
    let folder = file.parent().unwrap_or(file);
    for (index, line) in text.lines().enumerate() {
        let words = words_of(line);
        let calls = |names: &[&str]| words.iter().any(|word| names.contains(&word.as_str()));
        let begins = |prefix: &str| words.iter().any(|word| word.starts_with(prefix));
        let kind = if begins("py.") || calls(&["pyrun", "pyrunfile"]) {
            OutsideCodeKind::Python
        } else if begins("clib.") || calls(&["loadlibrary", "calllib"]) {
            OutsideCodeKind::NativeLibrary
        } else if begins("java.") || calls(&["javaObject", "javaMethod"]) {
            OutsideCodeKind::Java
        } else if calls_mex(&words, folder).await {
            OutsideCodeKind::Mex
        } else {
            continue;
        };
        return Some((kind, index + 1));
    }
    None
}

/// Whether one of `words` is the name of a compiled MEX file in `folder`.
async fn calls_mex(words: &[String], folder: &Path) -> bool {
    for name in words.iter().filter(|word| !word.contains('.')) {
        for extension in MEX_EXTENSIONS {
            let file = folder.join(format!("{name}.{extension}"));
            if runmat_filesystem::metadata_async(file).await.is_ok() {
                return true;
            }
        }
    }
    false
}

/// Whether `error` says that a function is missing which is a compiled MEX file beside `function`.
/// A signal's session has no files, so it can only name the function.
async fn names_mex_beside(function: &Path, error: &str) -> bool {
    if !error.contains("Undefined function") {
        return false;
    }
    let names = words_of(error);
    let texts = error.split(['\'', '"', '`']).map(str::to_owned);
    let names = names.into_iter().chain(texts).collect::<Vec<_>>();
    calls_mex(&names, function.parent().unwrap_or(function)).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_refused_signal_names_its_file_as_people_write_it() {
        for (file, shown) in [
            (r"\\?\D:\My Project\gust.m", r"D:\My Project\gust.m"),
            (r"\\?\UNC\server\share\gust.m", r"\\server\share\gust.m"),
            ("/work/gust.m", "/work/gust.m"),
        ] {
            let used = SignalOutsideCode {
                signal: "gust".into(),
                function: "gust".into(),
                file: file.into(),
                kind: OutsideCodeKind::Python,
                line: Some(2),
            };
            assert_eq!(used.shown_file(), shown);
            let refused = OutsideCodeNotAllowed {
                used,
                reason: OutsideCodeRefusal::Ask,
            };
            let begins = format!("{shown}:2: the load signal 'gust' uses Python.");
            assert!(refused.to_string().starts_with(&begins), "{refused}");
        }
    }

    #[test]
    fn a_signals_folder_is_the_real_one_in_the_project() {
        let project = tempfile::tempdir().unwrap();
        let other = tempfile::tempdir().unwrap();
        let folder = project.path().canonicalize().unwrap();
        std::fs::create_dir(folder.join("loads")).unwrap();
        let signal = folder.join("loads/push.m");
        std::fs::write(&signal, "").unwrap();
        std::fs::write(other.path().join("push.m"), "").unwrap();

        let on_disk = AllowedProject::on_disk(folder.clone());
        assert_eq!(on_disk.folder_of(&signal), Some(folder.join("loads")));
        assert_eq!(on_disk.folder_of(&other.path().join("push.m")), None);
        // The app shows the project's files under `/`.
        let in_app = AllowedProject {
            folder: folder.clone(),
            mounted_at: "/".into(),
        };
        let shown = Path::new("/loads/push.m");
        assert_eq!(in_app.folder_of(shown), Some(folder.join("loads")));
        assert_eq!(on_disk.folder_of(shown), None);
    }
}
