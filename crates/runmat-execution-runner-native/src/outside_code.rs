//! Load signals whose functions run outside code: Python, Java, MEX files, native libraries.
//!
//! A `.fea` function runs in a session that only calculates. A signal's function may also call
//! outside code when the person allowed the project ([`StudyOutsideCode::Allowed`]). The host
//! that starts a study states the decision with the run, [`admit_study`] checks it before any
//! geometry or meshing work, and each signal's worker gets the project and the function's folder
//! together with its program ([`OutsideCodeGrant`]).

use runmat_analysis_core::{GeneratorCallable, GeneratorEffectPolicy, PhysicalSignal};
use runmat_analysis_execution::PreparedInputMaterialization;
use runmat_execution_artifact::{OutsideCodeGrant, ProgramArtifactId};
use runmat_language::m_calls::{interop_candidates, strip_comment_and_strings, MEX_EXTENSIONS};
use runmat_runtime::analysis::ResolvedFeaRoot;
use runmat_runtime::context::computation_only::OutsideCodeKind;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The setting's name in the app.
const SETTING: &str = "Allow running Python and external programs";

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
    /// The `.m` function that computes the signal, and its file.
    pub function: String,
    pub file: PathBuf,
    pub kind: OutsideCodeKind,
    /// The first line of the file that uses it. `None` when another function does.
    pub line: Option<usize>,
}

/// A study didn't start: one of its load signals runs outside code that isn't allowed.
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
            used.file.display(),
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
    allowed: Option<(AllowedProject, StudyFolder)>,
    /// One entry per signal program that this process starts.
    programs: BTreeMap<ProgramArtifactId, OutsideCodeGrant>,
}

/// The folder a study's module paths start at.
type StudyFolder = PathBuf;

impl OutsideCodeAccess {
    pub(crate) fn for_study(decision: &StudyOutsideCode, source_root: &Path) -> Self {
        let allowed = match decision {
            StudyOutsideCode::Allowed(project) => {
                Some((project.clone(), source_root.to_path_buf()))
            }
            StudyOutsideCode::Never | StudyOutsideCode::Ask => None,
        };
        Self {
            allowed,
            programs: BTreeMap::new(),
        }
    }

    /// Lets the programs of the audited signals in `prepared` run outside code. An audited
    /// signal without an allowed project is refused.
    pub(crate) fn admit_signals(
        &mut self,
        prepared: &[PreparedInputMaterialization],
    ) -> Result<(), String> {
        self.programs.clear();
        for prepared in prepared {
            let PreparedInputMaterialization::Signal(signal) = prepared else {
                continue;
            };
            if !audited(&signal.authored) {
                continue;
            }
            let Some((project, source_root)) = self.allowed.as_ref() else {
                return refuse_audited_signal(&signal.authored);
            };
            let (function, file) = function_of(&signal.authored, source_root)?;
            let folder = project.folder_of(&file).ok_or_else(|| {
                OutsideCodeNotAllowed {
                    used: SignalOutsideCode {
                        signal: signal.authored.signal_id().0.clone(),
                        function,
                        file,
                        kind: OutsideCodeKind::Program,
                        line: None,
                    },
                    reason: OutsideCodeRefusal::OtherFolder,
                }
                .to_string()
            })?;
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
        let reason = match decision {
            StudyOutsideCode::Allowed(project) if project.folder_of(&file).is_some() => continue,
            StudyOutsideCode::Allowed(_) => OutsideCodeRefusal::OtherFolder,
            StudyOutsideCode::Ask => OutsideCodeRefusal::Ask,
            StudyOutsideCode::Never => OutsideCodeRefusal::Never,
        };
        let text = source.read_source(&file).await.unwrap_or_default();
        let (kind, line) = first_use(&String::from_utf8_lossy(&text), &file).await;
        return Err(OutsideCodeNotAllowed {
            used: SignalOutsideCode {
                signal: signal.signal_id().0.clone(),
                function,
                file,
                kind,
                line,
            },
            reason,
        });
    }
    Ok(())
}

/// Whether the function of `signal` runs outside code. Its samples are then computed twice and
/// compared, which is what "audited" means here.
fn audited(signal: &PhysicalSignal) -> bool {
    signal.generator().is_some_and(|generator| {
        generator.invocation.effects == GeneratorEffectPolicy::OpaqueAudited
    })
}

/// Refuses a signal whose function runs outside code, on a path that has no decision about it.
pub fn refuse_audited_signal(signal: &PhysicalSignal) -> Result<(), String> {
    if !audited(signal) {
        return Ok(());
    }
    Err(format!(
        "the load signal '{}' uses Python or an external program. Run the study on your own \
computer, in a project with \u{201c}{SETTING}\u{201d} turned on.",
        signal.signal_id().0
    ))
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

/// What a function file uses, as far as its own text shows, and the first line that does.
async fn first_use(text: &str, file: &Path) -> (OutsideCodeKind, Option<usize>) {
    let folder = file.parent().unwrap_or(file);
    for (index, line) in text.lines().enumerate() {
        let code = strip_comment_and_strings(line);
        let words = code
            .split(|c: char| !(c.is_alphanumeric() || c == '_' || c == '.'))
            .filter(|word| !word.is_empty())
            .collect::<Vec<_>>();
        let calls = |names: &[&str]| words.iter().any(|word| names.contains(word));
        let begins = |prefix: &str| words.iter().any(|word| word.starts_with(prefix));
        let kind = if begins("py.") || calls(&["pyrun", "pyrunfile"]) {
            OutsideCodeKind::Python
        } else if begins("clib.") || calls(&["loadlibrary", "calllib"]) {
            OutsideCodeKind::NativeLibrary
        } else if begins("java.") || calls(&["javaObject", "javaMethod"]) {
            OutsideCodeKind::Java
        } else if calls_mex(line, folder).await {
            OutsideCodeKind::Mex
        } else {
            continue;
        };
        return (kind, Some(index + 1));
    }
    (OutsideCodeKind::Program, None)
}

/// Whether a name on `line` is that of a compiled MEX file in `folder`.
async fn calls_mex(line: &str, folder: &Path) -> bool {
    for name in interop_candidates(line) {
        let compiled = name
            .rsplit_once('.')
            .is_some_and(|(_, extension)| MEX_EXTENSIONS.contains(&extension));
        if compiled
            && runmat_filesystem::metadata_async(folder.join(name))
                .await
                .is_ok()
        {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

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
