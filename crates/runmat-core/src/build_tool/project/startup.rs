//! Capture the exact supported inputs of one fixed-path startup sequence.
//! This code cannot open a project or execute a hook.

use super::{
    fixed_path::FixedPathDirectory,
    invalid,
    name::{attribute, require_info},
    read_descriptor, visit_descriptor,
};
use quick_xml::name::ResolveResult;
use runmat_execution::Digest;
use runmat_filesystem::{CapturedReadScope, FsProvider};
use runmat_runtime::context::{MatlabProjectStartupInput, RuntimeContext};
use std::{
    collections::{BTreeMap, BTreeSet},
    io,
    path::{Path, PathBuf},
};

const MAX_STARTUP_FILES: usize = 16;
const MAX_STARTUP_SOURCE_BYTES: u64 = 256 * 1024;

struct StartupRecord {
    path: PathBuf,
    previous: Option<String>,
    pointer_digest: Digest,
    definition_digest: Digest,
}

pub(super) async fn capture(
    filesystem: &CapturedReadScope,
    provider: &dyn FsProvider,
    runtime: &RuntimeContext,
    project_root: &Path,
    fixed_root: &FixedPathDirectory,
) -> io::Result<(Box<[MatlabProjectStartupInput]>, bool)> {
    if fixed_root.has_unpaired_definition()
        || fixed_root
            .pointers()
            .any(|(_, pointer)| pointer.location().is_none() || pointer.kind().is_none())
    {
        return Err(invalid("project root collection inventory is incomplete"));
    }
    let mut collections = fixed_root
        .pointers()
        .filter(|(_, pointer)| pointer.is("Root", "EntryPoints"));
    let Some((stem, _)) = collections.next() else {
        return Ok((Box::new([]), true));
    };
    if collections.next().is_some() || !fixed_root.has_single_pointer(stem) {
        return Err(invalid("ambiguous root EntryPoints collection"));
    }
    let entries = FixedPathDirectory::open(
        filesystem,
        provider,
        project_root.join("resources/project").join(stem),
    )
    .await?;
    if entries.has_unpaired_definition() {
        return Err(invalid("project entry point definition has no pointer"));
    }
    let mut ids = BTreeSet::new();
    let mut scripts = BTreeMap::new();
    let mut paths = BTreeSet::new();
    let mut cooperation = runtime.cpu_cooperation();
    let mut startup_only = true;
    for (stem, pointer) in entries.pointers() {
        cooperation.checkpoint(1).await.map_err(|_| cancelled())?;
        startup_only &= pointer.is_plain();
        let kind = pointer
            .kind()
            .ok_or_else(|| invalid("project entry point pointer has no type"))?;
        if kind != "EntryPoint" {
            startup_only = false;
            continue;
        }
        let id = pointer
            .location()
            .filter(|id| !id.is_empty() && *id != "HEAD")
            .ok_or_else(|| invalid("project entry point has no identity"))?;
        if !ids.insert(id) {
            return Err(invalid("duplicate project entry point identity"));
        }
        let definition = entries.read_definition(filesystem, provider, stem).await?;
        let (entry, ordinary) = startup_definition(&definition)?;
        startup_only &= ordinary;
        let Some((path, previous)) = entry else {
            continue;
        };
        if scripts.len() == MAX_STARTUP_FILES {
            return Err(unsupported("project startup exceeds its input count limit"));
        }
        if !paths.insert(path.clone()) {
            return Err(invalid("duplicate project startup file"));
        }
        scripts.insert(
            id.to_owned(),
            StartupRecord {
                path,
                previous,
                pointer_digest: pointer.digest(),
                definition_digest: Digest::sha256(&definition),
            },
        );
    }
    let ordered = order(scripts)?;
    let mut retained = Vec::with_capacity(ordered.len());
    for record in ordered {
        cooperation.checkpoint(1).await.map_err(|_| cancelled())?;
        // Every component was admitted by startup_path. read_descriptor also
        // checks the exact canonical file and rejects symlink redirection.
        let bytes = read_descriptor(
            filesystem,
            provider,
            &project_root.join(&record.path),
            MAX_STARTUP_SOURCE_BYTES,
        )
        .await?;
        std::str::from_utf8(&bytes).map_err(io::Error::other)?;
        retained.push(MatlabProjectStartupInput::from_verified_source(
            record.path,
            Digest::sha256(&bytes),
            bytes.into_boxed_slice(),
            record.pointer_digest,
            record.definition_digest,
        ));
    }
    Ok((retained.into_boxed_slice(), startup_only))
}

type StartupDefinition = (Option<(PathBuf, Option<String>)>, bool);

fn startup_definition(bytes: &[u8]) -> io::Result<StartupDefinition> {
    let mut path = None;
    let mut previous = None;
    let mut ordinary = true;
    visit_descriptor(bytes, |depth, namespace, element, opens| {
        if depth == 0 {
            require_info(namespace, element)?;
            match attribute(element, b"Type")?.as_deref() {
                Some("StartUp") => {
                    ordinary = element.attributes().all(|attribute| {
                        attribute.is_ok_and(|attribute| {
                            matches!(
                                attribute.key.as_ref(),
                                b"Type" | b"File" | b"Name" | b"Visible" | b"GroupUUID" | b"Icon"
                            )
                        })
                    });
                    let file = attribute(element, b"File")?
                        .ok_or_else(|| invalid("project startup entry has no file"))?;
                    path = Some(startup_path(&file)?);
                }
                Some("Basic") => {}
                Some("Shutdown") => ordinary = false,
                _ => return Err(unsupported("unknown project entry point type")),
            }
        } else if depth == 1
            && path.is_some()
            && matches!(namespace, ResolveResult::Unbound)
            && element.local_name().as_ref() == b"Extension"
            && attribute(element, b"Name")?.as_deref() == Some("StartUpPrev")
        {
            if previous.is_some() {
                return Err(invalid("project startup entry has multiple predecessors"));
            }
            ordinary &= !opens
                && element.attributes().all(|attribute| {
                    attribute
                        .is_ok_and(|attribute| matches!(attribute.key.as_ref(), b"Name" | b"Value"))
                });
            previous = Some(
                attribute(element, b"Value")?
                    .filter(|id| !id.is_empty())
                    .ok_or_else(|| invalid("project startup entry has an empty predecessor"))?,
            );
        } else if path.is_some() {
            ordinary = false;
        }
        Ok(())
    })?;
    Ok((
        path.map(|path| (path, previous.filter(|id| id != "HEAD"))),
        ordinary,
    ))
}

fn startup_path(file: &str) -> io::Result<PathBuf> {
    if file.contains(['\\', ':', '\0'])
        || file
            .split('/')
            .any(|part| part.is_empty() || matches!(part, "." | ".."))
    {
        return Err(invalid(
            "project startup file is not a normalized relative path",
        ));
    }
    let path = file.split('/').collect::<PathBuf>();
    if !path
        .extension()
        .and_then(std::ffi::OsStr::to_str)
        .is_some_and(|extension| extension.eq_ignore_ascii_case("m"))
    {
        return Err(unsupported(
            "only captured UTF-8 .m project startup inputs are admitted",
        ));
    }
    Ok(path)
}

fn order(mut scripts: BTreeMap<String, StartupRecord>) -> io::Result<Vec<StartupRecord>> {
    // A supported chain has exactly one head (explicit HEAD or absent) and
    // one successor at every step. Never use directory order as a tiebreak.
    let mut successors = BTreeMap::new();
    for (id, record) in &scripts {
        if successors
            .insert(record.previous.clone(), id.clone())
            .is_some()
        {
            return Err(invalid(
                "project startup sequence has multiple heads or successors",
            ));
        }
    }
    let mut previous = None;
    let mut ordered = Vec::with_capacity(scripts.len());
    while let Some(id) = successors.remove(&previous) {
        let record = scripts
            .remove(&id)
            .ok_or_else(|| invalid("invalid project startup sequence"))?;
        ordered.push(record);
        previous = Some(id);
    }
    if !scripts.is_empty() {
        return Err(invalid(
            "project startup sequence has a cycle or missing predecessor",
        ));
    }
    Ok(ordered)
}

fn unsupported(detail: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::Unsupported, detail)
}

fn cancelled() -> io::Error {
    io::Error::new(
        io::ErrorKind::Interrupted,
        "project startup capture was cancelled",
    )
}
