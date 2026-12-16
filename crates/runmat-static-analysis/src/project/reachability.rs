use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Component, Path, PathBuf};

use runmat_hir::{CallSyntax, HirCallableRef};
use runmat_package::{DiscoveredSourceSymbols, ProjectSymbolDefinition};

use super::ProjectSource;

/// Pure lexical path equivalence; adapters retain filesystem/symlink authority.
/// In particular, never collapse a parent component through a possible symlink.
pub(super) fn path_key(path: &Path) -> PathBuf {
    let mut key = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            other => key.push(other.as_os_str()),
        }
    }
    key
}

pub(super) fn private_visible(caller: &Path, definition: &Path) -> bool {
    let owner = definition.parent().and_then(Path::parent).map(path_key);
    owner.is_some() && caller.parent().map(path_key) == owner
}

/// Apply the checker's lookup and environment rules to malformed loose
/// companions. Ignore calls in unrelated files even when they were composed.
pub fn reached_parse_failure<'a>(
    lowering: &runmat_hir::LoweringResult,
    mir: &runmat_mir::MirAssembly,
    primary: runmat_types::ProgramSourceId,
    paths: &[Option<&'a Path>],
    catalog: &DiscoveredSourceSymbols,
    failures: &'a HashMap<PathBuf, String>,
) -> Option<(Vec<&'a Path>, &'a String)> {
    let mut edges = HashMap::new();
    for call in &lowering.hir_index.calls {
        let HirCallableRef::Function(id) = &call.callee else {
            continue;
        };
        if let Some(function) = mir.functions.get(id) {
            edges
                .entry(call.source.unwrap_or(primary))
                .or_insert_with(Vec::new)
                .push(function.source);
        }
    }
    let mut reached = HashMap::from([(primary, None)]);
    let mut queue = VecDeque::from([primary]);
    while let Some(caller) = queue.pop_front() {
        for target in edges.remove(&caller).unwrap_or_default() {
            if let std::collections::hash_map::Entry::Vacant(entry) = reached.entry(target) {
                entry.insert(Some(caller));
                queue.push_back(target);
            }
        }
    }
    let sources = paths
        .iter()
        .enumerate()
        .map(|(index, path)| {
            path.filter(|_| reached.contains_key(&runmat_types::ProgramSourceId(index as u32)))
        })
        .collect::<Vec<_>>();
    select_sources(
        lowering,
        mir,
        &sources,
        Some(catalog),
        &HashSet::new(),
        &mut Vec::new(),
        false,
    )
    .into_iter()
    .find_map(|(caller, selected)| {
        let (path, error) = failures.get_key_value(&selected.source_path)?;
        let mut chain = vec![path.as_path()];
        let mut current = Some(runmat_types::ProgramSourceId(caller as u32));
        while let Some(id) = current {
            if let Some(Some(source)) = paths.get(id.0 as usize) {
                chain.push(*source);
            }
            current = reached.get(&id).copied().flatten();
        }
        chain.reverse();
        Some((chain, error))
    })
}

pub(super) fn pending_sources(
    lowering: &runmat_hir::LoweringResult,
    mir: &runmat_mir::MirAssembly,
    sources: &[ProjectSource],
    catalog: Option<&DiscoveredSourceSymbols>,
    seen: &HashSet<PathBuf>,
    inspected_owners: &HashSet<PathBuf>,
    incomplete: &mut Vec<PathBuf>,
) -> Vec<(ProjectSymbolDefinition, bool)> {
    let paths = sources
        .iter()
        .map(|source| Some(source.path.as_path()))
        .collect::<Vec<_>>();
    // Prefer an exact qualified function. Only inspect class owners after
    // ordinary dependencies have resolved, including shadowing definitions.
    let mut pending = select_sources(lowering, mir, &paths, catalog, seen, incomplete, false);
    let owners = pending.is_empty();
    if owners {
        pending = select_sources(lowering, mir, &paths, catalog, seen, incomplete, true);
        pending.retain(|(_, def)| !inspected_owners.contains(&path_key(&def.source_path)));
    }
    pending
        .into_iter()
        .map(|(_, definition)| (definition, owners))
        .collect()
}

fn select_sources(
    lowering: &runmat_hir::LoweringResult,
    mir: &runmat_mir::MirAssembly,
    sources: &[Option<&Path>],
    catalog: Option<&DiscoveredSourceSymbols>,
    seen: &HashSet<PathBuf>,
    incomplete: &mut Vec<PathBuf>,
    owners_only: bool,
) -> Vec<(usize, ProjectSymbolDefinition)> {
    let Some(catalog) = catalog else {
        return Vec::new();
    };
    let mut pending = Vec::new();
    let mut queued_paths = HashSet::new();
    let aliases = super::composition::project_symbol_aliases(Some(catalog));
    let calls = lowering.hir_index.calls.iter().filter_map(|call| {
        let bound_elsewhere = matches!(&call.callee,
        HirCallableRef::Function(function) if mir.functions.get(function).is_some_and(|metadata| {
            Some(metadata.source) != call.source
        }));
        let name = match &call.callee {
            HirCallableRef::Builtin(_) => call.queried_class.as_ref().map(ToString::to_string),
            HirCallableRef::Imported(path) => path.module.display_name(),
            HirCallableRef::Unresolved(name)
                if matches!(call.syntax, CallSyntax::Plain | CallSyntax::Command) =>
            {
                name.display_name()
            }
            HirCallableRef::Function(_) if bound_elsewhere => call.name.display_name(),
            // A bound/local/builtin target already has its canonical identity;
            // a receiver-dependent method is not a statically selected file.
            _ => None,
        };
        let name = name?;
        let name = if owners_only {
            if !matches!(call.callee, HirCallableRef::Unresolved(_))
                || catalog.symbols.contains(&name)
            {
                return None;
            }
            let (owner, _) = name.rsplit_once('.')?;
            owner.to_owned()
        } else {
            name
        };
        let source = call.source.map_or(0, |source| source.0 as usize);
        Some((source, name, bound_elsewhere, Some(call.span.start)))
    });
    let literals = lowering
        .hir_index
        .class_literals
        .iter()
        .filter(|_| !owners_only)
        .map(|(source, name)| (source.0 as usize, name.to_string(), false, None));
    for (source, name, bound_elsewhere, call_start) in calls.chain(literals) {
        let Some(&Some(caller)) = sources.get(source) else {
            continue;
        };
        // One physical source can have multiple dependency-alias views. A
        // private lookup may use catalog ownership only when every effective
        // composed view agrees; catalog iteration order is never authority.
        let owners = catalog
            .definitions
            .iter()
            .filter(|definition| path_key(&definition.source_path) == path_key(caller))
            .map(|definition| {
                super::composition::function_owner_scope_from_qualified_name(
                    aliases
                        .get(&definition.name)
                        .unwrap_or(&definition.qualified_name),
                )
            })
            .collect::<HashSet<_>>();
        if owners.len() > 1 {
            if !incomplete.iter().any(|path| path == caller) {
                incomplete.push(caller.to_owned());
            }
            continue;
        }
        let private_qualified_name = (!name.contains('.'))
            .then(|| {
                owners
                    .into_iter()
                    .next()
                    .filter(|owner| !owner.is_empty())
                    .map(|owner| format!("{owner}.{name}"))
            })
            .flatten();
        let prior_environment_change = mir.bodies.iter().any(|(function, body)| {
            mir.functions
                .get(function)
                .is_some_and(|metadata| metadata.source.0 as usize == source)
                && body
                    .blocks
                    .iter()
                    .flat_map(|block| &block.statements)
                    .any(|statement| {
                        call_start.is_some_and(|start| statement.span.start < start)
                            && matches!(
                                statement.kind,
                                runmat_mir::MirStmtKind::EnvironmentEffect(_)
                            )
                    })
        });
        if prior_environment_change {
            continue;
        }
        let candidates = catalog
            .definitions
            .iter()
            .filter(|definition| {
                (definition.name == name
                    || (definition.is_private
                        && private_qualified_name.as_ref()
                            == Some(
                                aliases
                                    .get(&definition.name)
                                    .unwrap_or(&definition.qualified_name),
                            )))
                    && (!bound_elsewhere || definition.is_private)
                    && (!definition.is_private || private_visible(caller, &definition.source_path))
            })
            .collect::<Vec<_>>();
        let has_private = candidates.iter().any(|definition| definition.is_private);
        let mut selected: Option<&ProjectSymbolDefinition> = None;
        let mut ambiguous = false;
        for definition in candidates
            .into_iter()
            .filter(|definition| !has_private || definition.is_private)
        {
            if let Some(previous) = selected {
                if path_key(&previous.source_path) != path_key(&definition.source_path) {
                    ambiguous = true;
                    for path in [&previous.source_path, &definition.source_path] {
                        if !incomplete.contains(path) {
                            incomplete.push(path.clone());
                        }
                    }
                    break;
                }
            }
            selected = Some(definition);
        }
        if let Some(definition) = selected.filter(|_| !ambiguous) {
            let key = path_key(&definition.source_path);
            if !seen.contains(&key) && queued_paths.insert(key) {
                pending.push((source, definition.clone()));
            }
        }
    }
    pending
}
