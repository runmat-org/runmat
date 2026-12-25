//! Function files a computation is given with their text: each is a source of its own, so its
//! local functions and the places of its errors are its own, as in an ordinary run.

use super::program_sources::ProgramSourceTable;
use super::*;
use crate::design_value::{is_function_file, line_of};
use crate::session::compute::ComputeError;

/// The functions of `sources`, paths with their text, for a script that calls them. Each file's
/// first function has the file's name. Of two files with the same name the first counts, then
/// one in a `private` folder. Scripts and class files are left out: the session finds them on its
/// search path.
pub(in crate::session) fn compose(
    sources: &[(String, String)],
    compat_mode: runmat_parser::CompatMode,
) -> Result<CompanionSourceDiscovery, ComputeError> {
    let mut discovery = CompanionSourceDiscovery::default();
    let mut size = runmat_parser::ProgramSize::default();
    let mut names = HashSet::new();
    let mut files: Vec<_> = sources
        .iter()
        .enumerate()
        .filter(|(_, (_, text))| is_function_file(text))
        .collect();
    files.sort_by_key(|(at, (path, _))| (*at != 0, !is_private_file(path), *at));
    for (_, (path, text)) in files {
        let name = file_stem(path);
        if !names.insert(name) {
            continue;
        }
        let parsed = size.add(text).and_then(|()| {
            runmat_parser::parse_with_profile(text, ParserOptions::new(compat_mode).into())
        });
        let mut body = match parsed {
            Ok(program) => program.body,
            Err(error) => {
                return Err(ComputeError::in_file(
                    error.message,
                    path,
                    line_of(text, error.position),
                ))
            }
        };
        if !is_function_source_body(&body) {
            continue;
        }
        qualify_companion_functions(&mut body, name);
        discovery.extend_body(
            body,
            None,
            HashMap::new(),
            Some(SourceContextData {
                display_name: path.clone(),
                fullpath_name: Some(path.clone()),
                text: text.clone(),
            }),
        );
    }
    Ok(discovery)
}

fn file_stem(path: &str) -> &str {
    let file = path.rsplit(['/', '\\']).next().unwrap_or(path);
    file.strip_suffix(".m").unwrap_or(file)
}

fn is_private_file(path: &str) -> bool {
    path.rsplit(['/', '\\']).nth(1) == Some("private")
}

/// The error of code that can't be lowered. A computation names the file it is in.
pub(super) fn bind_lowering_error(
    error: runmat_hir::HirError,
    source_table: &ProgramSourceTable,
) -> RunError {
    let source = error
        .source
        .filter(|source| *source != source_table.primary_source())
        .filter(|_| runmat_runtime::context::computation_only::active());
    let (Some(source), Some(span)) = (source, error.span) else {
        return error.into();
    };
    let mut bound = runmat_vm::CompileError::new(error.message)
        .with_span(span)
        .with_source(source);
    if let Some(identifier) = error.identifier {
        bound = bound.with_identifier(identifier);
    }
    bind_compile_error(bound, source_table)
}
