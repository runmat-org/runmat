//! The dialect compilers behind a design document's diagnostics: the part regenerates on the
//! design kernel (OCCT in the native server; the grid test double in the browser build),
//! assemblies resolve through the design tools' check, drawings and circuits
//! report their front ends and ERC.

use super::*;
use runmat_language::semantic::workspace_path;

/// Runs the dialect's compiler: its problems in this file and its projection.
pub(super) fn compile(
    dialect: Dialect,
    path: &str,
    text: &str,
    files: &DesignFiles,
    values: &DesignValues,
    table: &SymbolTable,
) -> (Vec<Problem>, Option<Value>) {
    match dialect {
        Dialect::Part => compile_part(path, text, files, values, table),
        Dialect::Assembly => {
            let (mut problems, projection) = cad_front_end(
                runmat_cad::syntax::parse_assembly_in(path, text, &module_scope(path, text, files)),
                path,
                files,
                text,
            );
            problems.extend(assembly_problems(path, text, files));
            (problems, projection)
        }
        Dialect::Drawing => cad_front_end(
            runmat_cad::syntax::parse_drawing_in(path, text, &module_scope(path, text, files)),
            path,
            files,
            text,
        ),
        Dialect::Circuit | Dialect::CircuitLayout | Dialect::Module => {
            let options = runmat_circuit::runtime::CompileOptions {
                values: values.clone(),
                ..Default::default()
            };
            let out = runmat_circuit::runtime::check(path, text, files, &options);
            let problems = out
                .diagnostics
                .iter()
                .map(|d| {
                    let in_file = d.path == path;
                    Problem {
                        span: if in_file {
                            Span {
                                start: byte_offset(text, d.start),
                                end: byte_offset(text, d.end),
                            }
                        } else {
                            Span::default()
                        },
                        severity: severity(&d.severity),
                        code: d.code.clone(),
                        message: if in_file {
                            d.message.clone()
                        } else {
                            format!("{}: {}", d.path, d.message)
                        },
                    }
                })
                .collect();
            (
                problems,
                out.index.and_then(|index| serde_json::to_value(index).ok()),
            )
        }
        Dialect::Fea => (Vec::new(), None),
    }
}

/// The folder scope of `files` with this document among them.
pub(super) fn module_scope(
    path: &str,
    text: &str,
    files: &DesignFiles,
) -> runmat_cad::modules::ModuleScope {
    runmat_cad::modules::ModuleScope::from_files(
        files
            .iter()
            .filter(|(p, _)| p.as_str() != path)
            .map(|(p, t)| (p.as_str(), t.as_str()))
            .chain(std::iter::once((path, text))),
    )
}

pub(super) fn severity(text: &str) -> DiagnosticSeverity {
    match text {
        "warning" => DiagnosticSeverity::WARNING,
        "info" => DiagnosticSeverity::INFORMATION,
        _ => DiagnosticSeverity::ERROR,
    }
}

/// The byte offset of a UTF-16 offset.
pub(super) fn byte_offset(text: &str, utf16: usize) -> usize {
    if text.is_ascii() {
        return utf16.min(text.len());
    }
    let mut units = 0;
    for (byte, ch) in text.char_indices() {
        if units >= utf16 {
            return byte;
        }
        units += ch.len_utf16();
    }
    text.len()
}

/// A part regenerated on the design kernel (OCCT in the native server, as Desktop regenerates);
/// regeneration diagnostics at their sites.
///
/// Values that call `.m` functions resolve through the folder scope and read their results from
/// `values`, the calls the host has run (the editor has no runtime). A call the host hasn't run
/// yet stays pending, and neither it nor what depends on it is reported as a problem.
fn compile_part(
    path: &str,
    text: &str,
    files: &DesignFiles,
    values: &DesignValues,
    table: &SymbolTable,
) -> (Vec<Problem>, Option<Value>) {
    use runmat_cad::regen::{regenerate, RegenCache, RegenContext, RegenRequest};
    use runmat_cad::value::m_functions::MFunctions;
    use runmat_cad::value::m_table::{TableRunner, PENDING};
    let parsed = runmat_cad::syntax::parse_part(path, text);
    let mut problems = model_problems(&parsed.diagnostics);
    let Some(document) = parsed.document else {
        return (problems, None);
    };
    let kernel = runmat_design_tools::kernel::make();
    // Without OCCT (the browser server has no geometry host of its own) the part regenerates on
    // the grid test kernel. That kernel's verdicts on an operation are not the product's, so
    // failures are the test double's limits, not the user's errors, and are left out.
    let test_kernel = runmat_design_tools::kernel::name() == "reference";
    let scope = module_scope(path, text, files);
    let mut all = files.clone();
    all.insert(path.to_owned(), text.to_owned());
    // Its gauge and bend table and its library files, as the app's build reads them.
    let (built, file_problems) = runmat_design_tools::with_part_files(path, &document, &all);
    let (runner, pending) = TableRunner::new(values.clone(), "editor");
    let values = MFunctions::new(&scope, &all, path, &runner);
    let ctx = RegenContext {
        kernel: kernel.as_ref(),
        tessellator: Some(kernel.as_ref()),
        solver: &runmat_cad::sketch_solver::ConstraintSketchSolver,
        units: &runmat_cad::units::Units,
        dynamic: &values,
        lock: None,
        catalog: None,
        policy: Default::default(),
        slots: None,
    };
    // The part's imports come from the STEP files gathered with it (the kernel reads no disk).
    let mut result = runmat_design_tools::kernel::with_imports(&all, || {
        regenerate(
            &built,
            &ctx,
            &RegenRequest::default(),
            &mut RegenCache::default(),
        )
    });
    file_problems.report(&built, &mut result);
    let mut report = result.diagnostics.clone();
    report.attach_spans(&parsed.spans);
    let waiting = !pending.borrow().is_empty();
    let unknown = if test_kernel {
        kernel_verdicts(&report.diagnostics)
    } else {
        Default::default()
    };
    for d in &report.diagnostics {
        let cascade = matches!(d.cause, runmat_cad::diagnostics::Cause::Cascade { .. });
        if d.message.contains(PENDING) || (waiting && cascade) || unknown.contains(&d.id) {
            continue;
        }
        let span = d
            .span
            .as_ref()
            .map(|s| Span {
                start: s.start as usize,
                end: s.end as usize,
            })
            .or_else(|| site_span(&d.site, table))
            .unwrap_or_default();
        problems.push(Problem {
            span,
            severity: match d.severity {
                runmat_cad::diagnostics::Severity::Error if cascade => DiagnosticSeverity::WARNING,
                runmat_cad::diagnostics::Severity::Error => DiagnosticSeverity::ERROR,
                runmat_cad::diagnostics::Severity::Warning => DiagnosticSeverity::WARNING,
                _ => DiagnosticSeverity::INFORMATION,
            },
            code: serde_json::to_value(d.code)
                .ok()
                .and_then(|v| v.as_str().map(str::to_string)),
            message: d.message.clone(),
        });
    }
    let mut index = runmat_cad::index::build_index(&built, &result, None);
    for row in &mut index.lets {
        if let Some(function) = &row.function {
            row.file = values.resolve(function).ok().map(|f| f.file);
        }
    }
    // The calls still to run, as the CAD host's compile lists them.
    // What each feature reference resolves to, for reference hovers. The browser server's test
    // kernel doesn't match the viewport, so there the Desktop's CAD host forwards them instead
    // (`DesignDocumentAnalysis::with_entities`).
    let facts = (!test_kernel).then(|| runmat_cad::index::reference_facts(&built, &result));
    let projection = serde_json::json!({ "document": &document, "index": &index, "pending_values": &*pending.borrow(), "facts": facts });
    (problems, Some(projection))
}

/// The diagnostics that are a kernel's verdict on an operation (not supported, failed, no
/// history) and those that cascade from one. On the test kernel the editor can't tell whether
/// the product's kernel would agree, so it reports none of them.
fn kernel_verdicts(
    diagnostics: &[runmat_cad::diagnostics::Diagnostic],
) -> std::collections::BTreeSet<u32> {
    use runmat_cad::diagnostics::{Cause, DiagCode};
    let mut ids = std::collections::BTreeSet::new();
    for d in diagnostics {
        let verdict = matches!(
            d.code,
            DiagCode::KernelNotSupported
                | DiagCode::KernelFailed
                | DiagCode::KernelHistoryIncomplete
        );
        let follows = matches!(d.cause, Cause::Cascade { root } if ids.contains(&root));
        if verdict || follows {
            ids.insert(d.id);
        }
    }
    ids
}

/// The declaration a diagnostic's site names, when the span map has no entry for it.
fn site_span(site: &runmat_cad::diagnostics::Site, table: &SymbolTable) -> Option<Span> {
    let key = site.key();
    let base = key.split('#').next().unwrap_or(&key);
    let (kind, name) = base.split_once('.')?;
    table
        .symbols
        .iter()
        .find(|s| s.kind == kind && s.name == name)
        .map(|s| s.name_span)
}

fn model_problems(diagnostics: &[runmat_language::FeaSyntaxDiagnostic]) -> Vec<Problem> {
    diagnostics
        .iter()
        .map(|d| Problem {
            span: d.span,
            severity: DiagnosticSeverity::ERROR,
            code: Some(d.stable_code().to_string()),
            message: d.message.clone(),
        })
        .collect()
}

/// An assembly's or drawing's front end: model errors, and each design file it names that
/// isn't open or in the workspace.
fn cad_front_end<T>(
    parsed: runmat_cad::syntax::Parsed<T>,
    path: &str,
    files: &DesignFiles,
    text: &str,
) -> (Vec<Problem>, Option<Value>) {
    let mut problems = model_problems(&parsed.diagnostics);
    let syntax = parse_source(Dialect::for_path(path).unwrap_or(Dialect::Assembly), text);
    let source = syntax.source();
    for node in syntax.syntax().descendants() {
        if node.kind() != runmat_language::tree::NodeKind::StringLiteral {
            continue;
        }
        let span = node.trimmed_span();
        let Some(inner) = source
            .get(span.start..span.end)
            .and_then(|t| t.strip_prefix('"'))
            .and_then(|t| t.strip_suffix('"'))
        else {
            continue;
        };
        if !(inner.ends_with(".part") || inner.ends_with(".assembly")) {
            continue;
        }
        let resolved = workspace_path::resolve_path(path, inner);
        if !files.contains_key(&resolved)
            && !files
                .keys()
                .any(|k| k.ends_with(&format!("/{}", inner.trim_start_matches("./"))))
        {
            problems.push(Problem {
                span,
                severity: DiagnosticSeverity::WARNING,
                code: Some("cad.file.missing".into()),
                message: format!("{inner} isn't open or in the workspace, so it draws as its box"),
            });
        }
    }
    (problems, None)
}

/// An assembly's resolve diagnostics (mates, patterns, occurrences, configurations), from the
/// design tools' check over the parts it uses. Front-end and missing-file problems are left to
/// [`cad_front_end`], which places them on the `use` line.
fn assembly_problems(path: &str, text: &str, files: &DesignFiles) -> Vec<Problem> {
    let mut all = files.clone();
    all.insert(path.to_owned(), text.to_owned());
    let Ok(out) = runmat_design_tools::check::check(
        &runmat_design_tools::check::CheckInput {
            path: path.to_owned(),
        },
        &all,
    ) else {
        return Vec::new();
    };
    out.diagnostics
        .into_iter()
        // The compiler's own diagnostics carry an id; the runtime's front-end problems don't.
        .filter(|d| d.id.is_some())
        .map(|d| Problem {
            span: d
                .range
                .as_ref()
                .filter(|r| r.path == path)
                .map(|r| Span {
                    start: byte_offset(text, r.start),
                    end: byte_offset(text, r.end),
                })
                .unwrap_or_default(),
            severity: severity(&d.severity),
            code: d.code,
            message: d.message,
        })
        .collect()
}
