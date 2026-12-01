use super::{
    logical_path_is_within, resolve_logical_path, FeaModuleEdge, FeaModuleGraph,
    ModuleGraphRequest, ParsedFeaModule,
};
use crate::{
    AnalysisOperationCatalog, FeaDiagnostic, FeaDiagnosticLocation, FeaDiagnosticPhase,
    FeaModuleSource, FeaRelatedDiagnostic, LogicalSourcePath, ModuleRequest, SourceAvailability,
};
use crate::{FeaModuleItem, FeaSyntaxDiagnostic};
use std::collections::{BTreeMap, BTreeSet};

pub fn build_module_graph<H>(host: &H, request: ModuleGraphRequest) -> FeaModuleGraph
where
    H: FeaModuleSource + AnalysisOperationCatalog + ?Sized,
{
    let root = request.root.logical_path.clone();
    let mut builder = ModuleGraphBuilder {
        host,
        source_root: request.source_root.clone(),
        modules: BTreeMap::new(),
        edges: Vec::new(),
        diagnostics: Vec::new(),
        visiting: Vec::new(),
        complete: BTreeSet::new(),
    };
    if !logical_path_is_within(&request.source_root, &root) {
        builder.diagnostics.push(FeaDiagnostic::error(
            "fea.module.root_outside_source_root",
            format!(
                "root module `{root}` is outside source root `{}`",
                request.source_root
            ),
            FeaDiagnosticPhase::ModuleGraph,
            None,
        ));
    }
    builder.insert_and_visit(ParsedFeaModule::from_source(request.root));
    let resources = builder.load_resources();
    let designs = builder.load_designs();
    let shared = builder.load_shared();
    FeaModuleGraph {
        root,
        source_root: request.source_root,
        catalog_fingerprint: host.fingerprint(),
        modules: builder.modules,
        edges: builder.edges,
        resources,
        designs,
        shared,
        diagnostics: builder.diagnostics,
    }
}

struct ModuleGraphBuilder<'a, H: ?Sized> {
    host: &'a H,
    source_root: LogicalSourcePath,
    modules: BTreeMap<LogicalSourcePath, ParsedFeaModule>,
    edges: Vec<FeaModuleEdge>,
    diagnostics: Vec<FeaDiagnostic>,
    visiting: Vec<LogicalSourcePath>,
    complete: BTreeSet<LogicalSourcePath>,
}

impl<H> ModuleGraphBuilder<'_, H>
where
    H: FeaModuleSource + AnalysisOperationCatalog + ?Sized,
{
    /// Load the board layouts the modules' cross-sections read their stackups from.
    fn load_resources(&mut self) -> BTreeMap<LogicalSourcePath, crate::SourceModule> {
        let mut resources = BTreeMap::new();
        let references = self
            .modules
            .iter()
            .flat_map(|(path, module)| {
                module
                    .syntax
                    .iter()
                    .flat_map(super::stackup_references)
                    .map(move |reference| (path.clone(), reference))
            })
            .collect::<Vec<_>>();
        for (module, (relative, span)) in references {
            let location = FeaDiagnosticLocation {
                path: module.clone(),
                span,
            };
            let target = match resolve_logical_path(&self.source_root, &module, &relative) {
                Ok(target) => target,
                Err(error) => {
                    self.diagnostics.push(FeaDiagnostic::error(
                        "fea.module.invalid_path",
                        format!("cannot resolve stackup `{relative}`: {error}"),
                        FeaDiagnosticPhase::ModuleGraph,
                        Some(location),
                    ));
                    continue;
                }
            };
            if resources.contains_key(&target) {
                continue;
            }
            match self.host.load(&ModuleRequest {
                referrer: Some(module.clone()),
                logical_path: target.clone(),
            }) {
                Ok(source) if source.logical_path == target => {
                    resources.insert(target, source);
                }
                Ok(source) => self.diagnostics.push(FeaDiagnostic::error(
                    "fea.module.identity_mismatch",
                    format!(
                        "source returned `{}` for requested stackup `{target}`",
                        source.logical_path
                    ),
                    FeaDiagnosticPhase::ModuleGraph,
                    Some(location),
                )),
                Err(error) => {
                    let mut diagnostic = FeaDiagnostic::error(
                        error.code,
                        error.message,
                        FeaDiagnosticPhase::ModuleGraph,
                        Some(location),
                    );
                    diagnostic.availability = error.availability;
                    self.diagnostics.push(diagnostic);
                }
            }
        }
        resources
    }

    /// Read the parts and assemblies the modules name: design imports, and `file =` paths to a
    /// design, whose error names the import to write. A path that does not resolve or a file
    /// that cannot be read is left out here; host inspection reports it at the geometry that
    /// reads it.
    fn load_designs(&mut self) -> BTreeMap<LogicalSourcePath, super::FeaDesignSource> {
        let mut designs = BTreeMap::new();
        let mut named = Vec::new();
        for (path, module) in &self.modules {
            let Some(syntax) = &module.syntax else {
                continue;
            };
            for item in &syntax.items {
                if let FeaModuleItem::Import(import) = item {
                    if import.imports_designs() {
                        named.push((path.clone(), import.source.clone()));
                    }
                }
            }
            for (_, file) in syntax.geometry_files() {
                if crate::is_design_source(&file.path) {
                    named.push((path.clone(), file.path));
                }
            }
        }
        for (module, relative) in named {
            let Ok(target) = resolve_logical_path(&self.source_root, &module, &relative) else {
                continue;
            };
            if designs.contains_key(&target) {
                continue;
            }
            if let Ok(source) = self.host.load(&ModuleRequest {
                referrer: Some(module),
                logical_path: target.clone(),
            }) {
                if source.logical_path == target {
                    designs.insert(target, super::FeaDesignSource::new(source));
                }
            }
        }
        designs
    }

    /// Load the `.module` files the modules import materials from, and the modules and parts
    /// those files read in turn. A file a study imports that cannot be read is reported at the
    /// import; a file further down is reported by the resolver at the material that needs it.
    fn load_shared(&mut self) -> BTreeMap<LogicalSourcePath, crate::SourceModule> {
        let mut shared = BTreeMap::new();
        let mut queue = Vec::new();
        for (path, module) in &self.modules {
            let Some(syntax) = &module.syntax else {
                continue;
            };
            for item in &syntax.items {
                if let FeaModuleItem::Import(import) = item {
                    if import.imports_modules() {
                        let location = FeaDiagnosticLocation {
                            path: path.clone(),
                            span: import.span,
                        };
                        queue.push((path.clone(), import.source.clone(), Some(location)));
                    }
                }
            }
        }
        queue.reverse();
        while let Some((referrer, relative, location)) = queue.pop() {
            let target = match resolve_logical_path(&self.source_root, &referrer, &relative) {
                Ok(target) => target,
                Err(error) => {
                    if let Some(location) = location {
                        self.diagnostics.push(FeaDiagnostic::error(
                            "fea.module.invalid_path",
                            format!("cannot resolve `{relative}`: {error}"),
                            FeaDiagnosticPhase::ModuleGraph,
                            Some(location),
                        ));
                    }
                    continue;
                }
            };
            if shared.contains_key(&target) {
                continue;
            }
            match self.host.load(&ModuleRequest {
                referrer: Some(referrer.clone()),
                logical_path: target.clone(),
            }) {
                Ok(source) if source.logical_path == target => {
                    let (reads, diagnostics) = super::shared::read_shared(&target, &source);
                    self.diagnostics.extend(diagnostics);
                    for from in reads.into_iter().rev() {
                        queue.push((target.clone(), from, None));
                    }
                    shared.insert(target, source);
                }
                Ok(source) => {
                    if let Some(location) = location {
                        self.diagnostics.push(FeaDiagnostic::error(
                            "fea.module.identity_mismatch",
                            format!(
                                "module source returned `{}` for requested `{target}`",
                                source.logical_path
                            ),
                            FeaDiagnosticPhase::ModuleGraph,
                            Some(location),
                        ));
                    }
                }
                Err(error) => {
                    if let Some(location) = location {
                        let mut diagnostic = FeaDiagnostic::error(
                            error.code,
                            error.message,
                            FeaDiagnosticPhase::ModuleGraph,
                            Some(location),
                        );
                        diagnostic.availability = error.availability;
                        self.diagnostics.push(diagnostic);
                    }
                }
            }
        }
        shared
    }

    fn insert_and_visit(&mut self, module: ParsedFeaModule) {
        let path = module.source.logical_path.clone();
        self.diagnostics.extend(module.diagnostics.iter().cloned());
        self.modules.insert(path.clone(), module);
        self.visit(path);
    }

    fn visit(&mut self, path: LogicalSourcePath) {
        if self.complete.contains(&path) {
            return;
        }
        self.visiting.push(path.clone());
        let imports = self
            .modules
            .get(&path)
            .and_then(|module| module.syntax.as_ref())
            .map(|syntax| {
                syntax
                    .items
                    .iter()
                    .filter_map(|item| match item {
                        FeaModuleItem::Import(import) if import.imports_declarations() => {
                            Some(import.clone())
                        }
                        _ => None,
                    })
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();

        for import in imports {
            let target = match resolve_logical_path(&self.source_root, &path, &import.source) {
                Ok(target) => target,
                Err(error) => {
                    self.diagnostics.push(FeaDiagnostic::error(
                        "fea.module.invalid_path",
                        format!("cannot resolve `{}`: {error}", import.source),
                        FeaDiagnosticPhase::ModuleGraph,
                        Some(FeaDiagnosticLocation {
                            path: path.clone(),
                            span: import.span,
                        }),
                    ));
                    continue;
                }
            };
            self.edges.push(FeaModuleEdge {
                source: path.clone(),
                target: target.clone(),
                names: import
                    .names
                    .iter()
                    .map(|imported| imported.name.text.clone())
                    .collect(),
                span: import.span,
            });
            if let Some(cycle_start) = self
                .visiting
                .iter()
                .position(|candidate| candidate == &target)
            {
                let cycle = self.visiting[cycle_start..]
                    .iter()
                    .chain(std::iter::once(&target))
                    .map(LogicalSourcePath::as_str)
                    .collect::<Vec<_>>()
                    .join(" -> ");
                self.diagnostics.push(
                    FeaDiagnostic::error(
                        "fea.module.import_cycle",
                        format!("FEA import cycle: {cycle}"),
                        FeaDiagnosticPhase::ModuleGraph,
                        Some(FeaDiagnosticLocation {
                            path: path.clone(),
                            span: import.span,
                        }),
                    )
                    .with_related(FeaRelatedDiagnostic {
                        message: "cycle returns to this module".to_string(),
                        location: FeaDiagnosticLocation {
                            path: target,
                            span: runmat_types::Span { start: 0, end: 0 },
                        },
                    }),
                );
                continue;
            }
            if !self.modules.contains_key(&target) {
                let loaded = self.host.load(&ModuleRequest {
                    referrer: Some(path.clone()),
                    logical_path: target.clone(),
                });
                match loaded {
                    Ok(source) if source.logical_path == target => {
                        let parsed = ParsedFeaModule::from_source(source);
                        self.diagnostics.extend(parsed.diagnostics.iter().cloned());
                        self.modules.insert(target.clone(), parsed);
                    }
                    Ok(source) => {
                        self.diagnostics.push(FeaDiagnostic::error(
                            "fea.module.identity_mismatch",
                            format!(
                                "module source returned `{}` for requested `{target}`",
                                source.logical_path
                            ),
                            FeaDiagnosticPhase::ModuleGraph,
                            Some(FeaDiagnosticLocation {
                                path: path.clone(),
                                span: import.span,
                            }),
                        ));
                        continue;
                    }
                    Err(error) => {
                        let mut diagnostic = FeaDiagnostic::error(
                            error.code,
                            error.message,
                            FeaDiagnosticPhase::ModuleGraph,
                            Some(FeaDiagnosticLocation {
                                path: path.clone(),
                                span: import.span,
                            }),
                        );
                        diagnostic.availability = error.availability;
                        self.diagnostics.push(diagnostic);
                        continue;
                    }
                }
            }
            self.visit(target);
        }
        self.visiting.pop();
        self.complete.insert(path);
    }
}

pub fn syntax_diagnostics(
    path: &LogicalSourcePath,
    diagnostics: &[FeaSyntaxDiagnostic],
) -> Vec<FeaDiagnostic> {
    diagnostics
        .iter()
        .map(|diagnostic| FeaDiagnostic {
            code: format!("fea.syntax.{:?}", diagnostic.kind).to_ascii_lowercase(),
            message: diagnostic.message.clone(),
            severity: crate::FeaDiagnosticSeverity::Error,
            phase: FeaDiagnosticPhase::Syntax,
            location: Some(FeaDiagnosticLocation {
                path: path.clone(),
                span: diagnostic.span,
            }),
            label: None,
            related: Vec::new(),
            availability: SourceAvailability::Available,
        })
        .collect()
}
