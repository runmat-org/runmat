use super::{FeaBlock, FeaExpression, FeaName, FeaReference, FeaTokenRange};
use runmat_types::Span;

/// One name an `.fea` import brings in: `name` or `name as alias`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FeaImportName {
    pub name: FeaName,
    pub alias: Option<FeaName>,
}

impl FeaImportName {
    /// The name the importing file uses: the alias when there is one.
    pub fn local(&self) -> &FeaName {
        self.alias.as_ref().unwrap_or(&self.name)
    }
}

/// `import { a, b as c } from "<path>"`. A `.m` path imports RunMat functions, a `.part` or
/// `.assembly` path imports the RunMat MCAD design that file declares, and a `.module` path
/// imports the materials that module exports. Any other path imports every top-level
/// declaration of each name in that `.fea` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FeaImport {
    pub names: Vec<FeaImportName>,
    pub source: String,
    pub source_span: Span,
    pub span: Span,
}

impl FeaImport {
    /// Whether the import names RunMat functions, which its `.m` path decides.
    pub fn imports_functions(&self) -> bool {
        is_function_source(&self.source)
    }

    /// Whether the import names a RunMat MCAD part or assembly, which its path decides.
    pub fn imports_designs(&self) -> bool {
        is_design_source(&self.source)
    }

    /// Whether the import names materials a `.module` file exports, which its path decides.
    pub fn imports_modules(&self) -> bool {
        is_module_source(&self.source)
    }

    /// Whether the import names `.fea` declarations: not functions, a design or a module.
    pub fn imports_declarations(&self) -> bool {
        !self.imports_functions() && !self.imports_designs() && !self.imports_modules()
    }
}

/// Whether a path names a `.module` file, whose materials a study imports.
pub fn is_module_source(path: &str) -> bool {
    crate::Dialect::for_path(path) == Some(crate::Dialect::Module)
}

/// Whether an import path names a RunMat function file (`.m`).
pub fn is_function_source(path: &str) -> bool {
    path.to_ascii_lowercase().ends_with(".m")
}

/// Whether a path names a RunMat MCAD part or assembly (`.part`, `.assembly`), which a geometry
/// names with `design = <name>`.
pub fn is_design_source(path: &str) -> bool {
    matches!(
        crate::Dialect::for_path(path),
        Some(crate::Dialect::Part | crate::Dialect::Assembly)
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FeaDeclarationKind {
    Geometry,
    Mesh,
    Material,
    Model,
    Study,
    Sweep,
    Execution,
    /// A named quantity over a domain, e.g. `table z : impedance over frequency { ... }`.
    Table,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FeaDeclaration {
    pub kind: FeaDeclarationKind,
    pub name: FeaName,
    pub source: Option<FeaReference>,
    pub material_source: Option<FeaExpression>,
    pub target: Option<FeaReference>,
    pub header: FeaTokenRange,
    pub body: FeaBlock,
    pub span: Span,
}
