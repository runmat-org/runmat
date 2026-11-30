//! The file an imported geometry reads. A CAD exchange file (STEP, IGES, BREP) is named by path,
//! `file = "./bracket.step"`. A RunMat MCAD part or assembly is imported and named,
//! `import { arm } from "./arm.part"` with `design = arm`. Every reader of a geometry's source
//! file (the module graph's dependencies, host inspection, editors) resolves it here.

use super::{
    FeaDeclaration, FeaDeclarationKind, FeaExpression, FeaExpressionKind, FeaImport, FeaImportName,
    FeaModuleItem, FeaStatementKind, FeaSyntaxModule,
};
use runmat_types::Span;

/// How a geometry names the file it reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FeaGeometryFileForm {
    /// `file = "<path>"`.
    File,
    /// `design = <name>`, a part or assembly the module imports.
    Design,
}

/// The file an imported geometry reads, as the module names it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FeaGeometryFile {
    /// The path relative to the module: the `file =` string, or the path of the design import.
    pub path: String,
    /// The span of the field's value. Diagnostics about the file point here.
    pub span: Span,
    pub form: FeaGeometryFileForm,
}

/// The value of a geometry's top-level `<name> = …` member.
pub fn geometry_member<'a>(
    declaration: &'a FeaDeclaration,
    name: &str,
) -> Option<&'a FeaExpression> {
    declaration.body.statements.iter().find_map(|statement| {
        let FeaStatementKind::Assignment { target, value, .. } = &statement.kind else {
            return None;
        };
        (target.segments.len() == 1 && target.segments[0].text == name).then_some(value)
    })
}

impl FeaSyntaxModule {
    /// The design import that binds the local name `local`: `import { arm }` or
    /// `import { arm_study as arm }` from a `.part` or `.assembly` file.
    pub fn design_import(&self, local: &str) -> Option<(&FeaImport, &FeaImportName)> {
        self.items.iter().find_map(|item| {
            let FeaModuleItem::Import(import) = item else {
                return None;
            };
            if !import.imports_designs() {
                return None;
            }
            import
                .names
                .iter()
                .find(|imported| imported.local().text == local)
                .map(|imported| (import, imported))
        })
    }

    /// The file a geometry declaration reads: the design import its `design = <name>` names, or
    /// its `file = "<path>"`. `None` for a geometry that reads no file (constructed, generated, a
    /// cross-section) and for a `design` name that no design import binds.
    pub fn geometry_file(&self, declaration: &FeaDeclaration) -> Option<FeaGeometryFile> {
        if declaration.kind != FeaDeclarationKind::Geometry {
            return None;
        }
        if let Some(value) = geometry_member(declaration, "design") {
            let FeaExpressionKind::Reference(reference) = &value.kind else {
                return None;
            };
            let [name] = reference.segments.as_slice() else {
                return None;
            };
            let (import, _) = self.design_import(&name.text)?;
            return Some(FeaGeometryFile {
                path: import.source.clone(),
                span: value.span,
                form: FeaGeometryFileForm::Design,
            });
        }
        let value = geometry_member(declaration, "file")?;
        let FeaExpressionKind::String(path) = &value.kind else {
            return None;
        };
        Some(FeaGeometryFile {
            path: path.clone(),
            span: value.span,
            form: FeaGeometryFileForm::File,
        })
    }

    /// The files the module's geometry declarations read, with the geometry each belongs to.
    pub fn geometry_files(&self) -> Vec<(&FeaDeclaration, FeaGeometryFile)> {
        self.items
            .iter()
            .filter_map(|item| match item {
                FeaModuleItem::Declaration(declaration) => self
                    .geometry_file(declaration)
                    .map(|file| (declaration, file)),
                _ => None,
            })
            .collect()
    }
}
