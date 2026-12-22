use crate::*;

pub(super) const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("__runmat_import_from"),
    slug: Some("__runmat_import_from"),
    summary: "Read the values a RunMat design file or module exports, for an import line.",
    description: "`import * as arm from \"arm.part\"` and `import { oak } from \"lib/shop.module\"` lower to this hidden helper. It resolves the path against the importing script's folder and the names as design-file imports resolve them, and returns typed designs or module values.",
    keywords: &["import", "module", "part", "assembly", "design", "internal"],
    related: &[],
    sections: &[
        BuiltinDocumentationSection { heading: "Values", paragraphs: &[
            "A module gives one field per exported input or material; a part or an assembly gives `path`, `inputs` and `materials`, plus `mass`, `volume`, `cg` and `inertia` when the process can regenerate it.",
            "With names, the result is one value per name, in order. Feature definitions, profiles, tables and rules have no value in .m code and are refused by name.",
        ] },
    ],
    examples: &[],
    example_exemption: Some("Hidden import helper; the import statement examples in the design-language guide exercise it."),
    faqs: &[],
    links: &[],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[BuiltinDocumentationLink { label: "Runtime import resolver", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/introspection/import_from.rs") }],
        verification: &[],
        notes: &[],
    },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};

pub(super) const RUN:BuiltinDocumentation=BuiltinDocumentation{
    title:Some("design_run"),
    slug:Some("design_run"),
    summary:"Evaluate an imported design with checked input values.",
    description:"Pass the design followed by input names and values in pairs. Each call starts from the file defaults and leaves the file unchanged.",
    keywords:&["design","import","sweep"],
    sections:&[],
    example_exemption:Some("Requires a project file. See the design scripting guide for complete examples."),
    ..DOCUMENTATION
};
