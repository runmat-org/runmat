use crate::{BuiltinCatalogAlias, BuiltinCatalogProvenance};

pub(super) const ALIASES: &[&BuiltinCatalogAlias] = &[
    &BuiltinCatalogAlias::with_provenance(
        "meta.class.fromName",
        "metaclass_literal",
        BuiltinCatalogProvenance::new(file!(), module_path!()),
    ),
    &BuiltinCatalogAlias::with_provenance(
        "isstr",
        "ischar",
        BuiltinCatalogProvenance::new(file!(), module_path!()),
    ),
    &BuiltinCatalogAlias::with_provenance(
        "chdir",
        "cd",
        BuiltinCatalogProvenance::new(file!(), module_path!()),
    ),
    &BuiltinCatalogAlias::with_provenance(
        "fields",
        "fieldnames",
        BuiltinCatalogProvenance::new(file!(), module_path!()),
    ),
];
