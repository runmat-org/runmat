use crate::{BuiltinCatalogAlias,BuiltinCatalogProvenance};
const SOURCE:BuiltinCatalogProvenance=BuiltinCatalogProvenance::new(file!(),module_path!());
pub(super) const ALIASES:&[&BuiltinCatalogAlias]=&[
 &BuiltinCatalogAlias::with_provenance("isstr","ischar",SOURCE),
 &BuiltinCatalogAlias::with_provenance("fields","fieldnames",SOURCE),
 &BuiltinCatalogAlias::with_provenance("isdir","isfolder",SOURCE),
 &BuiltinCatalogAlias::with_provenance("chdir","cd",SOURCE),
];
