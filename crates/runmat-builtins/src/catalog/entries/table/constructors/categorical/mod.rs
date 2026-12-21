mod contract;
mod documentation;
mod inference;
mod integer;
pub use contract::*;
pub use integer::*;

pub const CATEGORICAL_CATALOG_ENTRY: crate::BuiltinCatalogEntry =
    super::entry::entry(super::entry::Definition {
        name: "categorical",
        provenance: crate::BuiltinCatalogProvenance::new(file!(), module_path!()),
        descriptor: &CATEGORICAL_DESCRIPTOR,
        documentation: documentation::DOCUMENTATION,
        inference: inference::infer,
        extensions: &CATEGORICAL_EXTENSIONS,
        integer_capabilities: &CATEGORICAL_INTEGER_CAPABILITIES,
    });

pub(crate) fn categorical_array_fact(shape: runmat_types::ShapeFact) -> runmat_types::ValueFact {
    super::facts::categorical(shape)
}
