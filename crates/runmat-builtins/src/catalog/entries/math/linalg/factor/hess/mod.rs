mod contract;
mod documentation;
mod inference;

pub use contract::*;

pub const HESS_CATALOG_ENTRY: crate::BuiltinCatalogEntry =
    super::entry::owned_host_cpu_factor_entry(super::entry::FactorEntrySpec {
        name: "hess",
        provenance: crate::BuiltinCatalogProvenance::new(file!(), module_path!()),
        documentation: documentation::DOCUMENTATION,
        descriptor: &HESS_DESCRIPTOR,
        inference: crate::IdentityInferenceRule::new(inference::infer),
        extensions: &[],
        integer_capabilities: &[],
        residency: crate::BuiltinResidencyPolicy::Host,
        maturity: crate::BuiltinContractMaturity::Incomplete,
    });

pub(super) const ENTRIES: &[&crate::BuiltinCatalogEntry] = &[&HESS_CATALOG_ENTRY];
