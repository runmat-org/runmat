use crate::fea_contract::{
    catalog_entry::{self, ConstructorEntryDefinition},
    study_types::integer::FEA_OBSERVATION_STRUCTURAL_INTEGER_AUDIT,
};
use crate::*;

mod documentation;

pub(super) const ENTRY: BuiltinCatalogEntry = catalog_entry::study_choice_entry(
    ConstructorEntryDefinition {
        provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
        name: "fea.SignalPrecision.complex64",
        documentation: documentation::DOCUMENTATION,
        descriptor: &super::FEA_SIGNAL_PRECISION_COMPLEX64_DESCRIPTOR,
        inference: super::inference::complex64,
        integer_capabilities: &[],
        integer_audit: Some(&FEA_OBSERVATION_STRUCTURAL_INTEGER_AUDIT),
        filesystem_read: false,
        distributed: BuiltinDistributedPolicy::Unsupported,
    },
    &super::inference::COMPLEX64,
);
