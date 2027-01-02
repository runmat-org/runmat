use crate::fea_contract::{
    catalog_entry::{self, ConstructorEntryDefinition},
    study_types::integer::FEA_OBSERVATION_STRUCTURAL_INTEGER_AUDIT,
};
use crate::*;

mod documentation;

pub(super) const ENTRY: BuiltinCatalogEntry = catalog_entry::study_choice_entry(
    ConstructorEntryDefinition {
        provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
        name: "fea.ObservationEvent.convergenceFailure",
        documentation: documentation::DOCUMENTATION,
        descriptor: &super::FEA_OBSERVATION_EVENT_CONVERGENCE_FAILURE_DESCRIPTOR,
        inference: super::inference::convergence_failure,
        integer_capabilities: &[],
        integer_audit: Some(&FEA_OBSERVATION_STRUCTURAL_INTEGER_AUDIT),
        filesystem_read: false,
        distributed: BuiltinDistributedPolicy::Unsupported,
    },
    &super::inference::CONVERGENCE_FAILURE,
);
