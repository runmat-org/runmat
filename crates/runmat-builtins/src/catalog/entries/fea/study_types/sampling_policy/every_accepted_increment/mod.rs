use crate::fea_contract::{
    catalog_entry::{self, ConstructorEntryDefinition},
    study_types::integer::FEA_OBSERVATION_STRUCTURAL_INTEGER_AUDIT,
};
use crate::*;

mod documentation;

pub(super) const ENTRY: BuiltinCatalogEntry = catalog_entry::study_choice_entry(
    ConstructorEntryDefinition {
        provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
        name: "fea.SamplingPolicy.everyAcceptedIncrement",
        documentation: documentation::DOCUMENTATION,
        descriptor: &super::FEA_SAMPLING_POLICY_EVERY_ACCEPTED_INCREMENT_DESCRIPTOR,
        inference: super::inference::every_accepted_increment,
        integer_capabilities: &[],
        integer_audit: Some(&FEA_OBSERVATION_STRUCTURAL_INTEGER_AUDIT),
        filesystem_read: false,
        distributed: BuiltinDistributedPolicy::Unsupported,
    },
    &super::inference::EVERY_ACCEPTED_INCREMENT,
);
