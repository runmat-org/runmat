use crate::fea_contract::{
    catalog_entry::{self, ConstructorEntryDefinition},
    study_types::integer::FEA_OBSERVATION_STRUCTURAL_INTEGER_AUDIT,
};
use crate::*;

mod documentation;

pub(super) const ENTRY: BuiltinCatalogEntry = catalog_entry::IdentifierForm::target(
    &super::inference::CONSTRAINT,
)
.attach(catalog_entry::entry(ConstructorEntryDefinition {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    name: "fea.ObservationTarget.constraint",
    documentation: documentation::DOCUMENTATION,
    descriptor: &super::FEA_OBSERVATION_TARGET_CONSTRAINT_DESCRIPTOR,
    inference: super::inference::constraint,
    integer_capabilities: &[],
    integer_audit: Some(&FEA_OBSERVATION_STRUCTURAL_INTEGER_AUDIT),
    filesystem_read: false,
    distributed: BuiltinDistributedPolicy::Unsupported,
}));
