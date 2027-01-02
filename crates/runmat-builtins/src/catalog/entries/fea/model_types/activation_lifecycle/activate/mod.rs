use crate::fea_contract::catalog_entry::{self, ConstructorEntryDefinition};
use crate::*;

mod documentation;

pub(super) const ENTRY: BuiltinCatalogEntry = catalog_entry::model_choice_entry(
    ConstructorEntryDefinition {
        provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
        name: "fea.ActivationLifecycle.activate",
        documentation: documentation::DOCUMENTATION,
        descriptor: &super::FEA_ACTIVATION_LIFECYCLE_ACTIVATE_DESCRIPTOR,
        inference: super::inference::activate,
        integer_capabilities: &[],
        integer_audit: Some(&super::FEA_ACTIVATION_LIFECYCLE_INTEGER_AUDIT),
        filesystem_read: false,
        distributed: BuiltinDistributedPolicy::Unsupported,
    },
    &super::inference::ACTIVATE,
);
