use crate::fea_contract::catalog_entry::{self, ConstructorEntryDefinition};
use crate::*;

mod documentation;

pub(super) const ENTRY: BuiltinCatalogEntry =
    catalog_entry::IdentifierForm::model(&super::inference::STATIC_STEP, true).attach(
        catalog_entry::entry(ConstructorEntryDefinition {
            provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
            name: "fea.StructuralStep.static",
            documentation: documentation::DOCUMENTATION,
            descriptor: &super::FEA_STRUCTURAL_STEP_STATIC_STEP_DESCRIPTOR,
            inference: super::inference::static_step,
            integer_capabilities: &[],
            integer_audit: Some(&super::FEA_STRUCTURAL_STEP_INTEGER_AUDIT),
            filesystem_read: false,
            distributed: BuiltinDistributedPolicy::Unsupported,
        }),
    );
