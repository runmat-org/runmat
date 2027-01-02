use crate::fea_contract::catalog_entry::{self, ConstructorEntryDefinition};
use crate::*;

mod documentation;

pub(super) const ENTRY: BuiltinCatalogEntry =
    catalog_entry::IdentifierForm::model(&super::inference::HARMONIC, true).attach(
        catalog_entry::entry(ConstructorEntryDefinition {
            provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
            name: "fea.ElectromagneticStep.harmonic",
            documentation: documentation::DOCUMENTATION,
            descriptor: &super::FEA_ELECTROMAGNETIC_STEP_HARMONIC_DESCRIPTOR,
            inference: super::inference::harmonic,
            integer_capabilities: &[],
            integer_audit: Some(&super::FEA_ELECTROMAGNETIC_STEP_INTEGER_AUDIT),
            filesystem_read: false,
            distributed: BuiltinDistributedPolicy::Unsupported,
        }),
    );
