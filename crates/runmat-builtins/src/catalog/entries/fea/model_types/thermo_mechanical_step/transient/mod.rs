use crate::fea_contract::catalog_entry::{self, ConstructorEntryDefinition};
use crate::*;

mod documentation;

pub(super) const ENTRY: BuiltinCatalogEntry =
    catalog_entry::IdentifierForm::model(&super::inference::TRANSIENT, true).attach(
        catalog_entry::entry(ConstructorEntryDefinition {
            provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
            name: "fea.ThermoMechanicalStep.transient",
            documentation: documentation::DOCUMENTATION,
            descriptor: &super::FEA_THERMO_MECHANICAL_STEP_TRANSIENT_DESCRIPTOR,
            inference: super::inference::transient,
            integer_capabilities: &[],
            integer_audit: Some(&super::FEA_THERMO_MECHANICAL_STEP_INTEGER_AUDIT),
            filesystem_read: false,
            distributed: BuiltinDistributedPolicy::Unsupported,
        }),
    );
