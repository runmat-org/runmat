mod contract;
mod documentation;
mod inference;

pub use contract::*;

pub const EIG_CATALOG_ENTRY: crate::BuiltinCatalogEntry =
    super::entry::factor_entry(super::entry::FactorEntrySpec {
        name: "eig",
        provenance: crate::BuiltinCatalogProvenance::new(file!(), module_path!()),
        documentation: documentation::DOCUMENTATION,
        descriptor: &EIG_DESCRIPTOR,
        inference: crate::IdentityInferenceRule::new(inference::infer),
        extensions: &EIG_EXTENSIONS,
        integer_capabilities: &EIG_INTEGER_CAPABILITIES,
        residency: crate::BuiltinResidencyPolicy::Dynamic,
        maturity: crate::BuiltinContractMaturity::Complete,
    });

pub(super) const ENTRIES: &[&crate::BuiltinCatalogEntry] = &[&EIG_CATALOG_ENTRY];

#[derive(Clone, Copy)]
pub struct EigOptions {
    pub balance: bool,
    pub vector_output: bool,
}

impl Default for EigOptions {
    fn default() -> Self {
        Self {
            balance: true,
            vector_output: false,
        }
    }
}

impl EigOptions {
    /// Apply selectors in source order. Return whether this selector fixes the
    /// output shape, even if a preceding selector was unknown at check time.
    pub fn apply(&mut self, text: &str) -> Option<bool> {
        use crate::FactorOption;
        let option = FactorOption::parse(text)?;
        match option {
            FactorOption::Balance => self.balance = true,
            FactorOption::NoBalance => self.balance = false,
            FactorOption::Vector => self.vector_output = true,
            FactorOption::Matrix => self.vector_output = false,
            _ => return None,
        }
        Some(matches!(
            option,
            FactorOption::Vector | FactorOption::Matrix
        ))
    }
}
