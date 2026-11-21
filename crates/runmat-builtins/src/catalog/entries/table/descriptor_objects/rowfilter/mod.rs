mod descriptor;
mod documentation;
mod inference;
mod methods;

pub use descriptor::*;
pub const ROWFILTER_STANDARD_CLASS: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("matlab.io.RowFilter");
pub(super) use methods::METHODS as ROWFILTER_METHODS;

pub const ROWFILTER_ENTRY: crate::BuiltinCatalogEntry = {
    let mut entry = super::contract::entry(super::contract::Definition {
        provenance: crate::BuiltinCatalogProvenance::new(file!(), module_path!()),
        name: "rowfilter",
        category: "table",
        documentation: documentation::DOCUMENTATION,
        descriptor: &ROWFILTER_DESCRIPTOR,
        inference: inference::infer,
        extensions: &[],
        integer_capabilities: &[],
        integer_audit: Some(&ROWFILTER_INTEGER_AUDIT),
    });
    entry.contract.maturity = crate::BuiltinContractMaturity::Incomplete;
    entry.contract.purity = crate::BuiltinPurity::Impure;
    entry.contract.effects = &[
        runmat_types::EffectKind::FilesystemRead,
        runmat_types::EffectKind::MaySuspend,
        runmat_types::EffectKind::MayThrow,
    ];
    entry
};
