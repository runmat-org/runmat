use super::PARQUET_DATASTORE_TOO_MANY_OUTPUTS as TOO_MANY_OUTPUTS;
use crate::*;
use runmat_types::{CallInference, CallRequest, EffectKind, ValueFact, ValueKindFact};

const RECEIVER: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "ds",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "The exact selected native Parquet datastore handle.",
};
const AVAILABLE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "tf",
    ty: BuiltinParamType::LogicalArray,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "True if the original selection has another physical read unit.",
};
const DATA: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "data",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description:
        "Table or timetable from the next row group, file, or unfiltered numeric row window.",
};
const DOC: BuiltinDocumentation = BuiltinDocumentation {
    title: None,
    slug: None,
    examples: &[],
    example_exemption: Some("The native cursor fixture supplies exact immutable Parquet inputs."),
    ..super::documentation::DOCUMENTATION
};

pub const PARQUET_DATASTORE_READ_ENTRY: BuiltinCatalogEntry = {
    let mut entry = method(
        "parquetDatastore.read",
        &BuiltinDescriptor {
            signatures: &[BuiltinSignatureDescriptor {
                label: "data = read(ds)",
                inputs: &[RECEIVER],
                outputs: &[DATA],
            }],
            output_mode: BuiltinOutputMode::Fixed,
            completion_policy: BuiltinCompletionPolicy::MethodOnly,
            errors: &[TOO_MANY_OUTPUTS],
        },
        infer_read,
        &[
            EffectKind::EnvironmentRead,
            EffectKind::EnvironmentWrite,
            EffectKind::FilesystemRead,
            EffectKind::MaySuspend,
            EffectKind::MayThrow,
        ],
    );
    entry.contract.maturity = BuiltinContractMaturity::Incomplete;
    entry
};

pub const PARQUET_DATASTORE_READALL_ENTRY: BuiltinCatalogEntry = {
    let mut entry = method(
        "parquetDatastore.readall",
        &BuiltinDescriptor {
            completion_policy: BuiltinCompletionPolicy::MethodOnly,
            ..super::super::readall::READALL_DESCRIPTOR
        },
        infer_read,
        super::super::readall::READALL_EFFECTS,
    );
    entry.contract.maturity = BuiltinContractMaturity::Incomplete;
    entry
};

pub const PARQUET_DATASTORE_HASDATA_ENTRY: BuiltinCatalogEntry = method(
    "parquetDatastore.hasdata",
    &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "tf = hasdata(ds)",
            inputs: &[RECEIVER],
            outputs: &[AVAILABLE],
        }],
        output_mode: BuiltinOutputMode::Fixed,
        completion_policy: BuiltinCompletionPolicy::MethodOnly,
        errors: &[TOO_MANY_OUTPUTS],
    },
    infer_hasdata,
    &[
        EffectKind::EnvironmentRead,
        EffectKind::EnvironmentWrite,
        EffectKind::FilesystemRead,
        EffectKind::MaySuspend,
        EffectKind::MayThrow,
    ],
);

pub const PARQUET_DATASTORE_PREVIEW_ENTRY: BuiltinCatalogEntry = {
    let mut entry = method(
        "parquetDatastore.preview",
        &BuiltinDescriptor {
            signatures: &[BuiltinSignatureDescriptor {
                label: "data = preview(ds)",
                inputs: &[RECEIVER],
                outputs: &[BuiltinParamDescriptor {
                    description:
                        "The first eight matching rows as a table, without advancing the cursor.",
                    ..DATA
                }],
            }],
            output_mode: BuiltinOutputMode::Fixed,
            completion_policy: BuiltinCompletionPolicy::MethodOnly,
            errors: &[TOO_MANY_OUTPUTS],
        },
        infer_read,
        &[
            EffectKind::EnvironmentRead,
            EffectKind::EnvironmentWrite,
            EffectKind::FilesystemRead,
            EffectKind::MaySuspend,
            EffectKind::MayThrow,
        ],
    );
    entry.contract.maturity = BuiltinContractMaturity::Incomplete;
    entry
};

pub const PARQUET_DATASTORE_RESET_ENTRY: BuiltinCatalogEntry = {
    let mut entry = method(
        "parquetDatastore.reset",
        &BuiltinDescriptor {
            signatures: &[BuiltinSignatureDescriptor {
                label: "reset(ds)",
                inputs: &[RECEIVER],
                outputs: &[],
            }],
            output_mode: BuiltinOutputMode::Fixed,
            completion_policy: BuiltinCompletionPolicy::MethodOnly,
            errors: &[TOO_MANY_OUTPUTS],
        },
        infer_reset,
        &[EffectKind::EnvironmentWrite, EffectKind::MayThrow],
    );
    // Reset updates the cursor in one poll; it does not read a Parquet batch.
    entry.contract.async_behavior = BuiltinAsyncBehavior::NeverSuspends;
    entry
};

const fn method(
    name: &'static str,
    descriptor: &'static BuiltinDescriptor,
    inference: fn(&CallRequest, &BuiltinCatalogEntry) -> CallInference,
    effects: &'static [EffectKind],
) -> BuiltinCatalogEntry {
    let mut entry = super::super::contract::entry(super::super::contract::Definition {
        provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
        name,
        category: "io/tabular",
        documentation: DOC,
        descriptor,
        inference,
        extensions: &[],
        integer_capabilities: &[],
        integer_audit: Some(&BuiltinIntegerAuditDescriptor {
            kind: BuiltinIntegerAuditKind::NotApplicable,
            canonical_builtin: None,
            notes: "These methods accept a datastore receiver. Reads preserve the physical numeric classes of selected columns.",
        }),
    });
    entry.contract.purity = BuiltinPurity::Impure;
    entry.contract.effects = effects;
    entry.placement.portability = BuiltinPortability::NativeAndWasm;
    entry
}

fn infer_hasdata(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    crate::catalog::inference::finish_positional(
        entry,
        request,
        ValueFact::scalar(ValueKindFact::Logical),
    )
}

fn infer_reset(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    crate::catalog::inference::finish_positional(
        entry,
        request,
        ValueFact::unknown(runmat_types::DynamicReason::RuntimeValue),
    )
}

fn infer_read(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    crate::catalog::inference::finish_positional(
        entry,
        request,
        ValueFact::unknown(runmat_types::DynamicReason::RuntimeValue),
    )
}
