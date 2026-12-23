//! Input and result facts for coordinate frames and structural constraints.
use crate::fea_contract::{
    identities::{FEA_DISPLACEMENT_CLASS, FEA_POSITION_CLASS, FEA_ROTATION_CLASS},
    model_types::classes::*,
    policy_types::inference::{infer_policy, PolicyArg, PolicyCall},
};
use crate::*;
use runmat_types::{CallInference, CallRequest, EffectKind};

const AXES: &[PolicyArg] = &[
    PolicyArg::Text,
    PolicyArg::Typed(&[FEA_POSITION_CLASS]),
    PolicyArg::Typed(&[FEA_DIRECTION_CLASS]),
    PolicyArg::Typed(&[FEA_DIRECTION_CLASS]),
];

macro_rules! constructor {
    ($name:ident, $class:ident, $args:expr) => {
        pub(super) fn $name(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
            infer_policy(
                request,
                entry,
                &PolicyCall {
                    result: $class,
                    arguments: $args,
                },
            )
        }
    };
}

constructor!(cartesian, FEA_CARTESIAN_COORDINATE_FRAME_CLASS, AXES);
constructor!(cylindrical, FEA_CYLINDRICAL_COORDINATE_FRAME_CLASS, AXES);
constructor!(spherical, FEA_SPHERICAL_COORDINATE_FRAME_CLASS, AXES);
constructor!(global_frame, FEA_GLOBAL_COORDINATE_FRAME_CLASS, &[]);
constructor!(material_frame, FEA_MATERIAL_COORDINATE_FRAME_CLASS, &[]);
constructor!(element_frame, FEA_ELEMENT_COORDINATE_FRAME_CLASS, &[]);
constructor!(
    boundary_normal_tangent,
    FEA_BOUNDARY_NORMAL_TANGENT_FRAME_CLASS,
    &[]
);
constructor!(
    reference_point,
    FEA_REFERENCE_POINT_CLASS,
    &[PolicyArg::Text, PolicyArg::Typed(&[FEA_POSITION_CLASS])]
);
constructor!(translation, FEA_STRUCTURAL_TRANSLATION_DOF_CLASS, &[]);
constructor!(rotation, FEA_STRUCTURAL_ROTATION_DOF_CLASS, &[]);
constructor!(
    translation_value,
    FEA_STRUCTURAL_TRANSLATION_DOF_VALUE_CLASS,
    &[
        PolicyArg::Typed(&[FEA_STRUCTURAL_TRANSLATION_DOF_CLASS]),
        PolicyArg::Typed(&[FEA_DISPLACEMENT_CLASS])
    ]
);
constructor!(
    rotation_value,
    FEA_STRUCTURAL_ROTATION_DOF_VALUE_CLASS,
    &[
        PolicyArg::Typed(&[FEA_STRUCTURAL_ROTATION_DOF_CLASS]),
        PolicyArg::Typed(&[FEA_ROTATION_CLASS])
    ]
);

pub(super) const fn entry(
    provenance: BuiltinCatalogProvenance,
    name: &'static str,
    documentation: BuiltinDocumentation,
    descriptor: &'static BuiltinDescriptor,
    inference: fn(&CallRequest, &BuiltinCatalogEntry) -> CallInference,
) -> BuiltinCatalogEntry {
    let mut entry = crate::fea_contract::catalog_entry::entry(
        crate::fea_contract::catalog_entry::ConstructorEntryDefinition {
            provenance,
            name,
            documentation,
            descriptor,
            inference,
            integer_capabilities: &[],
            integer_audit: Some(&super::constraint_support::FEA_TYPED_CONSTRAINT_INTEGER_AUDIT),
            filesystem_read: false,
            distributed: BuiltinDistributedPolicy::Unsupported,
        },
    );
    // Registration and validation remain observable runtime effects.
    entry.contract.compatibility = BuiltinCompatibility::Matlab;
    entry.contract.async_behavior = BuiltinAsyncBehavior::MaySuspend;
    entry.contract.purity = BuiltinPurity::Impure;
    entry.contract.effects = &[
        EffectKind::MaySuspend,
        EffectKind::MayThrow,
        EffectKind::Unknown,
    ];
    entry
}
