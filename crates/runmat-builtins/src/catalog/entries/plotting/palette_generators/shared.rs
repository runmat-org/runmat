//! Shared, value-independent facts for the named RGB palette generators.

use crate::{
    catalog::inference::{argument_error, finish_fixed_outputs},
    *,
};
use runmat_types::*;

pub const MAX_PALETTE_LENGTH: usize = 1_000_000;

pub(super) const INPUTS_NONE: [BuiltinParamDescriptor; 0] = [];
pub(super) const INPUTS_LENGTH: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "m",
    ty: BuiltinParamType::NumericScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description:
        "Nonnegative integral number of RGB rows; defaults to the current colormap length.",
}];
pub(super) const OUTPUTS: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "c",
    ty: BuiltinParamType::NumericArray,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Host double m-by-3 RGB matrix with entries in [0,1].",
}];
pub const PALETTE_INVALID_ARGUMENT: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.COLORMAP_ARRAY.INVALID_ARGUMENT",
    identifier: Some("RunMat:colormapArray:InvalidArgument"),
    when: "The length is not a host real numeric scalar containing a nonnegative integer, or exceeds the existing allocation guard.",
    message: "colormap array: invalid argument",
};
pub(super) const ERRORS: [BuiltinErrorDescriptor; 1] = [PALETTE_INVALID_ARGUMENT];

pub(super) const LENGTH_INTEGER_INPUTS: [BuiltinIntegerInputCapability; 1] =
    [BuiltinIntegerInputCapability {
        name: "m",
        classes: &ALL_INTEGER_CLASSES,
        availability: BuiltinIntegerInputAvailability::Documented,
        scalar_double: BuiltinIntegerScalarDoubleRule::Allowed,
        notes: "All eight host integer classes are read exactly as a structural row count. Resident controls are rejected without provider access.",
    }];

pub(super) const EXTENSION_LENGTH_INTEGER_INPUTS: [BuiltinIntegerInputCapability; 1] =
    [BuiltinIntegerInputCapability {
        name: "m",
        classes: &ALL_INTEGER_CLASSES,
        availability: BuiltinIntegerInputAvailability::RunMatOnly,
        scalar_double: BuiltinIntegerScalarDoubleRule::Allowed,
        notes: "The RunMat-only palette accepts all eight exact host integer row-count classes; no MATLAB builtin compatibility is claimed.",
    }];
/// The checker may know the input class before the number of rows is known.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PaletteLength {
    Current,
    Unknown,
    Exact(usize),
}

#[derive(Clone, Copy)]
pub enum PaletteScalar {
    Real(f64),
    Integer(i128),
}

#[derive(Clone, Copy, Debug)]
pub enum PaletteError {
    Counts,
    Type,
    Range,
}

impl PaletteError {
    pub fn message(self) -> &'static str {
        match self {
            Self::Counts => "expected zero or one input and at most one output",
            Self::Type => "colormap length must be a host real numeric scalar",
            Self::Range => {
                "colormap length must be a nonnegative integer within the allocation guard"
            }
        }
    }
}

pub fn bind_palette(
    descriptor: &BuiltinDescriptor,
    inputs: usize,
    outputs: usize,
    argument: Option<(&ValueFact, Option<PaletteScalar>)>,
) -> Result<PaletteLength, PaletteError> {
    let form = descriptor
        .positional_form(inputs, outputs)
        .ok_or(PaletteError::Counts)?;
    match (form.inputs, argument) {
        ([], None) => Ok(PaletteLength::Current),
        ([control], Some((fact, value))) if control.ty == BuiltinParamType::NumericScalar => {
            let invalid_kind = match fact.kind {
                ValueKindFact::Numeric(numeric) => numeric.domain == NumericDomain::Complex,
                ValueKindFact::Unknown => false,
                _ => true,
            };
            if invalid_kind
                || fact.shape.element_count().is_some_and(|n| n != 1)
                || matches!(fact.storage, StorageFact::Sparse)
                || matches!(
                    fact.residency,
                    ResidencyFact::Device { .. } | ResidencyFact::Remote { .. }
                )
            {
                return Err(PaletteError::Type);
            }
            match value {
                None => Ok(PaletteLength::Unknown),
                Some(PaletteScalar::Integer(n))
                    if (0..=MAX_PALETTE_LENGTH as i128).contains(&n) =>
                {
                    Ok(PaletteLength::Exact(n as usize))
                }
                Some(PaletteScalar::Real(n))
                    if (0.0..=MAX_PALETTE_LENGTH as f64).contains(&n) && n.fract() == 0.0 =>
                {
                    Ok(PaletteLength::Exact(n as usize))
                }
                _ => Err(PaletteError::Range),
            }
        }
        _ => Err(PaletteError::Counts),
    }
}

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let value = request
        .literals
        .literal_args
        .first()
        .and_then(|literal| match literal {
            LiteralValue::Number(value) => Some(PaletteScalar::Real(*value)),
            LiteralValue::Real { text, .. } => text.parse().ok().map(PaletteScalar::Real),
            LiteralValue::Integer { .. } => {
                literal.integer_value_i128().map(PaletteScalar::Integer)
            }
            _ => None,
        });
    let mut diagnostics = Vec::new();
    let selected = bind_palette(
        entry.descriptor,
        request.arguments.len(),
        request.outputs.requested.known_count().unwrap_or(1),
        request.arguments.first().map(|arg| (arg, value)),
    );
    let rows = match selected {
        Ok(PaletteLength::Exact(n)) => Some(n),
        Ok(_) => None,
        Err(error) => {
            let code = match error {
                PaletteError::Counts => "RM-CATALOG-PALETTE-ARITY",
                PaletteError::Type => "RM-CATALOG-PALETTE-LENGTH",
                PaletteError::Range => "RM-CATALOG-PALETTE-LENGTH-RANGE",
            };
            diagnostics.push(argument_error(
                code,
                error.message(),
                request.arguments.len().saturating_sub(1),
            ));
            None
        }
    };
    let output = ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        }),
        ShapeFact::from(vec![rows, Some(3)]),
        StorageFact::Dense,
    );
    let mut result = finish_fixed_outputs(entry, request, vec![output], diagnostics);
    if !request.arguments.is_empty() {
        // Only the omitted-length form observes selected graphics state.
        result.effects.0.remove(&EffectKind::EnvironmentRead);
    }
    result
}

// Each palette owns its documentation and provenance. The default and
// explicit length signatures differ only in the name of the palette.
macro_rules! declare_palette {
    ($entry:ident, $name:literal, $compat:ident, $classes:ident, $docs:expr) => {
        use super::shared;
        use crate::*;
        const SIGNATURES: [BuiltinSignatureDescriptor; 2] = [
            BuiltinSignatureDescriptor {
                label: concat!("c = ", $name, "()"),
                inputs: &shared::INPUTS_NONE,
                outputs: &shared::OUTPUTS,
            },
            BuiltinSignatureDescriptor {
                label: concat!("c = ", $name, "(m)"),
                inputs: &shared::INPUTS_LENGTH,
                outputs: &shared::OUTPUTS,
            },
        ];

        const DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
            signatures: &SIGNATURES,
            output_mode: BuiltinOutputMode::Fixed,
            completion_policy: BuiltinCompletionPolicy::Public,
            errors: &shared::ERRORS,
        };

        const INTEGER_CAPABILITIES: [BuiltinIntegerCapabilityDescriptor; 1] =
            [BuiltinIntegerCapabilityDescriptor {
                form: concat!("c = ", $name, "(integer_m)"),
                inputs: &shared::$classes,
                computation_domain: BuiltinIntegerComputationDomain::Structural,
                output_class: BuiltinIntegerOutputClassRule::Double,
                overflow: BuiltinIntegerOverflowRule::NotApplicable,
                backend: BuiltinIntegerBackendRule::HostOnly,
                overload: BuiltinIntegerOverloadKind::StructuralParameter,
                notes: "An exact host integer row count is range-checked before RGB generation; output remains host double.",
            }];

        pub const $entry: BuiltinCatalogEntry = BuiltinCatalogEntry {
            audience: crate::BuiltinCatalogAudience::Public,
            provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
            identity: BuiltinCatalogIdentity { name: $name },
            category: "plotting",
            documentation: $docs,
            descriptor: &DESCRIPTOR,
            contract: BuiltinContractDeclaration {
                maturity: BuiltinContractMaturity::Complete,
                inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
                    shared::infer,
                )),
                compatibility: BuiltinCompatibility::$compat,
                async_behavior: BuiltinAsyncBehavior::NeverSuspends,
                purity: BuiltinPurity::DeterministicReadOnly,
                semantic_kind: BuiltinSemanticKind::General,
                workspace_effect: None,
                environment_effect: None,
                effects: &[
                    runmat_types::EffectKind::EnvironmentRead,
                    runmat_types::EffectKind::MayThrow,
                ],
                capabilities: &[],
            },
            placement: BuiltinPlacementContract {
                preparation: BuiltinOperandPreparation::RuntimeOwned,
                portability: BuiltinPortability::NativeAndWasm,
                accelerator: BuiltinAcceleratorPolicy::Forbidden,
                residency: BuiltinResidencyPolicy::Host,
                fusion: BuiltinFusionPolicy::Boundary,
                distributed: BuiltinDistributedPolicy::Unsupported,
            },
            link: BuiltinLinkContract {
                reachability: BuiltinReachability::Always,
                policy: BuiltinLinkPolicy::PortableRuntime,
                execution_stack: runmat_types::ExecutionStackRequirement::Any,
                artifact_dependencies: &[],
            },
            bindings: &REQUIRED_DEFAULT_BINDING,
            extensions: &[],
            integer_capabilities: &INTEGER_CAPABILITIES,
            integer_audit: None,
            suppress_auto_output: false,
        };
    };
}
pub(super) use declare_palette;
