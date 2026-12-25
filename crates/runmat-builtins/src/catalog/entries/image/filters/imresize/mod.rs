mod documentation;

use crate::*;
use runmat_types::{
    CallInference, CallRequest, DynamicReason, EffectKind, ExecutionStackRequirement, ValueFact,
};

const IMAGE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "A",
    ty: BuiltinParamType::NumericArray,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Image: M-by-N, M-by-N-by-C or more pages; numeric or logical.",
};
const SCALE: [BuiltinParamDescriptor; 4] = [
    IMAGE,
    BuiltinParamDescriptor {
        name: "scale",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Positive scale factor, or [numrows numcols] with at most one NaN.",
    },
    BuiltinParamDescriptor {
        name: "method",
        ty: BuiltinParamType::StringScalar,
        arity: BuiltinParamArity::Optional,
        default: Some("\"bicubic\""),
        description: "nearest, bilinear or bicubic.",
    },
    BuiltinParamDescriptor {
        name: "options",
        ty: BuiltinParamType::NameValuePairs,
        arity: BuiltinParamArity::Variadic,
        default: None,
        description: "Method, Antialiasing, Scale or OutputSize.",
    },
];
const OUTPUT: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "B",
    ty: BuiltinParamType::NumericArray,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Resized image of the class of A.",
}];
const SIGNATURES: [BuiltinSignatureDescriptor; 2] = [
    BuiltinSignatureDescriptor {
        label: "B = imresize(A, Name=Value)",
        inputs: &[
            IMAGE,
            BuiltinParamDescriptor {
                name: "name",
                ty: BuiltinParamType::StringScalar,
                arity: BuiltinParamArity::Required,
                default: None,
                description: "First option name.",
            },
            BuiltinParamDescriptor {
                name: "value",
                ty: BuiltinParamType::Any,
                arity: BuiltinParamArity::Required,
                default: None,
                description: "First option value.",
            },
            SCALE[3],
        ],
        outputs: &OUTPUT,
    },
    BuiltinSignatureDescriptor {
        label: "B = imresize(A, scale_or_size, method, Name=Value)",
        inputs: &SCALE,
        outputs: &OUTPUT,
    },
];
pub const IMRESIZE_ERROR_INVALID_INPUT: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.IMRESIZE.INVALID_INPUT",
    identifier: Some("RunMat:imresize:InvalidInput"),
    when: "The image, size, method or a Name-Value argument is invalid or unsupported.",
    message: "imresize: invalid input",
};
const ERRORS: [BuiltinErrorDescriptor; 1] = [IMRESIZE_ERROR_INVALID_INPUT];
pub const IMRESIZE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &ERRORS,
};

const INTEGER_INPUTS: [BuiltinIntegerInputCapability; 1] = [BuiltinIntegerInputCapability {
    name: "A",
    classes: &crate::ALL_INTEGER_CLASSES,
    availability: BuiltinIntegerInputAvailability::Documented,
    scalar_double: BuiltinIntegerScalarDoubleRule::NotApplicable,
    notes: "Integer images are resampled in binary64 and converted back to their class (round to nearest, saturate).",
}];
pub const IMRESIZE_INTEGER_CAPABILITIES: [BuiltinIntegerCapabilityDescriptor; 1] =
    [BuiltinIntegerCapabilityDescriptor {
        form: "B = imresize(integer_A, scale_or_size, ...)",
        inputs: &INTEGER_INPUTS,
        computation_domain: BuiltinIntegerComputationDomain::FloatingPoint,
        output_class: BuiltinIntegerOutputClassRule::PreserveInput,
        overflow: BuiltinIntegerOverflowRule::Saturate,
        backend: BuiltinIntegerBackendRule::GatherFallback,
        overload: BuiltinIntegerOverloadKind::Multiple,
        notes: "Host resampling in binary64; the result rounds and saturates to the input class.",
    }];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResizeMethod {
    Nearest,
    Bilinear,
    Bicubic,
}

impl ResizeMethod {
    pub fn parse(text: &str) -> Option<Self> {
        match text.to_ascii_lowercase().as_str() {
            "nearest" => Some(Self::Nearest),
            "bilinear" => Some(Self::Bilinear),
            "bicubic" => Some(Self::Bicubic),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ResizeOption {
    Method,
    Antialiasing,
    Target,
}

impl ResizeOption {
    pub fn bind(
        count: usize,
        mut key: impl FnMut(usize) -> Option<String>,
    ) -> Result<Vec<(Self, usize)>, String> {
        let names = SCALE[3]
            .pair_offsets(count)
            .ok_or_else(|| "expected complete name-value pairs".to_string())?;
        let mut plan = Vec::with_capacity(count / 2);
        for i in names {
            let Some(name) = key(i) else { continue };
            let kind = match name.to_ascii_lowercase().as_str() {
                "scale" | "outputsize" => Self::Target,
                "method" => Self::Method,
                "antialiasing" => Self::Antialiasing,
                _ => return Err(format!("unknown option '{name}'")),
            };
            plan.push((kind, i + 1));
        }
        Ok(plan)
    }
}

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    use runmat_types::{ShapeFact, ValueKindFact};
    let mut diagnostics = Vec::new();
    let mut output = ValueFact::unknown(DynamicReason::RuntimeValue);
    let mut target = None;
    if !entry
        .descriptor
        .accepts_input_count(request.arguments.len())
    {
        diagnostics.push(crate::catalog::inference::argument_error(
            "RM-CATALOG-IMRESIZE-ARITY",
            "imresize requires an image and a scale or size",
            request.arguments.len().saturating_sub(1),
        ));
    } else {
        let literal = |i| request.literals.literal_string_at(i);
        let n = request.arguments.len();
        let method = |name: &str| ResizeMethod::parse(name).is_some();
        let prefix = match literal(1) {
            Some(s) if method(&s) => Some(2),
            Some(_) => Some(1),
            None if matches!(
                request.arguments[1].kind,
                runmat_types::ValueKindFact::Numeric(_)
            ) =>
            {
                if let Some(s) = literal(2) {
                    Some(if method(&s) { 3 } else { 2 })
                } else if n == 2 {
                    Some(2)
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some(start) = prefix {
            match ResizeOption::bind(n - start, |i| literal(start + i)) {
                Err(message) => diagnostics.push(crate::catalog::argument_error(
                    "RM-IMRESIZE-OPTIONS",
                    message,
                    start,
                )),
                Ok(plan)
                    if literal(1).is_some()
                        && !plan.iter().any(|(k, _)| *k == ResizeOption::Target)
                        && (start..n).step_by(2).all(|i| literal(i).is_some()) =>
                {
                    diagnostics.push(crate::catalog::argument_error(
                        "RM-IMRESIZE-TARGET",
                        "expected Scale or OutputSize",
                        1,
                    ))
                }
                Ok(plan) => {
                    let complete = plan.len() == (n - start) / 2;
                    if complete && literal(1).is_none() {
                        target = Some(1);
                    }
                    for (kind, offset) in plan {
                        let i = start + offset;
                        if complete && kind == ResizeOption::Target {
                            target = Some(i);
                        }
                        if kind == ResizeOption::Method && literal(i).is_some_and(|s| !method(&s)) {
                            diagnostics.push(crate::catalog::argument_error(
                                "RM-IMRESIZE-METHOD",
                                "expected nearest, bilinear or bicubic",
                                i,
                            ));
                        }
                    }
                }
            }
        }
    }
    if let Some(image) = request.arguments.first() {
        if matches!(
            image.kind,
            ValueKindFact::Logical | ValueKindFact::Numeric(_)
        ) {
            output.kind = image.kind.clone();
        }
        if let Some(mut dims) = image.shape.known_dims().filter(|d| d.len() >= 2) {
            if let Some(scale) = target.and_then(|i| request.literals.numeric_at(i)) {
                if scale.is_finite() && scale > 0.0 {
                    for d in &mut dims[..2] {
                        *d = d.map(|n| (n as f64 * scale).ceil() as usize);
                    }
                } else {
                    diagnostics.push(crate::catalog::argument_error(
                        "RM-IMRESIZE-SCALE",
                        "scale must be positive and finite",
                        target.unwrap_or(1),
                    ));
                    dims[..2].fill(None);
                }
            } else if let Some(size) = target
                .and_then(|i| request.literals.numeric_vector_at(i))
                .filter(|v| v.len() == 2)
            {
                dims[..2].copy_from_slice(&size);
            } else {
                dims[..2].fill(None);
            }
            output.shape = ShapeFact::from(dims);
        }
    }
    crate::catalog::inference::finish_fixed(entry, request, output, diagnostics)
}

pub const IMRESIZE_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "imresize" },
    category: "image/filters",
    documentation: documentation::DOCUMENTATION,
    descriptor: &IMRESIZE_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
            infer as fn(&CallRequest, &BuiltinCatalogEntry) -> CallInference,
        )),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Pure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[EffectKind::MaySuspend, EffectKind::MayThrow],
        capabilities: &[],
    },
    placement: BuiltinPlacementContract {
        preparation: BuiltinOperandPreparation::RuntimeOwned,
        portability: BuiltinPortability::NativeAndWasm,
        accelerator: BuiltinAcceleratorPolicy::Optional,
        residency: BuiltinResidencyPolicy::Dynamic,
        fusion: BuiltinFusionPolicy::Boundary,
        distributed: BuiltinDistributedPolicy::MaterializeArguments,
    },
    link: BuiltinLinkContract {
        reachability: BuiltinReachability::Always,
        policy: BuiltinLinkPolicy::PortableRuntime,
        execution_stack: ExecutionStackRequirement::Any,
        artifact_dependencies: &[],
    },
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &IMRESIZE_INTEGER_CAPABILITIES,
    integer_audit: None,
    suppress_auto_output: false,
};

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[&IMRESIZE_CATALOG_ENTRY];
