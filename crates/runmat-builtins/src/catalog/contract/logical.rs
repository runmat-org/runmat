use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum LogicalInferenceRule {
    Elementwise(LogicalElementwiseRule),
    MetadataPredicate(MetadataPredicate),
    NumericClassification(NumericClassificationPredicate),
    Relational(RelationalOperator),
    ScalarReduction(ScalarLogicalReduction),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum LogicalElementwiseRule {
    Binary(LogicalBinaryOperator),
    Unary(LogicalUnaryOperator),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum LogicalBinaryOperator {
    And,
    Or,
    Xor,
}

impl LogicalBinaryOperator {
    pub const fn name(self) -> &'static str {
        match self {
            Self::And => "and",
            Self::Or => "or",
            Self::Xor => "xor",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum LogicalUnaryOperator {
    Not,
}

impl LogicalUnaryOperator {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Not => "not",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum RelationalOperator {
    Equal,
    NotEqual,
    LessThan,
    LessThanOrEqual,
    GreaterThan,
    GreaterThanOrEqual,
}

impl RelationalOperator {
    pub const fn is_equality(self) -> bool {
        matches!(self, Self::Equal | Self::NotEqual)
    }
    pub const fn name(self) -> &'static str {
        match self {
            Self::Equal => "eq",
            Self::NotEqual => "ne",
            Self::LessThan => "lt",
            Self::LessThanOrEqual => "le",
            Self::GreaterThan => "gt",
            Self::GreaterThanOrEqual => "ge",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum MetadataPredicate {
    Cell,
    CellString,
    GpuArray,
    Logical,
    Numeric,
    Real,
    Sparse,
    Struct,
    Character,
    String,
    Float,
    Integer,
    Object,
    Enumeration,
}

impl MetadataPredicate {
    pub(crate) const fn category(self) -> &'static str {
        match self {
            Self::Character
            | Self::String
            | Self::Float
            | Self::Integer
            | Self::Object
            | Self::Enumeration => "introspection",
            _ => "logical/tests",
        }
    }
    pub(crate) const fn purity(self) -> crate::BuiltinPurity {
        match self {
            Self::Character
            | Self::String
            | Self::Float
            | Self::Integer
            | Self::Object
            | Self::Enumeration => crate::BuiltinPurity::DeterministicReadOnly,
            _ => crate::BuiltinPurity::Pure,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum NumericClassificationPredicate {
    Finite,
    Infinite,
    Nan,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum ScalarLogicalReduction {
    AllFinite,
}

macro_rules! define_metadata_predicate_entry {
    (
        entry: $entry:ident,
        descriptor: $descriptor:ident,
        internal_error: $internal_error:ident,
        output_error: $output_error:ident,
        name: $name:literal,
        upper: $upper:literal,
        predicate: $predicate:expr,
        documentation: $documentation:expr,
        input_description: $input_description:literal,
        output_description: $output_description:literal,
        distributed: $distributed:expr,
        integer_capabilities: $integer_capabilities:expr,
        integer_audit: $integer_audit:expr
    ) => {
        const OUTPUTS: [crate::BuiltinParamDescriptor; 1] = [crate::BuiltinParamDescriptor {
            name: "tf",
            ty: crate::BuiltinParamType::LogicalArray,
            arity: crate::BuiltinParamArity::Required,
            default: None,
            description: $output_description,
        }];
        const INPUTS: [crate::BuiltinParamDescriptor; 1] = [crate::BuiltinParamDescriptor {
            name: "A",
            ty: crate::BuiltinParamType::Any,
            arity: crate::BuiltinParamArity::Required,
            default: None,
            description: $input_description,
        }];
        const SIGNATURES: [crate::BuiltinSignatureDescriptor; 1] =
            [crate::BuiltinSignatureDescriptor {
                label: concat!("tf = ", $name, "(A)"),
                inputs: &INPUTS,
                outputs: &OUTPUTS,
            }];

        pub const $internal_error: crate::BuiltinErrorDescriptor = crate::BuiltinErrorDescriptor {
            code: concat!("RM.", $upper, ".INTERNAL"),
            identifier: Some(concat!("RunMat:", $name, ":InternalError")),
            when: "Internal value or resident-handle metadata is contradictory.",
            message: concat!($name, ": internal error"),
        };
        pub const $output_error: crate::BuiltinErrorDescriptor = crate::BuiltinErrorDescriptor {
            code: concat!("RM.", $upper, ".TOO_MANY_OUTPUTS"),
            identifier: Some(concat!("RunMat:", $name, ":TooManyOutputs")),
            when: "More than one output is requested.",
            message: concat!($name, ": too many output arguments"),
        };
        const ERRORS: [crate::BuiltinErrorDescriptor; 2] = [$internal_error, $output_error];
        pub const $descriptor: crate::BuiltinDescriptor = crate::BuiltinDescriptor {
            signatures: &SIGNATURES,
            output_mode: crate::BuiltinOutputMode::Fixed,
            completion_policy: crate::BuiltinCompletionPolicy::Public,
            errors: &ERRORS,
        };

        const BINDINGS: [crate::BuiltinBindingDeclaration; 1] = crate::REQUIRED_DEFAULT_BINDING;
        const EFFECTS: [runmat_types::EffectKind; 1] = [runmat_types::EffectKind::MayThrow];
        pub const $entry: crate::BuiltinCatalogEntry = crate::BuiltinCatalogEntry {
            audience: crate::BuiltinCatalogAudience::Public,
            provenance: crate::BuiltinCatalogProvenance::new(file!(), module_path!()),
            identity: crate::BuiltinCatalogIdentity { name: $name },
            category: ($predicate).category(),
            documentation: $documentation,
            descriptor: &$descriptor,
            contract: crate::BuiltinContractDeclaration {
                maturity: crate::BuiltinContractMaturity::Complete,
                inference_rule: crate::BuiltinInferenceRule::Logical(
                    crate::LogicalInferenceRule::MetadataPredicate($predicate),
                ),
                compatibility: crate::BuiltinCompatibility::Matlab,
                async_behavior: crate::BuiltinAsyncBehavior::NeverSuspends,
                purity: ($predicate).purity(),
                semantic_kind: crate::BuiltinSemanticKind::General,
                workspace_effect: None,
                environment_effect: None,
                effects: &EFFECTS,
                capabilities: &[],
            },
            placement: crate::BuiltinPlacementContract {
                preparation: crate::BuiltinOperandPreparation::RuntimeOwned,
                portability: crate::BuiltinPortability::NativeAndWasm,
                accelerator: crate::BuiltinAcceleratorPolicy::Optional,
                residency: crate::BuiltinResidencyPolicy::Host,
                fusion: crate::BuiltinFusionPolicy::Boundary,
                distributed: $distributed,
            },
            link: crate::BuiltinLinkContract {
                reachability: crate::BuiltinReachability::Always,
                policy: crate::BuiltinLinkPolicy::PortableRuntime,
                execution_stack: runmat_types::ExecutionStackRequirement::Any,
                artifact_dependencies: &[],
            },
            bindings: &BINDINGS,
            extensions: &[],
            integer_capabilities: $integer_capabilities,
            integer_audit: $integer_audit,
            suppress_auto_output: false,
        };
    };
}

pub(crate) use define_metadata_predicate_entry;
