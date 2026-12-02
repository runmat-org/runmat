use super::contracts::DLARRAY_CLASS_REGISTERED;
use super::*;
use runmat_types::MemberAccess;

static DLNETWORK_REGISTERED: crate::class_registry::ClassRegistration =
    crate::class_registry::ClassRegistration::new(runmat_types::standard::DL_NETWORK);
static SERIES_NETWORK_REGISTERED: crate::class_registry::ClassRegistration =
    crate::class_registry::ClassRegistration::new(runmat_types::standard::SERIES_NETWORK);
static DAG_NETWORK_REGISTERED: crate::class_registry::ClassRegistration =
    crate::class_registry::ClassRegistration::new(runmat_types::standard::DAG_NETWORK);

pub(in crate::builtins) fn ensure_dlarray_class_registered() {
    DLARRAY_CLASS_REGISTERED.ensure(|| {
        let methods =
            crate::class_registry::standard_runtime_methods(runmat_types::standard::DL_ARRAY);
        crate::class_registry::register_builtin_class(
            runmat_types::standard::DL_ARRAY,
            crate::class_registry::RuntimeClass {
                display: None,
                events: Default::default(),
                name: runmat_types::standard::DL_ARRAY.owned(),
                parent: None,
                properties: HashMap::new(),
                methods,
            },
        );
    });
}

pub(super) fn ensure_layer_class_registered(kind: runmat_builtins::DeepLearningLayerKind) {
    use runmat_builtins::DeepLearningLayerOption as O;
    use runmat_builtins::DeepLearningLayerStructuralProperty as P;
    use runmat_types::standard::LAYER_CLASS;
    fn property(name: &str, set_access: MemberAccess) -> crate::class_registry::RuntimeProperty {
        crate::class_registry::RuntimeProperty {
            display: None,
            name: name.into(),
            is_static: false,
            is_constant: false,
            is_dependent: false,
            get_access: if [
                P::WindowPolicy,
                P::AdditionAccumulator,
                P::HasBias,
                P::DenseBiasAfterDot,
                P::GroupedConvolutionInputOrder,
            ]
            .iter()
            .any(|property| name == property.canonical_name())
            {
                MemberAccess::Private
            } else {
                MemberAccess::Public
            },
            set_access,
            default_value: None,
        }
    }
    crate::class_registry::ClassRegistration::new(LAYER_CLASS).ensure(|| {
        crate::class_registry::register_abstract_builtin_class(
            LAYER_CLASS,
            crate::class_registry::RuntimeClass {
                display: None,
                name: LAYER_CLASS.owned(),
                parent: None,
                properties: ["Name", "Description"]
                    .into_iter()
                    .map(|name| (name.into(), property(name, MemberAccess::Public)))
                    .collect(),
                methods: HashMap::new(),
                events: Default::default(),
            },
        );
    });
    let identity = kind.class();
    crate::class_registry::ClassRegistration::new(identity).ensure(|| {
        let mut properties = HashMap::new();
        let mut add = |name: &str, set_access| {
            properties.insert(name.into(), property(name, set_access));
        };
        if kind == runmat_builtins::DeepLearningLayerKind::Gru {
            for name in [
                "InputSize",
                "HasStateInputs",
                "HasStateOutputs",
                "OutputMode",
                "ResetGateMode",
                "StateActivationFunction",
                "GateActivationFunction",
            ] {
                add(name, MemberAccess::Private);
            }
        }
        if kind == runmat_builtins::DeepLearningLayerKind::ImageInput {
            for option in [O::Normalization, O::SplitComplexInputs] {
                add(option.canonical_name(), MemberAccess::Private);
            }
            for option in [
                O::NormalizationDimension,
                O::Mean,
                O::StandardDeviation,
                O::Min,
                O::Max,
            ] {
                add(option.canonical_name(), MemberAccess::Public);
            }
        }
        if kind.is_spatial_convolution() {
            for option in [O::Stride, O::DilationFactor, O::PaddingValue] {
                add(option.canonical_name(), MemberAccess::Private);
            }
            if kind == runmat_builtins::DeepLearningLayerKind::Convolution2D {
                add(O::NumChannels.canonical_name(), MemberAccess::Private);
            }
            for option in [O::Weights, O::Bias] {
                add(option.canonical_name(), MemberAccess::Public);
            }
        }
        // Learnable parameters are public: a caller sets them on a layer
        // array before assembleNetwork (R2026a "Assemble Network from Layers").
        if kind == runmat_builtins::DeepLearningLayerKind::FullyConnected {
            for option in [O::Weights, O::Bias] {
                add(option.canonical_name(), MemberAccess::Public);
            }
        }
        // Classes of an output layer are set before assembleNetwork or after
        // an import (importONNXLayers "cLayer.Classes = ClassNames").
        if kind == runmat_builtins::DeepLearningLayerKind::ClassificationOutput {
            add("Classes", MemberAccess::Public);
        }
        if kind.recurrent_gate_count().is_some() {
            for option in [O::InputWeights, O::RecurrentWeights, O::Bias] {
                add(option.canonical_name(), MemberAccess::Public);
            }
        }
        if kind.is_spatial_pool() {
            add(O::Stride.canonical_name(), MemberAccess::Private);
            if kind == runmat_builtins::DeepLearningLayerKind::AveragePooling2D {
                add(O::PaddingValue.canonical_name(), MemberAccess::Private);
            }
        }
        for property in P::ALL
            .iter()
            .copied()
            .filter(|property| property.belongs_to(kind))
        {
            add(
                property.canonical_name(),
                // PReLU Alpha is learnable: the importKerasLayers example
                // assigns a per-channel Alpha after import.
                if property == P::Probability
                    || (property == P::Alpha
                        && kind == runmat_builtins::DeepLearningLayerKind::Prelu)
                {
                    MemberAccess::Public
                } else {
                    MemberAccess::Private
                },
            );
        }
        crate::class_registry::register_builtin_class(
            identity,
            crate::class_registry::RuntimeClass {
                display: None,
                name: identity.owned(),
                parent: Some(LAYER_CLASS.owned()),
                properties,
                methods: HashMap::new(),
                events: Default::default(),
            },
        );
    });
}

pub(in crate::builtins) fn ensure_layer_graph_class_registered() {
    let identity = runmat_types::standard::LAYER_GRAPH;
    crate::class_registry::ClassRegistration::new(identity).ensure(|| {
        crate::class_registry::register_builtin_class(
            identity,
            crate::class_registry::RuntimeClass {
                display: None,
                events: Default::default(),
                name: identity.owned(),
                parent: None,
                properties: [
                    "Layers",
                    "LayerNames",
                    "Connections",
                    "InputNames",
                    "OutputNames",
                ]
                .into_iter()
                .map(|name| {
                    (
                        name.into(),
                        crate::class_registry::RuntimeProperty {
                            display: None,
                            name: name.into(),
                            is_static: false,
                            is_constant: false,
                            is_dependent: false,
                            get_access: MemberAccess::Public,
                            set_access: MemberAccess::Private,
                            default_value: None,
                        },
                    )
                })
                .collect(),
                methods: HashMap::new(),
            },
        );
    });
}

pub(in crate::builtins) fn ensure_network_class_registered(
    identity: runmat_types::StaticClassIdentity,
) {
    let registration = if identity == runmat_types::standard::DL_NETWORK {
        &DLNETWORK_REGISTERED
    } else if identity == runmat_types::standard::SERIES_NETWORK {
        &SERIES_NETWORK_REGISTERED
    } else if identity == runmat_types::standard::DAG_NETWORK {
        &DAG_NETWORK_REGISTERED
    } else {
        return;
    };
    registration.ensure(|| {
        let mut properties = HashMap::new();
        for name in [
            "Layers",
            "LayerNames",
            "InputNames",
            "OutputNames",
            "Connections",
            "Initialized",
            "Initialize",
            "SupportedExecution",
            "TrainingInfo",
            "TrainingLoss",
            "TrainedWith",
        ] {
            properties.insert(
                name.into(),
                crate::class_registry::RuntimeProperty {
                    display: None,
                    name: name.into(),
                    is_static: false,
                    is_constant: false,
                    is_dependent: false,
                    get_access: MemberAccess::Public,
                    set_access: MemberAccess::Private,
                    default_value: None,
                },
            );
        }
        properties.insert(
            super::model::state_storage_property().into(),
            crate::class_registry::RuntimeProperty {
                display: None,
                name: super::model::state_storage_property().into(),
                is_static: false,
                is_constant: false,
                is_dependent: false,
                get_access: MemberAccess::Private,
                set_access: MemberAccess::Private,
                default_value: None,
            },
        );
        properties.insert(
            super::model::custom_layers::EXECUTION_LAYERS.into(),
            crate::class_registry::RuntimeProperty {
                display: None,
                name: super::model::custom_layers::EXECUTION_LAYERS.into(),
                is_static: false,
                is_constant: false,
                is_dependent: false,
                get_access: MemberAccess::Private,
                set_access: MemberAccess::Private,
                default_value: None,
            },
        );
        for name in ["Learnables", "State"] {
            properties.insert(
                name.into(),
                crate::class_registry::RuntimeProperty {
                    display: None,
                    name: name.into(),
                    is_static: false,
                    is_constant: false,
                    is_dependent: true,
                    get_access: MemberAccess::Public,
                    set_access: MemberAccess::Public,
                    default_value: None,
                },
            );
        }
        let mut methods = HashMap::new();
        for name in ["get.Learnables", "set.Learnables", "get.State", "set.State"] {
            methods.insert(
                name.into(),
                crate::class_registry::RuntimeMethod {
                    display: None,
                    name: name.into(),
                    is_static: false,
                    is_abstract: false,
                    is_sealed: false,
                    access: MemberAccess::Public,
                    function_name: name.into(),
                    implicit_class_argument: None,
                    role: runmat_types::ClassMethodRole::Ordinary,
                },
            );
        }
        crate::class_registry::register_builtin_class(
            identity,
            crate::class_registry::RuntimeClass {
                display: None,
                events: Default::default(),
                name: identity.owned(),
                parent: None,
                properties,
                methods,
            },
        );
    });
}
