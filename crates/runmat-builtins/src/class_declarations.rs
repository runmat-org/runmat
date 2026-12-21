use runmat_types::{
    standard, BuiltinId, CallableIdentity, ClassIdentity, ClassKind, ExternalClassDeclaration,
    ExternalMethodDeclaration, ExternalPropertyDeclaration, MemberAccess, MethodAttributes,
    PropertyAttributes, QualifiedName, StaticClassIdentity, StaticMethodName, SymbolName,
};

mod arrays;
mod tabular;
pub use tabular::DATASTORE_METHODS;
mod equation_problem;
mod layers;
mod optim_warm_start;
mod optimization_exitflag;
mod optimization_model;
mod optimization_problem;
mod optimization_variable;
pub use arrays::{
    standard_array_method_candidate, CALENDAR_DAYS_PROPERTY, CALENDAR_METHOD_PROPERTY,
    CALENDAR_MONTHS_PROPERTY, CALENDAR_SECONDS_PROPERTY, DATETIME_SERIAL_PROPERTY,
    DICTIONARY_OBJECT_FUNCTIONS, DLARRAY_DATA_PROPERTY, DURATION_DAYS_PROPERTY,
};
pub use layers::*;

/// Borrow the immutable shape protocol without rebuilding class/member
/// declarations on each runtime structural query.
pub fn standard_class_array_shape(
    identity: &ClassIdentity,
) -> Option<&'static runmat_types::ClassArrayShape> {
    arrays::shape(identity)
}

/// Return immutable standard-library class metadata used during composition.
/// Mutable runtime registrations and static property values are intentionally
/// not visible through this interface.
pub fn standard_class_declaration(identity: &ClassIdentity) -> Option<ExternalClassDeclaration> {
    #[cfg(not(target_arch = "wasm32"))]
    if identity.is(standard::BUILD_PLAN) {
        return Some(ExternalClassDeclaration {
            name: identity.qualified_name(),
            parent: None,
            kind: ClassKind::Value,
            is_sealed: false,
            is_abstract: false,
            properties: ["RootFolder", "DefaultTasks", "Tasks", "Project"]
                .into_iter()
                .map(|name| ExternalPropertyDeclaration {
                    name: name.into(),
                    attributes: PropertyAttributes {
                        set_access: if name == "DefaultTasks" {
                            MemberAccess::Public
                        } else {
                            MemberAccess::Private
                        },
                        ..Default::default()
                    },
                })
                .collect(),
            methods: ["load", "run", "files", "plot", "subsref", "subsasgn"]
                .into_iter()
                .map(|method| ExternalMethodDeclaration {
                    name: method.into(),
                    is_static: method == "load",
                    attributes: MethodAttributes {
                        is_sealed: true,
                        ..Default::default()
                    },
                    callable: CallableIdentity::Builtin(BuiltinId(format!(
                        "matlab.buildtool.Plan.{method}"
                    ))),
                    implicit_class_argument: None,
                })
                .collect(),
            array_shape: None,
        });
    }
    if identity.is(standard::BUILD_FILE_COLLECTION) {
        // The patterns and root folder are the collection's private state;
        // `paths` expands them through the selected filesystem on each call.
        // File and Glob (one element per path) derive from it.
        return Some(ExternalClassDeclaration {
            name: identity.qualified_name(),
            parent: None,
            kind: ClassKind::Value,
            is_sealed: false,
            is_abstract: false,
            properties: ["Patterns", "RootFolder"]
                .into_iter()
                .map(|name| ExternalPropertyDeclaration {
                    name: name.into(),
                    attributes: PropertyAttributes {
                        get_access: MemberAccess::Private,
                        set_access: MemberAccess::Private,
                        is_hidden: true,
                        ..Default::default()
                    },
                })
                .collect(),
            methods: ["paths", "replace", "fromPaths", "subsref"]
                .into_iter()
                .map(|method| ExternalMethodDeclaration {
                    name: method.into(),
                    is_static: method == "fromPaths",
                    attributes: MethodAttributes {
                        is_sealed: true,
                        ..Default::default()
                    },
                    callable: CallableIdentity::Builtin(BuiltinId(format!(
                        "matlab.buildtool.io.FileCollection.{method}"
                    ))),
                    implicit_class_argument: None,
                })
                .collect(),
            array_shape: None,
        });
    }
    if identity.is(standard::MEXCEPTION) {
        return Some(ExternalClassDeclaration {
            name: identity.qualified_name(),
            parent: None,
            kind: ClassKind::Value,
            is_sealed: true,
            is_abstract: false,
            properties: runmat_types::ExceptionProperty::ALL
                .into_iter()
                .map(|property| ExternalPropertyDeclaration {
                    name: property.name().into(),
                    attributes: PropertyAttributes {
                        set_access: MemberAccess::Private,
                        ..Default::default()
                    },
                })
                .collect(),
            methods: ["addCause", "throw", "throwAsCaller", "getReport", "rethrow"]
                .into_iter()
                .map(|method| ExternalMethodDeclaration {
                    name: method.into(),
                    attributes: MethodAttributes {
                        is_sealed: true,
                        ..Default::default()
                    },
                    is_static: false,
                    callable: CallableIdentity::Builtin(BuiltinId(format!("MException.{method}"))),
                    implicit_class_argument: None,
                })
                .collect(),
            array_shape: None,
        });
    }
    if identity.is(standard::AUTOMATION_DIAGNOSTIC)
        || identity.is(standard::UNIT_TEST_FIGURE_DIAGNOSTIC)
    {
        let base = identity.is(standard::AUTOMATION_DIAGNOSTIC);
        let parent = if base {
            standard::HANDLE
        } else {
            standard::AUTOMATION_DIAGNOSTIC
        };
        let names: &[&str] = if base {
            &["DiagnosticText", "Artifacts"]
        } else {
            &["Figure", "Formats", "Prefix"]
        };
        return Some(ExternalClassDeclaration {
            name: identity.qualified_name(),
            parent: Some(parent.owned().qualified_name()),
            kind: ClassKind::Handle,
            is_sealed: false,
            is_abstract: base,
            properties: names
                .iter()
                .map(|name| ExternalPropertyDeclaration {
                    name: (*name).into(),
                    attributes: PropertyAttributes {
                        set_access: MemberAccess::Private,
                        ..Default::default()
                    },
                })
                .collect(),
            methods: if base {
                Vec::new()
            } else {
                vec![ExternalMethodDeclaration {
                    name: "diagnose".into(),
                    attributes: MethodAttributes::default(),
                    is_static: false,
                    callable: CallableIdentity::Builtin(BuiltinId(
                        "matlab.unittest.diagnostics.FigureDiagnostic.diagnose".into(),
                    )),
                    implicit_class_argument: None,
                }]
            },
            array_shape: None,
        });
    }
    if identity.is(standard::UNIT_TEST_DIAGNOSTIC_RECORD) {
        return Some(ExternalClassDeclaration {
            name: identity.qualified_name(),
            parent: None,
            kind: ClassKind::Value,
            is_sealed: false,
            is_abstract: true,
            properties: ["Event", "EventScope", "EventLocation", "Report", "Stack"]
                .into_iter()
                .map(|name| ExternalPropertyDeclaration {
                    name: name.into(),
                    attributes: PropertyAttributes {
                        set_access: MemberAccess::Private,
                        ..Default::default()
                    },
                })
                .collect(),
            methods: [
                "selectFailed",
                "selectIncomplete",
                "selectLogged",
                "selectPassed",
            ]
            .into_iter()
            .map(|name| ExternalMethodDeclaration {
                name: name.into(),
                attributes: MethodAttributes::default(),
                is_static: false,
                callable: CallableIdentity::Builtin(BuiltinId(format!(
                    "{}.{name}",
                    standard::UNIT_TEST_DIAGNOSTIC_RECORD.display_name(),
                ))),
                implicit_class_argument: None,
            })
            .collect(),
            array_shape: None,
        });
    }
    if identity.is(standard::UNIT_TEST_RECORDING_PLUGIN) {
        return Some(ExternalClassDeclaration {
            name: identity.qualified_name(),
            parent: Some(standard::UNIT_TEST_RUNNER_PLUGIN.owned().qualified_name()),
            kind: ClassKind::Handle,
            is_sealed: false,
            is_abstract: false,
            properties: ["IncludePassingDiagnostics", "LoggingLevel", "OutputDetail"]
                .into_iter()
                .map(|name| ExternalPropertyDeclaration {
                    name: name.into(),
                    attributes: PropertyAttributes {
                        set_access: MemberAccess::Private,
                        ..Default::default()
                    },
                })
                .collect(),
            methods: Vec::new(),
            array_shape: None,
        });
    }
    if identity.is(standard::UNIT_TEST_STOP_PLUGIN) {
        return Some(ExternalClassDeclaration {
            name: identity.qualified_name(),
            parent: Some(standard::UNIT_TEST_RUNNER_PLUGIN.owned().qualified_name()),
            kind: ClassKind::Handle,
            is_sealed: false,
            is_abstract: false,
            properties: Vec::new(),
            methods: Vec::new(),
            array_shape: None,
        });
    }
    if identity.is(standard::UNIT_TEST_TAP_PLUGIN) {
        return Some(ExternalClassDeclaration {
            name: identity.qualified_name(),
            parent: Some(standard::UNIT_TEST_RUNNER_PLUGIN.owned().qualified_name()),
            kind: ClassKind::Handle,
            is_sealed: false,
            is_abstract: false,
            properties: Vec::new(),
            methods: ["producingOriginalFormat", "producingVersion13"]
                .into_iter()
                .map(|name| ExternalMethodDeclaration {
                    name: name.into(),
                    attributes: MethodAttributes::default(),
                    is_static: true,
                    callable: CallableIdentity::Builtin(BuiltinId(format!(
                        "matlab.unittest.plugins.TAPPlugin.{name}"
                    ))),
                    implicit_class_argument: None,
                })
                .collect(),
            array_shape: None,
        });
    }
    if identity.is(standard::UNIT_TEST_XML_PLUGIN) {
        return Some(ExternalClassDeclaration {
            name: identity.qualified_name(),
            parent: Some(standard::UNIT_TEST_RUNNER_PLUGIN.owned().qualified_name()),
            kind: ClassKind::Handle,
            is_sealed: false,
            is_abstract: false,
            properties: Vec::new(),
            methods: vec![ExternalMethodDeclaration {
                name: "producingJUnitFormat".into(),
                attributes: MethodAttributes::default(),
                is_static: true,
                callable: CallableIdentity::Builtin(BuiltinId(
                    "matlab.unittest.plugins.XMLPlugin.producingJUnitFormat".into(),
                )),
                implicit_class_argument: None,
            }],
            array_shape: None,
        });
    }
    if identity.is(standard::UNIT_TEST_SUITE) {
        return Some(ExternalClassDeclaration {
            name: identity.qualified_name(),
            parent: None,
            kind: ClassKind::Value,
            is_sealed: false,
            is_abstract: false,
            properties: ["Name", "ProcedureName", "TestFile", "BaseFolder", "Tags"]
                .iter()
                .map(|name| ExternalPropertyDeclaration {
                    name: (*name).into(),
                    attributes: PropertyAttributes {
                        set_access: MemberAccess::Private,
                        ..Default::default()
                    },
                })
                .collect(),
            methods: [
                ("run", false),
                ("selectIf", false),
                ("fromFolder", true),
                ("fromFile", true),
                ("fromClass", true),
            ]
            .into_iter()
            .map(|(name, is_static)| ExternalMethodDeclaration {
                name: name.into(),
                attributes: MethodAttributes {
                    is_sealed: true,
                    ..Default::default()
                },
                is_static,
                callable: CallableIdentity::Builtin(BuiltinId(format!(
                    "matlab.unittest.TestSuite.{name}"
                ))),
                implicit_class_argument: None,
            })
            .collect(),
            array_shape: None,
        });
    }
    if identity.is(standard::UNIT_TEST_RUNNER) {
        return Some(ExternalClassDeclaration {
            name: identity.qualified_name(),
            parent: Some(standard::HANDLE.owned().qualified_name()),
            kind: ClassKind::Handle,
            is_sealed: true,
            is_abstract: false,
            properties: vec![
                ExternalPropertyDeclaration {
                    name: "Plugins".into(),
                    attributes: PropertyAttributes {
                        set_access: MemberAccess::Private,
                        ..Default::default()
                    },
                },
                ExternalPropertyDeclaration {
                    name: "ArtifactsRootFolder".into(),
                    attributes: PropertyAttributes::default(),
                },
                ExternalPropertyDeclaration {
                    name: "PrebuiltFixtures".into(),
                    attributes: PropertyAttributes::default(),
                },
            ],
            methods: [
                ("withDefaultPlugins", true),
                ("withNoPlugins", true),
                ("withTextOutput", true),
                ("addPlugin", false),
                ("run", false),
            ]
            .into_iter()
            .map(|(name, is_static)| ExternalMethodDeclaration {
                name: name.into(),
                attributes: MethodAttributes::default(),
                is_static,
                callable: CallableIdentity::Builtin(BuiltinId(format!(
                    "{}.{name}",
                    standard::UNIT_TEST_RUNNER.display_name()
                ))),
                implicit_class_argument: None,
            })
            .collect(),
            array_shape: None,
        });
    }
    let standard_members: Option<&[&str]> = if identity.is(standard::ON_OFF_SWITCH) {
        Some(&standard::ON_OFF_MEMBERS)
    } else if identity.is(standard::UNIT_TEST_VERBOSITY) {
        Some(&standard::UNIT_TEST_VERBOSITY_MEMBERS)
    } else if identity.is(standard::UNIT_TEST_SCOPE) {
        Some(&standard::UNIT_TEST_SCOPE_MEMBERS)
    } else {
        None
    };
    if let Some(members) = standard_members {
        return Some(ExternalClassDeclaration {
            name: identity.qualified_name(),
            parent: None,
            kind: ClassKind::Value,
            is_sealed: true,
            is_abstract: false,
            properties: members
                .iter()
                .copied()
                .map(|name| ExternalPropertyDeclaration {
                    name: name.into(),
                    attributes: PropertyAttributes {
                        is_static: true,
                        get_access: MemberAccess::Public,
                        set_access: MemberAccess::Private,
                        ..Default::default()
                    },
                })
                .collect(),
            methods: Vec::new(),
            array_shape: None,
        });
    }
    if identity.is(standard::MATLAB_RELEASE) {
        return Some(ExternalClassDeclaration {
            name: identity.qualified_name(),
            parent: None,
            kind: ClassKind::Value,
            is_sealed: false,
            is_abstract: false,
            properties: standard::MATLAB_RELEASE_MEMBERS
                .into_iter()
                .map(|name| ExternalPropertyDeclaration {
                    name: name.into(),
                    attributes: PropertyAttributes {
                        get_access: MemberAccess::Public,
                        set_access: MemberAccess::Private,
                        ..Default::default()
                    },
                })
                .collect(),
            methods: Vec::new(),
            array_shape: None,
        });
    }
    if standard::is_layer_array_class(identity) {
        let is_root = identity.is(standard::LAYER_CLASS);
        return Some(ExternalClassDeclaration {
            name: identity.qualified_name(),
            parent: (!is_root).then(|| standard::LAYER_CLASS.owned().qualified_name()),
            kind: ClassKind::Value,
            is_sealed: false,
            is_abstract: is_root,
            properties: if is_root {
                ["Name", "Description"]
                    .into_iter()
                    .map(|name| ExternalPropertyDeclaration {
                        name: name.into(),
                        attributes: PropertyAttributes::default(),
                    })
                    .collect()
            } else {
                Vec::new()
            },
            methods: Vec::new(),
            array_shape: None,
        });
    }
    let polyshape = StaticClassIdentity::new("polyshape");
    if identity.is(polyshape) {
        return Some(ExternalClassDeclaration {
            name: identity.qualified_name(),
            parent: None,
            kind: ClassKind::Value,
            is_sealed: true,
            is_abstract: false,
            properties: ["Vertices", "NumRegions", "NumHoles"]
                .into_iter()
                .map(|name| ExternalPropertyDeclaration {
                    name: name.into(),
                    attributes: PropertyAttributes {
                        set_access: MemberAccess::Private,
                        ..PropertyAttributes::default()
                    },
                })
                .collect(),
            methods: vec![public_instance_method(
                polyshape,
                StaticMethodName::new("area"),
            )],
            array_shape: None,
        });
    }
    let tiff = StaticClassIdentity::new("Tiff");
    if identity.is(tiff) {
        return Some(ExternalClassDeclaration {
            name: identity.qualified_name(),
            parent: Some(standard::HANDLE.owned().qualified_name()),
            kind: ClassKind::Handle,
            is_sealed: true,
            is_abstract: false,
            properties: Vec::new(),
            methods: ["read", "close"]
                .into_iter()
                .map(|name| public_instance_method(tiff, StaticMethodName::new(name)))
                .collect(),
            array_shape: None,
        });
    }
    if let Some(declaration) = tabular::declaration(identity) {
        return Some(declaration);
    }
    if let Some(declaration) = optim_warm_start::declaration(identity) {
        return Some(declaration);
    }
    if let Some(declaration) = optimization_exitflag::declaration(identity) {
        return Some(declaration);
    }
    if let Some(declaration) = equation_problem::declaration(identity) {
        return Some(declaration);
    }
    if let Some(declaration) = optimization_problem::declaration(identity) {
        return Some(declaration);
    }
    if let Some(declaration) = optimization_model::declaration(identity) {
        return Some(declaration);
    }
    if let Some(declaration) = optimization_variable::declaration(identity) {
        return Some(declaration);
    }
    if let Some(declaration) = arrays::declaration(identity) {
        return Some(declaration);
    }
    if identity.is(standard::PATTERN) {
        return Some(ExternalClassDeclaration {
            name: identity.qualified_name(),
            parent: None,
            kind: ClassKind::Value,
            is_sealed: false,
            is_abstract: false,
            properties: Vec::new(),
            methods: ["plus", "or"]
                .map(|name| public_instance_method(standard::PATTERN, StaticMethodName::new(name)))
                .into(),
            array_shape: None,
        });
    }
    if identity.is(standard::STRING) || identity.is(standard::HALF) {
        return Some(ExternalClassDeclaration {
            name: identity.qualified_name(),
            parent: None,
            kind: ClassKind::Value,
            is_sealed: false,
            is_abstract: false,
            properties: Vec::new(),
            methods: vec![static_empty_method(identity)],
            array_shape: None,
        });
    }
    if identity.is(standard::GPU_ARRAY) {
        return Some(ExternalClassDeclaration {
            name: identity.qualified_name(),
            parent: None,
            kind: ClassKind::Value,
            is_sealed: false,
            is_abstract: false,
            properties: Vec::new(),
            methods: vec![
                ExternalMethodDeclaration {
                    name: StaticMethodName::new("zeros").owned(),
                    attributes: MethodAttributes {
                        access: MemberAccess::Public,
                        ..MethodAttributes::default()
                    },
                    is_static: true,
                    callable: CallableIdentity::Builtin(BuiltinId("zeros".into())),
                    implicit_class_argument: Some(standard::GPU_ARRAY.owned()),
                },
                public_instance_method(standard::GPU_ARRAY, StaticMethodName::new("arrayfun")),
                public_instance_method(standard::GPU_ARRAY, StaticMethodName::new("existsOnGPU")),
                public_instance_method(standard::GPU_ARRAY, StaticMethodName::new("gather")),
                public_instance_method(standard::GPU_ARRAY, StaticMethodName::new("isgpuarray")),
                public_instance_method(
                    standard::GPU_ARRAY,
                    StaticMethodName::new("isUnderlyingType"),
                ),
                public_instance_method(standard::GPU_ARRAY, StaticMethodName::new("ndims")),
                public_instance_method(standard::GPU_ARRAY, StaticMethodName::new("pagefun")),
                public_instance_method(standard::GPU_ARRAY, StaticMethodName::new("size")),
                public_instance_method(
                    standard::GPU_ARRAY,
                    StaticMethodName::new("underlyingType"),
                ),
            ],
            array_shape: None,
        });
    }
    if let Some(primitive) = standard::NUMERIC_AND_LOGICAL_CLASSES
        .into_iter()
        .find(|candidate| identity.is(*candidate))
    {
        // Every primitive numeric and logical class has a public static
        // `empty` (MATLAB double.empty, single.empty, logical.empty, int8.empty, ...).
        let methods = vec![
            ExternalMethodDeclaration {
                name: StaticMethodName::new("zeros").owned(),
                attributes: MethodAttributes {
                    access: MemberAccess::Public,
                    ..MethodAttributes::default()
                },
                is_static: true,
                callable: CallableIdentity::Builtin(BuiltinId("zeros".into())),
                implicit_class_argument: Some(primitive.owned()),
            },
            ExternalMethodDeclaration {
                name: StaticMethodName::new("empty").owned(),
                attributes: MethodAttributes {
                    access: MemberAccess::Public,
                    ..MethodAttributes::default()
                },
                is_static: true,
                callable: CallableIdentity::Builtin(BuiltinId(format!(
                    "{}.empty",
                    primitive.display_name()
                ))),
                implicit_class_argument: None,
            },
        ];
        return Some(ExternalClassDeclaration {
            name: identity.qualified_name(),
            parent: None,
            kind: ClassKind::Value,
            is_sealed: false,
            is_abstract: false,
            properties: Vec::new(),
            methods,
            array_shape: None,
        });
    }
    if let Some(&owner) = standard::CLASS_MIXINS
        .iter()
        .find(|&&name| identity.is(name))
    {
        let handle = standard::mixin_is_handle(identity);
        let methods: &[&str] = if identity.is(standard::MIXIN_COPYABLE) {
            &["copy"]
        } else if identity.is(standard::MIXIN_SET_GET) {
            &["get", "set"]
        } else {
            &[]
        };
        return Some(ExternalClassDeclaration {
            name: identity.qualified_name(),
            parent: handle.then(|| qualified_static(standard::HANDLE)),
            kind: if handle {
                ClassKind::Handle
            } else {
                ClassKind::Value
            },
            is_sealed: false,
            is_abstract: true,
            properties: vec![],
            methods: methods
                .iter()
                .map(|&name| {
                    let mut method = public_instance_method(owner, StaticMethodName::new(name));
                    method.callable = CallableIdentity::Builtin(BuiltinId(name.to_owned()));
                    method
                })
                .collect(),
            array_shape: None,
        });
    }
    let (parent, kind) = if identity.is(standard::HANDLE) {
        (None, ClassKind::Handle)
    } else if identity.is(standard::MOCK_TEST_CASE) || identity.is(standard::PERF_TEST_CASE) {
        (Some(standard::UNIT_TEST_CASE), ClassKind::Handle)
    } else if identity.is(standard::DYNAMIC_PROPERTIES)
        || identity.is(standard::EVENT_DATA)
        || identity.is(standard::METADATA_DYNAMIC_PROPERTY)
        || identity.is(standard::UNIT_TEST_CASE)
        || identity.is(standard::UNIT_TEST_RUNNER_PLUGIN)
        || identity.is(standard::IO_DATASTORE)
    {
        (Some(standard::HANDLE), ClassKind::Handle)
    } else if identity.is(standard::METADATA_PROPERTY)
        || identity.is(standard::UNIT_TEST_PARALLELIZABLE)
        || identity.is(standard::IO_DATASTORE_SUBSETTABLE)
        || identity.is(standard::NNET_LAYER)
        || identity.is(standard::NNET_FORMATTABLE)
    {
        (None, ClassKind::Value)
    } else {
        return None;
    };
    let methods = if identity.is(standard::METADATA_DYNAMIC_PROPERTY) {
        vec![public_instance_method(
            standard::METADATA_DYNAMIC_PROPERTY,
            StaticMethodName::new("delete"),
        )]
    } else {
        Vec::new()
    };
    let properties = if identity.is(standard::EVENT_DATA) {
        ["Source", "EventName"]
            .into_iter()
            .map(|name| ExternalPropertyDeclaration {
                name: name.into(),
                attributes: PropertyAttributes {
                    set_access: MemberAccess::Private,
                    ..PropertyAttributes::default()
                },
            })
            .collect()
    } else if identity.is(standard::NNET_LAYER) {
        NNET_LAYER_PROPERTIES
            .into_iter()
            .map(|name| ExternalPropertyDeclaration {
                name: name.into(),
                attributes: PropertyAttributes::default(),
            })
            .collect()
    } else {
        Vec::new()
    };
    Some(ExternalClassDeclaration {
        name: identity.qualified_name(),
        parent: parent.map(qualified_static),
        kind,
        is_sealed: false,
        is_abstract: identity.is(standard::UNIT_TEST_RUNNER_PLUGIN)
            || identity.is(standard::UNIT_TEST_PARALLELIZABLE)
            || identity.is(standard::IO_DATASTORE)
            || identity.is(standard::IO_DATASTORE_SUBSETTABLE)
            || identity.is(standard::NNET_LAYER)
            || identity.is(standard::NNET_FORMATTABLE),
        properties,
        methods,
        array_shape: None,
    })
}

/// The public properties of `nnet.layer.Layer`, the base class of custom
/// deep learning layers.
pub const NNET_LAYER_PROPERTIES: [&str; 7] = [
    "Name",
    "Description",
    "Type",
    "NumInputs",
    "NumOutputs",
    "InputNames",
    "OutputNames",
];

pub fn standard_class_is_subclass(
    class_name: &ClassIdentity,
    ancestor_name: &ClassIdentity,
) -> bool {
    let mut current = Some(class_name.clone());
    let mut visited = std::collections::BTreeSet::new();
    while let Some(name) = current {
        if !visited.insert(name.clone()) {
            return false;
        }
        if &name == ancestor_name {
            return true;
        }
        current = standard_class_declaration(&name)
            .and_then(|declaration| declaration.parent)
            .and_then(|name| ClassIdentity::from_qualified_name(&name).ok());
    }
    false
}

fn qualified_static(name: StaticClassIdentity) -> QualifiedName {
    name.owned().qualified_name()
}

fn static_empty_method(identity: &ClassIdentity) -> ExternalMethodDeclaration {
    ExternalMethodDeclaration {
        name: StaticMethodName::new("empty").owned(),
        attributes: MethodAttributes {
            access: MemberAccess::Public,
            ..MethodAttributes::default()
        },
        is_static: true,
        callable: CallableIdentity::Builtin(BuiltinId(format!(
            "{}.empty",
            identity.display_name()
        ))),
        implicit_class_argument: None,
    }
}

fn public_instance_method(
    owner: StaticClassIdentity,
    name: StaticMethodName,
) -> ExternalMethodDeclaration {
    let mut callable = owner.owned().qualified_name();
    callable.0.push(SymbolName(name.display_name().to_owned()));
    ExternalMethodDeclaration {
        name: name.owned(),
        attributes: MethodAttributes::default(),
        is_static: false,
        callable: CallableIdentity::ExternalName(callable),
        implicit_class_argument: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn primitive_and_handle_metadata_is_deterministic() {
        let double = standard_class_declaration(&standard::DOUBLE.owned()).unwrap();
        assert_eq!(double.methods[0].name.0, "zeros");
        assert!(standard_class_is_subclass(
            &standard::DYNAMIC_PROPERTIES.owned(),
            &standard::HANDLE.owned()
        ));
        assert!(!standard_class_is_subclass(
            &standard::DOUBLE.owned(),
            &standard::HANDLE.owned()
        ));
    }

    #[test]
    fn event_data_is_a_handle_standard_class_with_private_set_metadata() {
        let class = standard_class_declaration(&standard::EVENT_DATA.owned()).unwrap();
        assert_eq!(
            class.parent,
            Some(standard::HANDLE.owned().qualified_name())
        );
        assert_eq!(class.kind, ClassKind::Handle);
        assert_eq!(class.properties.len(), 2);
        for property in class.properties {
            assert_eq!(property.attributes.get_access, MemberAccess::Public);
            assert_eq!(property.attributes.set_access, MemberAccess::Private);
        }
    }

    #[test]
    fn gpu_array_methods_carry_complete_typed_declarations() {
        let declaration = standard_class_declaration(&standard::GPU_ARRAY.owned()).unwrap();
        assert_eq!(declaration.methods.len(), 10);
        for method in declaration.methods {
            if method.is_static {
                assert_eq!(method.name.0, "zeros");
                assert_eq!(
                    method.callable,
                    CallableIdentity::Builtin(BuiltinId("zeros".into()))
                );
                assert_eq!(
                    method.implicit_class_argument,
                    Some(standard::GPU_ARRAY.owned())
                );
                continue;
            }
            let CallableIdentity::ExternalName(callable) = method.callable else {
                panic!("gpuArray method must carry a qualified callable identity");
            };
            let mut expected = standard::GPU_ARRAY.owned().qualified_name();
            expected.0.push(SymbolName(method.name.0.clone()));
            assert_eq!(callable, expected);
            assert_eq!(method.attributes.access, MemberAccess::Public);
            assert!(!method.is_static);
        }
    }
}
