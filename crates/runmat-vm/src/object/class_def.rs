use runmat_runtime::class_registry::DirectSuperclasses;
use runmat_types::{ClassIdentity, MemberAccess};
use runmat_value::Value;

use crate::bytecode::instr::{BytecodeClassProperty, Instr};

pub struct RuntimeClassPropertyRegistration {
    pub events: runmat_types::PropertyEvents,
    pub is_transient: bool,
    pub is_hidden: Option<bool>,
    pub is_abstract: Option<bool>,
    pub name: runmat_types::MemberName,
    pub is_static: bool,
    pub is_constant: bool,
    pub is_dependent: bool,
    pub default_value: Option<Value>,
    pub get_access: MemberAccess,
    pub set_access: MemberAccess,
}

pub struct ClassRegistration<P> {
    pub display: Option<runmat_types::DisplayAttributeFacts>,
    pub name: ClassIdentity,
    pub parent: DirectSuperclasses,
    pub is_sealed: bool,
    pub is_abstract: bool,
    pub properties: Vec<P>,
    pub methods: Vec<crate::bytecode::instr::BytecodeClassMethod>,
    pub events: Vec<runmat_types::EventDeclaration>,
    pub enumerations: Vec<runmat_types::EnumerationDeclaration>,
}

impl<P> ClassRegistration<P> {
    pub fn try_map_properties<Q, E>(
        self,
        convert: impl FnMut(P) -> Result<Q, E>,
    ) -> Result<ClassRegistration<Q>, E> {
        Ok(ClassRegistration {
            display: self.display,
            name: self.name,
            parent: self.parent,
            is_sealed: self.is_sealed,
            is_abstract: self.is_abstract,
            properties: self
                .properties
                .into_iter()
                .map(convert)
                .collect::<Result<_, _>>()?,
            methods: self.methods,
            events: self.events,
            enumerations: self.enumerations,
        })
    }
}

impl ClassRegistration<BytecodeClassProperty> {
    pub(crate) fn from_instruction(
        instruction: &Instr,
    ) -> Result<Option<Self>, runmat_runtime::RuntimeError> {
        let Instr::RegisterClass {
            inferior_classes,
            display,
            name,
            is_sealed,
            is_abstract,
            properties,
            methods,
            events,
            enumerations,
            ..
        } = instruction
        else {
            return Ok(None);
        };
        let (parents, handle_compatible) = instruction.class_parents().map_err(|error| {
            runmat_runtime::build_runtime_error(error)
                .with_identifier("RunMat:ClassProductInvalid")
                .build()
        })?;
        Ok(Some(Self {
            display: *display,
            name: name.clone(),
            parent: DirectSuperclasses {
                names: parents.to_vec(),
                inferior_classes: inferior_classes.clone(),
                handle_compatible,
            },
            is_sealed: *is_sealed,
            is_abstract: *is_abstract,
            properties: properties.clone(),
            methods: methods.clone(),
            events: events.clone(),
            enumerations: enumerations.clone(),
        }))
    }
}

pub(crate) fn checked_class_registration(
    registration: ClassRegistration<RuntimeClassPropertyRegistration>,
) -> runmat_runtime::class_registry::CheckedClassRegistration<DirectSuperclasses> {
    let ClassRegistration {
        display,
        name,
        parent,
        is_sealed,
        is_abstract,
        properties,
        methods,
        events,
        enumerations,
    } = registration;
    let mut prop_map = std::collections::HashMap::new();
    for (declaration_index, property) in properties.into_iter().enumerate() {
        prop_map.insert(
            property.name.clone(),
            runmat_runtime::class_registry::RuntimeProperty {
                display: Some(runmat_types::PropertyDisplayFacts {
                    events: property.events,
                    is_transient: property.is_transient,
                    declaration_index,
                    is_hidden: property.is_hidden,
                    is_abstract: property.is_abstract,
                }),
                name: property.name,
                is_static: property.is_static,
                is_constant: property.is_constant,
                is_dependent: property.is_dependent,
                get_access: property.get_access.clone(),
                set_access: property.set_access.clone(),
                default_value: property.default_value,
            },
        );
    }
    let mut method_map = std::collections::HashMap::new();
    for method in methods {
        method_map.insert(
            method.name.clone(),
            runmat_runtime::class_registry::RuntimeMethod {
                display: method.display,
                name: method.name,
                role: method.role,
                is_static: method.is_static,
                is_abstract: method.is_abstract,
                is_sealed: method.is_sealed,
                access: method.access.clone(),
                function_name: method.function_name,
                implicit_class_argument: None,
            },
        );
    }

    let def = runmat_runtime::class_registry::RuntimeClass {
        display,
        events: events
            .into_iter()
            .map(|event| (event.name.clone(), event))
            .collect(),
        name: name.clone(),
        parent,
        properties: prop_map,
        methods: method_map,
    };
    runmat_runtime::class_registry::CheckedClassRegistration {
        class: def,
        method_bindings: std::collections::HashMap::new(),
        is_sealed,
        is_abstract,
        enumerations,
    }
}
