//! Install the linked Native IR's immutable class declarations in this session.

use std::collections::HashMap;

use runmat_native_codegen::NativeClassDeclaration;
use runmat_runtime::class_registry::{
    CheckedClassRegistration, DirectSuperclasses, RuntimeClass, RuntimeMethod, RuntimeProperty,
};
use runmat_value::{IntValue, Value};

use super::native_error;

pub(super) fn install(
    executor: &runmat_native_executor::NativeExecutor,
    runtime: &runmat_runtime::context::RuntimeContext,
) -> Result<(), Box<runmat_runtime::RuntimeError>> {
    let classes = executor.class_declarations();
    admit_supported_defaults(classes)?;
    let _scope = runtime.enter();
    let batch = classes
        .iter()
        .map(|class| registration(class, executor))
        .collect::<Result<Vec<_>, _>>()?;
    runmat_runtime::class_registry::register_checked_classes(batch).map_err(Box::new)
}

fn admit_supported_defaults(
    classes: &[NativeClassDeclaration],
) -> Result<(), Box<runmat_runtime::RuntimeError>> {
    if classes
        .iter()
        .flat_map(|class| &class.properties)
        .any(|property| property.has_default && property.default_literal.is_none())
    {
        return Err(Box::new(native_error(
            "standalone class property default has no supported literal projection",
        )));
    }
    Ok(())
}

fn native_default_value(
    literal: &runmat_native_codegen::NativeClassDefaultLiteral,
) -> Result<Value, Box<runmat_runtime::RuntimeError>> {
    use runmat_native_codegen::NativeClassDefaultLiteral as Literal;
    use runmat_runtime::class_registry::default_literal::{
        default_cell_value, default_matrix_value,
    };
    let elements = |elements: &[Literal]| {
        elements
            .iter()
            .map(native_default_value)
            .collect::<Result<Vec<_>, _>>()
    };
    Ok(match literal {
        Literal::EmptyDatetime => {
            runmat_runtime::class_registry::default_literal::empty_datetime()?
        }
        Literal::EmptyDuration => {
            runmat_runtime::class_registry::default_literal::empty_duration()?
        }
        Literal::EmptyMap => runmat_runtime::builtins::containers::map::empty_map_default()?,
        Literal::Struct(fields) => {
            let fields = fields
                .iter()
                .map(|(k, v)| native_default_value(v).map(|v| (k.clone(), v)))
                .collect::<Result<Vec<_>, _>>()?;
            Value::Struct(runmat_value::StructValue::from_fields_unbounded(fields))
        }
        Literal::Num(value) => Value::Num(*value),
        Literal::Int(value) => Value::Int(IntValue::from(value)),
        Literal::Bool(value) => Value::Bool(*value),
        Literal::String(value) => Value::String(value.clone().into()),
        Literal::CharRow(value) => Value::CharArray(runmat_value::CharArray::literal(value)),
        Literal::Matrix {
            rows,
            cols,
            elements: items,
        } => default_matrix_value(*rows, *cols, elements(items)?)
            .map_err(|message| runmat_runtime::build_runtime_error(message).build())?,
        Literal::Cell {
            rows,
            cols,
            elements: items,
        } => default_cell_value(*rows, *cols, elements(items)?)
            .map_err(|message| runmat_runtime::build_runtime_error(message).build())?,
    })
}

fn registration(
    class: &NativeClassDeclaration,
    executor: &runmat_native_executor::NativeExecutor,
) -> Result<CheckedClassRegistration<DirectSuperclasses>, Box<runmat_runtime::RuntimeError>> {
    let mut properties = HashMap::new();
    for (declaration_index, property) in class.properties.iter().enumerate() {
        let default_value = property
            .default_literal
            .as_ref()
            .map(native_default_value)
            .transpose()?;
        let attributes = &property.attributes;
        if properties
            .insert(
                property.name.clone(),
                RuntimeProperty {
                    display: Some(runmat_types::PropertyDisplayFacts {
                        events: attributes.events,
                        is_transient: attributes.is_transient,
                        declaration_index,
                        is_hidden: Some(attributes.is_hidden),
                        is_abstract: property.is_abstract,
                    }),
                    name: property.name.clone(),
                    is_static: attributes.is_static,
                    is_constant: attributes.is_constant,
                    is_dependent: attributes.is_dependent,
                    get_access: attributes.get_access.clone(),
                    set_access: attributes.set_access.clone(),
                    default_value,
                },
            )
            .is_some()
        {
            return Err(Box::new(native_error("linked class repeats a property")));
        }
    }
    let mut methods = HashMap::new();
    let mut method_bindings = HashMap::new();
    for method in &class.methods {
        let metadata = executor
            .function_metadata(method.function)
            .ok_or_else(|| native_error("linked class method has no executable body"))?;
        if metadata.class_method_owner.as_ref().is_none_or(|owner| {
            owner.declaring_class != class.class
                || owner.method != method.name
                || owner.is_static != method.is_static
        }) {
            return Err(Box::new(native_error(
                "linked class method disagrees with its typed body owner",
            )));
        }
        let function_name = metadata.name.clone();
        let function = method.function.0;
        let origin = runmat_execution::FunctionBindingOrigin::from_revision(
            executor.program_revision(),
            metadata.portable_id,
        )
        .map_err(native_error)?;
        // ProgramInvocationGuards installed the selected source catalog and
        // execution-source resolver before this class batch. They are the
        // only authority allowed to issue the retained method lease: a
        // selected product receives SelectedNative, while an unselected
        // portable catalog receives the exact immutable origin.
        let binding = runmat_runtime::user_functions::bound_function_binding_for(function);
        let issued_origin = match &binding.authority {
            runmat_value::BoundFunctionAuthority::Portable { origin } => Some(*origin),
            runmat_value::BoundFunctionAuthority::SelectedNative { origin, lease }
                if lease.is_live() && lease.origin() == *origin =>
            {
                Some(*origin)
            }
            _ => None,
        };
        if binding.function != function || issued_origin != Some(origin) {
            return Err(Box::new(native_error(
                "linked class method has no live exact issued binding",
            )));
        }
        method_bindings.insert(method.name.clone(), binding);
        if methods
            .insert(
                method.name.clone(),
                RuntimeMethod {
                    display: Some(method.display_attributes()),
                    name: method.name.clone(),
                    is_static: method.is_static,
                    is_abstract: method.attributes.is_abstract,
                    is_sealed: method.attributes.is_sealed,
                    access: method.attributes.access.clone(),
                    function_name,
                    implicit_class_argument: None,
                    role: if class
                        .constructor
                        .as_ref()
                        .is_some_and(|constructor| constructor.function == method.function)
                    {
                        runmat_types::ClassMethodRole::Constructor
                    } else {
                        runmat_types::ClassMethodRole::Ordinary
                    },
                },
            )
            .is_some()
        {
            return Err(Box::new(native_error("linked class repeats a method")));
        }
    }
    let events = class
        .events
        .iter()
        .map(|event| (event.name.clone(), event.clone()))
        .collect();
    let definition = RuntimeClass {
        display: class.display,
        name: class.class.clone(),
        parent: DirectSuperclasses {
            names: class.direct_superclasses.clone(),
            inferior_classes: class.inferior_classes.clone(),
            handle_compatible: class.handle_compatible,
        },
        properties,
        methods,
        events,
    };
    Ok(CheckedClassRegistration {
        class: definition,
        method_bindings,
        is_sealed: class.is_sealed,
        is_abstract: class.is_abstract,
        enumerations: class.enumerations.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsupported_class_default_rejects_before_any_registration() {
        let class = NativeClassDeclaration {
            display: None,
            class: runmat_types::ClassIdentity::new("DefaultClass").expect("class"),
            direct_superclasses: Vec::new(),
            inferior_classes: Vec::new(),
            handle_compatible: None,
            is_sealed: false,
            is_abstract: false,
            properties: vec![runmat_native_codegen::NativeClassProperty {
                is_abstract: None,
                name: runmat_types::MemberName::from("value"),
                attributes: runmat_types::PropertyAttributes::default(),
                has_default: true,
                default_literal: None,
            }],
            methods: Vec::new(),
            events: Vec::new(),
            enumerations: Vec::new(),
            constructor: None,
        };
        assert!(admit_supported_defaults(&[class]).is_err());
    }
}
