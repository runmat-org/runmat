//! Scalar `meta.class` properties of a class reference (`?Name`,
//! `metaclass(obj)`, `classref("Name")`), as MATLAB documents them.

use runmat_types::ClassIdentity;
use runmat_value::{CharArray, Value};

/// Scalar meta.class property names, in MATLAB's display order.
pub(crate) const META_CLASS_SCALAR_PROPERTIES: [&str; 10] = [
    "Name",
    "Description",
    "DetailedDescription",
    "Hidden",
    "Sealed",
    "Abstract",
    "Enumeration",
    "ConstructOnLoad",
    "HandleCompatible",
    "RestrictsSubclassing",
];

/// The value of a scalar meta.class property, or `None` when `field` is not
/// one. A class's own static member of the same name is read first.
pub(crate) fn meta_class_property(class: &ClassIdentity, field: &str) -> Option<Value> {
    Some(match field {
        "Name" => Value::CharArray(CharArray::literal(class.display_name())),
        "Description" | "DetailedDescription" => Value::CharArray(CharArray::literal("")),
        "Hidden" | "ConstructOnLoad" | "RestrictsSubclassing" => Value::Bool(false),
        "Sealed" => Value::Bool(crate::class_registry::is_class_sealed(class)),
        "Abstract" => Value::Bool(crate::class_registry::is_class_abstract(class)),
        "Enumeration" => {
            Value::Bool(crate::class_registry::class_enumeration_members(class).is_some())
        }
        "HandleCompatible" => Value::Bool(class_is_handle_compatible(class)),
        _ => return None,
    })
}

fn class_is_handle_compatible(class: &ClassIdentity) -> bool {
    if class.display_name() == "handle" {
        return true;
    }
    crate::class_registry::superclass_chain(class)
        .is_some_and(|chain| chain.iter().any(|parent| parent.display_name() == "handle"))
}

/// MATLAB refuses to read `DefaultValue` of a meta.property whose
/// `HasDefault` is false; the stored `[]` is only a display placeholder.
pub(crate) fn meta_property_default_read_error(
    object: &runmat_value::ObjectInstance,
    field: &str,
) -> Option<crate::RuntimeError> {
    if field != "DefaultValue"
        || object.class_name().display_name() != META_PROPERTY.display_name()
        || !matches!(object.property("HasDefault"), Some(Value::Bool(false)))
    {
        return None;
    }
    let name = match object.property("Name") {
        Some(Value::CharArray(name)) => String::from_utf16_lossy(
            &name
                .data()
                .iter()
                .map(|unit| unit.raw())
                .collect::<Vec<_>>(),
        ),
        _ => String::new(),
    };
    Some(
        crate::build_runtime_error(format!(
            "Property '{name}' has no default value; check HasDefault before reading DefaultValue."
        ))
        .with_identifier("RunMat:class:NoDefaultValue")
        .build(),
    )
}

/// Element classes of the meta.class list properties.
const META_PROPERTY: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("meta.property");
const META_METHOD: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("meta.method");
const META_EVENT: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("meta.event");
const META_ENUMERATED_VALUE: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("meta.EnumeratedValue");

const META_PROPERTY_PROPERTIES: [&str; 17] = [
    "Name",
    "Description",
    "DetailedDescription",
    "GetAccess",
    "SetAccess",
    "Dependent",
    "Constant",
    "Abstract",
    "Transient",
    "Hidden",
    "GetObservable",
    "SetObservable",
    "AbortSet",
    "NonCopyable",
    "HasDefault",
    "DefaultValue",
    "DefiningClass",
];
const META_METHOD_PROPERTIES: [&str; 9] = [
    "Name",
    "Description",
    "DetailedDescription",
    "Access",
    "Static",
    "Abstract",
    "Sealed",
    "Hidden",
    "DefiningClass",
];
const META_EVENT_PROPERTIES: [&str; 7] = [
    "Name",
    "Description",
    "DetailedDescription",
    "Hidden",
    "NotifyAccess",
    "ListenAccess",
    "DefiningClass",
];
const META_ENUMERATED_VALUE_PROPERTIES: [&str; 5] = [
    "Name",
    "Description",
    "DetailedDescription",
    "Hidden",
    "DefiningClass",
];

static META_ELEMENT_CLASSES_REGISTERED: crate::class_registry::ClassRegistration =
    crate::class_registry::ClassRegistration::new(META_PROPERTY);

fn ensure_meta_element_classes() {
    use crate::class_registry::declaration::{immutable_properties, register_value_class};
    META_ELEMENT_CLASSES_REGISTERED.ensure(|| {
        for (class, properties) in [
            (META_PROPERTY, &META_PROPERTY_PROPERTIES[..]),
            (META_METHOD, &META_METHOD_PROPERTIES[..]),
            (META_EVENT, &META_EVENT_PROPERTIES[..]),
            (META_ENUMERATED_VALUE, &META_ENUMERATED_VALUE_PROPERTIES[..]),
        ] {
            register_value_class(
                class.display_name(),
                immutable_properties(properties.iter().copied()),
                std::collections::HashMap::new(),
            );
        }
    });
}

/// The value of a meta.class list property (`PropertyList`, `MethodList`,
/// `EventList`, `EnumerationMemberList`, `SuperclassList`,
/// `InferiorClasses`, `ContainingPackage`), or `None` when `field` is not
/// one. Lists are column arrays that include inherited members, each named
/// once (the most derived declaration), as in MATLAB.
pub(crate) fn meta_class_list_property(
    class: &ClassIdentity,
    field: &str,
) -> Option<Result<Value, String>> {
    let list = match field {
        "PropertyList" => property_list(class),
        "MethodList" => method_list(class),
        "EventList" => event_list(class),
        "EnumerationMemberList" => enumeration_member_list(class),
        "SuperclassList" => superclass_list(class),
        "InferiorClasses" => runmat_value::CellArray::new(Vec::new(), 0, 1).map(Value::Cell),
        // RunMat has no meta.package values; classes outside a package
        // report an empty one in MATLAB as well.
        "ContainingPackage" => {
            runmat_value::ObjectArray::empty("meta.package", vec![0, 0]).map(Value::ObjectArray)
        }
        _ => return None,
    };
    Some(list)
}

/// `class` followed by its superclasses, most derived first.
fn lineage(class: &ClassIdentity) -> Vec<ClassIdentity> {
    let mut classes = vec![class.clone()];
    classes.extend(crate::class_registry::superclass_chain(class).unwrap_or_default());
    classes
}

fn text(value: &str) -> Value {
    Value::CharArray(CharArray::literal(value))
}

fn access_text(access: &runmat_types::MemberAccess) -> Result<Value, String> {
    Ok(text(match access {
        runmat_types::MemberAccess::Public => "public",
        runmat_types::MemberAccess::Private => "private",
        runmat_types::MemberAccess::Immutable => "immutable",
        runmat_types::MemberAccess::Protected => "protected",
        runmat_types::MemberAccess::Classes(classes) => {
            return event_access(&runmat_types::EventAccess::Classes(classes.clone()))
        }
    }))
}

fn event_access(access: &runmat_types::EventAccess) -> Result<Value, String> {
    Ok(match access {
        runmat_types::EventAccess::Public => text("public"),
        runmat_types::EventAccess::Private => text("private"),
        runmat_types::EventAccess::Protected => text("protected"),
        runmat_types::EventAccess::Classes(classes) => Value::Cell(
            runmat_value::CellArray::new(
                classes
                    .iter()
                    .map(|class| Value::ClassRef(class.clone().into()))
                    .collect(),
                classes.len(),
                1,
            )
            .map_err(|error| error.to_string())?,
        ),
    })
}

fn element(
    class: runmat_types::StaticClassIdentity,
    fields: impl IntoIterator<Item = (&'static str, Value)>,
) -> Value {
    let mut object = runmat_value::UnboundedObjectBuilder::new(class.display_name().to_string());
    for (name, value) in fields {
        object.insert(name.to_string(), value);
    }
    Value::Object(object.finish())
}

fn column(class: runmat_types::StaticClassIdentity, elements: Vec<Value>) -> Result<Value, String> {
    ensure_meta_element_classes();
    let rows = elements.len();
    if rows == 0 {
        return runmat_value::ObjectArray::empty(class.display_name(), vec![0, 1])
            .map(Value::ObjectArray);
    }
    runmat_value::ObjectArray::new(class.display_name(), elements, vec![rows, 1])
        .map(Value::ObjectArray)
}

fn property_list(class: &ClassIdentity) -> Result<Value, String> {
    let mut seen = std::collections::HashSet::new();
    let mut elements = Vec::new();
    for owner in lineage(class) {
        let Some(definition) = crate::class_registry::get_class(&owner) else {
            continue;
        };
        let mut properties: Vec<_> = definition
            .properties
            .values()
            .filter(|property| !property.name.0.as_str().starts_with("__"))
            .collect();
        properties.sort_by(|left, right| {
            let order = |property: &crate::class_registry::RuntimeProperty| {
                property
                    .display
                    .as_ref()
                    .map_or(usize::MAX, |display| display.declaration_index)
            };
            order(left)
                .cmp(&order(right))
                .then_with(|| left.name.0.as_str().cmp(right.name.0.as_str()))
        });
        for property in properties {
            if !seen.insert(property.name.0.as_str().to_string()) {
                continue;
            }
            let display = property.display.as_ref();
            let hidden = display.and_then(|facts| facts.is_hidden).unwrap_or(false);
            let is_abstract = display.and_then(|facts| facts.is_abstract).unwrap_or(false);
            let default = property.default_value.clone();
            elements.push(element(
                META_PROPERTY,
                [
                    ("Name", text(property.name.0.as_str())),
                    ("Description", text("")),
                    ("DetailedDescription", text("")),
                    ("GetAccess", access_text(&property.get_access)?),
                    ("SetAccess", access_text(&property.set_access)?),
                    ("Dependent", Value::Bool(property.is_dependent)),
                    ("Constant", Value::Bool(property.is_constant)),
                    ("Abstract", Value::Bool(is_abstract)),
                    (
                        "Transient",
                        Value::Bool(display.is_some_and(|d| d.is_transient)),
                    ),
                    ("Hidden", Value::Bool(hidden)),
                    (
                        "GetObservable",
                        Value::Bool(display.is_some_and(|d| d.events.get_observable)),
                    ),
                    (
                        "SetObservable",
                        Value::Bool(display.is_some_and(|d| d.events.set_observable)),
                    ),
                    (
                        "AbortSet",
                        Value::Bool(display.is_some_and(|d| d.events.abort_set)),
                    ),
                    ("NonCopyable", Value::Bool(false)),
                    ("HasDefault", Value::Bool(default.is_some())),
                    (
                        "DefaultValue",
                        default.unwrap_or_else(|| {
                            Value::Tensor(runmat_value::Tensor::zeros(vec![0, 0]))
                        }),
                    ),
                    ("DefiningClass", Value::ClassRef(owner.clone().into())),
                ],
            ));
        }
    }
    column(META_PROPERTY, elements)
}

fn method_list(class: &ClassIdentity) -> Result<Value, String> {
    let mut seen = std::collections::HashSet::new();
    let mut elements = Vec::new();
    for owner in lineage(class) {
        let Some(definition) = crate::class_registry::get_class(&owner) else {
            continue;
        };
        let mut methods: Vec<_> = definition.methods.values().collect();
        methods.sort_by(|left, right| left.name.0.as_str().cmp(right.name.0.as_str()));
        for method in methods {
            if !seen.insert(method.name.0.as_str().to_string()) {
                continue;
            }
            let hidden = method
                .display
                .as_ref()
                .and_then(|facts| facts.is_hidden)
                .unwrap_or(false);
            elements.push(element(
                META_METHOD,
                [
                    ("Name", text(method.name.0.as_str())),
                    ("Description", text("")),
                    ("DetailedDescription", text("")),
                    ("Access", access_text(&method.access)?),
                    ("Static", Value::Bool(method.is_static)),
                    ("Abstract", Value::Bool(method.is_abstract)),
                    ("Sealed", Value::Bool(method.is_sealed)),
                    ("Hidden", Value::Bool(hidden)),
                    ("DefiningClass", Value::ClassRef(owner.clone().into())),
                ],
            ));
        }
    }
    column(META_METHOD, elements)
}

fn event_list(class: &ClassIdentity) -> Result<Value, String> {
    let mut seen = std::collections::HashSet::new();
    let mut elements = Vec::new();
    for owner in lineage(class) {
        let Some(definition) = crate::class_registry::get_class(&owner) else {
            continue;
        };
        let mut events: Vec<_> = definition.events.values().collect();
        events.sort_by(|left, right| left.name.0.as_str().cmp(right.name.0.as_str()));
        for event in events {
            if !seen.insert(event.name.0.as_str().to_string()) {
                continue;
            }
            elements.push(element(
                META_EVENT,
                [
                    ("Name", text(event.name.0.as_str())),
                    ("Description", text("")),
                    ("DetailedDescription", text("")),
                    ("Hidden", Value::Bool(event.attributes.is_hidden)),
                    (
                        "NotifyAccess",
                        event_access(&event.attributes.notify_access)?,
                    ),
                    (
                        "ListenAccess",
                        event_access(&event.attributes.listen_access)?,
                    ),
                    ("DefiningClass", Value::ClassRef(owner.clone().into())),
                ],
            ));
        }
    }
    column(META_EVENT, elements)
}

fn enumeration_member_list(class: &ClassIdentity) -> Result<Value, String> {
    let members = crate::class_registry::class_enumeration_members(class).unwrap_or_default();
    let elements = members
        .iter()
        .map(|member| {
            element(
                META_ENUMERATED_VALUE,
                [
                    ("Name", text(member)),
                    ("Description", text("")),
                    ("DetailedDescription", text("")),
                    ("Hidden", Value::Bool(false)),
                    ("DefiningClass", Value::ClassRef(class.clone().into())),
                ],
            )
        })
        .collect();
    column(META_ENUMERATED_VALUE, elements)
}

/// Direct superclasses. A class with one superclass answers that class's
/// meta.class value; none answers a 0x1 meta.class array; several answer a
/// column meta.class array in declaration order.
fn superclass_list(class: &ClassIdentity) -> Result<Value, String> {
    let direct = crate::class_registry::get_class(class)
        .map(|definition| definition.parent.names)
        .unwrap_or_default();
    let meta_class = runmat_types::standard::META_CLASS.display_name();
    match direct.as_slice() {
        [] => runmat_value::ObjectArray::empty(meta_class, vec![0, 1]).map(Value::ObjectArray),
        [parent] => Ok(Value::ClassRef(parent.clone().into())),
        parents => runmat_value::ObjectArray::new(
            meta_class,
            parents
                .iter()
                .map(|parent| Value::ClassRef(parent.clone().into()))
                .collect(),
            vec![parents.len(), 1],
        )
        .map(Value::ObjectArray),
    }
}
