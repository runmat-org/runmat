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
