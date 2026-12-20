//! Immutable representation declarations for object-backed array classes.

use super::public_instance_method;
use runmat_types::{
    standard, ClassArrayPayload, ClassArrayShape, ClassIdentity, ClassKind,
    ExternalClassDeclaration, ExternalPropertyDeclaration, MemberAccess, PropertyAttributes,
    StaticMethodName,
};

pub const DURATION_DAYS_PROPERTY: &str = "__days";
pub use runmat_types::standard::DATETIME_SERIAL_PROPERTY;
pub const CALENDAR_MONTHS_PROPERTY: &str = "__months";
pub const CALENDAR_SECONDS_PROPERTY: &str = "__elapsedSeconds";
pub const CALENDAR_METHOD_PROPERTY: &str = "ArithmeticMethod";
pub const CALENDAR_DAYS_PROPERTY: &str = "__days";
pub const DLARRAY_DATA_PROPERTY: &str = "Data";

pub(super) fn declaration(identity: &ClassIdentity) -> Option<ExternalClassDeclaration> {
    find(identity).cloned()
}

pub(super) fn shape(identity: &ClassIdentity) -> Option<&'static ClassArrayShape> {
    find(identity).and_then(|declaration| declaration.array_shape.as_ref())
}

fn find(identity: &ClassIdentity) -> Option<&'static ExternalClassDeclaration> {
    declarations().get(identity)
}

/// Public dictionary methods callable with a receiver as the first input.
pub const DICTIONARY_OBJECT_FUNCTIONS: &[StaticMethodName] = &[
    StaticMethodName::new("keys"),
    StaticMethodName::new("isKey"),
    StaticMethodName::new("numEntries"),
    StaticMethodName::new("isConfigured"),
    StaticMethodName::new("types"),
    StaticMethodName::new("values"),
    StaticMethodName::new("lookup"),
    StaticMethodName::new("insert"),
    StaticMethodName::new("remove"),
    StaticMethodName::new("entries"),
];

/// A plain function invocation can select a public instance method at runtime.
/// This is a candidate lookup only. It does not create a global function alias.
pub fn standard_array_method_candidate(name: &str) -> bool {
    declarations().values().any(|class| {
        class.methods.iter().any(|method| {
            !method.is_static
                && method.attributes.access == MemberAccess::Public
                && method.name.0 == name
        })
    })
}

fn declarations() -> &'static std::collections::BTreeMap<ClassIdentity, ExternalClassDeclaration> {
    static DECLARATIONS: std::sync::OnceLock<
        std::collections::BTreeMap<ClassIdentity, ExternalClassDeclaration>,
    > = std::sync::OnceLock::new();
    DECLARATIONS.get_or_init(|| {
        [
            standard::DURATION,
            standard::DATETIME,
            standard::CALENDAR_DURATION,
            standard::DL_ARRAY,
            standard::NOMINAL,
            standard::CATEGORICAL,
        ]
        .into_iter()
        .map(|class| {
            (
                class.owned(),
                build_declaration(&class.owned()).expect("declared standard array class"),
            )
        })
        .collect()
    })
}

fn build_declaration(identity: &ClassIdentity) -> Option<ExternalClassDeclaration> {
    let (class, shape, properties, methods) = if identity.is(standard::DURATION) {
        (
            standard::DURATION,
            real_property(DURATION_DAYS_PROPERTY),
            vec!["Format"],
            {
                let mut methods = elapsed_methods();
                methods.extend(["uplus", "uminus"]);
                methods
            },
        )
    } else if identity.is(standard::DATETIME) {
        (
            standard::DATETIME,
            ClassArrayShape::Alternatives(vec![
                real_property(DATETIME_SERIAL_PROPERTY),
                ClassArrayShape::ConsistentProperties {
                    primary: standard::DATETIME_INSTANT_SECONDS_PROPERTY.into(),
                    others: vec![standard::DATETIME_INSTANT_NANOS_PROPERTY.into()],
                    payload: ClassArrayPayload::RealNumeric,
                },
            ]),
            vec!["Format", standard::DATETIME_TIME_ZONE_PROPERTY],
            elapsed_methods(),
        )
    } else if identity.is(standard::CALENDAR_DURATION) {
        (
            standard::CALENDAR_DURATION,
            ClassArrayShape::ConsistentProperties {
                primary: CALENDAR_MONTHS_PROPERTY.into(),
                others: vec![CALENDAR_DAYS_PROPERTY.into()],
                payload: ClassArrayPayload::RealNumeric,
            },
            vec![CALENDAR_METHOD_PROPERTY],
            vec!["plus", "minus", "uplus", "uminus", "eq", "ne", "subsref"],
        )
    } else if identity.is(standard::NOMINAL) {
        (
            standard::NOMINAL,
            real_property("Codes"),
            Vec::new(),
            vec![
                "addlevels",
                "droplevels",
                "getlabels",
                "getlevels",
                "isundefined",
                "levelcounts",
                "mergelevels",
                "reorderlevels",
                "setlabels",
                "subsasgn",
                "subsref",
            ],
        )
    } else if identity.is(standard::CATEGORICAL) {
        // Parenthesis indexing and assignment of the stored codes
        // (www.mathworks.com/help/matlab/ref/categorical.html).
        (
            standard::CATEGORICAL,
            real_property("Codes"),
            Vec::new(),
            vec!["isundefined", "subsasgn", "subsref"],
        )
    } else if identity.is(standard::DL_ARRAY) {
        (
            standard::DL_ARRAY,
            ClassArrayShape::Property {
                property: DLARRAY_DATA_PROPERTY.into(),
                payload: ClassArrayPayload::NumericOrLogical,
            },
            vec![DLARRAY_DATA_PROPERTY, "Format", "Labels"],
            vec![
                "plus", "minus", "times", "rdivide", "mtimes", "sum", "softmax",
            ],
        )
    } else {
        return None;
    };
    let mut methods: Vec<_> = methods
        .into_iter()
        .map(|name| public_instance_method(class, StaticMethodName::new(name)))
        .collect();
    if identity.is(standard::DATETIME) || identity.is(standard::DURATION) {
        methods.push(super::static_empty_method(identity));
    }
    Some(ExternalClassDeclaration {
        name: identity.qualified_name(),
        parent: None,
        kind: ClassKind::Value,
        is_sealed: false,
        is_abstract: false,
        properties: properties
            .into_iter()
            .map(|name| ExternalPropertyDeclaration {
                name: name.into(),
                attributes: PropertyAttributes {
                    set_access: if name == standard::DATETIME_TIME_ZONE_PROPERTY {
                        MemberAccess::Private
                    } else {
                        MemberAccess::Public
                    },
                    ..Default::default()
                },
            })
            .collect(),
        methods,
        array_shape: Some(shape),
    })
}

fn elapsed_methods() -> Vec<&'static str> {
    vec![
        "subsref", "subsasgn", "plus", "minus", "eq", "ne", "lt", "le", "gt", "ge",
    ]
}

fn real_property(property: &str) -> ClassArrayShape {
    ClassArrayShape::Property {
        property: property.into(),
        payload: ClassArrayPayload::RealNumeric,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn array_geometry_and_methods_share_the_class_declaration() {
        for class in [
            standard::DURATION,
            standard::DATETIME,
            standard::CALENDAR_DURATION,
            standard::DL_ARRAY,
            standard::NOMINAL,
            standard::CATEGORICAL,
        ] {
            let declaration = declaration(&class.owned()).unwrap();
            assert!(declaration.array_shape.is_some());
            assert!(!declaration.methods.is_empty());
            if class == standard::DURATION || class == standard::CALENDAR_DURATION {
                for unary in ["uplus", "uminus"] {
                    assert!(declaration
                        .methods
                        .iter()
                        .any(|method| method.name.0 == unary));
                }
            }
            for method in declaration.methods {
                assert_eq!(
                    method.callable.display_name().unwrap(),
                    format!("{class}.{}", method.name.0)
                );
            }
        }
        assert!(declaration(&standard::STATE_SPACE.owned()).is_none());
    }
}
