//! Registration and construction for built-in value classes whose objects
//! are created by builtins: fitted models (`ClassificationTree`,
//! `RegressionLinear`, ...), `lime` and `Portfolio`.
//!
//! The owner registers each class once from the fields of its first object:
//! public properties in display order, hidden public properties, and
//! private storage (names with a leading `__`). It records which statement
//! display the class uses. The shared
//! object display writer (`builtins/io/disp/render/objects.rs`) reads these
//! facts, so every class shows its properties the way its MATLAB reference
//! page shows them.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use runmat_types::{MemberAccess, MemberName, PropertyDisplayFacts, StaticClassIdentity};
use runmat_value::Value;

use super::{ClassRegistration, RuntimeClass, RuntimeMethod, RuntimeProperty};
use crate::context::RuntimeContext;
use crate::BuiltinResult;

/// How a statement such as `m = fitctree(...)` displays the object.
#[derive(Clone, Copy, Debug)]
pub(crate) enum ModelDisplay {
    /// `  Class with properties:`, a blank line, then every displayed
    /// property (lime, Portfolio).
    Properties,
    /// The fitted-model display: `  Class` followed by the listed
    /// properties, a blank line and `  Properties, Methods`.
    Compact(&'static [&'static str]),
}

pub(crate) struct ModelClass {
    pub class: StaticClassIdentity,
    /// Public properties that the display omits (solver settings and the
    /// like). Fields named with a leading `__` are private storage.
    pub hidden: &'static [&'static str],
    /// Whether code may assign the public properties (`p.Name = "x"`).
    pub settable: bool,
    /// Methods callable as `obj.method(...)`; each names a builtin of the
    /// same name that takes the object first.
    pub methods: &'static [&'static str],
    pub display: ModelDisplay,
}

impl ModelClass {
    /// Register the class from the fields of its first object: public
    /// properties display in the order given, as the reference page lists
    /// them.
    fn ensure_registered(&'static self, fields: &[(&str, &Value)]) {
        if let ModelDisplay::Compact(shown) = self.display {
            if let Ok(mut map) = compact_displays().lock() {
                map.insert(self.class.display_name().to_string(), shown);
            }
        }
        ClassRegistration::new(self.class).ensure(|| {
            let mut properties = HashMap::new();
            for (index, (name, _)) in fields.iter().enumerate() {
                let private = name.starts_with("__");
                let hidden = private || self.hidden.contains(name);
                let member: MemberName = (*name).into();
                let access = if private {
                    MemberAccess::Private
                } else {
                    MemberAccess::Public
                };
                properties.insert(
                    member.clone(),
                    RuntimeProperty {
                        display: Some(PropertyDisplayFacts {
                            events: Default::default(),
                            is_transient: false,
                            declaration_index: index,
                            is_hidden: Some(hidden),
                            is_abstract: None,
                        }),
                        name: member,
                        is_static: false,
                        is_constant: false,
                        is_dependent: false,
                        get_access: access,
                        set_access: if self.settable && !private {
                            MemberAccess::Public
                        } else {
                            MemberAccess::Private
                        },
                        default_value: None,
                    },
                );
            }
            let methods = self
                .methods
                .iter()
                .map(|name| {
                    (
                        (*name).into(),
                        RuntimeMethod {
                            display: None,
                            name: (*name).into(),
                            is_static: false,
                            is_abstract: false,
                            is_sealed: false,
                            access: MemberAccess::Public,
                            function_name: (*name).to_string(),
                            implicit_class_argument: None,
                            role: runmat_types::ClassMethodRole::Ordinary,
                        },
                    )
                })
                .collect();
            super::register_builtin_class(
                self.class,
                RuntimeClass {
                    display: None,
                    name: self.class.into(),
                    parent: None,
                    properties,
                    methods,
                    events: Default::default(),
                },
            );
        });
    }

    /// Build an object from named values, registering the class on first use.
    /// Every object of the class has the same fields in the same order.
    pub(crate) fn construct(
        &'static self,
        runtime: Option<&RuntimeContext>,
        fields: &[(&str, &Value)],
    ) -> BuiltinResult<Value> {
        self.ensure_registered(fields);
        let object = crate::execution::object::construct_object_from_borrowed_fields(
            runtime,
            self.class.display_name(),
            fields.iter().map(|(name, value)| (*name, *value)),
        )?;
        Ok(object.into_value_and_lease().0)
    }
}

/// Compact fitted-model display lists, keyed by class name.
fn compact_displays() -> &'static Mutex<HashMap<String, &'static [&'static str]>> {
    static DISPLAYS: OnceLock<Mutex<HashMap<String, &'static [&'static str]>>> = OnceLock::new();
    DISPLAYS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The compact fitted-model display list of a registered model class.
pub(crate) fn compact_display(class: &str) -> Option<&'static [&'static str]> {
    compact_displays()
        .lock()
        .ok()
        .and_then(|map| map.get(class).copied())
}
