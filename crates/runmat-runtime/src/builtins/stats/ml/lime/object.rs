//! The `lime` class: 14 read-only properties and the private options that
//! `fit` reuses.

use std::collections::HashMap;

use runmat_types::{standard, MemberAccess, MemberName};
use runmat_value::Value;

use super::invalid;
use crate::class_registry::{ClassRegistration, RuntimeClass, RuntimeProperty};
use crate::context::RuntimeContext;
use crate::BuiltinResult;

pub(super) const PROPERTIES: [&str; 14] = [
    "BlackboxModel",
    "CategoricalPredictors",
    "DataLocality",
    "NumImportantPredictors",
    "NumSyntheticData",
    "QueryPoint",
    "Type",
    "X",
    "BlackboxFitted",
    "Fitted",
    "ImportantPredictors",
    "SimpleModel",
    "SimpleModelFitted",
    "SyntheticData",
];
pub(super) const OPTIONS: &str = "__runmat_lime_options";
pub(super) const PLOT_NAMES: &str = "__runmat_lime_plot_names";
pub(super) const PLOT_VALUES: &str = "__runmat_lime_plot_values";

static REGISTERED: ClassRegistration = ClassRegistration::new(standard::LIME);

fn ensure_class() {
    REGISTERED.ensure(|| {
        let mut properties = HashMap::new();
        let private = [OPTIONS, PLOT_NAMES, PLOT_VALUES];
        for name in PROPERTIES.iter().chain(private.iter()) {
            let member: MemberName = (*name).into();
            properties.insert(
                member.clone(),
                RuntimeProperty {
                    display: None,
                    name: member,
                    is_static: false,
                    is_constant: false,
                    is_dependent: false,
                    get_access: if private.contains(name) {
                        MemberAccess::Private
                    } else {
                        MemberAccess::Public
                    },
                    set_access: MemberAccess::Private,
                    default_value: None,
                },
            );
        }
        crate::class_registry::register_builtin_class(
            standard::LIME,
            RuntimeClass {
                display: None,
                name: standard::LIME.into(),
                parent: None,
                properties,
                methods: HashMap::new(),
                events: Default::default(),
            },
        );
    });
}

pub(crate) fn is_lime_object(value: &Value) -> bool {
    matches!(value, Value::Object(object) if object.class_name().is(standard::LIME))
}

/// Every property value, public ones in documented order then the private ones.
pub(super) struct Fields {
    pub values: HashMap<&'static str, Value>,
}

impl Fields {
    pub(super) fn new() -> Self {
        Self {
            values: HashMap::new(),
        }
    }

    pub(super) fn set(&mut self, name: &'static str, value: Value) {
        self.values.insert(name, value);
    }

    pub(super) fn read(object: &Value) -> BuiltinResult<Self> {
        let Value::Object(instance) = object else {
            return Err(invalid("expected a lime object"));
        };
        let mut fields = Self::new();
        for name in PROPERTIES
            .iter()
            .chain([OPTIONS, PLOT_NAMES, PLOT_VALUES].iter())
        {
            let value = instance
                .properties()
                .get(name)
                .cloned()
                .ok_or_else(|| invalid(format!("the lime object has no {name} property")))?;
            fields.values.insert(name, value);
        }
        Ok(fields)
    }

    pub(super) fn get(&self, name: &str) -> &Value {
        self.values.get(name).expect("lime property")
    }

    pub(super) fn build(&self, runtime: &RuntimeContext) -> BuiltinResult<Value> {
        ensure_class();
        let order: Vec<(&str, &Value)> = PROPERTIES
            .iter()
            .chain([OPTIONS, PLOT_NAMES, PLOT_VALUES].iter())
            .map(|name| {
                (
                    *name,
                    self.values
                        .get(name)
                        .expect("every lime property is set before construction"),
                )
            })
            .collect();
        let object = crate::execution::object::construct_object_from_borrowed_fields(
            Some(runtime),
            standard::LIME.display_name(),
            order.into_iter(),
        )?;
        Ok(object.into_value_and_lease().0)
    }
}
