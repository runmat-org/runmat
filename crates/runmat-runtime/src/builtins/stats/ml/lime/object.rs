//! The `lime` class: 14 read-only properties and the private options that
//! `fit` reuses.

use std::collections::HashMap;

use runmat_types::standard;
use runmat_value::Value;

use super::invalid;
use crate::class_registry::model_class::{ModelClass, ModelDisplay};
use crate::context::RuntimeContext;
use crate::BuiltinResult;

/// Public properties in the order the lime display lists them.
pub(super) const PROPERTIES: [&str; 14] = [
    "BlackboxModel",
    "DataLocality",
    "CategoricalPredictors",
    "Type",
    "X",
    "QueryPoint",
    "NumImportantPredictors",
    "NumSyntheticData",
    "SyntheticData",
    "Fitted",
    "SimpleModel",
    "ImportantPredictors",
    "BlackboxFitted",
    "SimpleModelFitted",
];
pub(super) const OPTIONS: &str = "__runmat_lime_options";
pub(super) const PLOT_NAMES: &str = "__runmat_lime_plot_names";
pub(super) const PLOT_VALUES: &str = "__runmat_lime_plot_values";

static CLASS: ModelClass = ModelClass {
    class: standard::LIME,
    hidden: &[],
    settable: false,
    methods: &["fit", "plot"],
    display: ModelDisplay::Properties,
};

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
        CLASS.construct(Some(runtime), &order)
    }
}
