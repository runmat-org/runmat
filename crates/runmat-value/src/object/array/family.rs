//! Flat standard value-class families admitted in object arrays.

use runmat_types::{standard, ClassIdentity, StaticClassIdentity};

use crate::Value;

/// A closed set of framework classes that may share one nominal array class.
/// Source-selected objects and handles keep their ordinary class authority.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BuiltinObjectArrayFamily {
    Layer,
    DiagnosticRecord,
}

impl BuiltinObjectArrayFamily {
    pub fn from_root(class: &ClassIdentity) -> Option<Self> {
        [Self::Layer, Self::DiagnosticRecord]
            .into_iter()
            .find(|family| class.is(family.root()))
    }

    pub fn root(self) -> StaticClassIdentity {
        match self {
            Self::Layer => standard::LAYER_CLASS,
            Self::DiagnosticRecord => standard::UNIT_TEST_DIAGNOSTIC_RECORD,
        }
    }

    pub fn leaf_class(self, class: &ClassIdentity) -> Option<StaticClassIdentity> {
        match self {
            Self::Layer => standard::layer_array_leaf(class),
            Self::DiagnosticRecord => [
                standard::UNIT_TEST_QUALIFICATION_RECORD,
                standard::UNIT_TEST_LOGGED_RECORD,
                standard::UNIT_TEST_EXCEPTION_RECORD,
            ]
            .into_iter()
            .find(|&member| class.is(member)),
        }
    }

    pub fn leaf(self, value: &Value) -> Option<StaticClassIdentity> {
        let Value::Object(value) = value else {
            return None;
        };
        if value.selected_class().is_some() {
            return None;
        }
        self.leaf_class(value.class_name())
    }

    /// A selection with one concrete type uses that class; a mixed or
    /// empty selection of a family-root array uses the root.
    pub fn common_class<'a>(
        self,
        values: impl IntoIterator<Item = Option<&'a Value>>,
    ) -> Option<StaticClassIdentity> {
        let mut class = None;
        for value in values {
            let leaf = self.leaf(value?)?;
            class = Some(match class {
                Some(current) if current != leaf => self.root(),
                _ => leaf,
            });
        }
        Some(class.unwrap_or_else(|| self.root()))
    }
}
