//! Retained function and call contracts shared by the frontend and executors.
//!
//! These are serialized in HIR, MIR, and native products. Keep their wire
//! representation independent of a parser or frontend crate.

use crate::{
    BindingId, ClassMethodRole, FunctionArgDefaultValue, FunctionArgSizeSpec, FunctionArgValidator,
    FunctionId,
};
use serde::{
    de::{value::MapAccessDeserializer, Error as _, MapAccess, Visitor},
    Deserialize, Deserializer, Serialize,
};

mod input_layout;
pub use input_layout::{
    required_fixed_input_minimum, FunctionInputLayout, FunctionInputLayoutError,
};

#[derive(Debug, PartialEq, Clone, Serialize, Deserialize)]
pub enum FunctionKind {
    Named,
    Anonymous,
    SyntheticEntrypoint,
    ClassMethod {
        is_static: bool,
        role: ClassMethodRole,
    },
}

#[derive(Debug, PartialEq, Clone, Serialize, Deserialize, Default)]
pub struct FunctionModifiers {
    pub isolated: bool,
    pub is_async: bool,
}

/// The destination of one fixed argument in declaration order. A discarded
/// input still occupies a caller position but has no callee binding.
#[derive(Debug, PartialEq, Eq, Clone, Copy, Serialize, Deserialize)]
pub enum FunctionInputTarget<T> {
    Bind(T),
    Ignore,
}

#[derive(Debug, PartialEq, Clone, Serialize, Deserialize, Default)]
pub struct FunctionAbi {
    pub fixed_inputs: Vec<BindingId>,
    pub varargin: Option<BindingId>,
    pub fixed_outputs: Vec<BindingId>,
    pub varargout: Option<BindingId>,
    pub implicit_nargin: Option<BindingId>,
    pub implicit_nargout: Option<BindingId>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_ordered_inputs"
    )]
    pub ordered_inputs: Option<OrderedFunctionInputs>,
}

/// Retained positional facts not already owned by the lexical ABI. Ordinals
/// are zero-based; neither names nor destination locals are stored here.
#[derive(Debug, PartialEq, Eq, Clone, Serialize)]
pub struct OrderedFunctionInputs {
    ignored: Vec<usize>,
    minimum_fixed: usize,
}

fn deserialize_ordered_inputs<'de, D>(
    deserializer: D,
) -> Result<Option<OrderedFunctionInputs>, D::Error>
where
    D: Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Stored {
        ignored: Vec<usize>,
        minimum_fixed: usize,
    }
    struct Object;
    impl<'de> Visitor<'de> for Object {
        type Value = Stored;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("an ordered function input object")
        }

        fn visit_map<M: MapAccess<'de>>(self, map: M) -> Result<Self::Value, M::Error> {
            Stored::deserialize(MapAccessDeserializer::new(map))
        }
    }

    // A missing field is legacy. An explicit null or empty record is not a
    // second spelling for the legacy ABI.
    let Stored {
        ignored,
        minimum_fixed,
    } = deserializer.deserialize_map(Object)?;
    if ignored.is_empty() || ignored.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(D::Error::custom(
            "ignored input ordinals must be nonempty and strictly increasing",
        ));
    }
    Ok(Some(OrderedFunctionInputs {
        ignored,
        minimum_fixed,
    }))
}

impl OrderedFunctionInputs {
    pub fn from_layout(layout: &FunctionInputLayout<BindingId>) -> Option<Self> {
        let ignored: Vec<_> = layout
            .fixed()
            .iter()
            .enumerate()
            .filter_map(|(ordinal, target)| {
                (*target == FunctionInputTarget::Ignore).then_some(ordinal)
            })
            .collect();
        (!ignored.is_empty()).then_some(Self {
            ignored,
            minimum_fixed: layout.minimum_fixed(),
        })
    }
}

impl FunctionAbi {
    /// Reconstruct the shared checked layout in the exact body owner's
    /// namespace. The reader must then validate the owning body's locals and
    /// argument-validation metadata before creating an executable frame.
    pub fn ordered_input_layout(
        &self,
        function: FunctionId,
    ) -> Result<Option<FunctionInputLayout<BindingId>>, String> {
        let Some(ordered) = &self.ordered_inputs else {
            return Ok(None);
        };
        let named = match self.varargin {
            Some(variadic) => {
                let (_, named) = self
                    .fixed_inputs
                    .split_last()
                    .filter(|(last, _)| **last == variadic)
                    .ok_or("ordered lexical inputs do not end in their varargin binding")?;
                named
            }
            None => self.fixed_inputs.as_slice(),
        };
        let width = named
            .len()
            .checked_add(ordered.ignored.len())
            .ok_or("ordered fixed input count exceeds the supported argument count")?;
        if ordered.ignored.last().is_none_or(|last| *last >= width) {
            return Err("ignored input ordinal is outside the fixed input count".into());
        }
        let mut ignored = ordered.ignored.iter().copied().peekable();
        let mut bindings = named.iter().copied();
        let mut fixed = Vec::with_capacity(width);
        for ordinal in 0..width {
            fixed.push(if ignored.next_if_eq(&ordinal).is_some() {
                FunctionInputTarget::Ignore
            } else {
                FunctionInputTarget::Bind(
                    bindings
                        .next()
                        .ok_or("ordered inputs exceed their lexical binding inventory")?,
                )
            });
        }
        FunctionInputLayout::checked(function, fixed, ordered.minimum_fixed, self.varargin)
            .map(Some)
            .map_err(|error| error.to_string())
    }

    /// Fixed result bindings in declaration order, excluding the separately
    /// expanded `varargout` binding retained in the stored declaration list.
    pub fn fixed_output_bindings(&self) -> impl Iterator<Item = &BindingId> {
        self.fixed_outputs
            .iter()
            .filter(|binding| Some(**binding) != self.varargout)
    }
}

#[derive(Debug, PartialEq, Clone, Serialize, Deserialize)]
pub struct FunctionArgumentValidation {
    pub binding: BindingId,
    pub size: Option<FunctionArgSizeSpec>,
    pub class_name: Option<String>,
    pub validators: Vec<FunctionArgValidator>,
    pub default_value: Option<FunctionArgDefaultValue>,
}

#[derive(Debug, PartialEq, Clone, Serialize, Deserialize)]
pub struct CapturedBinding {
    pub binding: BindingId,
    pub from_function: FunctionId,
}

#[derive(Debug, PartialEq, Clone, Serialize, Deserialize)]
pub enum CallSyntax {
    Plain,
    Method,
    DottedInvoke,
    Command,
}

#[derive(Debug, PartialEq, Clone, Serialize, Deserialize)]
pub enum WorkspaceEffect {
    None,
    ReadsWorkspace,
    CreatesBinding,
    ClearsBinding,
    ClearsFunctionCache,
    MutatesGlobal,
    MutatesPersistent,
    LoadsExternalBindings,
    DynamicEval,
}

#[derive(Debug, PartialEq, Clone, Serialize, Deserialize)]
pub enum EnvironmentEffect {
    PathMutation,
    WorkingDirectoryMutation,
    FunctionCacheInvalidation,
    DynamicLookupInvalidation,
}

#[derive(Debug, PartialEq, Eq, Clone, Hash, Serialize, Deserialize)]
pub struct StringLiteral(pub String);

impl StringLiteral {
    /// Decode the source spelling into the text observed by execution.
    pub fn runtime_text(&self) -> String {
        if self.0.starts_with('"') && self.0.ends_with('"') && self.0.len() >= 2 {
            self.0[1..self.0.len() - 1].replace("\"\"", "\"")
        } else if self.0.starts_with('\'') && self.0.ends_with('\'') && self.0.len() >= 2 {
            self.0[1..self.0.len() - 1].replace("''", "'")
        } else {
            self.0.clone()
        }
    }

    pub fn is_character_row(&self) -> bool {
        self.0.starts_with('\'') && self.0.ends_with('\'') && self.0.len() >= 2
    }
}
