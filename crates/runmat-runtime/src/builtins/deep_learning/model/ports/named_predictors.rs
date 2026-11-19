//! Borrowed predictor bindings for a declared data-only input profile.
//!
//! This owner maps public `InputNames` positions to typed input layer roots.
//! It grants no topology, geometry, placement, or execution authority.

use super::{fail, K, MAX_DATA_INPUTS};
#[cfg(test)]
use crate::call::FunctionArgumentView;
use crate::context::{
    host_allocation::{host_allocation_runtime_error, HostAllocationError},
    RuntimeContext,
};
use crate::execution::ExecutionServiceError;
use crate::BuiltinResult;
use runmat_execution::CancellationToken;
use runmat_value::{StringArray, Utf16CodeUnit, Value};

// A private profile limit; not a limit of MATLAB's public InputNames.
const MAX_NAME_UNITS: usize = 1024;

pub(in crate::builtins::deep_learning::model) struct NamedPredictors<'a> {
    declaration: &'a StringArray,
    producers: [Option<usize>; MAX_DATA_INPUTS],
    runtime: Option<&'a RuntimeContext>,
    cancellation: Option<CancellationToken>,
    function: &'static str,
}

#[derive(Clone, Copy)]
#[cfg(test)]
pub(in crate::builtins::deep_learning::model) struct BoundPredictor<'a> {
    pub layer_index: usize,
    pub value: &'a Value,
}

#[cfg(test)]
pub(in crate::builtins::deep_learning::model) struct BoundPredictors<'a> {
    slots: [Option<BoundPredictor<'a>>; MAX_DATA_INPUTS],
    len: usize,
}

#[cfg(test)]
impl<'a> BoundPredictors<'a> {
    pub(in crate::builtins::deep_learning::model) fn ordered(
        &self,
    ) -> impl ExactSizeIterator<Item = BoundPredictor<'a>> + '_ {
        self.slots[..self.len]
            .iter()
            .copied()
            .map(|entry| entry.expect("admitted named input slot"))
    }
}

impl<'a> NamedPredictors<'a> {
    pub(in crate::builtins::deep_learning::model) fn admit(
        // Retain this borrow until the resulting binding is no longer used:
        // producer indices are valid only for this immutable layer sequence.
        layers: &'a [Value],
        declaration: &'a StringArray,
        runtime: Option<&'a RuntimeContext>,
        function: &'static str,
    ) -> BuiltinResult<Self> {
        let mut plan = Self {
            declaration,
            producers: [None; MAX_DATA_INPUTS],
            runtime,
            cancellation: runtime.map(RuntimeContext::cancellation),
            function,
        };
        plan.checkpoint()?;
        let [rows, columns] = declaration.shape() else {
            return Err(fail(function, "InputNames must be a row or column vector"));
        };
        declaration
            .validate_layout()
            .map_err(|error| fail(function, error))?;
        if (*rows != 1 && *columns != 1)
            || !(1..=MAX_DATA_INPUTS).contains(&declaration.data().len())
        {
            return Err(fail(
                function,
                format!("named predictor profile requires a vector of 1 through {MAX_DATA_INPUTS} input names"),
            ));
        }
        for (index, value) in declaration.data().iter().enumerate() {
            plan.checkpoint()?;
            let name = value
                .as_str()
                .filter(|name| valid_name(name))
                .ok_or_else(|| {
                    fail(
                        function,
                        "InputNames must contain nonmissing, nonempty bounded names",
                    )
                })?;
            if declaration.data()[..index]
                .iter()
                .any(|other| other.as_str() == Some(name))
            {
                return Err(fail(function, "duplicate declared input name"));
            }
        }
        for (layer_index, layer) in layers.iter().enumerate() {
            if layer_index.is_multiple_of(128) {
                plan.checkpoint()?;
            }
            let Value::Object(layer) = layer else {
                return Err(fail(
                    function,
                    "named input topology requires typed layer objects",
                ));
            };
            if !K::from_identity(layer.class_name()).is_some_and(K::is_input) {
                continue;
            }
            plan.checkpoint()?;
            let root = layer
                .property("Name")
                .and_then(RootName::borrow)
                .ok_or_else(|| {
                    fail(
                        function,
                        "each predictor root requires an explicit bounded layer name",
                    )
                })?;
            let index = plan
                .names()
                .position(|name| root.matches(name))
                .ok_or_else(|| fail(function, "InputNames omits a typed predictor root"))?;
            if plan.producers[index].replace(layer_index).is_some() {
                return Err(fail(
                    function,
                    "declared input matches multiple predictor roots",
                ));
            }
        }
        if plan.producers[..plan.len()].iter().any(Option::is_none) {
            return Err(fail(
                function,
                "InputNames contains a name that is not a typed predictor root",
            ));
        }
        plan.checkpoint()?;
        Ok(plan)
    }

    fn names(&self) -> impl ExactSizeIterator<Item = &str> {
        self.declaration
            .data()
            .iter()
            .map(|name| name.as_str().expect("admitted InputNames"))
    }

    fn len(&self) -> usize {
        self.declaration.data().len()
    }

    pub(in crate::builtins::deep_learning::model) fn root_count(&self) -> usize {
        self.len()
    }

    // A published named-root profile uses a canonical row. Validate a known
    // MAT carrier before decode_text clones any of its names.
    pub(in crate::builtins::deep_learning::model) fn persisted_row(
        value: &Value,
        function: &'static str,
    ) -> BuiltinResult<[usize; 2]> {
        let invalid = || {
            fail(
                function,
                "named InputNames must be a bounded row of data-root names",
            )
        };
        let (shape, count) = match value {
            Value::StringArray(names) => (names.shape(), names.data().len()),
            Value::Cell(names) => (names.shape(), names.data().len()),
            _ => return Err(invalid()),
        };
        if !(2..=MAX_DATA_INPUTS).contains(&count) || shape != [1, count] {
            return Err(invalid());
        }
        let bounded = match value {
            Value::StringArray(names) => {
                names.validate_layout().is_ok()
                    && names
                        .data()
                        .iter()
                        .all(|name| name.as_str().is_some_and(valid_name))
            }
            Value::Cell(names) => {
                names.validate_layout().is_ok()
                    && names
                        .data()
                        .iter()
                        .all(|name| RootName::borrow(name).is_some())
            }
            _ => unreachable!("matched MAT carrier"),
        };
        if !bounded {
            return Err(invalid());
        }
        Ok([1, count])
    }

    // The host executor still binds one primary predictor. The test callers
    // exercise these helpers until the host plan consumes every bound root.
    #[cfg(test)]
    pub(in crate::builtins::deep_learning::model) fn bind_named<'b>(
        &'b self,
        named: &[(&str, &'b Value)],
    ) -> BuiltinResult<BoundPredictors<'b>> {
        let mut output = self.prepare_binding(named.len())?;
        for &(name, value) in named {
            self.checkpoint()?;
            if !valid_name(name) {
                return Err(fail(
                    self.function,
                    "supplied input name is not a bounded nonempty name",
                ));
            }
            let index = self
                .names()
                .position(|expected| expected == name)
                .ok_or_else(|| fail(self.function, "supplied input name is not declared"))?;
            if output.slots[index]
                .replace(self.binding(index, value))
                .is_some()
            {
                return Err(fail(self.function, "duplicate supplied input name"));
            }
        }
        self.checkpoint()?;
        Ok(output)
    }

    #[cfg(test)]
    pub(in crate::builtins::deep_learning::model) fn bind_positional<'b>(
        &'b self,
        values: FunctionArgumentView<'b>,
    ) -> BuiltinResult<BoundPredictors<'b>> {
        let mut output = self.prepare_binding(values.len())?;
        for (index, value) in values.into_iter().enumerate() {
            self.checkpoint()?;
            output.slots[index] = Some(self.binding(index, value));
        }
        self.checkpoint()?;
        Ok(output)
    }

    #[cfg(test)]
    fn prepare_binding(&self, len: usize) -> BuiltinResult<BoundPredictors<'_>> {
        self.checkpoint()?;
        if len != self.len() {
            return Err(fail(
                self.function,
                "predictor value count must match InputNames",
            ));
        }
        Ok(BoundPredictors {
            slots: [None; MAX_DATA_INPUTS],
            len,
        })
    }

    #[cfg(test)]
    fn binding<'b>(&self, index: usize, value: &'b Value) -> BoundPredictor<'b> {
        BoundPredictor {
            layer_index: self.producers[index].expect("admitted predictor root"),
            value,
        }
    }

    pub(in crate::builtins::deep_learning::model) fn checkpoint(&self) -> BuiltinResult<()> {
        if let (Some(runtime), Some(token)) = (self.runtime, &self.cancellation) {
            if token.is_cancelled() {
                return Err(
                    ExecutionServiceError::Cancelled.into_runtime_error_in_context(Some(runtime))
                );
            }
            if !token.same_generation(&runtime.cancellation()) {
                return Err(host_allocation_runtime_error(
                    Some(runtime),
                    "RunMat:deepLearning:InputBinding",
                    "named input binding lost its selected invocation",
                    HostAllocationError::StaleAuthority,
                ));
            }
        }
        Ok(())
    }
}

fn valid_name(name: &str) -> bool {
    !name.is_empty() && name.len() <= MAX_NAME_UNITS && !name.as_bytes().contains(&0)
}

#[derive(Clone, Copy)]
enum RootName<'a> {
    Text(&'a str),
    CodeUnits(&'a [Utf16CodeUnit]),
}

impl<'a> RootName<'a> {
    fn borrow(value: &'a Value) -> Option<Self> {
        let text = match value {
            Value::String(text) => text.as_str(),
            Value::StringArray(text)
                if text.shape() == [1, 1] && text.validate_layout().is_ok() =>
            {
                text.data()[0].as_str()
            }
            Value::CharArray(text)
                if text.rows == 1
                    && (1..=MAX_NAME_UNITS).contains(&text.cols)
                    && text.shape().len() == 2
                    && text.validate_layout().is_ok() =>
            {
                return Some(Self::CodeUnits(text.data()))
            }
            _ => None,
        }?;
        valid_name(text).then_some(Self::Text(text))
    }

    fn matches(self, expected: &str) -> bool {
        match self {
            Self::Text(text) => text == expected,
            Self::CodeUnits(text) => text
                .iter()
                .map(|unit| unit.raw())
                .eq(expected.encode_utf16()),
        }
    }
}

#[cfg(test)]
mod tests;
