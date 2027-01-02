//! Static argument checks for time-sampled and callable-backed signals.
//!
//! Diagnostics are raised only for facts proven incompatible with the runtime
//! admission rules; unknown kinds, shapes, and option names never error. Codes
//! shared with fixed-arity policy constructors keep their meaning.

use super::descriptor::{FunctionSignalOption, FunctionSignalOptions};
use crate::{
    catalog::{argument_error, finish_fixed},
    fea_contract::{
        constructor_inference::{host_text, possible_object},
        policy_types::{
            classes::{SIGNAL_DOMAIN, SIGNAL_EXTRAPOLATION, SIGNAL_INTERPOLATION, SIGNAL_SAMPLING},
            inference::{policy_object, VectorRule, ARITY, NUMERIC, RESIDENT, SHAPE, TEXT, TYPED},
        },
    },
    BuiltinCatalogEntry,
};
use runmat_types::{
    CallInference, CallRequest, InferenceDiagnostic, NumericDomain, ResidencyFact,
    StaticClassIdentity, ValueFact, ValueKindFact,
};

pub const CALLABLE: &str = "RM-CATALOG-FEA-SIGNAL-CALLABLE";
pub const OPTION: &str = "RM-CATALOG-FEA-SIGNAL-OPTION";
pub const ARGUMENTS: &str = "RM-CATALOG-FEA-SIGNAL-ARGUMENTS";

/// Ordinate layout of one signal class.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize)]
pub enum SignalShape {
    Scalar,
    Vector3,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize)]
pub struct SignalForm {
    pub class: StaticClassIdentity,
    pub shape: SignalShape,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SampleLayout {
    Rows,
    Columns,
}

impl SignalShape {
    pub const fn components(self) -> usize {
        match self {
            Self::Scalar => 1,
            Self::Vector3 => 3,
        }
    }

    /// Match either orientation without multiplying extents. For a square
    /// matrix the runtime takes samples in rows. The checker only asks if
    /// at least one orientation is possible when some extents are unknown.
    pub fn layout(
        self,
        rows: Option<usize>,
        cols: Option<usize>,
        times: Option<usize>,
    ) -> Option<SampleLayout> {
        let width = self.components();
        let samples = |n: Option<usize>| n.is_none_or(|n| n >= 2 && times.is_none_or(|t| n == t));
        let components = |n: Option<usize>| n.is_none_or(|n| n == width);
        if times.is_some_and(|t| t < 2) {
            return None;
        }
        if samples(rows) && components(cols) {
            Some(SampleLayout::Rows)
        } else if components(rows) && samples(cols) {
            Some(SampleLayout::Columns)
        } else {
            None
        }
    }

    pub(crate) fn possible(self, fact: &ValueFact, times: Option<usize>) -> bool {
        if fact.shape.rank().is_some_and(|rank| rank != 2) {
            return false;
        }
        match fact.shape.known_dims().as_deref() {
            Some(&[rows, cols]) => self.layout(rows, cols, times).is_some(),
            None => true,
            _ => false,
        }
    }
}

/// `fea.<Quantity>Signal.fromTimeSamples(id, times, values, interpolation, extrapolation)`.
pub fn infer_time_samples(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
    class: StaticClassIdentity,
    shape: SignalShape,
) -> CallInference {
    let arguments = &request.arguments;
    let mut diagnostics = Vec::new();
    if !entry.descriptor.accepts_input_count(arguments.len()) {
        diagnostics.push(argument_error(
            ARITY,
            format!(
                "{} requires id, times, values, interpolation, and extrapolation",
                entry.identity.name
            ),
            arguments.len().min(5),
        ));
    }
    let times = arguments.get(1).and_then(count);
    for (index, fact) in arguments.iter().enumerate().take(5) {
        let failure = if resident(fact) {
            Some((
                RESIDENT,
                "signal constructor arguments are host values; gather device data explicitly",
            ))
        } else {
            match index {
                0 => (!host_text(fact)
                    || !crate::fea_contract::catalog_entry::IdentifierForm::Reference(class)
                        .possible(request, 0))
                .then_some((TEXT, "signal id must be nonblank text")),
                1 => real_numeric(fact).or_else(|| {
                    (!SignalShape::Scalar.possible(fact, None))
                        .then_some((SHAPE, "times must be a vector of at least two samples"))
                }),
                2 => real_numeric(fact).or_else(|| {
                    (!shape.possible(fact, times)).then_some((
                        SHAPE,
                        "values must hold one sample per time in the signal's shape",
                    ))
                }),
                3 => (!possible_object(fact, &[SIGNAL_INTERPOLATION])).then_some((
                    TYPED,
                    "interpolation must be a fea.SignalInterpolation policy",
                )),
                _ => (!possible_object(fact, &[SIGNAL_EXTRAPOLATION])).then_some((
                    TYPED,
                    "extrapolation must be a fea.SignalExtrapolation policy",
                )),
            }
        };
        if let Some((code, message)) = failure {
            diagnostics.push(argument_error(code, message, index));
        }
    }
    if request
        .literals
        .literal_args
        .get(1)
        .is_some_and(|v| !VectorRule::SamplingPoints.possible_literal(v))
    {
        diagnostics.push(argument_error(
            NUMERIC,
            VectorRule::SamplingPoints.requirement(),
            1,
        ));
    }
    if request
        .literals
        .literal_args
        .get(2)
        .is_some_and(crate::fea_contract::quantity_entry::nonfinite_component)
    {
        diagnostics.push(argument_error(NUMERIC, "signal values must be finite", 2));
    }
    finish_fixed(entry, request, policy_object(class), diagnostics)
}

/// `fea.<Quantity>Signal.fromFunction(id, callable, domain, sampling, Name, Value, ...)`.
pub fn infer_function_signal(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
    class: StaticClassIdentity,
) -> CallInference {
    let arguments = &request.arguments;
    let mut diagnostics = Vec::new();
    let names = FunctionSignalOptions::names(entry.descriptor, arguments.len());
    if names.is_none() {
        diagnostics.push(argument_error(
            ARITY,
            format!(
                "{} requires id, callable, domain, sampling, and complete Name/Value pairs",
                entry.identity.name
            ),
            arguments.len(),
        ));
    }
    for (index, fact) in arguments.iter().enumerate().take(4) {
        let failure = if resident(fact) {
            Some((
                RESIDENT,
                "signal constructor arguments are host values; gather device data explicitly",
            ))
        } else {
            match index {
                0 => (!host_text(fact)
                    || !crate::fea_contract::catalog_entry::IdentifierForm::Reference(class)
                        .possible(request, 0))
                .then_some((TEXT, "signal id must be nonblank text")),
                1 => (!matches!(
                    fact.kind,
                    ValueKindFact::Unknown | ValueKindFact::Callable(_)
                ))
                .then_some((
                    CALLABLE,
                    "the generator must be a function handle or closure",
                )),
                2 => (!possible_object(fact, &[SIGNAL_DOMAIN]))
                    .then_some((TYPED, "domain must be a fea.SignalDomain value")),
                _ => (!possible_object(fact, &[SIGNAL_SAMPLING]))
                    .then_some((TYPED, "sampling must be a fea.SignalSampling value")),
            }
        };
        if let Some((code, message)) = failure {
            diagnostics.push(argument_error(code, message, index));
        }
    }
    let mut seen = FunctionSignalOptions::default();
    for index in names.into_iter().flatten() {
        diagnostics.extend(function_option(request, index, &mut seen));
    }
    finish_fixed(entry, request, policy_object(class), diagnostics)
}

fn function_option(
    request: &CallRequest,
    index: usize,
    seen: &mut FunctionSignalOptions,
) -> Vec<InferenceDiagnostic> {
    let mut diagnostics = Vec::new();
    let name = &request.arguments[index];
    if resident(name) || !host_text(name) {
        diagnostics.push(argument_error(
            OPTION,
            "fromFunction option names must be text scalars",
            index,
        ));
    }
    let value = request.arguments.get(index + 1);
    if value.is_some_and(resident) {
        diagnostics.push(argument_error(
            RESIDENT,
            "fromFunction option values are host values",
            index + 1,
        ));
    }
    let Some(literal) = request.literals.literal_string_at(index) else {
        return diagnostics;
    };
    let option = match seen.select(&literal) {
        Ok(option) => option,
        Err(message) => {
            diagnostics.push(argument_error(OPTION, message, index));
            return diagnostics;
        }
    };
    let Some(value) = value else {
        return diagnostics;
    };
    let failure = match option {
        FunctionSignalOption::Arguments => {
            (!possible_arguments(value)).then_some((ARGUMENTS,
                "Arguments must be a cell array of real scalars or vectors, logical scalars, or text scalars"))
        }
        FunctionSignalOption::Interpolation => (!possible_object(value, &[SIGNAL_INTERPOLATION]))
            .then_some((TYPED,"Interpolation must be a fea.SignalInterpolation policy")),
        FunctionSignalOption::Extrapolation => (!possible_object(value, &[SIGNAL_EXTRAPOLATION]))
            .then_some((TYPED,"Extrapolation must be a fea.SignalExtrapolation policy")),
    };
    if let Some((code, message)) = failure {
        diagnostics.push(argument_error(code, message, index + 1));
    }
    diagnostics
}

fn possible_arguments(fact: &ValueFact) -> bool {
    match &fact.kind {
        ValueKindFact::Unknown => true,
        ValueKindFact::Cell(cell) => {
            cell.elements.iter().all(possible_argument)
                && (cell.elements_complete
                    || count(fact).is_none_or(|n| n == 0)
                    || possible_argument(&cell.element))
        }
        _ => false,
    }
}

fn possible_argument(fact: &ValueFact) -> bool {
    if resident(fact) || fact.storage == runmat_types::StorageFact::Sparse {
        return false;
    }
    match fact.kind {
        ValueKindFact::Unknown | ValueKindFact::Never => true,
        ValueKindFact::String | ValueKindFact::Character => host_text(fact),
        ValueKindFact::Logical => !fact.shape.is_definitely_nonscalar(),
        ValueKindFact::Numeric(_) => {
            real_numeric(fact).is_none()
                && crate::fea_contract::policy_types::inference::possible_vector(&fact.shape, 1)
        }
        _ => false,
    }
}

fn resident(fact: &ValueFact) -> bool {
    matches!(fact.residency, ResidencyFact::Device { .. })
}

fn count(fact: &ValueFact) -> Option<usize> {
    fact.shape.element_count()
}

fn real_numeric(fact: &ValueFact) -> Option<(&'static str, &'static str)> {
    let real = match &fact.kind {
        ValueKindFact::Unknown => true,
        ValueKindFact::Numeric(numeric) => numeric.domain == NumericDomain::Real,
        _ => false,
    };
    (!real || fact.storage == runmat_types::StorageFact::Sparse)
        .then_some((NUMERIC, "expected a real numeric array"))
}
