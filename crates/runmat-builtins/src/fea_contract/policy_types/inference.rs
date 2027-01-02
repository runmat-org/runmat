//! Static argument checks for typed FEA policy constructors.
//!
//! Every policy constructor has a positional signature (required arguments,
//! then optional trailing ones) and returns one immutable host object of a known class. The checks below only reject
//! arguments whose kind, shape, or residency is proven incompatible with the
//! runtime admission rules; unknown facts never produce a diagnostic.

use crate::fea_contract::constructor_inference::{host_text, possible_object};
use crate::fea_contract::policy_choices::inference::SignalShape;
use crate::{
    catalog::{argument_error, finish_fixed},
    BuiltinCatalogEntry,
};
use runmat_types::{
    CallInference, CallRequest, DimensionFact, InferenceDiagnostic, NumericDomain, ObjectFact,
    ResidencyFact, ShapeFact, StaticClassIdentity, StorageFact, ValueFact, ValueKindFact,
};
use std::collections::BTreeMap;

pub const ARITY: &str = "RM-CATALOG-FEA-POLICY-ARITY";
pub const TEXT: &str = "RM-CATALOG-FEA-POLICY-TEXT";
pub const NUMERIC: &str = "RM-CATALOG-FEA-POLICY-NUMERIC";
pub const SHAPE: &str = "RM-CATALOG-FEA-POLICY-SHAPE";
pub const LOGICAL: &str = "RM-CATALOG-FEA-POLICY-LOGICAL";
pub const TYPED: &str = "RM-CATALOG-FEA-POLICY-TYPED";
pub const RESIDENT: &str = "RM-CATALOG-FEA-POLICY-RESIDENT";

/// Values are compared after conversion to their stored binary64 representation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum VectorRule {
    Ordinates,
    SpectrumAxis,
    SamplingPoints,
}

impl VectorRule {
    pub const fn minimum(self) -> usize {
        match self {
            Self::SamplingPoints => 2,
            Self::SpectrumAxis | Self::Ordinates => 1,
        }
    }

    fn valid_component(self, previous: Option<f64>, value: f64) -> bool {
        value.is_finite()
            && (self != Self::SpectrumAxis || value > 0.0)
            && (self == Self::Ordinates || previous.is_none_or(|last| last < value))
    }

    pub fn accepts(self, values: &[f64]) -> bool {
        values.len() >= self.minimum()
            && values
                .iter()
                .enumerate()
                .all(|(i, &n)| self.valid_component(i.checked_sub(1).map(|j| values[j]), n))
    }

    pub fn requirement(self) -> &'static str {
        match self {
            Self::SamplingPoints => {
                "signal sampling requires at least two finite, strictly increasing points"
            }
            Self::SpectrumAxis => "spectrum axis must be positive and strictly increasing",
            Self::Ordinates => "spectrum ordinates must be finite",
        }
    }

    pub(crate) fn possible_literal(self, literal: &runmat_types::LiteralValue) -> bool {
        use runmat_types::{LiteralContext, LiteralValue as L};
        let mut previous = None;
        let mut check = |item: &L| {
            let Some(number) = LiteralContext::numeric_from_literal(item) else {
                return true;
            };
            let valid = self.valid_component(previous, number);
            previous = Some(number);
            valid
        };
        match literal {
            L::Vector(values) => values.iter().all(check),
            L::Matrix(rows) if rows.len() == 1 || rows.iter().all(|r| r.len() == 1) => {
                rows.iter().flatten().all(check)
            }
            scalar => check(scalar),
        }
    }
}

/// Statically checkable admission rule for one positional argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum PolicyArg {
    /// Character row vector or string scalar.
    Text,
    /// A nonblank object identifier.
    Identifier,
    /// Real numeric scalar; integer classes are admitted.
    RealScalar,
    /// Nonnegative integer-valued numeric scalar (sample counts, ceilings).
    Count,
    /// Nonempty real numeric row or column vector.
    RealVector { rule: VectorRule },
    /// Real numeric vector with exactly three components.
    RealVector3,
    /// Real scalar or three-component vector. Ordinates in one call must
    /// have the same component count, including both limits of a jump.
    ScalarOrVector3,
    /// Logical scalar; numeric zero and one are rejected by the runtime.
    Logical,
    /// One host object of any listed class.
    Typed(&'static [StaticClassIdentity]),
    /// One host object of a listed class, or a cell array of such objects.
    TypedOrCell(&'static [StaticClassIdentity]),
    /// A row or column cell array holding at least `minimum` such objects.
    TypedCell {
        classes: &'static [StaticClassIdentity],
        minimum: usize,
    },
    /// At least two ordered knots with ordinates of the declared shape.
    SignalKnots(SignalShape),
    /// A trailing argument the caller may omit; when present it follows the inner rule.
    /// Only trailing positions may be optional.
    Optional(&'static PolicyArg),
}

/// A row or column can satisfy the length constraint if its unknown extents
/// can be completed in either orientation.
pub fn vector_dimensions(rows: Option<usize>, columns: Option<usize>, minimum: usize) -> bool {
    let fits = |side: Option<usize>, length: Option<usize>| {
        side.is_none_or(|n| n == 1) && length.is_none_or(|n| n >= minimum)
    };
    fits(rows, columns) || fits(columns, rows)
}

pub(crate) fn possible_vector(shape: &ShapeFact, minimum: usize) -> bool {
    match shape {
        ShapeFact::Unknown => true,
        ShapeFact::Scalar => minimum <= 1,
        ShapeFact::Ranked { rank } => *rank == 2,
        ShapeFact::Shaped { dims } => {
            let extent = |d: &DimensionFact| match d {
                DimensionFact::Known(n) => Some(*n),
                _ => None,
            };
            matches!(dims.as_slice(), [r, c] if vector_dimensions(extent(r), extent(c), minimum))
        }
    }
}

/// A partially known vector must still fit one permitted orientation.
pub fn vector3_dimensions(rows: Option<usize>, columns: Option<usize>) -> bool {
    let fits = |r, c| rows.is_none_or(|n| n == r) && columns.is_none_or(|n| n == c);
    fits(1, 3) || fits(3, 1)
}

pub(crate) fn possible_vector3(fact: &ValueFact) -> bool {
    if fact.shape.rank().is_some_and(|rank| rank != 2) {
        return false;
    }
    match fact.shape.known_dims().as_deref() {
        Some(&[rows, columns]) => vector3_dimensions(rows, columns),
        None => true,
        _ => false,
    }
}

impl PolicyArg {
    pub const fn is_optional(self) -> bool {
        matches!(self, PolicyArg::Optional(_))
    }

    /// The rule a supplied argument must satisfy.
    pub const fn supplied(self) -> PolicyArg {
        match self {
            PolicyArg::Optional(inner) => *inner,
            rule => rule,
        }
    }
}

/// The complete static call shape of one typed policy constructor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub struct PolicyCall {
    pub result: StaticClassIdentity,
    pub arguments: &'static [PolicyArg],
}

impl PolicyCall {
    /// The number of leading arguments a call must supply.
    pub fn required(&self) -> usize {
        self.arguments
            .iter()
            .take_while(|rule| !rule.is_optional())
            .count()
    }
}

pub fn infer_policy(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
    call: &PolicyCall,
) -> CallInference {
    let mut diagnostics = Vec::new();
    let (required, maximum) = (call.required(), call.arguments.len());
    if !entry
        .descriptor
        .accepts_input_count(request.arguments.len())
    {
        let expected = if required == maximum {
            format!("exactly {maximum}")
        } else {
            format!("{required} to {maximum}")
        };
        diagnostics.push(argument_error(
            ARITY,
            format!("{} requires {expected} argument(s)", entry.identity.name),
            request.arguments.len().min(maximum),
        ));
    }
    let mut ordinate_width = None;
    for (index, (fact, rule)) in request.arguments.iter().zip(call.arguments).enumerate() {
        if let Some(diagnostic) = check_argument(fact, *rule, index) {
            diagnostics.push(diagnostic);
        } else if matches!(rule.supplied(), PolicyArg::Identifier)
            && !crate::fea_contract::catalog_entry::IdentifierForm::Reference(call.result)
                .possible(request, index)
        {
            diagnostics.push(argument_error(
                TEXT,
                "expected a nonblank identifier",
                index,
            ));
        } else if matches!(
            call.arguments,
            [
                PolicyArg::Identifier,
                PolicyArg::RealScalar | PolicyArg::RealVector3
            ]
        ) && index == 1
            && request
                .literals
                .literal_args
                .get(index)
                .is_some_and(crate::fea_contract::quantity_entry::nonfinite_component)
        {
            diagnostics.push(argument_error(
                NUMERIC,
                "constant signal values must be finite",
                index,
            ));
        } else if let PolicyArg::RealVector { rule } = rule.supplied() {
            if request
                .literals
                .literal_args
                .get(index)
                .is_some_and(|v| !rule.possible_literal(v))
            {
                diagnostics.push(argument_error(NUMERIC, rule.requirement(), index));
            }
        } else if matches!(rule.supplied(), PolicyArg::ScalarOrVector3) {
            if let Some(width) = count(fact) {
                if *ordinate_width.get_or_insert(width) != width {
                    diagnostics.push(argument_error(
                        SHAPE,
                        "knot ordinates must have the same number of components",
                        index,
                    ));
                }
            }
        }
    }
    finish_fixed(entry, request, policy_object(call.result), diagnostics)
}

pub fn policy_object(class: StaticClassIdentity) -> ValueFact {
    let mut fact = ValueFact::proven(
        ValueKindFact::Object(ObjectFact {
            class: None,
            runtime_class: Some(class.owned()),
            properties: BTreeMap::new(),
            properties_complete: false,
            handle_semantics: Some(false),
        }),
        ShapeFact::Scalar,
        StorageFact::Opaque,
    );
    fact.residency = ResidencyFact::Host;
    fact
}

fn check_argument(fact: &ValueFact, rule: PolicyArg, index: usize) -> Option<InferenceDiagnostic> {
    if matches!(fact.residency, ResidencyFact::Device { .. }) {
        return Some(argument_error(
            RESIDENT,
            "typed FEA policy arguments are host values; gather device data explicitly",
            index,
        ));
    }
    let failure = match rule.supplied() {
        PolicyArg::Optional(_) => unreachable!("optional rules wrap a supplied rule"),
        PolicyArg::Text | PolicyArg::Identifier => {
            (!host_text(fact)).then_some((TEXT, "expected a text scalar"))
        }
        PolicyArg::RealScalar | PolicyArg::Count => numeric(fact, Some(1..=1)),
        PolicyArg::RealVector { rule } => numeric(fact, None).or_else(|| {
            (!possible_vector(&fact.shape, rule.minimum())).then_some((
                SHAPE,
                "expected a row or column vector of sufficient length",
            ))
        }),
        PolicyArg::RealVector3 => numeric(fact, Some(3..=3)).or_else(|| {
            (!possible_vector3(fact)).then_some((SHAPE, "expected a 1-by-3 or 3-by-1 vector"))
        }),
        PolicyArg::ScalarOrVector3 => numeric(fact, Some(1..=3)).or_else(|| {
            (fact.shape.is_definitely_nonscalar() && !possible_vector3(fact))
                .then_some((SHAPE, "expected a scalar or three-component vector"))
        }),
        PolicyArg::Logical => {
            (!matches!(fact.kind, ValueKindFact::Unknown | ValueKindFact::Logical)
                || count(fact).is_some_and(|count| count != 1))
            .then_some((LOGICAL, "expected a logical scalar"))
        }
        PolicyArg::Typed(classes) => (!possible_object(fact, classes)).then_some((
            TYPED,
            "expected a typed FEA policy object of the documented class",
        )),
        PolicyArg::TypedOrCell(classes) => {
            (!possible_object(fact, classes) && !possible_cell(fact, classes)).then_some((
                TYPED,
                "expected a typed FEA object of the documented class or a cell array of them",
            ))
        }
        PolicyArg::SignalKnots(_) => {
            if !possible_cell(fact, &[super::classes::SIGNAL_KNOT]) {
                Some((TYPED, "expected a cell array of fea.SignalKnot values"))
            } else if !SignalShape::Scalar.possible(fact, None) {
                Some((
                    SHAPE,
                    "expected a row or column cell array of at least two knots",
                ))
            } else {
                None
            }
        }
        PolicyArg::TypedCell { classes, minimum } => {
            if !possible_cell(fact, classes) {
                Some((
                    TYPED,
                    "expected a cell array of typed FEA objects of the documented class",
                ))
            } else if count(fact).is_some_and(|count| count < minimum) || !vector_shape(fact) {
                Some((
                    SHAPE,
                    "expected a row or column cell array with enough elements",
                ))
            } else {
                None
            }
        }
    };
    failure.map(|(code, message)| argument_error(code, message, index))
}

fn count(fact: &ValueFact) -> Option<usize> {
    fact.shape.element_count()
}

/// `elements` bounds the known element count; `None` means any nonempty vector.
fn numeric(
    fact: &ValueFact,
    elements: Option<std::ops::RangeInclusive<usize>>,
) -> Option<(&'static str, &'static str)> {
    let real = match &fact.kind {
        ValueKindFact::Unknown => true,
        ValueKindFact::Numeric(numeric) => numeric.domain == NumericDomain::Real,
        _ => false,
    };
    if !real || fact.storage == runmat_types::StorageFact::Sparse {
        return Some((NUMERIC, "expected a real numeric value"));
    }
    let known = count(fact);
    let count_ok = match (&elements, known) {
        (_, Some(0)) => false,
        (Some(range), _) if *range.end() == 1 && fact.shape.is_definitely_nonscalar() => false,
        (Some(range), Some(count)) => range.contains(&count),
        _ => true,
    };
    (!count_ok || !vector_shape(fact)).then_some((
        SHAPE,
        "numeric argument has the wrong number of elements or is not a vector",
    ))
}

/// False only when the shape is proven to have two non-singleton extents.
fn vector_shape(fact: &ValueFact) -> bool {
    let ShapeFact::Shaped { dims } = &fact.shape else {
        return true;
    };
    dims.iter()
        .filter(|dim| matches!(dim, DimensionFact::Known(extent) if *extent != 1))
        .count()
        <= 1
}

fn possible_cell(fact: &ValueFact, classes: &[StaticClassIdentity]) -> bool {
    match &fact.kind {
        ValueKindFact::Unknown => true,
        ValueKindFact::Cell(cell) => {
            let element_ok = |element: &ValueFact| {
                matches!(element.kind, ValueKindFact::Never) || possible_object(element, classes)
            };
            element_ok(&cell.element) && cell.elements.iter().all(element_ok)
        }
        _ => false,
    }
}

#[test]
fn scalar_controls_reject_one_known_wide_dimension() {
    let mut fact = ValueFact::proven(
        ValueKindFact::Unknown,
        ShapeFact::from(vec![None, Some(2)]),
        StorageFact::Dense,
    );
    for rule in [PolicyArg::RealScalar, PolicyArg::Count] {
        assert!(check_argument(&fact, rule, 0).is_some());
    }
    fact.shape = ShapeFact::from(vec![None, Some(1)]);
    assert!(check_argument(&fact, PolicyArg::Count, 0).is_none());
}
