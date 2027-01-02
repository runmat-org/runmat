//! Shared contract facts for dimensioned FEA values (`fea.Displacement.meters`,
//! `fea.Temperature.celsius`, `fea.Position.millimeters`, ...). Each
//! constructor validates one host numeric input, converts it once to canonical
//! SI binary64 storage, and returns an immutable value object.

use super::constructor_inference::{object_fact, resident};
use super::descriptors::ERRORS;
use crate::{
    catalog::{argument_error, finish_fixed},
    BuiltinCatalogEntry, BuiltinCompletionPolicy, BuiltinDescriptor, BuiltinIntegerBackendRule,
    BuiltinIntegerCapabilityDescriptor, BuiltinIntegerComputationDomain,
    BuiltinIntegerInputAvailability, BuiltinIntegerInputCapability, BuiltinIntegerOutputClassRule,
    BuiltinIntegerOverflowRule, BuiltinIntegerOverloadKind, BuiltinIntegerScalarDoubleRule,
    BuiltinOutputMode, BuiltinParamArity, BuiltinParamDescriptor, BuiltinParamType,
    BuiltinSignatureDescriptor,
};
use runmat_types::{
    CallInference, CallRequest, InferenceDiagnostic, NumericDomain, StaticClassIdentity, ValueFact,
    ValueKindFact,
};

pub const QUANTITY_INPUTS: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "value",
    ty: BuiltinParamType::NumericScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Finite real scalar in the unit named by the constructor.",
}];
pub const QUANTITY_OUTPUTS: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "quantity",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Immutable dimensioned FEA value in canonical SI storage.",
}];
pub const VECTOR_QUANTITY_INPUTS: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "components",
    ty: BuiltinParamType::NumericArray,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Finite real three-component vector in the unit named by the constructor.",
}];
pub const VECTOR_QUANTITY_OUTPUTS: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "quantity",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Immutable three-component dimensioned FEA value in canonical meter storage.",
}];

pub const fn quantity_descriptor(
    signatures: &'static [BuiltinSignatureDescriptor],
) -> BuiltinDescriptor {
    BuiltinDescriptor {
        signatures,
        output_mode: BuiltinOutputMode::Fixed,
        completion_policy: BuiltinCompletionPolicy::Public,
        errors: &ERRORS,
    }
}

pub const QUANTITY_INTEGER_INPUTS: [BuiltinIntegerInputCapability; 1] =
    [BuiltinIntegerInputCapability {
        name: "value",
        classes: &crate::ALL_INTEGER_CLASSES,
        availability: BuiltinIntegerInputAvailability::Documented,
        scalar_double: BuiltinIntegerScalarDoubleRule::Allowed,
        notes: "The exact scalar is validated before one explicit conversion to canonical binary64 SI storage; sufficiently wide integers can round.",
    }];
pub const QUANTITY_INTEGER_CAPABILITIES: [BuiltinIntegerCapabilityDescriptor; 1] =
    [BuiltinIntegerCapabilityDescriptor {
        form: "dimensioned scalar value",
        inputs: &QUANTITY_INTEGER_INPUTS,
        computation_domain: BuiltinIntegerComputationDomain::FloatingPoint,
        output_class: BuiltinIntegerOutputClassRule::NotApplicable,
        overflow: BuiltinIntegerOverflowRule::NotApplicable,
        backend: BuiltinIntegerBackendRule::HostOnly,
        overload: BuiltinIntegerOverloadKind::ScalarOnly,
        notes: "Unit conversion and canonical storage are binary64 operations; resident values are rejected without provider execution.",
    }];
pub const VECTOR_QUANTITY_INTEGER_INPUTS: [BuiltinIntegerInputCapability; 1] =
    [BuiltinIntegerInputCapability {
        name: "components",
        classes: &crate::ALL_INTEGER_CLASSES,
        availability: BuiltinIntegerInputAvailability::Documented,
        scalar_double: BuiltinIntegerScalarDoubleRule::Allowed,
        notes: "A three-component real integer vector is shape-checked before one explicit conversion to canonical binary64 meter storage; sufficiently wide integers can round.",
    }];
pub const VECTOR_QUANTITY_INTEGER_CAPABILITIES: [BuiltinIntegerCapabilityDescriptor; 1] =
    [BuiltinIntegerCapabilityDescriptor {
        form: "three-component dimensioned vector",
        inputs: &VECTOR_QUANTITY_INTEGER_INPUTS,
        computation_domain: BuiltinIntegerComputationDomain::FloatingPoint,
        output_class: BuiltinIntegerOutputClassRule::NotApplicable,
        overflow: BuiltinIntegerOverflowRule::NotApplicable,
        backend: BuiltinIntegerBackendRule::HostOnly,
        overload: BuiltinIntegerOverloadKind::FunctionSpecific,
        notes: "Unit conversion and canonical vector storage are binary64 operations; resident values are rejected without provider execution.",
    }];

/// The canonical unit is determined by the quantity class.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum UnitConversion {
    Canonical,
    Millimeters,
    Micrometers,
    Celsius,
    Degrees,
}

impl UnitConversion {
    fn coefficients(self) -> (f64, f64) {
        match self {
            Self::Canonical => (1.0, 0.0),
            Self::Millimeters => (1.0e-3, 0.0),
            Self::Micrometers => (1.0e-6, 0.0),
            Self::Celsius => (1.0, 273.15),
            Self::Degrees => (std::f64::consts::PI / 180.0, 0.0),
        }
    }

    pub fn convert(self, value: f64) -> f64 {
        let (scale, offset) = self.coefficients();
        if offset == 0.0 {
            value * scale
        } else {
            value * scale + offset
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum QuantityInput {
    /// Name of the field holding the canonical scalar.
    Scalar(&'static str),
    /// Three spatial components in meters.
    Vector,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub struct QuantityForm {
    pub class: StaticClassIdentity,
    pub input: QuantityInput,
    pub unit: UnitConversion,
}

impl QuantityForm {
    pub(crate) const fn attach(self, mut entry: BuiltinCatalogEntry) -> BuiltinCatalogEntry {
        entry.contract.maturity = crate::BuiltinContractMaturity::Complete;
        entry.contract.inference_rule = crate::BuiltinInferenceRule::Identity(
            crate::IdentityInferenceRule::with_quantity(infer, self),
        );
        entry
    }
}

pub(crate) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let crate::BuiltinInferenceRule::Identity(rule) = entry.contract.inference_rule else {
        unreachable!("quantity inference requires an identity rule")
    };
    let form = rule
        .quantity()
        .expect("quantity inference requires a declared unit");
    match form.input {
        QuantityInput::Vector => infer_vector(request, entry, form.class),
        QuantityInput::Scalar(_) => infer_scalar_with(request, entry, form.class, |x| {
            QuantityRange::for_class(form.class.display_name()).admits(form.unit.convert(x))
        }),
    }
}

/// Admissible range of the canonical SI value.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum QuantityRange {
    /// Any finite real value.
    Finite,
    /// `value >= 0`.
    NonNegative,
    /// `value > 0`.
    Positive,
    /// `0 <= value <= 1`.
    UnitInterval,
}

impl QuantityRange {
    pub fn for_class(class: &str) -> Self {
        use super::identities::*;
        if [
            FEA_TEMPERATURE_CLASS,
            FEA_LENGTH_CLASS,
            FEA_HEAT_TRANSFER_COEFFICIENT_CLASS,
            FEA_THERMAL_CONTACT_RESISTANCE_CLASS,
            FEA_FRICTION_COEFFICIENT_CLASS,
            FEA_RAYLEIGH_MASS_COEFFICIENT_CLASS,
            FEA_RAYLEIGH_STIFFNESS_COEFFICIENT_CLASS,
        ]
        .iter()
        .any(|id| id.display_name() == class)
        {
            Self::NonNegative
        } else if [
            FEA_SPECIFIC_ACOUSTIC_IMPEDANCE_CLASS,
            FEA_FREQUENCY_CLASS,
            FEA_MASS_DENSITY_CLASS,
            FEA_DYNAMIC_VISCOSITY_CLASS,
        ]
        .iter()
        .any(|id| id.display_name() == class)
        {
            Self::Positive
        } else if class == FEA_TURBULENCE_INTENSITY_CLASS.display_name() {
            Self::UnitInterval
        } else {
            Self::Finite
        }
    }

    pub fn admits(self, value: f64) -> bool {
        value.is_finite()
            && match self {
                Self::Finite => true,
                Self::NonNegative => value >= 0.0,
                Self::Positive => value > 0.0,
                Self::UnitInterval => (0.0..=1.0).contains(&value),
            }
    }
}

/// One scalar quantity constructor: result class, unit conversion
/// (`canonical = if offset == 0.0 { value * scale } else { value * scale + offset }`), and canonical range.
#[derive(Clone, Copy, Debug)]
pub struct ScalarQuantity {
    pub class: StaticClassIdentity,
    pub scale: f64,
    pub offset: f64,
    pub range: QuantityRange,
}

/// Partial shapes stay admissible while at least one completion is scalar.
pub fn possible_numeric_scalar(value: &ValueFact) -> bool {
    possible_real_numeric(value) && !value.shape.is_definitely_nonscalar()
}

/// Use the same orientation and storage rules for a live value and a partial fact.
pub fn possible_numeric_vector3(value: &ValueFact) -> bool {
    possible_real_numeric(value) && super::policy_types::inference::possible_vector3(value)
}

fn scalar_literal(value: &runmat_types::LiteralValue) -> Option<f64> {
    use runmat_types::{LiteralContext, LiteralValue};
    let scalar = match value {
        LiteralValue::Vector(items) if items.len() == 1 => &items[0],
        LiteralValue::Matrix(rows) if rows.len() == 1 && rows[0].len() == 1 => &rows[0][0],
        _ => value,
    };
    LiteralContext::numeric_from_literal(scalar)
        .or_else(|| scalar.integer_value_i128().map(|n| n as f64))
}

fn possible_real_numeric(fact: &ValueFact) -> bool {
    !resident(fact)
        && !matches!(fact.residency, runmat_types::ResidencyFact::Remote { .. })
        && !matches!(
            fact.storage,
            runmat_types::StorageFact::Sparse | runmat_types::StorageFact::Opaque
        )
        && match &fact.kind {
            ValueKindFact::Unknown => true,
            ValueKindFact::Numeric(number) => number.domain == NumericDomain::Real,
            _ => false,
        }
}

fn arity(request: &CallRequest, diagnostics: &mut Vec<InferenceDiagnostic>) {
    if request.arguments.len() != 1 {
        diagnostics.push(argument_error(
            "RM-CATALOG-FEA-ARITY",
            "dimensioned value constructors take one numeric argument",
            request.arguments.len(),
        ));
    }
}

pub fn infer_scalar(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
    quantity: ScalarQuantity,
) -> CallInference {
    infer_scalar_with(request, entry, quantity.class, |x| {
        quantity.range.admits(x * quantity.scale + quantity.offset)
    })
}

fn infer_scalar_with(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
    class: StaticClassIdentity,
    admits: impl FnOnce(f64) -> bool,
) -> CallInference {
    let mut diagnostics = Vec::new();
    arity(request, &mut diagnostics);
    if let Some(value) = request.arguments.first() {
        if !possible_numeric_scalar(value) {
            diagnostics.push(argument_error(
                "RM-CATALOG-FEA-QUANTITY",
                "the value must be a real numeric scalar on the host",
                0,
            ));
        }
        if let Some(literal) = request
            .literals
            .literal_args
            .first()
            .and_then(scalar_literal)
        {
            if !admits(literal) {
                diagnostics.push(argument_error(
                    "RM-CATALOG-FEA-QUANTITY-RANGE",
                    "the value is outside the admissible range of this physical quantity",
                    0,
                ));
            }
        }
    }
    finish_fixed(entry, request, object_fact(class), diagnostics)
}

pub(crate) fn nonfinite_component(literal: &runmat_types::LiteralValue) -> bool {
    use runmat_types::{LiteralContext, LiteralValue};
    let invalid = |value: &LiteralValue| {
        LiteralContext::numeric_from_literal(value).is_some_and(|number| !number.is_finite())
    };
    match literal {
        LiteralValue::Vector(values) => values.iter().any(invalid),
        LiteralValue::Matrix(rows) => rows.iter().flatten().any(invalid),
        value => invalid(value),
    }
}

pub fn infer_vector(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
    class: StaticClassIdentity,
) -> CallInference {
    let mut diagnostics = Vec::new();
    arity(request, &mut diagnostics);
    if let Some(value) = request.arguments.first() {
        if !possible_numeric_vector3(value)
            || request
                .literals
                .literal_args
                .first()
                .is_some_and(nonfinite_component)
        {
            diagnostics.push(argument_error(
                "RM-CATALOG-FEA-QUANTITY",
                "the components must be a finite real 1-by-3 or 3-by-1 numeric vector on the host",
                0,
            ));
        }
    }
    finish_fixed(entry, request, object_fact(class), diagnostics)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fea_contract::catalog_entry::{self, ConstructorEntryDefinition};
    use crate::{BuiltinCatalogProvenance, BuiltinDistributedPolicy, BuiltinDocumentation};
    use runmat_types::{
        DynamicReason, LiteralContext, LiteralValue, NumericClass, NumericFact, OutputSelection,
        RequestedOutputCount, ShapeFact,
    };

    const SIGNATURES: [BuiltinSignatureDescriptor; 1] = [BuiltinSignatureDescriptor {
        label: "value = fea.Temperature.celsius(value)",
        inputs: &QUANTITY_INPUTS,
        outputs: &QUANTITY_OUTPUTS,
    }];
    const DESCRIPTOR: BuiltinDescriptor = quantity_descriptor(&SIGNATURES);
    const CELSIUS: ScalarQuantity = ScalarQuantity {
        class: StaticClassIdentity::new("fea.Temperature"),
        scale: 1.0,
        offset: 273.15,
        range: QuantityRange::NonNegative,
    };

    fn entry() -> BuiltinCatalogEntry {
        catalog_entry::entry(ConstructorEntryDefinition {
            provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
            name: "fea.Temperature.celsius",
            documentation: BuiltinDocumentation::EMPTY,
            descriptor: &DESCRIPTOR,
            inference: |request, entry| infer_scalar(request, entry, CELSIUS),
            integer_capabilities: &QUANTITY_INTEGER_CAPABILITIES,
            integer_audit: None,
            filesystem_read: false,
            distributed: BuiltinDistributedPolicy::Unsupported,
        })
    }

    fn request(arguments: Vec<ValueFact>, literals: Vec<LiteralValue>) -> CallRequest {
        CallRequest {
            arguments,
            literals: LiteralContext::new(literals),
            outputs: OutputSelection::new(RequestedOutputCount::Exactly(1)),
        }
    }

    fn real(class: NumericClass) -> ValueFact {
        ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
            class,
            domain: NumericDomain::Real,
        }))
    }

    fn codes(inference: &CallInference) -> Vec<&str> {
        inference
            .diagnostics
            .iter()
            .map(|d| d.code.as_str())
            .collect()
    }

    #[test]
    fn scalar_quantities_check_kind_and_converted_literal_range() {
        let entry = entry();
        let valid = infer_scalar(
            &request(
                vec![real(NumericClass::Int32)],
                vec![LiteralValue::Number(20.0)],
            ),
            &entry,
            CELSIUS,
        );
        assert!(valid.diagnostics.is_empty(), "{:?}", valid.diagnostics);
        match &valid.outputs[0].kind {
            ValueKindFact::Object(object) => assert!(object
                .runtime_class
                .as_ref()
                .is_some_and(|class| class.is(StaticClassIdentity::new("fea.Temperature")))),
            other => panic!("expected object, got {other:?}"),
        }
        let below_zero = infer_scalar(
            &request(
                vec![real(NumericClass::Double)],
                vec![LiteralValue::Number(-300.0)],
            ),
            &entry,
            CELSIUS,
        );
        assert!(codes(&below_zero).contains(&"RM-CATALOG-FEA-QUANTITY-RANGE"));
        let logical = infer_scalar(
            &request(
                vec![ValueFact::scalar(ValueKindFact::Logical)],
                vec![LiteralValue::Unknown],
            ),
            &entry,
            CELSIUS,
        );
        assert!(codes(&logical).contains(&"RM-CATALOG-FEA-QUANTITY"));
        let arity = infer_scalar(&request(vec![], vec![]), &entry, CELSIUS);
        assert!(codes(&arity).contains(&"RM-CATALOG-FEA-ARITY"));
        let unknown = infer_scalar(
            &request(
                vec![ValueFact::unknown(DynamicReason::RuntimeValue)],
                vec![LiteralValue::Unknown],
            ),
            &entry,
            CELSIUS,
        );
        assert!(unknown.diagnostics.is_empty());
    }

    #[test]
    fn singleton_arrays_use_the_same_canonical_range_as_scalars() {
        let entry = entry();
        for (literal, valid) in [
            (LiteralValue::Number(-300.), false),
            (
                LiteralValue::Vector(vec![LiteralValue::Number(-300.)]),
                false,
            ),
            (
                LiteralValue::Matrix(vec![vec![LiteralValue::Number(-300.)]]),
                false,
            ),
            (LiteralValue::Vector(vec![LiteralValue::Unknown]), true),
            (
                LiteralValue::Matrix(vec![vec![LiteralValue::Number(-273.15)]]),
                true,
            ),
        ] {
            let result = infer_scalar(
                &request(vec![real(NumericClass::Double)], vec![literal]),
                &entry,
                CELSIUS,
            );
            assert_eq!(result.diagnostics.is_empty(), valid);
        }
    }

    #[test]
    fn scalar_quantity_rejects_a_known_nonscalar_extent_even_when_length_is_unknown() {
        let entry = entry();
        for (extent, valid) in [(0, false), (1, true), (2, false)] {
            let mut value = real(NumericClass::Double);
            value.shape = ShapeFact::from(vec![Some(extent), None]);
            let result = infer_scalar(
                &request(vec![value], vec![LiteralValue::Unknown]),
                &entry,
                CELSIUS,
            );
            assert_eq!(result.diagnostics.is_empty(), valid, "{extent}");
        }
    }

    #[test]
    fn vector_quantities_require_three_components() {
        let entry = entry();
        let class = StaticClassIdentity::new("fea.Position");
        let mut row = real(NumericClass::Double);
        for (dims, accepted) in [
            (vec![Some(1), Some(3)], true),
            (vec![Some(3), Some(1)], true),
            (vec![Some(1), None], true),
            (vec![None, Some(3)], true),
            (vec![Some(2), None], false),
            (vec![None, Some(0)], false),
            (vec![Some(1), Some(2)], false),
            (vec![Some(1), Some(1), Some(3)], false),
        ] {
            row.shape = ShapeFact::from(dims.clone());
            let result = infer_vector(
                &request(vec![row.clone()], vec![LiteralValue::Unknown]),
                &entry,
                class,
            );
            assert_eq!(result.diagnostics.is_empty(), accepted, "{dims:?}");
            if !accepted {
                assert!(codes(&result).contains(&"RM-CATALOG-FEA-QUANTITY"));
            }
        }
    }

    #[test]
    fn vector_quantities_check_known_components_without_assuming_unknown_values() {
        let entry = entry();
        let class = StaticClassIdentity::new("fea.Position");
        let mut v = real(NumericClass::Single);
        v.shape = ShapeFact::from(vec![Some(3), Some(1)]);
        v.storage = runmat_types::StorageFact::Dense;
        for (component, accepted) in [
            (LiteralValue::Unknown, true),
            (LiteralValue::Number(f64::NAN), false),
            (
                LiteralValue::Real {
                    text: "1e40".into(),
                    class: NumericClass::Single,
                },
                false,
            ),
        ] {
            let literal = LiteralValue::Matrix(vec![
                vec![LiteralValue::Number(1.)],
                vec![component],
                vec![LiteralValue::Unknown],
            ]);
            let result = infer_vector(&request(vec![v.clone()], vec![literal]), &entry, class);
            assert_eq!(result.diagnostics.is_empty(), accepted);
        }
        v.residency = runmat_types::ResidencyFact::Remote { pool: None };
        assert!(!infer_vector(&request(vec![v], vec![]), &entry, class)
            .diagnostics
            .is_empty());
    }

    #[test]
    fn ranges_match_runtime_rules() {
        assert!(QuantityRange::NonNegative.admits(0.0));
        assert!(!QuantityRange::Positive.admits(0.0));
        assert!(QuantityRange::UnitInterval.admits(1.0));
        assert!(!QuantityRange::UnitInterval.admits(1.5));
        assert!(!QuantityRange::Finite.admits(f64::INFINITY));
    }
}
