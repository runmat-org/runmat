//! The turbulence closure of a steady fluid step:
//!
//! ```fea
//! fluid steady {
//!     turbulence {
//!         model = k_omega_sst
//!         inlet_intensity = 0.05
//!         inlet_length_scale = 0.7 mm      // or inlet_hydraulic_diameter = 10 mm
//!     }
//! }
//! ```
//!
//! Without the block the step is laminar. `inlet_intensity` defaults to 0.05; without a length
//! scale or hydraulic diameter each inlet uses 0.07 times the equivalent diameter of its area.
use super::{lower::error, values};
use crate::{
    CheckedExpression, CheckedExpressionKind, CheckedFeaDeclaration, CheckedFeaStatement,
    CheckedFeaStatementKind, FeaDiagnostic, FeaType,
};
use runmat_analysis_core::{
    FluidSettings, FluidTurbulence, InletLengthScale, PhysicsFamily, ProcedureSettings,
    ProcedureStep, TurbulenceModel,
};

const MEMBERS: [&str; 4] = [
    "model",
    "inlet_intensity",
    "inlet_length_scale",
    "inlet_hydraulic_diameter",
];

/// The `turbulence` blocks among a procedure block's statements.
fn blocks(
    statements: &[CheckedFeaStatement],
) -> impl Iterator<Item = (&CheckedFeaStatement, &[CheckedFeaStatement])> {
    statements
        .iter()
        .filter_map(|statement| match &statement.kind {
            CheckedFeaStatementKind::Block {
                header, statements, ..
            } if header.split_whitespace().next() == Some("turbulence") => {
                Some((statement, statements.as_slice()))
            }
            _ => None,
        })
}

/// Reads the `turbulence` block of `step`'s procedure statements into its settings. Returns
/// `None` after reporting a diagnostic.
pub(super) fn apply(
    declaration: &CheckedFeaDeclaration,
    statements: &[CheckedFeaStatement],
    step: &mut ProcedureStep,
    diagnostics: &mut Vec<FeaDiagnostic>,
) -> Option<()> {
    let mut found = blocks(statements);
    let Some((block, members)) = found.next() else {
        return Some(());
    };
    if found.next().is_some() {
        return fail(
            declaration,
            "a fluid step takes one `turbulence` block",
            block.span,
            diagnostics,
        );
    }
    if step.family != PhysicsFamily::Fluid
        || step.procedure != runmat_analysis_core::AnalysisProcedure::Static
    {
        return fail(
            declaration,
            "`turbulence` applies to `fluid steady`",
            block.span,
            diagnostics,
        );
    }
    for member in members {
        match &member.kind {
            CheckedFeaStatementKind::Assignment { target, .. }
                if target.len() == 1 && MEMBERS.contains(&target[0].as_str()) => {}
            _ => {
                return fail(declaration, "`turbulence` takes `model`, `inlet_intensity` and one of `inlet_length_scale` or `inlet_hydraulic_diameter`",
                    member.span,
                    diagnostics,
                )
            }
        }
    }
    let model = match values::assignment(members, "model").map(|v| &v.kind) {
        Some(CheckedExpressionKind::Enum(name)) if name == "k_omega_sst" => {
            TurbulenceModel::KOmegaSst
        }
        _ => {
            return fail(
                declaration,
                "`turbulence` requires `model = k_omega_sst`",
                block.span,
                diagnostics,
            )
        }
    };
    let mut turbulence = FluidTurbulence::k_omega_sst();
    turbulence.model = model;
    if let Some(value) = values::assignment(members, "inlet_intensity") {
        match ratio(value) {
            Some(intensity) if intensity > 0.0 && intensity < 1.0 => {
                turbulence.inlet_intensity = intensity
            }
            _ => {
                return fail(
                    declaration,
                    "`inlet_intensity` must be a dimensionless ratio in (0, 1)",
                    value.span,
                    diagnostics,
                )
            }
        }
    }
    let length = values::assignment(members, "inlet_length_scale");
    let diameter = values::assignment(members, "inlet_hydraulic_diameter");
    turbulence.inlet_length_scale = match (length, diameter) {
        (Some(_), Some(value)) => {
            return fail(
                declaration,
                "give `inlet_length_scale` or `inlet_hydraulic_diameter`, not both",
                value.span,
                diagnostics,
            )
        }
        (Some(value), None) => InletLengthScale::Length {
            metres: positive_length(value).or_else(|| {
                fail(
                    declaration,
                    "`inlet_length_scale` must be a positive length",
                    value.span,
                    diagnostics,
                )
            })?,
        },
        (None, Some(value)) => InletLengthScale::HydraulicDiameter {
            metres: positive_length(value).or_else(|| {
                fail(
                    declaration,
                    "`inlet_hydraulic_diameter` must be a positive length",
                    value.span,
                    diagnostics,
                )
            })?,
        },
        (None, None) => InletLengthScale::InletArea,
    };
    step.settings = ProcedureSettings::Fluid(FluidSettings {
        turbulence: Some(turbulence),
    });
    Some(())
}

fn ratio(value: &CheckedExpression) -> Option<f64> {
    matches!(value.value_type, FeaType::Integer | FeaType::Real)
        .then(|| values::canonical_scalar(value))
        .flatten()
        .filter(|v| v.is_finite())
}

fn positive_length(value: &CheckedExpression) -> Option<f64> {
    value
        .value_type
        .is_quantity((crate::PhysicalDimension::LENGTH).into())
        .then(|| values::canonical_scalar(value))
        .flatten()
        .filter(|v| v.is_finite() && *v > 0.0)
}

fn fail<T>(
    declaration: &CheckedFeaDeclaration,
    message: &str,
    span: runmat_types::Span,
    diagnostics: &mut Vec<FeaDiagnostic>,
) -> Option<T> {
    error(declaration, span, message, diagnostics);
    None
}
