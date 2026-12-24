//! The `structural impact` step:
//!
//! ```fea
//! structural impact {
//!     end_time = 2 ms
//!     output_interval = 0.02 ms
//!     added_mass_limit = 0.01          // optional; no mass is added without it
//!     drop {
//!         height = 1 m                 // or speed = 4.43 m/s
//!         down = [0, 0, -1]            // the way the model falls, in model coordinates
//!         friction = 0.3               // optional; the floor is frictionless without it
//!         gravity = 9.81 m/s^2         // optional; standard gravity without it
//!     }
//!     part_contact { friction = 0.2 }  // optional; contact between all parts
//! }
//! ```
//!
//! A drop from height `h` meets the floor at `sqrt(2 g h)`. The solve starts at that instant.
use super::header::ProcedureHeader;
use super::{lower::error, requirements, values};
use crate::{
    CheckedExpression, CheckedExpressionKind, CheckedFeaDeclaration, CheckedFeaStatement,
    CheckedFeaStatementKind, FeaDiagnostic, FeaType, PhysicalDimension,
};
use runmat_analysis_core::{
    ImpactDrop, ProcedureStep, StructuralImpactSettings, STANDARD_GRAVITY_M_PER_S2,
};

/// The blocks and members an impact step takes.
pub(super) const BLOCKS: [(&str, &[&str]); 2] = [
    ("drop", &["height", "speed", "down", "friction", "gravity"]),
    ("part_contact", &["friction"]),
];

struct Reader<'a> {
    declaration: &'a CheckedFeaDeclaration,
    diagnostics: &'a mut Vec<FeaDiagnostic>,
}

impl Reader<'_> {
    fn fail<T>(&mut self, span: runmat_types::Span, message: impl Into<String>) -> Option<T> {
        error(self.declaration, span, message, self.diagnostics);
        None
    }

    /// An optional member of `dimension` that `accept` allows. `Some(None)` when it is not
    /// written.
    fn quantity(
        &mut self,
        members: &[CheckedFeaStatement],
        name: &str,
        dimension: PhysicalDimension,
        accept: fn(f64) -> bool,
        expected: &str,
    ) -> Option<Option<f64>> {
        let Some(value) = values::assignment(members, name) else {
            return Some(None);
        };
        self.checked(value, name, dimension, accept, expected)
            .map(Some)
    }

    fn checked(
        &mut self,
        value: &CheckedExpression,
        name: &str,
        dimension: PhysicalDimension,
        accept: fn(f64) -> bool,
        expected: &str,
    ) -> Option<f64> {
        let typed = if dimension == PhysicalDimension::DIMENSIONLESS {
            matches!(value.value_type, FeaType::Integer | FeaType::Real)
        } else {
            value.value_type.is_quantity(dimension.into())
        };
        typed
            .then(|| values::canonical_scalar(value))
            .flatten()
            .filter(|v| v.is_finite() && accept(*v))
            .or_else(|| self.fail(value.span, format!("`{name}` must be {expected}")))
    }

    fn friction(&mut self, members: &[CheckedFeaStatement]) -> Option<f64> {
        self.quantity(
            members,
            "friction",
            PhysicalDimension::DIMENSIONLESS,
            |v| v >= 0.0,
            "a dimensionless coefficient of at least 0",
        )
        .map(Option::unwrap_or_default)
    }

    /// The one block called `name`, with only members it takes.
    fn block<'b>(
        &mut self,
        statements: &'b [CheckedFeaStatement],
        name: &str,
        allowed: &[&str],
    ) -> Option<Option<(&'b CheckedFeaStatement, &'b [CheckedFeaStatement])>> {
        let mut found = statements
            .iter()
            .filter_map(|statement| match &statement.kind {
                CheckedFeaStatementKind::Block {
                    header, statements, ..
                } if header.trim() == name => Some((statement, statements.as_slice())),
                _ => None,
            });
        let first = found.next();
        if let Some((again, _)) = found.next() {
            return self.fail(
                again.span,
                format!("an impact step takes one `{name}` block"),
            );
        }
        for member in first.map(|(_, members)| members).unwrap_or_default() {
            match &member.kind {
                CheckedFeaStatementKind::Assignment { target, .. }
                    if target.len() == 1 && allowed.contains(&target[0].as_str()) => {}
                _ => {
                    return self.fail(
                        member.span,
                        format!("`{name}` takes `{}`", allowed.join("`, `")),
                    )
                }
            }
        }
        Some(first)
    }

    fn drop(
        &mut self,
        block: &CheckedFeaStatement,
        members: &[CheckedFeaStatement],
    ) -> Option<ImpactDrop> {
        let positive = |v: f64| v > 0.0;
        let gravity = self
            .quantity(
                members,
                "gravity",
                PhysicalDimension::ACCELERATION,
                |v| v >= 0.0,
                "an acceleration of at least 0, taken along `down`",
            )?
            .unwrap_or(STANDARD_GRAVITY_M_PER_S2);
        let height = self.quantity(
            members,
            "height",
            PhysicalDimension::LENGTH,
            positive,
            "a positive length",
        )?;
        let speed = self.quantity(
            members,
            "speed",
            PhysicalDimension::VELOCITY,
            positive,
            "a positive speed",
        )?;
        let speed = match (height, speed) {
            (Some(height), None) if gravity > 0.0 => (2.0 * gravity * height).sqrt(),
            (Some(_), None) => {
                return self.fail(
                    block.span,
                    "a drop from a `height` needs gravity; give the impact `speed` instead",
                )
            }
            (None, Some(speed)) => speed,
            _ => {
                return self.fail(
                    block.span,
                    "`drop` needs either `height` or the impact `speed`",
                )
            }
        };
        let down = values::assignment(members, "down");
        let Some(down) = down else {
            return self.fail(
                block.span,
                "`drop` needs `down`, the direction of the fall in model coordinates",
            );
        };
        let vector = matches!(down.kind, CheckedExpressionKind::List(_))
            .then(|| values::canonical_vector3(down))
            .flatten();
        let length = vector
            .map(|v| v.iter().map(|c| c * c).sum::<f64>().sqrt())
            .filter(|length| length.is_finite() && *length > 0.0);
        let (Some(vector), Some(length)) = (vector, length) else {
            return self.fail(
                down.span,
                "`down` must be a direction of three numbers, such as [0, 0, -1]",
            );
        };
        Some(ImpactDrop {
            speed_m_per_s: speed,
            down: vector.map(|c| c / length),
            friction: self.friction(members)?,
            gravity_m_per_s2: gravity,
        })
    }
}

/// Lowers a `structural impact` block. Returns `None` after reporting a diagnostic.
pub(super) fn lower(
    id: String,
    declaration: &CheckedFeaDeclaration,
    header: &ProcedureHeader,
    statements: &[CheckedFeaStatement],
    diagnostics: &mut Vec<FeaDiagnostic>,
) -> Option<ProcedureStep> {
    let (end, intervals) =
        requirements::output_times(declaration, header, statements, diagnostics)?;
    let mut reader = Reader {
        declaration,
        diagnostics,
    };
    for statement in statements {
        if let CheckedFeaStatementKind::Block { header, .. } = &statement.kind {
            if !BLOCKS.iter().any(|(name, _)| *name == header.trim()) {
                return reader.fail(
                    statement.span,
                    "`structural impact` takes the blocks `drop` and `part_contact`",
                );
            }
        }
    }
    let [(drop_name, drop_members), (contact_name, contact_members)] = BLOCKS;
    let drop = match reader.block(statements, drop_name, drop_members)? {
        Some((block, members)) => Some(reader.drop(block, members)?),
        None => None,
    };
    let part_contact_friction = match reader.block(statements, contact_name, contact_members)? {
        Some((_, members)) => Some(reader.friction(members)?),
        None => None,
    };
    let added_mass_limit = reader
        .quantity(
            statements,
            "added_mass_limit",
            PhysicalDimension::DIMENSIONLESS,
            |v| (0.0..=1.0).contains(&v),
            "a dimensionless fraction from 0 to 1",
        )?
        .unwrap_or_default();
    Some(ProcedureStep::structural_impact(
        id,
        StructuralImpactSettings {
            drop,
            part_contact_friction,
            added_mass_limit,
        },
        end,
        intervals,
    ))
}
