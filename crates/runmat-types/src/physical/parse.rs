use super::UnitDefinition;
use crate::PhysicalDimension;
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UnitExpressionError {
    Empty,
    UnknownUnit(String),
    ExpectedUnit,
    ExpectedExponent,
    InvalidExponent(String),
    AffineComposition,
    ExponentOverflow,
    TrailingOperator,
    InvalidScale,
    UnbalancedParenthesis,
}

impl fmt::Display for UnitExpressionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => formatter.write_str("unit expression is empty"),
            Self::UnknownUnit(unit) => write!(formatter, "unknown unit `{unit}`"),
            Self::ExpectedUnit => formatter.write_str("expected a unit symbol"),
            Self::ExpectedExponent => formatter.write_str("expected an integer unit exponent"),
            Self::InvalidExponent(value) => write!(formatter, "invalid unit exponent `{value}`"),
            Self::AffineComposition => {
                formatter.write_str("affine units cannot be multiplied, divided, or exponentiated")
            }
            Self::ExponentOverflow => formatter.write_str("unit exponent exceeds supported bounds"),
            Self::TrailingOperator => formatter.write_str("unit expression ends with an operator"),
            Self::InvalidScale => {
                formatter.write_str("unit conversion scale must be finite and positive")
            }
            Self::UnbalancedParenthesis => {
                formatter.write_str("unit expression has an unbalanced parenthesis")
            }
        }
    }
}

pub fn parse_unit_expression(source: &str) -> Result<UnitDefinition, UnitExpressionError> {
    parse_with(source, unit)
}

/// [`parse_unit_expression`] where the value must measure `expected`. A symbol with two
/// readings takes the one that fits: `g` is standard gravity, but where a mass is expected it
/// is the gram, and so are its prefixed forms (`0.35 g`, `2 mg`, `g/cm^3` for a density).
/// When neither reading fits, the result is the ordinary reading, so the caller reports the
/// mismatch against the unit as usually read.
pub fn parse_unit_expecting(
    source: &str,
    expected: PhysicalDimension,
) -> Result<UnitDefinition, UnitExpressionError> {
    let ordinary = parse_with(source, unit);
    if matches!(&ordinary, Ok(u) if u.dimension == expected) || expected.mass == 0 {
        return ordinary;
    }
    match parse_with(source, |symbol| gram(symbol).or_else(|| unit(symbol))) {
        Ok(grams) if grams.dimension == expected => Ok(grams),
        _ => ordinary,
    }
}

/// The gram reading of `g` and its SI-prefixed forms (`mg`, `ug`, `kg`).
fn gram(symbol: &str) -> Option<UnitDefinition> {
    let factor = match symbol.strip_suffix('g')? {
        "" => 1.0,
        prefix => SI_PREFIXES.iter().find(|(p, _)| *p == prefix)?.1,
    };
    Some(UnitDefinition {
        dimension: PhysicalDimension::MASS,
        angle_power: 0,
        scale_bits: (factor * 1e-3_f64).to_bits(),
        offset_bits: 0.0_f64.to_bits(),
    })
}

fn parse_with(
    source: &str,
    unit: impl Fn(&str) -> Option<UnitDefinition>,
) -> Result<UnitDefinition, UnitExpressionError> {
    // The display forms read back as written: `µm`, `mm²`, `cm³` and `45°`.
    let normalized = source
        .replace(['µ', 'μ'], "u")
        .replace('²', "^2")
        .replace('³', "^3")
        .replace('°', "deg");
    let compact = normalized
        .chars()
        .filter(|value| !value.is_whitespace())
        .collect::<String>();
    if compact.is_empty() {
        return Err(UnitExpressionError::Empty);
    }
    // `1` is the unit of a bare number (a count or a ratio), as the unit table's dimensionless
    // row writes it, so a dimensionless quantity has a unit to name.
    if compact == "1" {
        return Ok(UnitDefinition {
            dimension: PhysicalDimension::DIMENSIONLESS,
            angle_power: 0,
            scale_bits: 1.0_f64.to_bits(),
            offset_bits: 0.0_f64.to_bits(),
        });
    }
    let mut reader = UnitReader {
        bytes: compact.as_bytes(),
        source: &compact,
        cursor: 0,
        unit: &unit,
    };
    let Product {
        dimension,
        angle_power,
        scale,
        affine,
    } = reader.product(0)?;
    if reader.cursor < reader.bytes.len() {
        // Only a `)` without its `(` stops the outermost product early.
        return Err(UnitExpressionError::UnbalancedParenthesis);
    }
    if !scale.is_finite() || scale <= 0.0 {
        return Err(UnitExpressionError::InvalidScale);
    }
    Ok(UnitDefinition {
        dimension,
        angle_power,
        scale_bits: scale.to_bits(),
        offset_bits: if affine {
            unit(&compact).map_or(0.0_f64, |unit| unit.offset())
        } else {
            0.0
        }
        .to_bits(),
    })
}

/// A unit expression's value so far: the product of its terms.
struct Product {
    dimension: PhysicalDimension,
    angle_power: i8,
    scale: f64,
    affine: bool,
}

impl Product {
    const ONE: Product = Product {
        dimension: PhysicalDimension::DIMENSIONLESS,
        angle_power: 0,
        scale: 1.0,
        affine: false,
    };

    /// This product times `factor` raised to `exponent`.
    fn times(self, factor: Product, exponent: i8) -> Result<Product, UnitExpressionError> {
        let overflow = UnitExpressionError::ExponentOverflow;
        Ok(Product {
            dimension: self
                .dimension
                .multiply(factor.dimension.power(exponent).ok_or(overflow.clone())?)
                .ok_or(overflow.clone())?,
            angle_power: self
                .angle_power
                .checked_add(
                    factor
                        .angle_power
                        .checked_mul(exponent)
                        .ok_or(overflow.clone())?,
                )
                .ok_or(overflow)?,
            scale: self.scale * factor.scale.powi(i32::from(exponent)),
            affine: self.affine || factor.affine,
        })
    }
}

/// Reads `term (('*' | '/') term)*`, where a term is a symbol or a parenthesized product,
/// either one optionally raised to an integer power: `W/(m*K)`, `kg/m^3`, `(m/s)^2`. Division
/// applies to the next term only, so `W/m/K` and `W/(m*K)` are the same unit.
struct UnitReader<'a, F> {
    bytes: &'a [u8],
    source: &'a str,
    cursor: usize,
    unit: &'a F,
}

impl<F: Fn(&str) -> Option<UnitDefinition>> UnitReader<'_, F> {
    fn product(&mut self, depth: usize) -> Result<Product, UnitExpressionError> {
        let mut value = Product::ONE;
        let mut divide = false;
        let mut terms = 0usize;
        loop {
            let (factor, mut exponent, symbol_offset) = self.term(depth)?;
            if divide {
                exponent = exponent
                    .checked_neg()
                    .ok_or(UnitExpressionError::ExponentOverflow)?;
            }
            // An affine unit (`degC`) stands alone: nothing multiplies, divides or raises it.
            if symbol_offset
                && (depth != 0 || terms != 0 || exponent != 1 || self.cursor < self.bytes.len())
            {
                return Err(UnitExpressionError::AffineComposition);
            }
            value = value.times(factor, exponent)?;
            terms += 1;
            match self.bytes.get(self.cursor) {
                None => return Ok(value),
                Some(b')') => return Ok(value),
                Some(b'*') => divide = false,
                Some(b'/') => divide = true,
                Some(_) => return Err(UnitExpressionError::ExpectedUnit),
            }
            self.cursor += 1;
            if self.cursor == self.bytes.len() {
                return Err(UnitExpressionError::TrailingOperator);
            }
        }
    }

    /// One term and its exponent; the flag says it is a symbol with an offset (`degC`).
    fn term(&mut self, depth: usize) -> Result<(Product, i8, bool), UnitExpressionError> {
        let (factor, affine_symbol) = if self.bytes.get(self.cursor) == Some(&b'(') {
            self.cursor += 1;
            let inner = self.product(depth + 1)?;
            if self.bytes.get(self.cursor) != Some(&b')') {
                return Err(UnitExpressionError::UnbalancedParenthesis);
            }
            self.cursor += 1;
            (inner, false)
        } else {
            let start = self.cursor;
            while self.cursor < self.bytes.len() && is_unit_character(self.bytes[self.cursor]) {
                self.cursor += 1;
            }
            if self.cursor == start {
                return Err(UnitExpressionError::ExpectedUnit);
            }
            let symbol = &self.source[start..self.cursor];
            let unit = (self.unit)(symbol)
                .ok_or_else(|| UnitExpressionError::UnknownUnit(symbol.to_string()))?;
            let affine = unit.offset() != 0.0;
            (
                Product {
                    dimension: unit.dimension,
                    angle_power: unit.angle_power(),
                    scale: unit.scale(),
                    affine,
                },
                affine,
            )
        };
        Ok((factor, self.exponent()?, affine_symbol))
    }

    fn exponent(&mut self) -> Result<i8, UnitExpressionError> {
        if self.bytes.get(self.cursor) != Some(&b'^') {
            return Ok(1);
        }
        self.cursor += 1;
        let start = self.cursor;
        if matches!(self.bytes.get(self.cursor), Some(b'+') | Some(b'-')) {
            self.cursor += 1;
        }
        while self.cursor < self.bytes.len() && self.bytes[self.cursor].is_ascii_digit() {
            self.cursor += 1;
        }
        if self.cursor == start
            || (self.cursor == start + 1 && matches!(self.bytes[start], b'+' | b'-'))
        {
            return Err(UnitExpressionError::ExpectedExponent);
        }
        let value = &self.source[start..self.cursor];
        value
            .parse::<i8>()
            .map_err(|_| UnitExpressionError::InvalidExponent(value.to_string()))
    }
}

fn is_unit_character(value: u8) -> bool {
    value.is_ascii_alphabetic() || value == b'_'
}

/// SI prefixes a prefixable unit takes (`pF`, `nH`, `mS`, `kJ`). `u` stands for micro; the
/// expression reader writes `µ` and `μ` as `u` before it looks a symbol up.
const SI_PREFIXES: &[(&str, f64)] = &[
    ("T", 1e12),
    ("G", 1e9),
    ("M", 1e6),
    ("k", 1e3),
    ("m", 1e-3),
    ("u", 1e-6),
    ("n", 1e-9),
    ("p", 1e-12),
    ("f", 1e-15),
];

/// Units an SI prefix may precede. The gravity unit `g`, kelvin, the angle units and the
/// information units take none, so `mg` and `mK` stay unknown rather than mean something odd.
const PREFIXABLE: &[&str] = &[
    "m", "s", "Hz", "N", "Pa", "J", "W", "A", "C", "V", "ohm", "F", "H", "S", "T",
];

fn unit(symbol: &str) -> Option<UnitDefinition> {
    named_unit(symbol).or_else(|| {
        SI_PREFIXES.iter().find_map(|(prefix, factor)| {
            let base = symbol.strip_prefix(prefix)?;
            if !PREFIXABLE.contains(&base) {
                return None;
            }
            let base = named_unit(base)?;
            Some(UnitDefinition {
                scale_bits: (factor * base.scale()).to_bits(),
                ..base
            })
        })
    })
}

fn named_unit(symbol: &str) -> Option<UnitDefinition> {
    let (dimension, scale, offset) = match symbol {
        "m" => (PhysicalDimension::LENGTH, 1.0, 0.0),
        "mm" => (PhysicalDimension::LENGTH, 1e-3, 0.0),
        "um" => (PhysicalDimension::LENGTH, 1e-6, 0.0),
        "nm" => (PhysicalDimension::LENGTH, 1e-9, 0.0),
        "cm" => (PhysicalDimension::LENGTH, 1e-2, 0.0),
        "km" => (PhysicalDimension::LENGTH, 1e3, 0.0),
        "in" | "inch" => (PhysicalDimension::LENGTH, 0.0254, 0.0),
        "ft" => (PhysicalDimension::LENGTH, 0.3048, 0.0),
        "mil" | "thou" => (PhysicalDimension::LENGTH, 2.54e-5, 0.0),
        "s" => (PhysicalDimension::TIME, 1.0, 0.0),
        "ms" => (PhysicalDimension::TIME, 1e-3, 0.0),
        "us" => (PhysicalDimension::TIME, 1e-6, 0.0),
        "ns" => (PhysicalDimension::TIME, 1e-9, 0.0),
        "Hz" => (PhysicalDimension::FREQUENCY, 1.0, 0.0),
        "kHz" => (PhysicalDimension::FREQUENCY, 1e3, 0.0),
        "MHz" => (PhysicalDimension::FREQUENCY, 1e6, 0.0),
        "GHz" => (PhysicalDimension::FREQUENCY, 1e9, 0.0),
        "kg" => (PhysicalDimension::MASS, 1.0, 0.0),
        "gram" => (PhysicalDimension::MASS, 1e-3, 0.0),
        "g" => (PhysicalDimension::ACCELERATION, 9.806_65, 0.0),
        "N" => (PhysicalDimension::FORCE, 1.0, 0.0),
        "kN" => (PhysicalDimension::FORCE, 1e3, 0.0),
        "Pa" => (PhysicalDimension::PRESSURE, 1.0, 0.0),
        "kPa" => (PhysicalDimension::PRESSURE, 1e3, 0.0),
        "MPa" => (PhysicalDimension::PRESSURE, 1e6, 0.0),
        "GPa" => (PhysicalDimension::PRESSURE, 1e9, 0.0),
        "J" => (PhysicalDimension::ENERGY, 1.0, 0.0),
        "W" => (PhysicalDimension::POWER, 1.0, 0.0),
        "mW" => (PhysicalDimension::POWER, 1e-3, 0.0),
        "kW" => (PhysicalDimension::POWER, 1e3, 0.0),
        "MW" => (PhysicalDimension::POWER, 1e6, 0.0),
        "K" => (PhysicalDimension::TEMPERATURE, 1.0, 0.0),
        "degC" => (PhysicalDimension::TEMPERATURE, 1.0, 273.15),
        "delta_degC" => (PhysicalDimension::TEMPERATURE, 1.0, 0.0),
        "A" => (PhysicalDimension::ELECTRIC_CURRENT, 1.0, 0.0),
        "mA" => (PhysicalDimension::ELECTRIC_CURRENT, 1e-3, 0.0),
        "kA" => (PhysicalDimension::ELECTRIC_CURRENT, 1e3, 0.0),
        "C" => (PhysicalDimension::new([0, 0, 1, 1, 0, 0, 0, 0]), 1.0, 0.0),
        "V" => (PhysicalDimension::ELECTRIC_POTENTIAL, 1.0, 0.0),
        "mV" => (PhysicalDimension::ELECTRIC_POTENTIAL, 1e-3, 0.0),
        "kV" => (PhysicalDimension::ELECTRIC_POTENTIAL, 1e3, 0.0),
        "MV" => (PhysicalDimension::ELECTRIC_POTENTIAL, 1e6, 0.0),
        "ohm" => (PhysicalDimension::new([2, 1, -3, -2, 0, 0, 0, 0]), 1.0, 0.0),
        "kohm" => (PhysicalDimension::new([2, 1, -3, -2, 0, 0, 0, 0]), 1e3, 0.0),
        "Mohm" => (PhysicalDimension::new([2, 1, -3, -2, 0, 0, 0, 0]), 1e6, 0.0),
        // Capacitance, inductance and conductance (circuit component values: `100 nF`).
        "F" => (PhysicalDimension::new([-2, -1, 4, 2, 0, 0, 0, 0]), 1.0, 0.0),
        "H" => (PhysicalDimension::new([2, 1, -2, -2, 0, 0, 0, 0]), 1.0, 0.0),
        "S" => (PhysicalDimension::new([-2, -1, 3, 2, 0, 0, 0, 0]), 1.0, 0.0),
        "T" => (PhysicalDimension::MAGNETIC_FLUX_DENSITY, 1.0, 0.0),
        "mT" => (PhysicalDimension::MAGNETIC_FLUX_DENSITY, 1e-3, 0.0),
        "rad" => (PhysicalDimension::DIMENSIONLESS, 1.0, 0.0),
        "deg" => (
            PhysicalDimension::DIMENSIONLESS,
            std::f64::consts::PI / 180.0,
            0.0,
        ),
        // Revolutions per minute: an angle per time.
        "rpm" => (
            PhysicalDimension::FREQUENCY,
            std::f64::consts::PI / 30.0,
            0.0,
        ),
        "B" => (PhysicalDimension::INFORMATION, 1.0, 0.0),
        "KiB" => (PhysicalDimension::INFORMATION, 1024.0, 0.0),
        "MiB" => (PhysicalDimension::INFORMATION, 1024.0 * 1024.0, 0.0),
        "GiB" => (
            PhysicalDimension::INFORMATION,
            1024.0 * 1024.0 * 1024.0,
            0.0,
        ),
        _ => return None,
    };
    Some(UnitDefinition {
        dimension,
        angle_power: if matches!(symbol, "rad" | "deg" | "rpm") {
            1
        } else {
            0
        },
        scale_bits: f64::to_bits(scale),
        offset_bits: f64::to_bits(offset),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // witness: FEA-PUBLIC-LANGUAGE-001/unit_prefixes @ shared_infrastructure/mesh_independent/source_check; coverage: partial; boundary: kV/mm, kA, mT and MHz parse with the correct scale and dimension; kW, MW, mA, MN and mN are not asserted here.
    #[test]
    fn electrical_prefixes_scale_to_si() {
        let field = parse_unit_expression("kV/mm").unwrap();
        assert_eq!(
            field.dimension,
            PhysicalDimension::ELECTRIC_POTENTIAL
                .divide(PhysicalDimension::LENGTH)
                .unwrap()
        );
        assert_eq!(field.scale(), 1e6);
        assert_eq!(parse_unit_expression("kA").unwrap().scale(), 1e3);
        assert_eq!(parse_unit_expression("mT").unwrap().scale(), 1e-3);
        assert_eq!(parse_unit_expression("MHz").unwrap().scale(), 1e6);
    }

    #[test]
    fn parenthesized_groups_read_as_one_term() {
        let grouped = parse_unit_expression("W/(m*K)").unwrap();
        let chained = parse_unit_expression("W/m/K").unwrap();
        assert_eq!(grouped, chained);
        assert_eq!(
            parse_unit_expression("J/(kg*K)").unwrap(),
            parse_unit_expression("J/kg/K").unwrap()
        );
        assert_eq!(
            parse_unit_expression("W / (m^2 * K)").unwrap(),
            parse_unit_expression("W/m^2/K").unwrap()
        );
        assert_eq!(
            parse_unit_expression("(m/s)^2").unwrap(),
            parse_unit_expression("m^2/s^2").unwrap()
        );
        assert_eq!(
            parse_unit_expression("kg/(m*(s^2))").unwrap(),
            parse_unit_expression("Pa").unwrap()
        );
        assert_eq!(parse_unit_expression("W/(mm*K)").unwrap().scale(), 1e3);
        assert_eq!(
            parse_unit_expression("W/(m*K"),
            Err(UnitExpressionError::UnbalancedParenthesis)
        );
        assert_eq!(
            parse_unit_expression("W/m)"),
            Err(UnitExpressionError::UnbalancedParenthesis)
        );
        assert_eq!(
            parse_unit_expression("W/()"),
            Err(UnitExpressionError::ExpectedUnit)
        );
        assert_eq!(
            parse_unit_expression("(degC)"),
            Err(UnitExpressionError::AffineComposition)
        );
        assert!(parse_unit_expression("degC").is_ok());
    }

    #[test]
    fn component_units_take_si_prefixes() {
        let capacitance = PhysicalDimension::new([-2, -1, 4, 2, 0, 0, 0, 0]);
        let farad = parse_unit_expression("pF").unwrap();
        assert_eq!(farad.dimension, capacitance);
        assert_eq!(farad.scale(), 1e-12);
        assert_eq!(parse_unit_expression("µF").unwrap().scale(), 1e-6);
        assert_eq!(parse_unit_expression("nH").unwrap().scale(), 1e-9);
        assert_eq!(parse_unit_expression("mS").unwrap().scale(), 1e-3);
        assert_eq!(parse_unit_expression("Gohm").unwrap().scale(), 1e9);
        assert_eq!(parse_unit_expression("kJ").unwrap().scale(), 1e3);
        // Named units win over a prefix reading: `ms` is a millisecond, `mm` a millimetre.
        assert_eq!(
            parse_unit_expression("ms").unwrap().dimension,
            PhysicalDimension::TIME
        );
        assert_eq!(parse_unit_expression("mm").unwrap().scale(), 1e-3);
        // Units that take no prefix.
        assert!(parse_unit_expression("mg").is_err());
        assert!(parse_unit_expression("kdeg").is_err());
    }

    #[test]
    fn parses_composed_si_and_scaled_units() {
        let density = parse_unit_expression("kg / m^3").unwrap();
        assert_eq!(density.dimension, PhysicalDimension::DENSITY);
        assert_eq!(density.scale(), 1.0);
        let pressure = parse_unit_expression("GPa").unwrap();
        assert_eq!(pressure.dimension, PhysicalDimension::PRESSURE);
        assert_eq!(pressure.scale(), 1e9);
    }

    #[test]
    fn g_is_the_gram_where_a_mass_is_expected() {
        let mass = PhysicalDimension::MASS;
        let gram = parse_unit_expecting("g", mass).unwrap();
        assert_eq!((gram.dimension, gram.scale()), (mass, 1e-3));
        assert_eq!(parse_unit_expecting("mg", mass).unwrap().scale(), 1e-6);
        assert_eq!(parse_unit_expecting("kg", mass).unwrap().scale(), 1.0);
        assert_eq!(parse_unit_expecting("gram", mass).unwrap().scale(), 1e-3);
        let density = parse_unit_expecting("g/cm^3", PhysicalDimension::DENSITY).unwrap();
        assert_eq!(density.dimension, PhysicalDimension::DENSITY);
        assert!((density.scale() - 1e3).abs() < 1e-9);
        // Elsewhere `g` stays standard gravity, and `mg` stays unknown.
        let acceleration = PhysicalDimension::ACCELERATION;
        assert_eq!(
            parse_unit_expecting("g", acceleration).unwrap().dimension,
            acceleration
        );
        assert!(parse_unit_expecting("mg", PhysicalDimension::LENGTH).is_err());
        // A unit that fits neither reading is the ordinary one, for the mismatch message.
        assert_eq!(
            parse_unit_expecting("mm", mass).unwrap().dimension,
            PhysicalDimension::LENGTH
        );
    }

    #[test]
    fn display_forms_read_back() {
        let area = parse_unit_expression("mm²").unwrap();
        assert_eq!(area.dimension, PhysicalDimension::LENGTH.power(2).unwrap());
        assert!((area.scale() - 1e-6).abs() < 1e-18);
        assert_eq!(parse_unit_expression("m²").unwrap().scale(), 1.0);
        let volume = parse_unit_expression("cm³").unwrap();
        assert!((volume.scale() - 1e-6).abs() < 1e-18);
        let degree = parse_unit_expression("°").unwrap();
        assert_eq!(degree, parse_unit_expression("deg").unwrap());
    }

    #[test]
    fn distinguishes_acceleration_and_information_units() {
        assert_eq!(
            parse_unit_expression("g").unwrap().dimension,
            PhysicalDimension::ACCELERATION
        );
        assert_eq!(
            parse_unit_expression("GiB").unwrap().dimension,
            PhysicalDimension::INFORMATION
        );
    }

    #[test]
    fn rejects_affine_units_inside_compound_expressions() {
        assert_eq!(
            parse_unit_expression("degC/s"),
            Err(UnitExpressionError::AffineComposition)
        );
    }
}
