//! Products of the unit expressions fields are published in.

/// Pressure and flux density as a force and a flux per area, so that times a length, area or
/// volume they become the unit a reader knows: N, N*m or Wb.
const PER_AREA: &[(&str, &str)] = &[("Pa", "N"), ("T", "Wb")];

/// `unit` times `m^power`.
pub(super) fn times_length(unit: &str, power: i8) -> String {
    if power == 0 {
        return unit.to_string();
    }
    let mut factors = Vec::new();
    for (symbol, exponent) in parse(unit) {
        match PER_AREA.iter().find(|(stress, _)| *stress == symbol) {
            Some((_, load)) => {
                multiply(&mut factors, load, exponent);
                multiply(&mut factors, "m", -2 * exponent);
            }
            None => multiply(&mut factors, symbol, exponent),
        }
    }
    multiply(&mut factors, "m", power);
    write(&factors)
}

pub(super) fn squared(unit: &str) -> String {
    let mut factors = parse(unit);
    for (_, exponent) in &mut factors {
        *exponent *= 2;
    }
    write(&factors)
}

type Factors<'a> = Vec<(&'a str, i8)>;

fn multiply<'a>(factors: &mut Factors<'a>, symbol: &'a str, exponent: i8) {
    match factors.iter_mut().find(|(known, _)| *known == symbol) {
        Some((_, total)) => *total += exponent,
        None => factors.push((symbol, exponent)),
    }
    factors.retain(|(_, exponent)| *exponent != 0);
}

/// The factors of a product such as `N*m/m` or `kg/s`; every factor after a `/` divides.
fn parse(unit: &str) -> Factors<'_> {
    let mut factors = Vec::new();
    for (index, side) in unit.split('/').enumerate() {
        for factor in side.split('*').filter(|factor| *factor != "1") {
            let (symbol, exponent) = match factor.split_once('^') {
                Some((symbol, exponent)) => (symbol, exponent.parse().unwrap_or(1)),
                None => (factor, 1),
            };
            multiply(
                &mut factors,
                symbol,
                if index == 0 { exponent } else { -exponent },
            );
        }
    }
    factors
}

fn write(factors: &Factors<'_>) -> String {
    let side = |sign: i8| {
        factors
            .iter()
            .filter(|(_, exponent)| exponent.signum() == sign)
            .map(|(symbol, exponent)| match exponent.abs() {
                1 => (*symbol).to_string(),
                power => format!("{symbol}^{power}"),
            })
            .collect::<Vec<_>>()
    };
    let (over, under) = (side(1), side(-1));
    let mut unit = if over.is_empty() {
        "1".to_string()
    } else {
        over.join("*")
    };
    for factor in under {
        unit.push('/');
        unit.push_str(&factor);
    }
    unit
}
