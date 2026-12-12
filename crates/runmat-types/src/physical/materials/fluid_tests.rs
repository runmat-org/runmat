use super::catalog::fluids::{ETHYLENE_GLYCOL_TABLES, TEMPERATURES_C};
use super::fluid::{FluidColumn, PropertyTable, FLUID_ROWS};
use super::*;
use crate::physical::{kind, Quantity};

fn kelvin(celsius: f64) -> Quantity<kind::Temperature> {
    Quantity::new(celsius + 273.15)
}

fn eg(percent: f64, celsius: f64) -> Result<FluidState, FluidLookupError> {
    fluid_state("ethylene_glycol_water", Some(percent), kelvin(celsius))
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1.0e-12 * a.abs().max(b.abs())
}

#[test]
fn tabulated_points_return_the_source_values() {
    // Table 11/15/19/23 of the guide, 50 % by volume at 80 C.
    let state = eg(50.0, 80.0).unwrap();
    assert_eq!(state.mass_density.value.si(), 1039.6);
    assert!(close(state.dynamic_viscosity.value.si(), 0.98e-3));
    assert_eq!(state.conductivity.value.si(), 0.394);
    assert!(close(state.specific_heat.value.si(), 3514.0));
    assert!(state
        .property_sources()
        .iter()
        .all(|(_, _, between)| between.is_none()));
    let properties = state.fea_properties();
    assert!(properties.contains(&("mass_density", "1039.6 kg/m^3".to_owned())));
    assert!(properties.contains(&("fluid.dynamic_viscosity", "0.00098 Pa*s".to_owned())));
    assert!(properties.contains(&("thermal.conductivity", "0.394 W/m/K".to_owned())));
    assert!(properties.contains(&("thermal.specific_heat", "3514 J/kg/K".to_owned())));
    assert!(properties.contains(&("thermal.reference_temperature", "353.15 K".to_owned())));

    // Water is the tables' 0 % column: 20 C.
    let water = fluid_state("water", None, kelvin(20.0)).unwrap();
    assert_eq!(water.mass_density.value.si(), 999.4);
    assert!(close(water.dynamic_viscosity.value.si(), 1.00e-3));
    assert_eq!(water.conductivity.value.si(), 0.599);
    assert!(close(water.specific_heat.value.si(), 4147.0));
    assert_eq!(water.declaration_name(), "water_20c");

    // Every filled cell of every admitted row comes back unchanged.
    for fluid in fluids() {
        for column in fluid.columns {
            for (row, &celsius) in TEMPERATURES_C.iter().enumerate() {
                if celsius < column.lowest_c || celsius > column.highest_c {
                    continue;
                }
                let state = fluid_state(fluid.id, Some(column.percent), kelvin(celsius)).unwrap();
                let cell = |table: &PropertyTable| table[row][column.index];
                if let Some(value) = cell(ETHYLENE_GLYCOL_TABLES.density_kg_per_m3.0) {
                    assert_eq!(state.mass_density.value.si(), value);
                }
                if let Some(value) = cell(ETHYLENE_GLYCOL_TABLES.viscosity_mpa_s.0) {
                    assert_eq!(state.dynamic_viscosity.value.si(), value * 1.0e-3);
                }
                if let Some(value) = cell(ETHYLENE_GLYCOL_TABLES.conductivity_w_per_m_k.0) {
                    assert_eq!(state.conductivity.value.si(), value);
                }
                if let Some(value) = cell(ETHYLENE_GLYCOL_TABLES.specific_heat_kj_per_kg_k.0) {
                    assert_eq!(state.specific_heat.value.si(), value * 1.0e3);
                }
            }
        }
    }
}

#[test]
fn between_rows_values_interpolate_linearly_and_viscosity_in_log() {
    // 50 % at 82.5 C: halfway between the 80 C and 85 C rows.
    let state = eg(50.0, 82.5).unwrap();
    assert!(close(
        state.mass_density.value.si(),
        (1039.6 + 1035.9) / 2.0
    ));
    assert!(close(state.conductivity.value.si(), (0.394 + 0.395) / 2.0));
    assert!(close(
        state.specific_heat.value.si(),
        (3.514 + 3.533) / 2.0 * 1.0e3
    ));
    // Log-linear: the geometric mean of 0.98 and 0.89 mPa*s.
    assert!(close(
        state.dynamic_viscosity.value.si(),
        (0.98_f64 * 0.89).sqrt() * 1.0e-3
    ));
    assert_eq!(state.mass_density.between_c, Some((80.0, 85.0)));
    assert_eq!(state.dynamic_viscosity.between_c, Some((80.0, 85.0)));
    assert_eq!(
        state.declaration_name(),
        "ethylene_glycol_water_50pct_82p5c"
    );

    // A quarter of the way from 20 C to 25 C, 30 %.
    let state = eg(30.0, 21.25).unwrap();
    assert!(close(
        state.mass_density.value.si(),
        1046.4 + (1044.5 - 1046.4) * 0.25
    ));
    let ln = |v: f64| v.ln();
    assert!(close(
        state.dynamic_viscosity.value.si(),
        (ln(2.20) + (ln(1.92) - ln(2.20)) * 0.25).exp() * 1.0e-3
    ));
}

#[test]
fn unreadable_source_cells_are_bridged_by_their_neighbours() {
    // The guide prints the 40 % specific heat at 20 C as "3.46:"; the library holds no value
    // there and interpolates from 15 C (3.453) to 25 C (3.486).
    assert_eq!(
        ETHYLENE_GLYCOL_TABLES.specific_heat_kj_per_kg_k.0[11][4],
        None
    );
    let state = eg(40.0, 20.0).unwrap();
    assert_eq!(state.specific_heat.between_c, Some((15.0, 25.0)));
    assert!(close(
        state.specific_heat.value.si(),
        (3.453 + 3.486) / 2.0 * 1.0e3
    ));
    // The other properties at 20 C are tabulated.
    assert_eq!(state.mass_density.value.si(), 1060.9);
    assert_eq!(state.mass_density.between_c, None);
    let state = eg(40.0, 50.0).unwrap();
    assert_eq!(state.specific_heat.between_c, Some((45.0, 55.0)));
}

#[test]
fn lookups_outside_the_liquid_range_are_refused() {
    // 10 % is tabulated from 0 C; below that it may freeze.
    assert!(matches!(
        eg(10.0, -5.0),
        Err(FluidLookupError::BelowRange { lowest_c, .. }) if lowest_c == 0.0
    ));
    assert!(eg(10.0, 0.0).is_ok());
    // 40 %: Table 11 fills -25 C, but Table 3's freezing point is about -24.8 C.
    let below = eg(40.0, -25.0).unwrap_err();
    assert!(matches!(
        &below,
        FluidLookupError::BelowRange { lowest_c, source, .. }
            if *lowest_c == -20.0 && source.contains("Table 3")
    ));
    assert!(below.to_string().contains("may freeze"));
    assert!(eg(40.0, -20.0).is_ok());
    // Water between 0 C and 5 C: the guide leaves 0 C blank.
    assert!(matches!(
        fluid_state("water", None, kelvin(2.0)),
        Err(FluidLookupError::BelowRange { lowest_c, .. }) if lowest_c == 5.0
    ));
    assert!(matches!(
        eg(50.0, 101.0),
        Err(FluidLookupError::AboveRange { highest_c, .. }) if highest_c == 100.0
    ));
    assert!(eg(50.0, 100.0).is_ok());
    assert_eq!(
        fluid_state("water", None, Quantity::new(f64::NAN)),
        Err(FluidLookupError::Temperature)
    );
}

#[test]
fn concentrations_and_names_are_checked() {
    assert!(matches!(
        eg(45.0, 20.0),
        Err(FluidLookupError::ConcentrationNotTabulated { ref tabulated, .. })
            if tabulated == &[0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
    ));
    assert!(matches!(
        fluid_state("ethylene glycol", None, kelvin(20.0)),
        Err(FluidLookupError::ConcentrationRequired { basis, .. })
            if basis == "volume percent ethylene glycol"
    ));
    assert!(matches!(
        fluid_state("water", Some(50.0), kelvin(20.0)),
        Err(FluidLookupError::NoConcentration { .. })
    ));
    assert!(fluid_state("water", Some(0.0), kelvin(20.0)).is_ok());
    assert!(matches!(
        fluid_state("brine", None, kelvin(20.0)),
        Err(FluidLookupError::UnknownFluid { .. })
    ));
    for name in [
        "EG/water",
        "Ethylene glycol",
        "glycol",
        "ethylene_glycol_water",
        "Ethylene glycol/water, inhibited",
    ] {
        assert_eq!(
            fluid_named(name).map(|f| f.id),
            Some("ethylene_glycol_water"),
            "{name}"
        );
    }
    assert_eq!(fluid_named("H2O").map(|f| f.id), Some("water"));
    // 0 % ethylene glycol is water, from the same column.
    let water = fluid_state("water", None, kelvin(40.0)).unwrap();
    let eg0 = eg(0.0, 40.0).unwrap();
    assert_eq!(water.mass_density, eg0.mass_density);
}

/// The tables' shape: every admitted column has all four properties at its lowest and highest
/// rows (so every admitted temperature lies between filled rows), every value is positive, and
/// density, conductivity and viscosity cells blank out together below each column's first row.
#[test]
fn tables_are_well_formed_and_cited() {
    let tables = &ETHYLENE_GLYCOL_TABLES;
    let all = [
        tables.density_kg_per_m3,
        tables.viscosity_mpa_s,
        tables.conductivity_w_per_m_k,
        tables.specific_heat_kj_per_kg_k,
    ];
    assert!(TEMPERATURES_C
        .windows(2)
        .all(|pair| pair[1] - pair[0] == 5.0));
    assert_eq!(TEMPERATURES_C.len(), FLUID_ROWS);
    let row = |celsius: f64| TEMPERATURES_C.iter().position(|t| *t == celsius).unwrap();
    for fluid in fluids() {
        for column in fluid.columns {
            let FluidColumn {
                index,
                lowest_c,
                highest_c,
                ..
            } = *column;
            for (table, citation) in all {
                assert!(citations::ALL.contains(&citation));
                assert!(
                    table[row(lowest_c)][index].is_some(),
                    "{} {}",
                    fluid.id,
                    column.percent
                );
                assert!(table[row(highest_c)][index].is_some());
                for cells in table.iter() {
                    if let Some(value) = cells[index] {
                        assert!(value.is_finite() && value > 0.0);
                    }
                }
            }
            assert!(citations::ALL.contains(&column.lowest_citation));
        }
    }
    // Below each column's first density row the other tables are blank too: the source blanks a
    // frozen cell in every table.
    for index in 0..7 {
        for r in 0..FLUID_ROWS {
            let filled = all.map(|(table, _)| table[r][index].is_some());
            let density = filled[0];
            assert_eq!(filled[1], density, "viscosity row {r} column {index}");
            assert_eq!(filled[2], density, "conductivity row {r} column {index}");
            // Specific heat has two unreadable interior cells at 40 %.
            if !(index == 4 && (r == row(20.0) || r == row(50.0))) {
                assert_eq!(filled[3], density, "specific heat row {r} column {index}");
            }
        }
    }
    // Spot checks against the printed tables.
    assert_eq!(tables.density_kg_per_m3.0[row(-35.0)][6], Some(1105.8));
    assert_eq!(tables.viscosity_mpa_s.0[row(-30.0)][5], Some(43.98));
    assert_eq!(tables.conductivity_w_per_m_k.0[row(5.0)][0], Some(0.572));
    assert_eq!(
        tables.specific_heat_kj_per_kg_k.0[row(100.0)][6],
        Some(3.434)
    );
}

#[test]
fn module_declaration_is_a_flow_material() {
    let state = eg(50.0, 80.0).unwrap();
    assert_eq!(
        state.module_declaration(&state.declaration_name()),
        "material ethylene_glycol_water_50pct_80c = {\n    mass_density = 1039.6 kg/m^3\n    fluid = {\n        law = incompressible_newtonian\n        dynamic_viscosity = 0.00098 Pa*s\n    }\n}\n"
    );
}
