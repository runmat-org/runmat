//! Every field the solvers publish has a unit, and the unit measures the field's quantity.
//!
//! The fields come from the solvers' own declarations where a solver has an inventory. The
//! fields a pipeline builds inline are in `inline`, named through the shared identifiers;
//! `every_shared_field_identifier_is_checked` fails when an identifier is in neither.
use std::collections::{BTreeMap, BTreeSet};

use runmat_analysis_core::{
    AnalysisFieldLayout, ComplexRepresentation, FieldLocation as L, FieldStatistic,
    ObservationQuantity as Q, StaticElectricalEquation, SOURCE_QUANTITIES,
};
use runmat_types::PhysicalDimension;

use super::{
    acoustic::{native_acoustic_field_definition, native_acoustic_field_plan, NATIVE_FIELD_IDS},
    acoustic_response_pressure_definition, coupled_fluid_field_definition_inventory,
    electrical_native_field_definition_inventory, magnetic_native_field_definition_inventory,
    maxwell_native_field_definition_inventory, FluidCoupling,
};
use crate::{
    contracts::*,
    post::{
        connector_observable_field_definitions,
        fields::{
            structural_observable_field_definitions, structural_static_observable_field_definitions,
        },
        StatisticalFieldQuantity,
    },
    results::field::RecoveredFieldDefinition,
    solve::dynamics::ResponseSpectrumNodalQuantity as Nodal,
};

/// Fields whose unit differs from their quantity's dimension, with the unit that is right.
const EXCEPTIONS: &[(&str, &str, &str)] = &[
    (
        "structural.strain_energy_density",
        "J/m^3",
        "its recovered definition declares the strain energy quantity",
    ),
    (
        "structural.shell_von_mises",
        "Pa",
        "the values are the surface stress; the quantity's dimension is a force per length",
    ),
    (
        "transient.energy_balance_residual.0",
        "J",
        "a balance in joules; the quantity also covers ratios",
    ),
    (
        "acoustic.mode_pressure",
        "1",
        "mode shapes are mass-normalized",
    ),
    (
        "acoustic.phase",
        "rad",
        "the phase of a pressure, in radians",
    ),
    (
        "acoustic.sound_pressure_level_db",
        "dB",
        "the level of a pressure",
    ),
];

fn declared() -> Vec<RecoveredFieldDefinition> {
    let mut definitions = structural_observable_field_definitions().unwrap();
    definitions.extend(structural_static_observable_field_definitions().unwrap());
    definitions.extend(connector_observable_field_definitions().unwrap());
    definitions.extend(crate::pipeline::transient::transient_field_definition_inventory().unwrap());
    definitions.extend(crate::pipeline::impact::field_definition_inventory().unwrap());
    definitions.extend(crate::physics::thermal::history_fields::definitions().unwrap());
    for equation in [
        StaticElectricalEquation::Electrostatics,
        StaticElectricalEquation::SteadyConduction,
    ] {
        definitions.extend(electrical_native_field_definition_inventory(equation).unwrap());
    }
    definitions.extend(maxwell_native_field_definition_inventory().unwrap());
    definitions.extend(magnetic_native_field_definition_inventory().unwrap());
    for coupling in [
        FluidCoupling::Standalone,
        FluidCoupling::ConjugateHeat,
        FluidCoupling::FluidStructure,
    ] {
        definitions.extend(coupled_fluid_field_definition_inventory(coupling).unwrap());
    }
    let plan = native_acoustic_field_plan(1, 1).unwrap();
    assert_eq!(plan.requirements.len(), NATIVE_FIELD_IDS.len());
    definitions.extend(
        NATIVE_FIELD_IDS
            .into_iter()
            .zip(&plan.requirements)
            .map(|(id, requirement)| native_acoustic_field_definition(id, requirement).unwrap()),
    );
    definitions.push(acoustic_response_pressure_definition().unwrap());
    definitions
}

fn statistical() -> Vec<(String, AnalysisFieldLayout)> {
    let mut fields = Vec::new();
    for quantity in StatisticalFieldQuantity::ALL {
        let layout =
            AnalysisFieldLayout::canonical(quantity.observation_quantity(), quantity.location());
        fields.push((
            ResponseSpectrumFieldSelector::Deformation(quantity).field_id(),
            layout
                .clone()
                .statistic(FieldStatistic::ComponentMagnitudeEnvelope),
        ));
        fields.push((
            RandomResponseFieldSelector::root_mean_square(quantity).field_id(),
            layout.clone().statistic(FieldStatistic::RootMeanSquare),
        ));
        if let Some(variance) = RandomResponseFieldSelector::variance(quantity) {
            fields.push((
                variance.field_id(),
                layout.statistic(FieldStatistic::Variance),
            ));
        }
    }
    for quantity in [
        Nodal::RelativeDisplacement,
        Nodal::Rotation,
        Nodal::RelativeVelocity,
        Nodal::RelativeAngularVelocity,
        Nodal::RelativeAcceleration,
        Nodal::RelativeAngularAcceleration,
        Nodal::AbsoluteAcceleration,
        Nodal::AbsoluteAngularAcceleration,
        Nodal::PseudoVelocity,
        Nodal::PseudoAngularVelocity,
        Nodal::PseudoAcceleration,
        Nodal::PseudoAngularAcceleration,
    ] {
        fields.push((
            ResponseSpectrumFieldSelector::Nodal(quantity).field_id(),
            quantity
                .layout()
                .statistic(FieldStatistic::ComponentMagnitudeEnvelope),
        ));
    }
    fields
}

/// Fields a pipeline builds without a declaration.
fn inline() -> Vec<(String, AnalysisFieldLayout)> {
    let mode = |id: String, quantity| {
        (
            id,
            AnalysisFieldLayout::canonical(quantity, L::Node).mode(0),
        )
    };
    let pressure = |id: &str, representation| {
        (
            id.to_string(),
            AnalysisFieldLayout::scalar(Q::AcousticPressure, L::Node)
                .representation(representation),
        )
    };
    let mut fields = vec![
        mode(fea_modal_mode_shape_field_id(0), Q::Displacement),
        mode("modal.rotation_shape.0".into(), Q::Rotation),
        mode(fea_buckling_mode_shape_field_id(0), Q::Displacement),
        mode(fea_buckling_rotation_shape_field_id(0), Q::Rotation),
        mode("acoustic.mode_shape.0".into(), Q::AcousticPressure),
        pressure(
            FEA_FIELD_ACOUSTIC_PRESSURE_REAL,
            ComplexRepresentation::Real,
        ),
        pressure(
            FEA_FIELD_ACOUSTIC_PRESSURE_IMAG,
            ComplexRepresentation::Imaginary,
        ),
        pressure(
            FEA_FIELD_ACOUSTIC_PRESSURE_MAGNITUDE,
            ComplexRepresentation::Magnitude,
        ),
        pressure(
            FEA_FIELD_ACOUSTIC_PHASE,
            ComplexRepresentation::PhaseRadians,
        ),
        pressure(
            FEA_FIELD_ACOUSTIC_SOUND_PRESSURE_LEVEL_DB,
            ComplexRepresentation::SoundPressureLevel,
        ),
        pressure(
            &fea_acoustic_frequency_response_field_id(0.0),
            ComplexRepresentation::Magnitude,
        ),
    ];
    let real = |id: &str, quantity, location| {
        (
            id.to_string(),
            AnalysisFieldLayout::canonical(quantity, location),
        )
    };
    fields.extend([
        real(
            FEA_FIELD_STRUCTURAL_VON_MISES,
            Q::VonMisesStress,
            L::Element,
        ),
        real(
            FEA_FIELD_STRUCTURAL_NODAL_VON_MISES,
            Q::VonMisesStress,
            L::Node,
        ),
        real(FEA_FIELD_STRUCTURAL_NODAL_STRESS, Q::Stress, L::Node),
        real(
            FEA_FIELD_STRUCTURAL_REACTION_MOMENT,
            Q::ReactionMoment,
            L::Node,
        ),
        real(
            FEA_FIELD_STRUCTURAL_TOTAL_STRAIN_ENERGY,
            Q::StrainEnergy,
            L::Global,
        ),
        real(FEA_FIELD_STRUCTURAL_RESIDUAL_NORM, Q::Residual, L::Global),
        real(
            FEA_FIELD_STRUCTURAL_EQUATION_SCALE,
            Q::EquationScale,
            L::Global,
        ),
        real(FEA_FIELD_BUCKLING_LOAD_FACTOR, Q::LoadFactor, L::Mode),
        real(FEA_FIELD_BUCKLING_RESIDUAL_NORM, Q::Residual, L::Mode),
        real(FEA_FIELD_MODAL_FREQUENCY_HZ, Q::ModalFrequency, L::Mode),
        real(FEA_FIELD_MODAL_EIGENVALUE, Q::Eigenvalue, L::Mode),
        real(FEA_FIELD_MODAL_MODAL_MASS, Q::ModalMass, L::Mode),
        real(FEA_FIELD_MODAL_MODAL_STIFFNESS, Q::ModalStiffness, L::Mode),
        real(
            FEA_FIELD_MODAL_PARTICIPATION_FACTOR,
            Q::ModalParticipation,
            L::Mode,
        ),
        real(FEA_FIELD_MODAL_EFFECTIVE_MASS, Q::ModalMass, L::Mode),
        real(
            FEA_FIELD_MODAL_CUMULATIVE_EFFECTIVE_MASS,
            Q::ModalMass,
            L::Mode,
        ),
        real(FEA_FIELD_MODAL_CUMULATIVE_MASS_RATIO, Q::MassRatio, L::Mode),
        real(FEA_FIELD_MODAL_TOTAL_FREE_MASS, Q::ModalMass, L::Global),
        real(FEA_FIELD_MODAL_RESIDUAL_NORM, Q::Residual, L::Mode),
        real(FEA_FIELD_MODAL_BACKWARD_ERROR, Q::BackwardError, L::Mode),
        real(
            FEA_FIELD_MODAL_RELATIVE_FREQUENCY_SEPARATION,
            Q::FrequencySeparation,
            L::Mode,
        ),
        real(
            FEA_FIELD_MODAL_M_ORTHOGONALITY,
            Q::MassOrthogonality,
            L::Global,
        ),
        real(
            FEA_FIELD_ACOUSTIC_PARTICLE_VELOCITY,
            Q::AcousticParticleVelocity,
            L::Node,
        ),
        real("acoustic.mode_pressure", Q::AcousticPressure, L::Mode),
        real("acoustic.pressure.time.1", Q::AcousticPressure, L::Node),
        real("acoustic.time_s", Q::Time, L::Global),
        real("acoustic.energy_j", Q::AcousticEnergy, L::Global),
        real(
            "acoustic.boundary_absorbed_energy_j",
            Q::AbsorbedEnergy,
            L::Global,
        ),
        real(FEA_FIELD_CFD_VELOCITY, Q::FluidVelocity, L::Node),
        real(FEA_FIELD_CFD_PRESSURE, Q::FluidPressure, L::Node),
        real(FEA_FIELD_CFD_VORTICITY, Q::Vorticity, L::Element),
        real(FEA_FIELD_CFD_WALL_SHEAR_STRESS, Q::WallShearStress, L::Face),
        real(FEA_FIELD_CFD_FACE_PRESSURE, Q::FluidPressure, L::Face),
        real(FEA_FIELD_CFD_RESIDUAL_MOMENTUM, Q::Residual, L::Global),
        real(FEA_FIELD_CFD_RESIDUAL_CONTINUITY, Q::Residual, L::Global),
        real(FEA_FIELD_CFD_REYNOLDS_NUMBER, Q::ReynoldsNumber, L::Global),
        real(FEA_FIELD_CHT_FLUID_VELOCITY, Q::FluidVelocity, L::Node),
        real(FEA_FIELD_CHT_FLUID_PRESSURE, Q::FluidPressure, L::Node),
        real(
            "cht.interface_second_side_temperature",
            Q::Temperature,
            L::Node,
        ),
    ]);
    let steps: [(fn(usize) -> String, Q, L); 57] = [
        (fea_cht_fluid_temperature_field_id, Q::Temperature, L::Node),
        (fea_cht_solid_temperature_field_id, Q::Temperature, L::Node),
        (
            fea_cht_interface_heat_flux_field_id,
            Q::HeatFlux,
            L::Interface,
        ),
        (
            fea_cht_interface_temperature_jump_field_id,
            Q::TemperatureJump,
            L::Interface,
        ),
        (fea_cht_energy_residual_field_id, Q::Residual, L::Global),
        (fea_fsi_fluid_velocity_field_id, Q::FluidVelocity, L::Node),
        (fea_fsi_fluid_pressure_field_id, Q::FluidPressure, L::Node),
        (
            fea_fsi_structural_displacement_field_id,
            Q::Displacement,
            L::Node,
        ),
        (
            fea_fsi_interface_pressure_field_id,
            Q::FluidPressure,
            L::Interface,
        ),
        (
            fea_fsi_interface_traction_field_id,
            Q::Traction,
            L::Interface,
        ),
        (
            fea_fsi_interface_displacement_field_id,
            Q::Displacement,
            L::Node,
        ),
        (fea_fsi_interface_residual_field_id, Q::Residual, L::Global),
        (
            fea_fsi_coupling_iteration_count_field_id,
            Q::IterationCount,
            L::Global,
        ),
        (fea_thermal_temperature_field_id, Q::Temperature, L::Node),
        (
            fea_thermal_interface_temperature_field_id,
            Q::Temperature,
            L::Node,
        ),
        (
            fea_thermal_temperature_gradient_field_id,
            Q::TemperatureGradient,
            L::Element,
        ),
        (fea_thermal_heat_flux_field_id, Q::HeatFlux, L::Element),
        (
            fea_thermal_energy_storage_rate_field_id,
            Q::ThermalEnergyStorageRateDensity,
            L::Element,
        ),
        (
            fea_transient_displacement_field_id,
            Q::Displacement,
            L::Node,
        ),
        (fea_transient_rotation_field_id, Q::Rotation, L::Node),
        (fea_transient_velocity_field_id, Q::Velocity, L::Node),
        (
            fea_transient_angular_velocity_field_id,
            Q::AngularVelocity,
            L::Node,
        ),
        (
            fea_transient_acceleration_field_id,
            Q::Acceleration,
            L::Node,
        ),
        (
            fea_transient_angular_acceleration_field_id,
            Q::AngularAcceleration,
            L::Node,
        ),
        (
            fea_transient_von_mises_field_id,
            Q::VonMisesStress,
            L::Element,
        ),
        (
            fea_transient_equivalent_plastic_strain_field_id,
            Q::EquivalentPlasticStrain,
            L::Element,
        ),
        (
            fea_transient_contact_pressure_field_id,
            Q::ContactPressure,
            L::Interface,
        ),
        (fea_transient_strain_field_id, Q::Strain, L::Element),
        (fea_transient_stress_field_id, Q::Stress, L::Element),
        (
            fea_transient_strain_energy_density_field_id,
            Q::StrainEnergyDensity,
            L::Element,
        ),
        (
            fea_transient_kinetic_energy_field_id,
            Q::KineticEnergy,
            L::Global,
        ),
        (
            fea_transient_strain_energy_field_id,
            Q::StrainEnergy,
            L::Global,
        ),
        (fea_transient_residual_norm_field_id, Q::Residual, L::Global),
        (
            fea_transient_reaction_force_field_id,
            Q::ReactionForce,
            L::Node,
        ),
        (
            fea_transient_reaction_moment_field_id,
            Q::ReactionMoment,
            L::Node,
        ),
        (
            fea_transient_connector_force_field_id,
            Q::ConnectorForce,
            L::Connector,
        ),
        (
            fea_transient_connector_stored_energy_field_id,
            Q::StrainEnergy,
            L::Connector,
        ),
        (
            fea_transient_external_work_field_id,
            Q::ExternalWork,
            L::Global,
        ),
        (
            fea_transient_support_work_field_id,
            Q::SupportWork,
            L::Global,
        ),
        (
            fea_transient_damping_dissipation_field_id,
            Q::DampingDissipation,
            L::Global,
        ),
        (
            fea_transient_energy_balance_residual_field_id,
            Q::Balance,
            L::Global,
        ),
        (
            fea_transient_relative_energy_balance_error_field_id,
            Q::Balance,
            L::Global,
        ),
        (
            fea_nonlinear_displacement_field_id,
            Q::Displacement,
            L::Node,
        ),
        (fea_nonlinear_rotation_field_id, Q::Rotation, L::Node),
        (
            fea_nonlinear_von_mises_field_id,
            Q::VonMisesStress,
            L::Element,
        ),
        (
            fea_nonlinear_plastic_strain_field_id,
            Q::PlasticStrain,
            L::Element,
        ),
        (
            fea_nonlinear_equivalent_plastic_strain_field_id,
            Q::EquivalentPlasticStrain,
            L::Element,
        ),
        (
            fea_nonlinear_contact_pressure_field_id,
            Q::ContactPressure,
            L::Interface,
        ),
        (
            fea_nonlinear_contact_gap_field_id,
            Q::ContactGap,
            L::Interface,
        ),
        (fea_nonlinear_load_factor_field_id, Q::LoadFactor, L::Global),
        (fea_nonlinear_residual_norm_field_id, Q::Residual, L::Global),
        (
            fea_thermo_mechanical_temperature_field_id,
            Q::Temperature,
            L::Element,
        ),
        (
            fea_thermo_mechanical_thermal_strain_field_id,
            Q::Strain,
            L::Element,
        ),
        (
            fea_thermo_mechanical_thermal_stress_field_id,
            Q::Stress,
            L::Element,
        ),
        (
            fea_thermo_mechanical_displacement_field_id,
            Q::Displacement,
            L::Node,
        ),
        (
            fea_thermo_mechanical_von_mises_field_id,
            Q::VonMisesStress,
            L::Element,
        ),
        (
            fea_thermo_mechanical_coupling_residual_field_id,
            Q::Residual,
            L::Global,
        ),
    ];
    fields.extend(steps.into_iter().map(|(id, quantity, location)| {
        (
            id(0),
            AnalysisFieldLayout::canonical(quantity, location).step(0),
        )
    }));
    fields
}

fn published() -> Vec<(String, AnalysisFieldLayout)> {
    let mut fields: Vec<_> = declared()
        .iter()
        .map(|definition| (definition.field_id().to_string(), definition.layout()))
        .collect();
    fields.extend(statistical());
    fields.extend(inline());
    fields
}

/// The dimension a published unit measures.
fn dimension(unit: &str) -> PhysicalDimension {
    let expression = match unit {
        "1" | "dB" => return PhysicalDimension::DIMENSIONLESS,
        "1/s" => "Hz",
        "Wb" => "T*m^2",
        "Wb/m" => "T*m",
        other => other,
    };
    runmat_types::physical::parse_unit_expression(expression)
        .unwrap_or_else(|error| panic!("unit {unit}: {error}"))
        .dimension()
}

#[test]
fn every_published_field_has_the_unit_of_its_quantity() {
    let fields = published();
    let mut wrong = BTreeSet::new();
    let mut used = BTreeSet::new();
    for (id, layout) in &fields {
        let Some(unit) = field_unit(layout, id) else {
            wrong.insert(format!("{id}: no unit"));
            continue;
        };
        if layout.normalized_unit().is_some() {
            // A mode shape's scale is a normalization, whatever its quantity.
            assert_eq!(unit, "1", "{id}");
            continue;
        }
        if let Some((name, right, _)) = EXCEPTIONS.iter().find(|(name, ..)| name == id) {
            used.insert(*name);
            if unit != *right {
                wrong.insert(format!("{id}: {unit}, not {right}"));
            }
            continue;
        }
        let quantity = layout.quantity.physical_dimension();
        // A variance is the mean square of its quantity.
        let expected = match layout.statistic {
            Some(FieldStatistic::Variance) => quantity.power(2).unwrap(),
            _ => quantity,
        };
        if dimension(unit) != expected {
            wrong.insert(format!(
                "{id}: {unit} does not measure {:?}",
                layout.quantity
            ));
        }
    }
    assert!(
        wrong.is_empty(),
        "{}",
        wrong.into_iter().collect::<Vec<_>>().join("\n")
    );
    let stale: Vec<_> = EXCEPTIONS
        .iter()
        .filter(|(name, ..)| !used.contains(name))
        .collect();
    assert!(stale.is_empty(), "exceptions no field needs: {stale:?}");
}

/// The unit a quantity is published in measures that quantity.
#[test]
fn every_quantity_unit_measures_its_quantity() {
    let quantities = published()
        .into_iter()
        .map(|(_, layout)| layout.quantity)
        .chain(SOURCE_QUANTITIES.iter().map(|row| row.quantity))
        // The shell's surface stress is in pascals; its dimension is a force per length.
        .filter(|quantity| *quantity != Q::ShellVonMises);
    for quantity in quantities {
        let unit = quantity_unit(quantity);
        assert_eq!(
            dimension(unit),
            quantity.physical_dimension(),
            "{quantity:?} in {unit}"
        );
    }
}

/// Each identifier in `contracts/field_ids.rs` belongs to a field checked above.
#[test]
fn every_shared_field_identifier_is_checked() {
    let checked: BTreeMap<_, _> = published().into_iter().collect();
    let source = include_str!("../contracts/field_ids.rs");
    let mut identifiers = 0;
    let mut missing = Vec::new();
    // String literals are the odd pieces between quotes.
    for literal in source.split('"').skip(1).step_by(2) {
        let id: String = match literal.split_once('{') {
            // `family.name.{index}`, at index 0.
            Some((stem, _)) if !stem.is_empty() => format!("{stem}0"),
            // Statistical identifiers are built from a prefix and a quantity's name.
            Some(_) => continue,
            None if !literal.contains('.') => continue,
            None if literal == "structural.response_spectrum"
                || literal == "structural.random_response" =>
            {
                continue
            }
            None => literal.to_string(),
        };
        identifiers += 1;
        if !checked.contains_key(&id) {
            missing.push(id);
        }
    }
    assert!(identifiers > 100, "read {identifiers} identifiers");
    assert!(missing.is_empty(), "identifiers not checked: {missing:?}");
}
