//! One small authored study of each physics other than linear mechanics. Each has the study
//! `response`.

/// Each family's `.module`, written beside its study.
pub(crate) const MODULES: &[(&str, &str)] = &[
    (
        "thermal.module",
        r#"material conductor = {
 mass_density = 2 kg/m^3
 thermal = { reference_temperature = 300 K, modulus_temperature_coefficient = 0 K^-1
  conductivity = 3 W/m/K, specific_heat = 4 J/kg/K, expansion_coefficient = 0 K^-1 }
}
"#,
    ),
    (
        "electrical.module",
        r#"material dielectric = {
 electrical = { reference_temperature = 293.15 K, conductivity = 3 A/V/m
  resistive_heating_coefficient = 0 K^-1, relative_permittivity = 4, relative_permeability = 1 }
}
"#,
    ),
    (
        "magnetic.module",
        r#"material vacuum = {
 electrical = { reference_temperature = 293.15 K, conductivity = 0 A/V/m
  resistive_heating_coefficient = 0 K^-1, relative_permittivity = 1, relative_permeability = 1 }
}
"#,
    ),
    (
        "maxwell.module",
        r#"material conductor = {
 electrical = { reference_temperature = 293.15 K, conductivity = 3 A/V/m
  resistive_heating_coefficient = 0 K^-1, relative_permittivity = 4, relative_permeability = 1 }
}
"#,
    ),
    (
        "acoustic.module",
        r#"material fluid = { mass_density = 3 kg/m^3, acoustic = { speed_of_sound = 2 m/s, damping_ratio = 0 } }
"#,
    ),
    (
        "fluid.module",
        r#"material liquid = { mass_density = 1 kg/m^3, fluid = { law = incompressible_newtonian, dynamic_viscosity = 1 Pa*s } }
"#,
    ),
    (
        "small-strain-j2.materials.module",
        include_str!("../../../../docs/simulation/examples/small-strain-j2.materials.module"),
    ),
];

pub(crate) const THERMAL: &str = r#"
import { conductor } from "./thermal.module"

geometry part {
 file = "./box.brep"; units = m
 region body : solid { select id "solid_000001"; expect exactly_one }
 region cold : face { select id "face_000001"; expect exactly_one }
 region hot : face { select id "face_000002"; expect exactly_one }
}
mesh volume on geometry.part { tetrahedra { order = linear; target_size = 1.5 m; maximum_deviation = 0.02 m } }
model bar {
 thermal { reference_temperature = 300 K }
 assign material.conductor to geometry.part.region.body
 constraint cold { thermal.temperature { target = geometry.part.region.cold; value = 300 K } }
 constraint hot { thermal.temperature { target = geometry.part.region.hot; value = 350 K } }
}
study response {
 geometry = geometry.part; mesh = mesh.volume; model = model.bar
 analysis heat { thermal steady {} }
 output temperature = analysis.heat.field.node.temperature
}
"#;

pub(crate) const ELECTRICAL: &str = r#"
import { dielectric } from "./electrical.module"

geometry part {
 file = "./box.brep"; units = m
 region body : solid { select id "solid_000001"; expect exactly_one }
 region low : face { select id "face_000001"; expect exactly_one }
 region high : face { select id "face_000002"; expect exactly_one }
}
mesh volume on geometry.part { tetrahedra { order = linear; target_size = 1.5 m; maximum_deviation = 0.02 m } }
model electric {
 electromagnetic { equation = steady_conduction }
 assign material.dielectric to geometry.part.region.body
 constraint low { electrical.potential { target = geometry.part.region.low; value = 0 V } }
 constraint high { electrical.potential { target = geometry.part.region.high; value = 2 V } }
}
study response {
 geometry = geometry.part; mesh = mesh.volume; model = model.electric
 analysis potential { electromagnetic static {}; accuracy { algebraic_relative_tolerance = 1e-11 } }
 output potential = analysis.potential.field.node.electric_potential
 output highest = max(analysis.potential.field.node.electric_potential, over = geometry.part.region.body)
 assessment insulation { value = output.highest; maximum = 3 V; evidence = authored_samples }
}
"#;

pub(crate) const MAGNETIC: &str = r#"
import { vacuum } from "./magnetic.module"

geometry part {
 construct { feature body = box(width = 1 m, depth = 1 m, height = 1 m); result = feature.body }
 region bulk : solid { select result; expect exactly_one }
 region exterior : face { select result; expect one_or_more }
}
mesh volume on geometry.part { tetrahedra { order = linear; target_size = 0.5 m; maximum_deviation = 0.02 m } }
model coil {
 electromagnetic { equation = magnetostatics }
 assign material.vacuum to geometry.part.region.bulk
 constraint ground { magnetic.vector_potential_ground { target = geometry.part.region.exterior } }
 constraint gauge { magnetic.coulomb_gauge { target = geometry.part.region.bulk } }
 load current { magnetic_volume_current_density on geometry.part.region.bulk = [0, 0, 1] A/m^2 }
 load_case drive { include load.current }
}
study response {
 geometry = geometry.part; mesh = mesh.volume; model = model.coil
 analysis potential { electromagnetic static {}; accuracy { algebraic_relative_tolerance = 1e-10 } }
 output flux = analysis.potential.field.integration_point.magnetic_flux_density
}
"#;

pub(crate) const MAXWELL: &str = r#"
import { conductor } from "./maxwell.module"

geometry part {
 construct { feature body = box(width = 1 m, depth = 1 m, height = 1 m); result = feature.body }
 region bulk : solid { select result; expect exactly_one }
 region exterior : face { select result; expect one_or_more }
}
mesh volume on geometry.part { tetrahedra { order = linear; target_size = 0.5 m; maximum_deviation = 0.02 m } }
model field {
 electromagnetic { equation = harmonic_maxwell; reference_frequency = 159154.94309189534 Hz }
 assign material.conductor to geometry.part.region.bulk
 constraint wall { electrical.perfect_conductor { target = geometry.part.region.exterior } }
 signal current : electric_current_density over frequency {
  samples = [{ at = 159154.94309189534 Hz,
   value = { real = [0 A/m^2, 0.6 A/m^2, 0 A/m^2], imaginary = [0 A/m^2, 0.8 A/m^2, 0 A/m^2] } }]
  interpolation = linear; extrapolation = reject; frame = global
 }
 excitation drive { magnetic_volume_current_density { target = geometry.part.region.bulk; signal = signal.current } }
 load_case driven { include excitation.drive }
}
study response {
 geometry = geometry.part; mesh = mesh.volume; model = model.field
 analysis phasor {
  electromagnetic harmonic { frequencies = [159154.94309189534 Hz] }
  accuracy { algebraic_relative_tolerance = 1e-10 }
 }
 output electric = analysis.phasor.field.integration_point.electric_field
}
"#;

pub(crate) const ACOUSTIC: &str = r#"
import { fluid } from "./acoustic.module"

geometry part {
 file = "./box.brep"; units = m
 region body : solid { select id "solid_000001"; expect exactly_one }
 region inlet : face { select id "face_000001"; expect exactly_one }
 region outlet : face { select id "face_000002"; expect exactly_one }
}
mesh volume on geometry.part { tetrahedra { order = linear; target_size = 1.5 m; maximum_deviation = 0.02 m } }
model duct {
 assign material.fluid to geometry.part.region.body
 load termination { acoustic.impedance { target = geometry.part.region.outlet; impedance = 6 Pa*s/m } }
 signal drive : velocity over frequency {
  samples = [
   { at = 0.2 Hz, value = { real = -0.16666666666666666 m/s, imaginary = -0.06666666666666667 m/s } },
   { at = 0.4 Hz, value = { real = -0.16666666666666666 m/s, imaginary = -0.06666666666666667 m/s } }
  ]
  interpolation = linear; extrapolation = reject
 }
 excitation inlet { normal_velocity { target = geometry.part.region.inlet; signal = signal.drive } }
 load_case driven { include excitation.inlet }
}
study response {
 geometry = geometry.part; mesh = mesh.volume; model = model.duct
 analysis sound { acoustic harmonic { frequencies = [0.2 Hz, 0.3 Hz, 0.4 Hz] } }
}
"#;

pub(crate) const FLUID: &str = r#"
import { liquid } from "./fluid.module"

geometry part {
 file = "./box.brep"; units = m
 region bulk : cell { select result; expect exactly_one }
 region outlet : face { select id "face_000002"; expect exactly_one }
 region lid : face { select id "face_000001"; expect exactly_one }
 region wall3 : face { select id "face_000003"; expect exactly_one }
 region wall4 : face { select id "face_000004"; expect exactly_one }
 region wall5 : face { select id "face_000005"; expect exactly_one }
 region wall6 : face { select id "face_000006"; expect exactly_one }
}
mesh volume on geometry.part { tetrahedra { order = linear; target_size = 1.5 m; maximum_deviation = 0.02 m } }
model flow {
 assign material.liquid to geometry.part.region.bulk
 constraint lid { fluid.velocity { target = geometry.part.region.lid; value = [0.001 m/s, 0 m/s, 0 m/s] } }
 constraint wall3 { fluid.no_slip_wall { target = geometry.part.region.wall3 } }
 constraint wall4 { fluid.no_slip_wall { target = geometry.part.region.wall4 } }
 constraint wall5 { fluid.no_slip_wall { target = geometry.part.region.wall5 } }
 constraint wall6 { fluid.no_slip_wall { target = geometry.part.region.wall6 } }
 load outlet { fluid.outlet_pressure { target = geometry.part.region.outlet; value = 0 Pa } }
}
study response {
 geometry = geometry.part; mesh = mesh.volume; model = model.flow
 analysis solve { fluid static {}; accuracy { algebraic_relative_tolerance = 1e-8 } }
 output velocity = analysis.solve.field.cell.fluid_velocity
}
"#;

pub(crate) fn nonlinear_source() -> String {
    include_str!("../../../../docs/simulation/examples/small-strain-j2.fea")
        .replace("./geometry/box.brep", "./box.brep")
        .replace("study plastic", "study response")
}
