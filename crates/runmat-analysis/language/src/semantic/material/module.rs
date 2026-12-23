//! A material a study imports from a `.module`, lowered to the solver's material model. The
//! shared resolver ([`runmat_language::shared::resolve::material`]) applies `extends` and
//! follows re-exports; the `.module` reader has already checked every field against the
//! property registry ([`runmat_types::physical::materials::properties`]). This step reads the
//! groups a solver needs and checks that each group is complete.

use crate::{FeaDiagnostic, FeaDiagnosticLocation, FeaDiagnosticPhase};
use runmat_analysis_core::{
    JohnsonCookSoftening, MaterialAcousticModel, MaterialElasticityModel, MaterialElectricalModel,
    MaterialFluidModel, MaterialMechanicalModel, MaterialModel, MaterialOrthotropicLaminaModel,
    MaterialPlasticModel, MaterialThermalModel, MechanicalDampingModel, RayleighMassCoefficient,
    RayleighStiffnessCoefficient,
};
use runmat_language::shared::material::Material;
use runmat_language::shared::SharedValue;
use runmat_types::physical as phys;

/// Share of plastic work that becomes heat when a material does not say (Taylor and Quinney 1934).
const DEFAULT_PLASTIC_HEAT_FRACTION: f64 = 0.9;

/// Reads one material's properties, reporting each problem at `location`.
struct Reader<'a> {
    material: &'a Material,
    location: &'a FeaDiagnosticLocation,
    diagnostics: &'a mut Vec<FeaDiagnostic>,
}

impl Reader<'_> {
    fn error(&mut self, message: impl Into<String>) {
        self.diagnostics.push(FeaDiagnostic::error(
            "fea.semantic.material",
            message,
            FeaDiagnosticPhase::Lowering,
            Some(self.location.clone()),
        ));
    }

    fn top(&self, key: &str) -> Option<&SharedValue> {
        self.material
            .fields
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }

    fn has_group(&self, group: &str) -> bool {
        self.top(group).is_some()
    }

    fn value(&self, group: Option<&str>, name: &str) -> Option<&SharedValue> {
        match group {
            None => self.top(name),
            Some(group) => self.top(group)?.field(name),
        }
    }

    fn written(&self, group: Option<&str>, name: &str) -> bool {
        self.value(group, name).is_some()
    }

    /// A property in SI canonical units, or `None` after reporting why.
    fn required(&mut self, group: Option<&str>, name: &str) -> Option<f64> {
        if !self.written(group, name) {
            self.error(format!("material capability requires `{name}`"));
            return None;
        }
        self.optional(group, name)
    }

    /// A property when written, in SI canonical units.
    fn optional(&mut self, group: Option<&str>, name: &str) -> Option<f64> {
        self.value(group, name)?;
        match self.material.quantity(group, name) {
            Ok(value) => Some(value),
            Err(message) => {
                self.error(format!("material property `{name}`: {message}"));
                None
            }
        }
    }

    /// A word property (`law = power_law`).
    fn word(&self, group: &str, name: &str) -> Option<String> {
        self.value(Some(group), name)?.as_word().map(str::to_string)
    }
}

/// The solver material for `material`, or `None` after reporting why it is incomplete.
pub(super) fn lower(
    material: &Material,
    location: &FeaDiagnosticLocation,
    diagnostics: &mut Vec<FeaDiagnostic>,
) -> Option<MaterialModel> {
    let initial = diagnostics.len();
    let mut r = Reader {
        material,
        location,
        diagnostics,
    };
    let fluid = match (r.has_group("fluid"), r.has_group("porous")) {
        (true, true) => {
            r.error(
                "a material is either a fluid or a porous medium the fluid flows through, not both",
            );
            None
        }
        (true, false) => fluid_law(&mut r),
        (false, true) => porous_law(&mut r),
        (false, false) => None,
    };
    let mass_density = r.optional(None, "mass_density");
    let isotropic = r.has_group("elastic").then(|| {
        let e = Some("elastic");
        Some(MaterialMechanicalModel {
            youngs_modulus_pa: phys::YoungsModulus::new(r.required(e, "youngs_modulus")?),
            poisson_ratio: phys::PoissonRatio::new(r.required(e, "poisson_ratio")?),
        })
    });
    let orthotropic = r.has_group("orthotropic_lamina").then(|| {
        let o = Some("orthotropic_lamina");
        Some(MaterialOrthotropicLaminaModel {
            longitudinal_modulus_pa: phys::YoungsModulus::new(
                r.required(o, "longitudinal_modulus")?,
            ),
            transverse_modulus_pa: phys::YoungsModulus::new(r.required(o, "transverse_modulus")?),
            major_poisson_ratio: phys::PoissonRatio::new(r.required(o, "major_poisson_ratio")?),
            in_plane_shear_modulus_pa: phys::ShearModulus::new(
                r.required(o, "in_plane_shear_modulus")?,
            ),
            transverse_shear_modulus_13_pa: phys::ShearModulus::new(
                r.required(o, "transverse_shear_modulus_13")?,
            ),
            transverse_shear_modulus_23_pa: phys::ShearModulus::new(
                r.required(o, "transverse_shear_modulus_23")?,
            ),
        })
    });
    let elasticity = match (isotropic.flatten(), orthotropic.flatten()) {
        (Some(value), None) => Some(MaterialElasticityModel::IsotropicLinear(value)),
        (None, Some(value)) => Some(MaterialElasticityModel::OrthotropicLamina(value)),
        (None, None) => None,
        (Some(_), Some(_)) => {
            r.error("material must declare at most one elasticity law");
            None
        }
    };
    let damping = r
        .has_group("rayleigh_damping")
        .then(|| {
            let g = Some("rayleigh_damping");
            Some(MechanicalDampingModel::Rayleigh {
                mass_coefficient: RayleighMassCoefficient::new(r.required(g, "mass_coefficient")?),
                stiffness_coefficient: RayleighStiffnessCoefficient::new(
                    r.required(g, "stiffness_coefficient")?,
                ),
            })
        })
        .flatten();
    let thermal = r
        .has_group("thermal")
        .then(|| {
            let t = Some("thermal");
            Some(MaterialThermalModel {
                reference_temperature_k: phys::Temperature::new(
                    r.required(t, "reference_temperature")?,
                ),
                modulus_temp_coeff_per_k: phys::InverseTemperature::new(
                    r.required(t, "modulus_temperature_coefficient")?,
                ),
                conductivity_w_per_mk: phys::ThermalConductivity::new(
                    r.required(t, "conductivity")?,
                ),
                specific_heat_j_per_kgk: phys::SpecificHeat::new(r.required(t, "specific_heat")?),
                expansion_coefficient_per_k: phys::ThermalExpansion::new(
                    r.required(t, "expansion_coefficient")?,
                ),
            })
        })
        .flatten();
    let acoustic = r
        .has_group("acoustic")
        .then(|| {
            let a = Some("acoustic");
            Some(MaterialAcousticModel {
                speed_of_sound_m_per_s: phys::SpeedOfSound::new(r.required(a, "speed_of_sound")?),
                damping_ratio: phys::DampingRatio::new(r.required(a, "damping_ratio")?),
            })
        })
        .flatten();
    let electrical = r
        .has_group("electrical")
        .then(|| {
            let e = Some("electrical");
            Some(MaterialElectricalModel {
                reference_temperature_k: phys::Temperature::new(
                    r.required(e, "reference_temperature")?,
                ),
                conductivity_s_per_m: phys::ElectricalConductivity::new(
                    r.required(e, "conductivity")?,
                ),
                resistive_heating_coefficient: phys::InverseTemperature::new(
                    r.required(e, "resistive_heating_coefficient")?,
                ),
                relative_permittivity: phys::RelativePermittivity::new(
                    r.required(e, "relative_permittivity")?,
                ),
                relative_permeability: phys::RelativePermeability::new(
                    r.required(e, "relative_permeability")?,
                ),
                conductivity_frequency_response: Vec::new(),
            })
        })
        .flatten();
    let plastic = r
        .has_group("plastic")
        .then(|| plastic_law(&mut r))
        .flatten();
    if r.diagnostics.len() != initial {
        return None;
    }
    Some(MaterialModel {
        material_id: material.name.clone(),
        name: material.name.clone(),
        provenance: runmat_analysis_core::MaterialProvenance::Authored,
        mass_density_kg_per_m3: mass_density.map(phys::MassDensity::new),
        elasticity,
        damping,
        thermal,
        acoustic,
        fluid,
        electrical,
        plastic,
    })
}

/// The plastic law: J2 flow with linear hardening, alone or with a Cowper-Symonds rate factor, or
/// the Johnson-Cook law.
fn plastic_law(r: &mut Reader<'_>) -> Option<MaterialPlasticModel> {
    let p = Some("plastic");
    let Some(law) = r.word("plastic", "law") else {
        r.error("material capability requires `law`");
        return None;
    };
    let members: &[&str] = match law.as_str() {
        "cowper_symonds" => &[
            "yield_stress",
            "isotropic_hardening_modulus",
            "reference_strain_rate",
            "rate_exponent",
        ],
        "johnson_cook" => &[
            "yield_stress",
            "hardening_coefficient",
            "hardening_exponent",
            "rate_coefficient",
            "reference_strain_rate",
            "thermal_exponent",
            "reference_temperature",
            "melting_temperature",
            "heat_fraction",
        ],
        _ => &["yield_stress", "isotropic_hardening_modulus"],
    };
    let unused = runmat_types::physical::materials::properties::MATERIAL_PROPERTIES
        .iter()
        .filter(|property| property.group == p && property.name != "law")
        .find(|property| !members.contains(&property.name) && r.written(p, property.name));
    if let Some(property) = unused {
        r.error(format!(
            "`{}` is not a property of `law = {law}`",
            property.name
        ));
        return None;
    }
    let yield_stress_pa = phys::YieldStress::new(r.required(p, "yield_stress")?);
    if law == "johnson_cook" {
        let softening = r.written(p, "thermal_exponent")
            || r.written(p, "melting_temperature")
            || r.written(p, "reference_temperature")
            || r.written(p, "heat_fraction");
        return Some(MaterialPlasticModel::JohnsonCook {
            yield_stress_pa,
            hardening_coefficient_pa: phys::HardeningModulus::new(
                r.required(p, "hardening_coefficient")?,
            ),
            hardening_exponent: r.required(p, "hardening_exponent")?,
            rate_coefficient: r.required(p, "rate_coefficient")?,
            reference_strain_rate_per_s: r.required(p, "reference_strain_rate")?,
            softening: if softening {
                Some(JohnsonCookSoftening {
                    exponent: r.required(p, "thermal_exponent")?,
                    reference_temperature_k: r.required(p, "reference_temperature")?,
                    melting_temperature_k: r.required(p, "melting_temperature")?,
                    specific_heat_j_per_kgk: r.required(Some("thermal"), "specific_heat")?,
                    heat_fraction: r
                        .optional(p, "heat_fraction")
                        .unwrap_or(DEFAULT_PLASTIC_HEAT_FRACTION),
                })
            } else {
                None
            },
        });
    }
    let isotropic_hardening_modulus_pa =
        phys::HardeningModulus::new(r.required(p, "isotropic_hardening_modulus")?);
    Some(if law == "cowper_symonds" {
        MaterialPlasticModel::CowperSymonds {
            yield_stress_pa,
            isotropic_hardening_modulus_pa,
            reference_strain_rate_per_s: r.required(p, "reference_strain_rate")?,
            rate_exponent: r.required(p, "rate_exponent")?,
        }
    } else {
        MaterialPlasticModel::J2IsotropicLinearHardening {
            yield_stress_pa,
            isotropic_hardening_modulus_pa,
        }
    })
}

/// The fluid law: `incompressible_newtonian`, or a generalized-Newtonian (shear-rate dependent)
/// viscosity law. Power-law consistency is a plain number in SI units (Pa·s^n).
fn fluid_law(r: &mut Reader<'_>) -> Option<MaterialFluidModel> {
    use runmat_analysis_core::GeneralizedNewtonianLaw as Law;
    let f = Some("fluid");
    let Some(law) = r.word("fluid", "law") else {
        r.error(
            "fluid law must be explicit: incompressible_newtonian, power_law, carreau, \
             carreau_yasuda, cross, bingham, herschel_bulkley or casson",
        );
        return None;
    };
    let rate = |r: &mut Reader<'_>| {
        r.optional(f, "minimum_shear_rate")
            .unwrap_or(DEFAULT_MINIMUM_SHEAR_RATE_PER_S)
    };
    let regularization = |r: &mut Reader<'_>| {
        r.optional(f, "regularization")
            .unwrap_or(DEFAULT_YIELD_REGULARIZATION_S)
    };
    let law = match law.as_str() {
        "incompressible_newtonian" => {
            return Some(MaterialFluidModel::IncompressibleNewtonian {
                dynamic_viscosity: runmat_analysis_core::DynamicViscosity::new(
                    r.required(f, "dynamic_viscosity")?,
                ),
            })
        }
        "power_law" => Law::PowerLaw {
            consistency_pa_s_n: r.required(f, "consistency")?,
            power_index: r.required(f, "power_index")?,
            minimum_shear_rate_per_s: rate(r),
        },
        "carreau" | "carreau_yasuda" => Law::CarreauYasuda {
            zero_shear_viscosity_pa_s: r.required(f, "zero_shear_viscosity")?,
            infinite_shear_viscosity_pa_s: r.required(f, "infinite_shear_viscosity")?,
            relaxation_time_s: r.required(f, "relaxation_time")?,
            power_index: r.required(f, "power_index")?,
            transition_exponent: if law == "carreau" {
                2.0
            } else {
                r.required(f, "transition_exponent")?
            },
        },
        "cross" => Law::Cross {
            zero_shear_viscosity_pa_s: r.required(f, "zero_shear_viscosity")?,
            infinite_shear_viscosity_pa_s: r.required(f, "infinite_shear_viscosity")?,
            time_constant_s: r.required(f, "time_constant")?,
            rate_index: r.required(f, "rate_index")?,
        },
        "bingham" => Law::HerschelBulkley {
            yield_stress_pa: r.required(f, "yield_stress")?,
            consistency_pa_s_n: r.required(f, "plastic_viscosity")?,
            power_index: 1.0,
            regularization_s: regularization(r),
            minimum_shear_rate_per_s: rate(r),
        },
        "herschel_bulkley" => Law::HerschelBulkley {
            yield_stress_pa: r.required(f, "yield_stress")?,
            consistency_pa_s_n: r.required(f, "consistency")?,
            power_index: r.required(f, "power_index")?,
            regularization_s: regularization(r),
            minimum_shear_rate_per_s: rate(r),
        },
        "casson" => Law::Casson {
            yield_stress_pa: r.required(f, "yield_stress")?,
            plastic_viscosity_pa_s: r.required(f, "plastic_viscosity")?,
            regularization_s: regularization(r),
            minimum_shear_rate_per_s: rate(r),
        },
        other => {
            r.error(format!("unknown fluid law `{other}`"));
            return None;
        }
    };
    if !law.is_valid() {
        r.error("fluid viscosity law parameters are out of range");
        return None;
    }
    Some(MaterialFluidModel::GeneralizedNewtonian { law })
}

/// A porous zone: `darcy` (viscous resistance μ/K) or `darcy_forchheimer` (adds the inertial
/// resistance ½ρC₂|u|). The flowing fluid is the one assigned to the surrounding fluid regions.
fn porous_law(r: &mut Reader<'_>) -> Option<MaterialFluidModel> {
    let p = Some("porous");
    let Some(law) = r.word("porous", "law") else {
        r.error("porous law must be explicit: darcy or darcy_forchheimer");
        return None;
    };
    let permeability_m2 = r.required(p, "permeability")?;
    let inertial_coefficient_per_m = match law.as_str() {
        "darcy" => {
            if r.written(p, "inertial_coefficient") {
                r.error("a darcy porous law has no inertial coefficient; use darcy_forchheimer");
                return None;
            }
            0.0
        }
        "darcy_forchheimer" => r.required(p, "inertial_coefficient")?,
        other => {
            r.error(format!("unknown porous law `{other}`"));
            return None;
        }
    };
    let porosity = r.required(p, "porosity")?;
    Some(MaterialFluidModel::PorousMedium {
        law: runmat_analysis_core::PorousMediumLaw {
            permeability_m2,
            inertial_coefficient_per_m,
            porosity,
        },
    })
}

/// Shear rate below which a shear-thinning or yield-stress law holds its viscosity constant.
const DEFAULT_MINIMUM_SHEAR_RATE_PER_S: f64 = 1e-3;
/// Papanastasiou regularization time of a yield-stress law.
const DEFAULT_YIELD_REGULARIZATION_S: f64 = 1000.0;
