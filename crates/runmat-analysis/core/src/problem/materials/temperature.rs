//! Material properties at a temperature. Every solver that needs a property at a temperature
//! reads it here, so an assembly, its load and its recovery use the same value.
use serde::{Deserialize, Serialize};
use thiserror::Error;

use super::{MaterialElasticityModel, MaterialMechanicalModel, MaterialModel};
use runmat_types::physical::{InverseTemperature, Temperature, YoungsModulus};

#[derive(Debug, Clone, PartialEq, Error)]
pub enum TemperaturePropertyError {
    #[error(
        "material `{material_id}` has no valid properties at a temperature of {temperature_k} K"
    )]
    InvalidTemperature {
        material_id: String,
        temperature_k: f64,
    },
    #[error("the elastic modulus of material `{material_id}` is {value_pa} Pa at {temperature_k} K; it must stay above zero over the temperatures of the study")]
    ModulusNotPositive {
        material_id: String,
        temperature_k: f64,
        value_pa: f64,
    },
}

/// Isotropic elasticity whose modulus changes with temperature:
/// `E(T) = E_ref (1 + c (T - T_ref))`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TemperatureElasticity {
    pub material_id: String,
    /// The coefficients at the reference temperature.
    pub reference: MaterialMechanicalModel,
    #[serde(with = "runmat_types::physical::canonical_scalar")]
    pub reference_temperature_k: Temperature,
    #[serde(with = "runmat_types::physical::canonical_scalar")]
    pub modulus_temp_coeff_per_k: InverseTemperature,
}

impl TemperatureElasticity {
    /// Floating-point operations of one [`Self::at`].
    pub const OPERATIONS: u64 = 5;

    pub fn at(
        &self,
        temperature: Temperature,
    ) -> Result<MaterialMechanicalModel, TemperaturePropertyError> {
        let temperature_k = temperature.canonical_value();
        if !temperature_k.is_finite() || temperature_k <= 0.0 {
            return Err(TemperaturePropertyError::InvalidTemperature {
                material_id: self.material_id.clone(),
                temperature_k,
            });
        }
        let change = self.modulus_temp_coeff_per_k.canonical_value()
            * (temperature_k - self.reference_temperature_k.canonical_value());
        let value_pa = self.reference.youngs_modulus_pa.canonical_value() * (1.0 + change);
        // A sum that cancels to rounding is a modulus of zero, whichever sign is left over.
        if !value_pa.is_finite() || 1.0 + change <= 1.0e-12 {
            return Err(TemperaturePropertyError::ModulusNotPositive {
                material_id: self.material_id.clone(),
                temperature_k,
                value_pa,
            });
        }
        Ok(MaterialMechanicalModel {
            youngs_modulus_pa: YoungsModulus::new(value_pa),
            poisson_ratio: self.reference.poisson_ratio,
        })
    }
}

impl MaterialModel {
    /// The isotropic elasticity law when it changes with temperature; `None` when the declared
    /// coefficients hold at every temperature.
    pub fn temperature_elasticity(&self) -> Option<TemperatureElasticity> {
        let Some(MaterialElasticityModel::IsotropicLinear(reference)) = &self.elasticity else {
            return None;
        };
        let thermal = self.thermal.as_ref()?;
        (thermal.modulus_temp_coeff_per_k.canonical_value() != 0.0).then(|| TemperatureElasticity {
            material_id: self.material_id.clone(),
            reference: reference.clone(),
            reference_temperature_k: thermal.reference_temperature_k,
            modulus_temp_coeff_per_k: thermal.modulus_temp_coeff_per_k,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_types::physical::PoissonRatio;

    fn law(coefficient: f64) -> TemperatureElasticity {
        TemperatureElasticity {
            material_id: "steel".into(),
            reference: MaterialMechanicalModel {
                youngs_modulus_pa: YoungsModulus::new(200.0e9),
                poisson_ratio: PoissonRatio::new(0.3),
            },
            reference_temperature_k: Temperature::new(293.15),
            modulus_temp_coeff_per_k: InverseTemperature::new(coefficient),
        }
    }

    #[test]
    fn modulus_falls_linearly_from_the_reference_temperature() {
        let law = law(-0.00625);
        for (rise, expected) in [(0.0, 200.0e9), (40.0, 150.0e9), (80.0, 100.0e9)] {
            let at = law.at(Temperature::new(293.15 + rise)).unwrap();
            let relative = at.youngs_modulus_pa.canonical_value() / expected - 1.0;
            assert!(relative.abs() < 1.0e-13, "{rise} K: {relative:e}");
            assert_eq!(at.poisson_ratio, law.reference.poisson_ratio);
        }
    }

    #[test]
    fn modulus_at_or_below_zero_names_material_temperature_and_value() {
        // 160 K up the modulus is zero; the subtraction leaves rounding of either sign.
        assert!(law(-0.00625).at(Temperature::new(453.15)).is_err());
        let error = law(-0.00625).at(Temperature::new(493.15)).unwrap_err();
        let text = error.to_string();
        assert!(matches!(
            error,
            TemperaturePropertyError::ModulusNotPositive { value_pa, .. } if value_pa < 0.0
        ));
        assert!(
            text.contains("`steel`") && text.contains("493.15 K"),
            "{text}"
        );
    }
}
