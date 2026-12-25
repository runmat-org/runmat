//! The heat balance of a conjugate heat transfer study: what heats the model and where it goes.
use crate::presentation::StreamStyles;
use runmat_analysis_fea::physics::conjugate_heat::ConjugateEnergyBalance;
use serde::Serialize;

/// Signed powers of the steady state, or of the last time step of a study over time, in watts.
/// The signs are those of the balance a thermal study prints.
#[derive(Serialize)]
pub(super) struct ConjugateEnergyBalanceSummary {
    /// End of the time step the balance covers, in a study over time.
    #[serde(skip_serializing_if = "Option::is_none")]
    last_time_step_end_s: Option<f64>,
    applied_power_w: f64,
    /// Heat the fluid gives up between its inlets and its outlets.
    fluid_heat_w: f64,
    convection_loss_w: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    radiation_loss_w: Option<f64>,
    storage_rate_w: f64,
    prescribed_boundary_power_w: f64,
    residual_w: f64,
    relative_residual: f64,
}

impl ConjugateEnergyBalanceSummary {
    pub(super) fn new(balance: &ConjugateEnergyBalance, last_time_step_end_s: Option<f64>) -> Self {
        let lost = balance.convective_loss_w + balance.radiative_loss_w.unwrap_or(0.0);
        Self {
            last_time_step_end_s,
            applied_power_w: balance.applied_heat_w,
            // Subtracted from zero: a fluid at rest gives up 0 W, never -0 W.
            fluid_heat_w: 0.0 - balance.enthalpy_outflow_w,
            convection_loss_w: balance.convective_loss_w,
            radiation_loss_w: balance.radiative_loss_w,
            storage_rate_w: balance.stored_heat_rate_w,
            prescribed_boundary_power_w: balance.prescribed_temperature_heat_w,
            residual_w: balance.stored_heat_rate_w + lost - balance.applied_heat_w
                + balance.enthalpy_outflow_w
                + balance.prescribed_temperature_heat_w,
            relative_residual: balance.relative_imbalance,
        }
    }

    pub(super) fn print(&self, styles: &StreamStyles) {
        let label = super::balance_label(self.last_time_step_end_s);
        println!("  {} {}", styles.label(label), self.terms());
    }

    fn terms(&self) -> String {
        let radiation = self
            .radiation_loss_w
            .map(|loss| format!("radiation loss {loss:.6} W, "))
            .unwrap_or_default();
        format!(
            "applied {:.6} W, heat from the fluid {:.6} W, convection loss {:.6} W, {radiation}storage {:.6} W, prescribed-temperature reaction {:.6} W, residual {:.3e} W (relative {:.3e})",
            self.applied_power_w,
            self.fluid_heat_w,
            self.convection_loss_w,
            self.storage_rate_w,
            self.prescribed_boundary_power_w,
            self.residual_w,
            self.relative_residual
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn balance(radiative_loss_w: Option<f64>) -> ConjugateEnergyBalance {
        ConjugateEnergyBalance {
            applied_heat_w: 2.0,
            convective_loss_w: 3.0,
            radiative_loss_w,
            enthalpy_outflow_w: -6.0,
            prescribed_temperature_heat_w: -0.5,
            stored_heat_rate_w: -1.0,
            relative_imbalance: 0.0,
        }
    }

    #[test]
    fn the_line_states_each_loss_and_closes() {
        let summary = ConjugateEnergyBalanceSummary::new(&balance(Some(6.5)), None);
        assert_eq!(
            summary.terms(),
            "applied 2.000000 W, heat from the fluid 6.000000 W, convection loss 3.000000 W, radiation loss 6.500000 W, storage -1.000000 W, prescribed-temperature reaction -0.500000 W, residual 0.000e0 W (relative 0.000e0)"
        );
    }

    #[test]
    fn a_model_without_radiation_has_no_radiation_loss() {
        let summary = ConjugateEnergyBalanceSummary::new(&balance(None), None);
        assert!(!summary.terms().contains("radiation"));
        assert_eq!(summary.residual_w, -6.5);
        let json = serde_json::to_value(&summary).unwrap();
        assert!(json.get("radiation_loss_w").is_none());
        assert!(json.get("last_time_step_end_s").is_none());
    }

    #[test]
    fn a_balance_of_a_study_over_time_names_its_last_time_step() {
        let summary = ConjugateEnergyBalanceSummary::new(&balance(None), Some(20.0));
        let json = serde_json::to_value(&summary).unwrap();
        assert_eq!(json["last_time_step_end_s"], 20.0);
        let label = super::super::balance_label;
        assert_eq!(label(None), "energy balance:");
        assert_eq!(label(Some(20.0)), "energy balance of the last time step:");
    }

    /// A result saved before conjugate studies could radiate has no radiation term.
    #[test]
    fn an_older_saved_balance_reads_without_a_radiation_loss() {
        let saved = r#"{"applied_heat_w":1.5,"convective_loss_w":0.0,"enthalpy_outflow_w":1.4,"prescribed_temperature_heat_w":0.1,"stored_heat_rate_w":0.0,"relative_imbalance":1e-9}"#;
        let balance: ConjugateEnergyBalance = serde_json::from_str(saved).unwrap();
        let terms = ConjugateEnergyBalanceSummary::new(&balance, None).terms();
        assert!(terms.starts_with(
            "applied 1.500000 W, heat from the fluid -1.400000 W, convection loss 0.000000 W, storage"
        ));
    }
}
