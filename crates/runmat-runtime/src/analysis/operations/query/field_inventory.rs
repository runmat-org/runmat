//! The fields a run result holds, visited in publication order and collected once per id.
use super::*;
use runmat_analysis_fea::results::observation::SeriesReductionPayload;

macro_rules! visit_analysis_result_fields {
    ($run_result:expr, $as_ref:ident, [$($borrow:tt)*], $visit:expr) => {{
        for field in $($borrow)* $run_result.run.fields {
            $visit(field);
        }
        for observation in $($borrow)* $run_result.run.observations {
            $visit($($borrow)* observation.field);
        }
        for reduction in $($borrow)* $run_result.run.series_reductions {
            match $($borrow)* reduction.payload {
                SeriesReductionPayload::Values { field, .. } => $visit(field),
                SeriesReductionPayload::Envelope {
                    minimum, maximum, ..
                } => {
                    $visit(minimum);
                    $visit(maximum);
                }
            }
        }
        if let Some(modal) = $run_result.modal_results.$as_ref() {
            for field in $($borrow)* modal.mode_shapes {
                $visit(field);
            }
        }
        if let Some(buckling) = $run_result.buckling_results.$as_ref() {
            for fields in [
                $($borrow)* buckling.mode_shapes,
                $($borrow)* buckling.rotation_mode_shapes,
            ] {
                for field in fields {
                    $visit(field);
                }
            }
        }
        if let Some(thermal) = $run_result.thermal_results.$as_ref() {
            for fields in [
                $($borrow)* thermal.temperature_snapshots,
                $($borrow)* thermal.temperature_gradient_snapshots,
                $($borrow)* thermal.heat_flux_snapshots,
                $($borrow)* thermal.energy_storage_rate_snapshots,
                $($borrow)* thermal.interface_temperature_snapshots,
            ] {
                for field in fields {
                    $visit(field);
                }
            }
        }
        if let Some(transient) = $run_result.transient_results.$as_ref() {
            for fields in [
                $($borrow)* transient.displacement_snapshots,
                $($borrow)* transient.rotation_snapshots,
                $($borrow)* transient.velocity_snapshots,
                $($borrow)* transient.angular_velocity_snapshots,
                $($borrow)* transient.acceleration_snapshots,
                $($borrow)* transient.angular_acceleration_snapshots,
                $($borrow)* transient.strain_snapshots,
                $($borrow)* transient.stress_snapshots,
                $($borrow)* transient.strain_energy_density_snapshots,
                $($borrow)* transient.von_mises_snapshots,
                $($borrow)* transient.kinetic_energy_snapshots,
                $($borrow)* transient.strain_energy_snapshots,
                $($borrow)* transient.residual_norm_snapshots,
                $($borrow)* transient.reaction_force_snapshots,
                $($borrow)* transient.reaction_moment_snapshots,
                $($borrow)* transient.external_work_snapshots,
                $($borrow)* transient.support_work_snapshots,
                $($borrow)* transient.damping_dissipation_snapshots,
                $($borrow)* transient.energy_balance_residual_snapshots,
                $($borrow)* transient.relative_energy_balance_error_snapshots,
                $($borrow)* transient.equivalent_plastic_strain_snapshots,
                $($borrow)* transient.contact_pressure_snapshots,
            ] {
                for field in fields {
                    $visit(field);
                }
            }
        }
        if let Some(nonlinear) = $run_result.nonlinear_results.$as_ref() {
            for fields in [
                $($borrow)* nonlinear.displacement_snapshots,
                $($borrow)* nonlinear.rotation_snapshots,
                $($borrow)* nonlinear.von_mises_snapshots,
                $($borrow)* nonlinear.plastic_strain_snapshots,
                $($borrow)* nonlinear.equivalent_plastic_strain_snapshots,
                $($borrow)* nonlinear.contact_pressure_snapshots,
                $($borrow)* nonlinear.contact_gap_snapshots,
                $($borrow)* nonlinear.load_factor_snapshots,
                $($borrow)* nonlinear.residual_norm_snapshots,
            ] {
                for field in fields {
                    $visit(field);
                }
            }
        }
    }};
}

pub(crate) fn visit_analysis_result_fields(
    run_result: &AnalysisRunResult,
    mut visit: impl FnMut(&AnalysisField),
) {
    visit_analysis_result_fields!(run_result, as_ref, [&], visit);
}

pub(crate) fn visit_analysis_result_fields_mut(
    run_result: &mut AnalysisRunResult,
    mut visit: impl FnMut(&mut AnalysisField),
) {
    visit_analysis_result_fields!(run_result, as_mut, [& mut], visit);
}

pub(crate) fn collect_analysis_result_fields(run_result: &AnalysisRunResult) -> Vec<AnalysisField> {
    let mut fields = Vec::new();
    let mut seen = HashSet::new();
    visit_analysis_result_fields(run_result, |field| {
        push_analysis_result_field(&mut fields, &mut seen, field);
    });
    fields
}

fn push_analysis_result_field(
    fields: &mut Vec<AnalysisField>,
    seen: &mut HashSet<String>,
    field: &AnalysisField,
) {
    if !seen.insert(field.field_id.clone()) {
        return;
    }
    fields.push(field.clone());
}

pub(crate) fn analysis_run_field_ids(run_result: &AnalysisRunResult) -> Vec<String> {
    collect_analysis_result_fields(run_result)
        .into_iter()
        .map(|field| field.field_id)
        .collect()
}

pub(super) fn filter_analysis_fields_by_indices(
    fields: &[AnalysisField],
    indices: &[usize],
) -> Vec<AnalysisField> {
    if fields.is_empty() {
        return Vec::new();
    }
    indices
        .iter()
        .filter_map(|index| fields.get(*index).cloned())
        .collect()
}

/// Whether a field of `layout` is a per-mode list: a scalar or vector at the `mode` location, so
/// its size is the mode count, independent of the mesh.
pub(super) fn is_per_mode_list(layout: &runmat_analysis_core::AnalysisFieldLayout) -> bool {
    layout.location == runmat_analysis_core::FieldLocation::Mode
        && matches!(
            layout.value_shape,
            runmat_analysis_core::ObservationValueShape::Scalar
                | runmat_analysis_core::ObservationValueShape::Vector3
        )
}

/// The values of a stored run's per-mode lists (natural frequencies, eigenvalues, participation
/// factors, effective masses), read from their pages: the stored metadata holds field shells
/// only. A metadata read returns them with the descriptors, while mesh-sized fields stay in
/// their pages.
pub(super) fn per_mode_fields(
    run_id: &str,
    descriptors: &[AnalysisFieldDescriptor],
    context: &OperationContext,
) -> Result<Vec<AnalysisField>, OperationErrorEnvelope> {
    let failure = |field_id: &str, message: String| {
        operation_error(
            ANALYSIS_RESULTS_OPERATION,
            ANALYSIS_RESULTS_OP_VERSION,
            context,
            OperationErrorSpec {
                error_code: "RM.FEA.RESULTS.FIELD_ARTIFACT_FAILED",
                error_type: OperationErrorType::Internal,
                retryable: true,
                severity: OperationErrorSeverity::Error,
            },
            message,
            BTreeMap::from([
                ("run_id".to_string(), run_id.to_string()),
                ("field_id".to_string(), field_id.to_string()),
            ]),
        )
    };
    descriptors
        .iter()
        .filter(|descriptor| is_per_mode_list(&descriptor.layout))
        .map(|descriptor| {
            let page = storage::load_field_page(
                run_id,
                &AnalysisFieldSelection::new(&descriptor.field_id, descriptor.sample),
                AnalysisFieldRequestOptions {
                    offset: Some(0),
                    limit: Some(descriptor.value_count),
                },
            )
            .map_err(|error| {
                failure(
                    &descriptor.field_id,
                    format!("failed to load per-mode field: {error}"),
                )
            })?;
            let storage::AnalysisFieldPageLookup::Page(page) = page else {
                return Err(failure(
                    &descriptor.field_id,
                    "per-mode field named by the run inventory is not readable".into(),
                ));
            };
            let (AnalysisFieldPageValues::Real(values), false) = (page.values, page.truncated)
            else {
                return Err(failure(
                    &descriptor.field_id,
                    "per-mode field is not one complete real page".into(),
                ));
            };
            Ok(AnalysisField::host_f64(
                descriptor.field_id.clone(),
                descriptor.layout.clone(),
                descriptor.shape.clone(),
                values,
            ))
        })
        .collect()
}
