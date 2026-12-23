use super::*;
use crate::builtins::fea::values::{quantity_scalar, TEMPERATURE_CLASS};
use crate::builtins::geometry::region::{region_ref_from_value, GeometryRegionRef};

pub(super) const STRUCTURAL_FIXED_NAME: &str = "fea.StructuralConstraint.fixed";
pub(super) const THERMAL_PRESCRIBED_NAME: &str = "fea.ThermalConstraint.prescribed";

/// Reject a request for more outputs than the catalog signature declares.
pub(crate) fn fixed_outputs(
    descriptor: &'static BuiltinDescriptor,
    builtin: &str,
) -> BuiltinResult<()> {
    crate::output_count::validate_fixed_outputs(descriptor, &ERROR_INPUT, builtin)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct GeometryBoundConstraint<T> {
    pub(super) geometry_id: String,
    pub(super) geometry_revision: u32,
    pub(super) constraint: T,
}

pub(super) type BoundStructuralConstraint = GeometryBoundConstraint<StructuralConstraint>;
pub(super) type BoundThermalConstraint = GeometryBoundConstraint<ThermalConstraint>;
pub(super) type BoundElectricalConstraint = GeometryBoundConstraint<ElectricalConstraint>;
pub(super) type BoundMagneticConstraint = GeometryBoundConstraint<MagneticConstraint>;
pub(super) type BoundAcousticConstraint = GeometryBoundConstraint<AcousticConstraint>;
pub(super) type BoundFluidConstraint = GeometryBoundConstraint<FluidConstraint>;

impl<T> GeometryBoundConstraint<T> {
    pub(super) fn require_geometry(
        &self,
        builtin: &'static str,
        geometry: &GeometryAsset,
    ) -> BuiltinResult<()> {
        require_geometry_binding(
            builtin,
            "constraint",
            &self.geometry_id,
            self.geometry_revision,
            geometry,
        )
    }
}

pub(super) fn require_geometry_binding(
    builtin: &'static str,
    label: &str,
    geometry_id: &str,
    geometry_revision: u32,
    geometry: &GeometryAsset,
) -> BuiltinResult<()> {
    if geometry_id != geometry.geometry_id || geometry_revision != geometry.revision {
        return Err(builtin_error(
            builtin,
            &ERROR_INPUT,
            format!(
                "{label} belongs to geometry `{geometry_id}` revision {geometry_revision}, but the model uses `{}` revision {}",
                geometry.geometry_id, geometry.revision
            ),
        ));
    }
    Ok(())
}

pub(super) fn bound_region(
    builtin: &'static str,
    id: String,
    region: &Value,
) -> BuiltinResult<(String, String, u32, RegionTarget)> {
    if id.is_empty() {
        return Err(builtin_error(
            builtin,
            &ERROR_INPUT,
            "constraint id must not be empty",
        ));
    }
    let (geometry_id, geometry_revision, target) = bound_region_target(builtin, region)?;
    Ok((id, geometry_id, geometry_revision, target))
}

pub(super) fn bound_region_target(
    builtin: &'static str,
    region: &Value,
) -> BuiltinResult<(String, u32, RegionTarget)> {
    let GeometryRegionRef {
        geometry_id,
        geometry_revision,
        region_id,
        ..
    } = region_ref_from_value(builtin, region)?;
    Ok((
        geometry_id,
        geometry_revision,
        RegionTarget::boundary(region_id),
    ))
}

fn bound_region_pair(
    builtin: &'static str,
    id: String,
    primary: &Value,
    secondary: &Value,
    pairing: &Value,
) -> BuiltinResult<(String, String, u32, PairedConstraint)> {
    if id.is_empty() {
        return Err(builtin_error(
            builtin,
            &ERROR_INPUT,
            "constraint id must not be empty",
        ));
    }
    let (geometry_id, geometry_revision, primary_target) = bound_region_target(builtin, primary)?;
    let (secondary_geometry_id, secondary_revision, secondary_target) =
        bound_region_target(builtin, secondary)?;
    if geometry_id != secondary_geometry_id || geometry_revision != secondary_revision {
        return Err(builtin_error(
            builtin,
            &ERROR_INPUT,
            "paired regions must belong to the same geometry revision",
        ));
    }
    if primary_target.region_id == secondary_target.region_id {
        return Err(builtin_error(
            builtin,
            &ERROR_INPUT,
            "paired constraints require distinct primary and secondary regions",
        ));
    }
    Ok((
        id,
        geometry_id,
        geometry_revision,
        PairedConstraint {
            primary: primary_target,
            secondary: secondary_target,
            pairing: support::pairing_policy_from_value(builtin, pairing)?,
        },
    ))
}

pub(super) fn bound_constraint_to_object<T: Serialize>(
    builtin: &'static str,
    class_name: &'static str,
    geometry_id: String,
    geometry_revision: u32,
    constraint: T,
) -> BuiltinResult<Value> {
    let mut object = serializable_to_object_value(
        builtin,
        &ERROR_INTERNAL,
        class_name,
        &GeometryBoundConstraint {
            geometry_id,
            geometry_revision,
            constraint,
        },
    )?;
    crate::builtins::fea::object_api::replace(
        builtin,
        &mut object,
        "geometry_revision",
        Value::Int(IntValue::U32(geometry_revision)),
    )?;
    Ok(Value::Object(object))
}

#[runtime_builtin(
    name = "fea.StructuralConstraint.fixed",
    binding_variant = "default",
    builtin_path = "crate::builtins::fea::constraints"
)]
pub async fn structural_fixed_builtin(id: String, region: Value) -> BuiltinResult<Value> {
    fixed_outputs(
        &runmat_builtins::FEA_STRUCTURAL_CONSTRAINT_FIXED_DESCRIPTOR,
        STRUCTURAL_FIXED_NAME,
    )?;
    if id.is_empty() {
        return Err(builtin_error(
            STRUCTURAL_FIXED_NAME,
            &ERROR_INPUT,
            "constraint id must not be empty",
        ));
    }
    let GeometryRegionRef {
        geometry_id,
        geometry_revision,
        region_id,
        ..
    } = region_ref_from_value(STRUCTURAL_FIXED_NAME, &region)?;
    bound_constraint_to_object(
        STRUCTURAL_FIXED_NAME,
        FEA_STRUCTURAL_CONSTRAINT_CLASS,
        geometry_id,
        geometry_revision,
        StructuralConstraint {
            constraint_id: id,
            frame: CoordinateFrame::Global,
            kind: StructuralConstraintKind::Fixed {
                target: RegionTarget::boundary(region_id),
            },
        },
    )
}

#[runtime_builtin(
    name = "fea.ThermalConstraint.prescribed",
    binding_variant = "default",
    builtin_path = "crate::builtins::fea::constraints"
)]
pub async fn thermal_prescribed_builtin(
    id: String,
    region: Value,
    temperature: Value,
) -> BuiltinResult<Value> {
    fixed_outputs(
        &runmat_builtins::FEA_THERMAL_CONSTRAINT_PRESCRIBED_DESCRIPTOR,
        THERMAL_PRESCRIBED_NAME,
    )?;
    if id.is_empty() {
        return Err(builtin_error(
            THERMAL_PRESCRIBED_NAME,
            &ERROR_INPUT,
            "constraint id must not be empty",
        ));
    }
    let GeometryRegionRef {
        geometry_id,
        geometry_revision,
        region_id,
        ..
    } = region_ref_from_value(THERMAL_PRESCRIBED_NAME, &region)?;
    let kelvin = quantity_scalar(
        THERMAL_PRESCRIBED_NAME,
        &temperature,
        TEMPERATURE_CLASS,
        "kelvin",
    )?;
    bound_constraint_to_object(
        THERMAL_PRESCRIBED_NAME,
        FEA_THERMAL_CONSTRAINT_CLASS,
        geometry_id,
        geometry_revision,
        ThermalConstraint {
            constraint_id: id,
            kind: ThermalConstraintKind::Prescribed {
                target: RegionTarget::boundary(region_id),
                value: PrescribedValue::Constant(Temperature::new(kelvin)),
            },
        },
    )
}

macro_rules! define_simple_constraint {
    (
        $function:ident, $descriptor:ident, $builtin_name:literal, $class:expr,
        $builtin_path:literal, $build:expr
    ) => {
        #[runtime_builtin(name = $builtin_name, binding_variant = "default", builtin_path = $builtin_path)]
        pub async fn $function(id: String, region: Value) -> BuiltinResult<Value> {
            fixed_outputs(&runmat_builtins::$descriptor, $builtin_name)?;
            let (id, geometry_id, geometry_revision, target) =
                bound_region($builtin_name, id, &region)?;
            let constraint = ($build)(id, target);
            bound_constraint_to_object(
                $builtin_name,
                $class,
                geometry_id,
                geometry_revision,
                constraint,
            )
        }
    };
}

macro_rules! define_quantity_constraint {
    (
        $function:ident, $descriptor:ident, $builtin_name:literal, $class:expr,
        $builtin_path:literal, $value_class:expr, $value_field:literal, $build:expr
    ) => {
        #[runtime_builtin(name = $builtin_name, binding_variant = "default", builtin_path = $builtin_path)]
        pub async fn $function(id: String, region: Value, value: Value) -> BuiltinResult<Value> {
            fixed_outputs(&runmat_builtins::$descriptor, $builtin_name)?;
            let (id, geometry_id, geometry_revision, target) =
                bound_region($builtin_name, id, &region)?;
            let value = quantity_scalar($builtin_name, &value, $value_class, $value_field)?;
            let constraint = ($build)(id, target, value);
            bound_constraint_to_object(
                $builtin_name,
                $class,
                geometry_id,
                geometry_revision,
                constraint,
            )
        }
    };
}

pub(crate) mod acoustic;
pub(crate) mod electrical;
pub(crate) mod fluid;
pub(crate) mod magnetic;
pub(crate) mod paired;
pub(crate) mod structural;
pub(crate) mod support;

pub(super) fn ensure_constraint_support_classes_registered() {
    support::ensure_constraint_support_classes_registered();
}

#[cfg(test)]
use self::{
    acoustic::acoustic_prescribed_pressure_builtin,
    electrical::electrical_potential_reference_builtin, fluid::fluid_no_slip_wall_builtin,
    magnetic::magnetic_vector_potential_ground_builtin,
};

#[cfg(test)]
mod coverage_tests;

#[cfg(test)]
mod tests;
