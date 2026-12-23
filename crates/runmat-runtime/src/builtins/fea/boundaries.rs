use super::*;
use crate::builtins::fea::constraints::{bound_region, fixed_outputs, require_geometry_binding};
use crate::builtins::fea::values::{
    quantity_scalar, ACOUSTIC_IMPEDANCE_CLASS, HEAT_FLUX_CLASS, HEAT_TRANSFER_COEFFICIENT_CLASS,
    PRESSURE_CLASS, TEMPERATURE_CLASS,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct GeometryBoundBoundary {
    pub(super) geometry_id: String,
    pub(super) geometry_revision: u32,
    pub(super) boundary: AnalysisBoundary,
}

impl GeometryBoundBoundary {
    pub(super) fn require_geometry(
        &self,
        builtin: &'static str,
        geometry: &GeometryAsset,
    ) -> BuiltinResult<()> {
        require_geometry_binding(
            builtin,
            "boundary",
            &self.geometry_id,
            self.geometry_revision,
            geometry,
        )
    }

    pub(super) fn require_class(
        &self,
        builtin: &'static str,
        class_name: &'static str,
    ) -> BuiltinResult<()> {
        let expected = match &self.boundary.operator {
            BoundaryOperator::StructuralPressure { .. } => FEA_STRUCTURAL_BOUNDARY_CLASS,
            BoundaryOperator::ThermalHeatFlux { .. }
            | BoundaryOperator::ThermalConvection { .. }
            | BoundaryOperator::ThermalRadiation { .. } => FEA_THERMAL_BOUNDARY_CLASS,
            BoundaryOperator::MagneticInsulation => FEA_MAGNETIC_BOUNDARY_CLASS,
            BoundaryOperator::AcousticRigidWall
            | BoundaryOperator::AcousticRadiation
            | BoundaryOperator::AcousticSphericalRadiation { .. }
            | BoundaryOperator::AcousticImpedance { .. }
            | BoundaryOperator::AcousticImpedanceLaw { .. } => FEA_ACOUSTIC_BOUNDARY_CLASS,
            BoundaryOperator::FluidOutletPressure { .. } => FEA_FLUID_BOUNDARY_CLASS,
        };
        if class_name != expected {
            return Err(builtin_error(
                builtin,
                &ERROR_INPUT,
                format!("boundary operator belongs to `{expected}`, not `{class_name}`"),
            ));
        }
        Ok(())
    }
}

fn boundary_to_object(
    builtin: &'static str,
    class_name: &'static str,
    geometry_id: String,
    geometry_revision: u32,
    boundary: AnalysisBoundary,
) -> BuiltinResult<Value> {
    let mut object = serializable_to_object_value(
        builtin,
        &ERROR_INTERNAL,
        class_name,
        &GeometryBoundBoundary {
            geometry_id,
            geometry_revision,
            boundary,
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

fn bound_boundary(
    builtin: &'static str,
    class_name: &'static str,
    id: String,
    region: &Value,
    operator: BoundaryOperator,
) -> BuiltinResult<Value> {
    if id.is_empty() {
        return Err(builtin_error(
            builtin,
            &ERROR_INPUT,
            "boundary id must not be empty",
        ));
    }
    let (id, geometry_id, geometry_revision, target) = bound_region(builtin, id, region)?;
    boundary_to_object(
        builtin,
        class_name,
        geometry_id,
        geometry_revision,
        AnalysisBoundary {
            boundary_id: id,
            target,
            operator,
        },
    )
}

macro_rules! region_boundary {
    ($function:ident, $descriptor:ident, $name:literal, $class:expr, $operator:expr) => {
        #[runtime_builtin(
                                            name = $name,
                                            binding_variant = "default",
                                            builtin_path = "crate::builtins::fea::boundaries"
                                        )]
        pub async fn $function(id: String, region: Value) -> BuiltinResult<Value> {
            fixed_outputs(&runmat_builtins::$descriptor, $name)?;
            bound_boundary($name, $class, id, &region, $operator)
        }
    };
}

macro_rules! scalar_boundary {
    ($function:ident, $descriptor:ident, $name:literal, $class:expr, $quantity_class:expr, $field:literal, $build:expr) => {
        #[runtime_builtin(
                                            name = $name,
                                            binding_variant = "default",
                                            builtin_path = "crate::builtins::fea::boundaries"
                                        )]
        pub async fn $function(id: String, region: Value, value: Value) -> BuiltinResult<Value> {
            fixed_outputs(&runmat_builtins::$descriptor, $name)?;
            let value = quantity_scalar($name, &value, $quantity_class, $field)?;
            bound_boundary($name, $class, id, &region, ($build)(value))
        }
    };
}

scalar_boundary!(
    structural_pressure_builtin,
    FEA_STRUCTURAL_BOUNDARY_PRESSURE_DESCRIPTOR,
    "fea.StructuralBoundary.pressure",
    FEA_STRUCTURAL_BOUNDARY_CLASS,
    PRESSURE_CLASS,
    "pascals",
    |value| BoundaryOperator::StructuralPressure {
        value: PrescribedValue::Constant(Pressure::new(value))
    }
);
scalar_boundary!(
    thermal_heat_flux_builtin,
    FEA_THERMAL_BOUNDARY_HEAT_FLUX_DESCRIPTOR,
    "fea.ThermalBoundary.heatFlux",
    FEA_THERMAL_BOUNDARY_CLASS,
    HEAT_FLUX_CLASS,
    "watts_per_square_meter",
    |value| BoundaryOperator::ThermalHeatFlux {
        value: PrescribedValue::Constant(HeatFlux::new(value))
    }
);
region_boundary!(
    magnetic_insulation_builtin,
    FEA_MAGNETIC_BOUNDARY_INSULATION_DESCRIPTOR,
    "fea.MagneticBoundary.insulation",
    FEA_MAGNETIC_BOUNDARY_CLASS,
    BoundaryOperator::MagneticInsulation
);
region_boundary!(
    acoustic_rigid_wall_builtin,
    FEA_ACOUSTIC_BOUNDARY_RIGID_WALL_DESCRIPTOR,
    "fea.AcousticBoundary.rigidWall",
    FEA_ACOUSTIC_BOUNDARY_CLASS,
    BoundaryOperator::AcousticRigidWall
);
region_boundary!(
    acoustic_radiation_builtin,
    FEA_ACOUSTIC_BOUNDARY_RADIATION_DESCRIPTOR,
    "fea.AcousticBoundary.radiation",
    FEA_ACOUSTIC_BOUNDARY_CLASS,
    BoundaryOperator::AcousticRadiation
);
scalar_boundary!(
    acoustic_impedance_builtin,
    FEA_ACOUSTIC_BOUNDARY_IMPEDANCE_DESCRIPTOR,
    "fea.AcousticBoundary.impedance",
    FEA_ACOUSTIC_BOUNDARY_CLASS,
    ACOUSTIC_IMPEDANCE_CLASS,
    "pascal_seconds_per_meter",
    |value| BoundaryOperator::AcousticImpedance {
        impedance: SpecificAcousticImpedance::new(value)
    }
);
scalar_boundary!(
    fluid_outlet_pressure_builtin,
    FEA_FLUID_BOUNDARY_OUTLET_PRESSURE_DESCRIPTOR,
    "fea.FluidBoundary.outletPressure",
    FEA_FLUID_BOUNDARY_CLASS,
    PRESSURE_CLASS,
    "pascals",
    |value| BoundaryOperator::FluidOutletPressure {
        value: PrescribedValue::Constant(Pressure::new(value))
    }
);

#[runtime_builtin(
    name = "fea.ThermalBoundary.convection",
    binding_variant = "default",
    builtin_path = "crate::builtins::fea::boundaries"
)]
pub async fn thermal_convection_builtin(
    id: String,
    region: Value,
    ambient_temperature: Value,
    coefficient: Value,
) -> BuiltinResult<Value> {
    const NAME: &str = "fea.ThermalBoundary.convection";
    fixed_outputs(
        &runmat_builtins::FEA_THERMAL_BOUNDARY_CONVECTION_DESCRIPTOR,
        NAME,
    )?;
    let ambient_temperature = Temperature::new(quantity_scalar(
        NAME,
        &ambient_temperature,
        TEMPERATURE_CLASS,
        "kelvin",
    )?);
    let coefficient = HeatTransferCoefficient::new(quantity_scalar(
        NAME,
        &coefficient,
        HEAT_TRANSFER_COEFFICIENT_CLASS,
        "watts_per_square_meter_kelvin",
    )?);
    bound_boundary(
        NAME,
        FEA_THERMAL_BOUNDARY_CLASS,
        id,
        &region,
        BoundaryOperator::ThermalConvection {
            ambient_temperature: PrescribedValue::Constant(ambient_temperature),
            coefficient,
        },
    )
}

#[cfg(test)]
mod tests;
