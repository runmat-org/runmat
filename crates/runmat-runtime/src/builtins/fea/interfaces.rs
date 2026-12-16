use super::*;
use crate::builtins::fea::constraints::{bound_region_target, require_geometry_binding};
use crate::builtins::fea::values::{
    quantity_scalar, FRICTION_COEFFICIENT_CLASS, HEAT_TRANSFER_COEFFICIENT_CLASS,
    THERMAL_CONTACT_RESISTANCE_CLASS,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct GeometryBoundInterface {
    pub(super) geometry_id: String,
    pub(super) geometry_revision: u32,
    pub(super) interface: AnalysisInterface,
}

impl GeometryBoundInterface {
    pub(super) fn require_geometry(
        &self,
        builtin: &'static str,
        geometry: &GeometryAsset,
    ) -> BuiltinResult<()> {
        require_geometry_binding(
            builtin,
            "interface",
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
        let expected = match self.interface.kind {
            AnalysisInterfaceKind::Contact(_) => FEA_CONTACT_INTERFACE_CLASS,
            AnalysisInterfaceKind::FluidStructure(_) => FEA_FLUID_STRUCTURE_INTERFACE_CLASS,
            AnalysisInterfaceKind::ConjugateHeatTransfer(_) => {
                FEA_CONJUGATE_HEAT_TRANSFER_INTERFACE_CLASS
            }
        };
        if class_name != expected {
            return Err(builtin_error(
                builtin,
                &ERROR_INPUT,
                format!("interface kind belongs to `{expected}`, not `{class_name}`"),
            ));
        }
        Ok(())
    }
}

fn bound_interface(
    builtin: &'static str,
    class_name: &'static str,
    id: Value,
    primary: &Value,
    secondary: &Value,
    kind: AnalysisInterfaceKind,
) -> BuiltinResult<Value> {
    let id = scalar_string(&id, builtin, &ERROR_INPUT)?;
    if id.is_empty() {
        return Err(builtin_error(
            builtin,
            &ERROR_INPUT,
            "interface id must not be empty",
        ));
    }
    let (geometry_id, geometry_revision, primary) = bound_region_target(builtin, primary)?;
    let (secondary_geometry_id, secondary_revision, secondary) =
        bound_region_target(builtin, secondary)?;
    if geometry_id != secondary_geometry_id || geometry_revision != secondary_revision {
        return Err(builtin_error(
            builtin,
            &ERROR_INPUT,
            "interface regions must belong to the same geometry revision",
        ));
    }
    if primary.region_id == secondary.region_id {
        return Err(builtin_error(
            builtin,
            &ERROR_INPUT,
            "interfaces require distinct primary and secondary regions",
        ));
    }
    let value = GeometryBoundInterface {
        geometry_id,
        geometry_revision,
        interface: AnalysisInterface {
            interface_id: id,
            primary,
            secondary,
            kind,
        },
    };
    let mut object = serializable_to_object_value(builtin, &ERROR_INTERNAL, class_name, &value)?;
    crate::builtins::fea::object_api::replace(
        builtin,
        &mut object,
        "geometry_revision",
        Value::Int(IntValue::U32(geometry_revision)),
    )?;
    Ok(Value::Object(object))
}

fn positive_quantity_scalar(
    builtin: &'static str,
    value: &Value,
    class_name: &'static str,
    property: &'static str,
) -> BuiltinResult<f64> {
    let scalar = quantity_scalar(builtin, value, class_name, property)?;
    if !scalar.is_finite() || scalar <= 0.0 {
        return Err(builtin_error(
            builtin,
            &ERROR_INPUT,
            format!("{class_name} must contain a finite positive `{property}` value"),
        ));
    }
    Ok(scalar)
}

#[runtime_builtin(
    name = "fea.ContactInterface.frictionless",
    binding_variant = "default",
    builtin_path = "crate::builtins::fea::interfaces"
)]
pub async fn contact_interface_frictionless_builtin(
    id: Value,
    primary: Value,
    secondary: Value,
) -> BuiltinResult<Value> {
    crate::builtins::fea::constraints::fixed_outputs(
        &runmat_builtins::FEA_CONTACT_INTERFACE_FRICTIONLESS_DESCRIPTOR,
        "fea.ContactInterface.frictionless",
    )?;
    bound_interface(
        "fea.ContactInterface.frictionless",
        FEA_CONTACT_INTERFACE_CLASS,
        id,
        &primary,
        &secondary,
        AnalysisInterfaceKind::Contact(ContactInterfaceModel {
            friction: ContactFriction::Frictionless,
        }),
    )
}

#[runtime_builtin(
    name = "fea.ContactInterface.coulomb",
    binding_variant = "default",
    builtin_path = "crate::builtins::fea::interfaces"
)]
pub async fn contact_interface_coulomb_builtin(
    id: Value,
    primary: Value,
    secondary: Value,
    friction: Value,
) -> BuiltinResult<Value> {
    crate::builtins::fea::constraints::fixed_outputs(
        &runmat_builtins::FEA_CONTACT_INTERFACE_COULOMB_DESCRIPTOR,
        "fea.ContactInterface.coulomb",
    )?;
    let friction = FrictionCoefficient::new(positive_quantity_scalar(
        "fea.ContactInterface.coulomb",
        &friction,
        FRICTION_COEFFICIENT_CLASS,
        "ratio",
    )?);
    bound_interface(
        "fea.ContactInterface.coulomb",
        FEA_CONTACT_INTERFACE_CLASS,
        id,
        &primary,
        &secondary,
        AnalysisInterfaceKind::Contact(ContactInterfaceModel {
            friction: ContactFriction::Coulomb {
                coefficient: friction,
            },
        }),
    )
}

#[runtime_builtin(
    name = "fea.FluidStructureInterface.noSlip",
    binding_variant = "default",
    builtin_path = "crate::builtins::fea::interfaces"
)]
pub async fn fluid_structure_interface_builtin(
    id: Value,
    fluid_region: Value,
    structure_region: Value,
) -> BuiltinResult<Value> {
    crate::builtins::fea::constraints::fixed_outputs(
        &runmat_builtins::FEA_FLUID_STRUCTURE_INTERFACE_NO_SLIP_DESCRIPTOR,
        "fea.FluidStructureInterface.noSlip",
    )?;
    bound_interface(
        "fea.FluidStructureInterface.noSlip",
        FEA_FLUID_STRUCTURE_INTERFACE_CLASS,
        id,
        &fluid_region,
        &structure_region,
        AnalysisInterfaceKind::FluidStructure(FluidStructureInterfaceModel {
            kinematics: FluidStructureKinematics::NoSlip,
        }),
    )
}

#[runtime_builtin(
    name = "fea.ConjugateHeatTransferInterface.perfect",
    binding_variant = "default",
    builtin_path = "crate::builtins::fea::interfaces"
)]
pub async fn conjugate_heat_transfer_interface_perfect_builtin(
    id: Value,
    fluid_region: Value,
    solid_region: Value,
) -> BuiltinResult<Value> {
    crate::builtins::fea::constraints::fixed_outputs(
        &runmat_builtins::FEA_CONJUGATE_HEAT_TRANSFER_INTERFACE_PERFECT_DESCRIPTOR,
        "fea.ConjugateHeatTransferInterface.perfect",
    )?;
    bound_interface(
        "fea.ConjugateHeatTransferInterface.perfect",
        FEA_CONJUGATE_HEAT_TRANSFER_INTERFACE_CLASS,
        id,
        &fluid_region,
        &solid_region,
        AnalysisInterfaceKind::ConjugateHeatTransfer(ConjugateHeatTransferInterfaceModel {
            transfer: ThermalInterfaceTransfer::Perfect,
        }),
    )
}

#[runtime_builtin(
    name = "fea.ConjugateHeatTransferInterface.conductance",
    binding_variant = "default",
    builtin_path = "crate::builtins::fea::interfaces"
)]
pub async fn conjugate_heat_transfer_interface_conductance_builtin(
    id: Value,
    fluid_region: Value,
    solid_region: Value,
    conductance: Value,
) -> BuiltinResult<Value> {
    crate::builtins::fea::constraints::fixed_outputs(
        &runmat_builtins::FEA_CONJUGATE_HEAT_TRANSFER_INTERFACE_CONDUCTANCE_DESCRIPTOR,
        "fea.ConjugateHeatTransferInterface.conductance",
    )?;
    let conductance = HeatTransferCoefficient::new(positive_quantity_scalar(
        "fea.ConjugateHeatTransferInterface.conductance",
        &conductance,
        HEAT_TRANSFER_COEFFICIENT_CLASS,
        "watts_per_square_meter_kelvin",
    )?);
    bound_interface(
        "fea.ConjugateHeatTransferInterface.conductance",
        FEA_CONJUGATE_HEAT_TRANSFER_INTERFACE_CLASS,
        id,
        &fluid_region,
        &solid_region,
        AnalysisInterfaceKind::ConjugateHeatTransfer(ConjugateHeatTransferInterfaceModel {
            transfer: ThermalInterfaceTransfer::Conductance(conductance),
        }),
    )
}

#[runtime_builtin(
    name = "fea.ConjugateHeatTransferInterface.resistance",
    binding_variant = "default",
    builtin_path = "crate::builtins::fea::interfaces"
)]
pub async fn conjugate_heat_transfer_interface_resistance_builtin(
    id: Value,
    fluid_region: Value,
    solid_region: Value,
    resistance: Value,
) -> BuiltinResult<Value> {
    crate::builtins::fea::constraints::fixed_outputs(
        &runmat_builtins::FEA_CONJUGATE_HEAT_TRANSFER_INTERFACE_RESISTANCE_DESCRIPTOR,
        "fea.ConjugateHeatTransferInterface.resistance",
    )?;
    let resistance = ThermalContactResistance::new(positive_quantity_scalar(
        "fea.ConjugateHeatTransferInterface.resistance",
        &resistance,
        THERMAL_CONTACT_RESISTANCE_CLASS,
        "square_meter_kelvin_per_watt",
    )?);
    bound_interface(
        "fea.ConjugateHeatTransferInterface.resistance",
        FEA_CONJUGATE_HEAT_TRANSFER_INTERFACE_CLASS,
        id,
        &fluid_region,
        &solid_region,
        AnalysisInterfaceKind::ConjugateHeatTransfer(ConjugateHeatTransferInterfaceModel {
            transfer: ThermalInterfaceTransfer::Resistance(resistance),
        }),
    )
}

#[cfg(test)]
mod tests;
