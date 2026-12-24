use serde::{Deserialize, Serialize};

use super::{
    prescribed_value::PrescribedValue,
    quantity::{
        HeatFlux, HeatTransferCoefficient, Pressure, SpecificAcousticImpedance, SurfaceEmissivity,
        Temperature,
    },
    target::RegionTarget,
};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnalysisBoundary {
    pub boundary_id: String,
    pub target: RegionTarget,
    pub operator: BoundaryOperator,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoundaryOperator {
    StructuralPressure {
        value: PrescribedValue<Pressure>,
    },
    ThermalHeatFlux {
        value: PrescribedValue<HeatFlux>,
    },
    ThermalConvection {
        ambient_temperature: PrescribedValue<Temperature>,
        coefficient: HeatTransferCoefficient,
    },
    /// Diffuse gray surface exchanging with a prescribed, nonparticipating ambient.
    /// This is not enclosure/view-factor or participating-medium radiation.
    ThermalRadiation {
        ambient_temperature: PrescribedValue<Temperature>,
        emissivity: SurfaceEmissivity,
    },
    MagneticInsulation,
    AcousticRigidWall,
    AcousticRadiation,
    /// Outgoing spherical-wave radiation centered at `center_m`: the first-order
    /// Bayliss-Turkel condition dp/dn = -(ik + 1/r) p, exact for a monopole field.
    AcousticSphericalRadiation {
        center_m: [f64; 3],
    },
    AcousticImpedance {
        impedance: SpecificAcousticImpedance,
    },
    /// Complex, frequency-dependent specific impedance (a table or a porous-layer model).
    AcousticImpedanceLaw {
        law: super::acoustic_impedance::AcousticImpedanceLaw,
    },
    FluidOutletPressure {
        value: PrescribedValue<Pressure>,
    },
}

/// The kind of a natural boundary, without its values. Authored and compiled boundaries share
/// it, so a solver states once which kinds it applies and that rule decides before meshing and
/// again on the compiled model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundaryKind {
    StructuralPressure,
    ThermalHeatFlux,
    ThermalConvection,
    ThermalRadiation,
    MagneticInsulation,
    AcousticRigidWall,
    AcousticRadiation,
    AcousticImpedance,
    FluidOutletPressure,
}

impl BoundaryKind {
    /// The name a study declares this boundary with.
    pub fn authored_name(self) -> &'static str {
        match self {
            Self::StructuralPressure => "structural.pressure",
            Self::ThermalHeatFlux => "thermal.heat_flux",
            Self::ThermalConvection => "thermal.convection",
            Self::ThermalRadiation => "thermal.radiation",
            Self::MagneticInsulation => "magnetic.insulation",
            Self::AcousticRigidWall => "acoustic.rigid_wall",
            Self::AcousticRadiation => "acoustic.radiation",
            Self::AcousticImpedance => "acoustic.impedance",
            Self::FluidOutletPressure => "fluid.outlet_pressure",
        }
    }
}

impl BoundaryOperator {
    pub fn kind(&self) -> BoundaryKind {
        match self {
            Self::StructuralPressure { .. } => BoundaryKind::StructuralPressure,
            Self::ThermalHeatFlux { .. } => BoundaryKind::ThermalHeatFlux,
            Self::ThermalConvection { .. } => BoundaryKind::ThermalConvection,
            Self::ThermalRadiation { .. } => BoundaryKind::ThermalRadiation,
            Self::MagneticInsulation => BoundaryKind::MagneticInsulation,
            Self::AcousticRigidWall => BoundaryKind::AcousticRigidWall,
            Self::AcousticRadiation | Self::AcousticSphericalRadiation { .. } => {
                BoundaryKind::AcousticRadiation
            }
            Self::AcousticImpedance { .. } | Self::AcousticImpedanceLaw { .. } => {
                BoundaryKind::AcousticImpedance
            }
            Self::FluidOutletPressure { .. } => BoundaryKind::FluidOutletPressure,
        }
    }
}
