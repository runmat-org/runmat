//! Input and output values of the explicit impact solver. The kernel knows nothing about
//! studies, geometry or files; callers translate into these types.
use super::material::ImpactMaterial;

/// Node lists of the solid mesh. One run uses one element order.
#[derive(Debug, Clone, PartialEq)]
pub enum ImpactElements {
    Linear(Vec<[u32; 4]>),
    /// Corners, then midsides of edges 01, 12, 20, 03, 13 and 23.
    Quadratic(Vec<[u32; 10]>),
}

impl ImpactElements {
    pub fn len(&self) -> usize {
        match self {
            Self::Linear(elements) => elements.len(),
            Self::Quadratic(elements) => elements.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Exterior face with outward orientation: three corners, then for quadratic meshes the
/// midsides of edges 01, 12 and 20.
#[derive(Debug, Clone, PartialEq)]
pub struct SurfaceFace {
    pub nodes: Vec<u32>,
    pub body: u32,
}

/// Rigid plane. Nodes may not pass below `normal . x = offset`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RigidFloor {
    pub normal: [f64; 3],
    pub offset: f64,
    pub friction: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum InterfaceLaw {
    /// Faces may open, close and slide.
    Contact { friction: f64 },
    /// Faces that touch at the start stay together. `reach` is the largest starting gap the
    /// tie closes over; without it, a tenth of the mean facet edge.
    Tied { reach: Option<f64> },
}

/// Interaction between two sets of faces. Contact between every pair of bodies is one
/// interface with the same faces on both sides; a face never meets its own body.
#[derive(Debug, Clone, PartialEq)]
pub struct ImpactInterface {
    pub name: String,
    pub law: InterfaceLaw,
    pub primary: Vec<SurfaceFace>,
    /// Empty when `primary` holds the faces of every participating body.
    pub secondary: Vec<SurfaceFace>,
}

/// Directions in which a node is held at its starting position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeldNode {
    pub node: u32,
    pub axes: [bool; 3],
}

#[derive(Debug, Clone)]
pub struct ImpactModel {
    pub coordinates: Vec<[f64; 3]>,
    pub elements: ImpactElements,
    /// Material and body of each element.
    pub element_material: Vec<u32>,
    pub element_body: Vec<u32>,
    pub materials: Vec<ImpactMaterial>,
    pub body_count: usize,
    pub initial_velocity: Vec<[f64; 3]>,
    pub gravity: [f64; 3],
    pub floor: Option<RigidFloor>,
    /// Exterior faces, used to find the nodes that can meet the floor and their areas.
    pub exterior: Vec<SurfaceFace>,
    pub interfaces: Vec<ImpactInterface>,
    /// Pairs of bodies joined directly to each other. Contact between all bodies leaves these
    /// pairs out; bodies joined only through a third one can meet.
    pub bonded: Vec<[u32; 2]>,
    pub held: Vec<HeldNode>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImpactControls {
    pub end_time: f64,
    pub output_intervals: usize,
    /// Mass that may be added to the smallest elements, as a fraction of the total mass.
    pub added_mass_limit: f64,
}

/// Energies at one output time, J. Every term is computed on its own from state or from
/// dissipation, so `residual` measures the error of the run.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct EnergyBalance {
    pub kinetic: f64,
    pub elastic: f64,
    pub plastic: f64,
    /// Bulk viscosity, stiffness-proportional damping and the pressure relaxation of yielding
    /// quadratic elements.
    pub viscous: f64,
    /// Mass-proportional damping.
    pub damping: f64,
    /// Energy stored in contact and tie springs.
    pub contact: f64,
    pub friction: f64,
    /// Work of gravity.
    pub external: f64,
    pub residual: f64,
}

/// Fields at one output time in the caller's node and element order.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ImpactSnapshot {
    pub time: f64,
    pub displacement: Vec<[f64; 3]>,
    pub velocity: Vec<[f64; 3]>,
    /// Velocity change over the interval that ends here, divided by the interval.
    pub acceleration: Vec<[f64; 3]>,
    /// Interval-mean force of the floor and of held directions on each node, N.
    pub support_force: Vec<[f64; 3]>,
    /// Interval-mean normal contact force per nodal surface area, Pa.
    pub contact_pressure: Vec<f64>,
    /// Element-mean Cauchy stress: xx, yy, zz, yz, xz, xy.
    pub stress: Vec<[f64; 6]>,
    /// Element-mean Green-Lagrange strain with tensor shear, same order.
    pub strain: Vec<[f64; 6]>,
    pub plastic_strain: Vec<f64>,
    pub history: ImpactHistoryPoint,
}

/// Scalar results at one output time. Forces and accelerations are interval means.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ImpactHistoryPoint {
    pub time: f64,
    pub energy: EnergyBalance,
    /// Force of the floor on the model, N.
    pub floor_force: [f64; 3],
    /// Force on the primary side of each interface, N.
    pub interface_force: Vec<[f64; 3]>,
    /// Mean acceleration of each body, m/s2.
    pub body_acceleration: Vec<[f64; 3]>,
    /// Net force on each body (its mass times its mean acceleration), N.
    pub body_force: Vec<[f64; 3]>,
    /// Linear momentum of the model, kg m/s.
    pub momentum: [f64; 3],
}

/// Facts about the run that hold for its whole length.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ImpactSummary {
    pub steps: u64,
    pub first_step: f64,
    pub smallest_step: f64,
    pub total_mass: f64,
    /// Mass added by scaling, kg.
    pub added_mass: f64,
    pub body_mass: Vec<f64>,
    /// Largest absolute energy residual over the outputs divided by the energy put in.
    pub energy_error: f64,
    /// Facets rebuilt by the contact search.
    pub contact_searches: u64,
}

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum ImpactError {
    #[error("the impact model is not valid: {0}")]
    Model(String),
    #[error(
        "element {element} turned inside out at {time:.4e} s; refine the mesh there or check the \
         material's yield data"
    )]
    Inverted { element: usize, time: f64 },
    #[error(
        "the energy balance is off by {percent:.1} % of the energy put in at {time:.4e} s, over \
         the 5 % limit; the result is not usable"
    )]
    EnergyBalance { percent: f64, time: f64 },
    #[error("the impact solve was cancelled")]
    Cancelled,
}
