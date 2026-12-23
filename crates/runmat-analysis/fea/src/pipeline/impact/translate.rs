//! From a compiled study to the plain values the impact solver takes.
use std::collections::{BTreeMap, BTreeSet};

use runmat_analysis_core::{
    AnalysisInterfaceKind, AnalysisModel, ContactFriction, IndependentDomain,
    MaterialElasticityModel, MaterialModel, MaterialPlasticModel, MechanicalDampingModel,
    PairingPolicy, ProcedureStep, RegionTarget, StructuralConstraint, StructuralConstraintKind,
};
use runmat_meshing_core::{
    BoundaryFaceRole, BoundaryTriangleOrder, ElementOrder, SolverMeshArtifact,
};

use super::parts::{parts, sharing_nodes, Parts};
use crate::{
    assembly::dofs::{StructuralDofLayout, StructuralNodeDofSet},
    constraints::resolve_nodal_target,
    contracts::{FeaRunError, StructuralInitialStateEvidence},
    physics::structural::{
        dynamics::initial_state,
        impact::{
            material::{FlowLaw, Hardening, ImpactMaterial, RateLaw, ThermalSoftening},
            HeldNode, ImpactControls, ImpactElements, ImpactInterface, ImpactModel, InterfaceLaw,
            RigidFloor, SurfaceFace,
        },
    },
    study::CompiledAnalysisStudy,
    topology::{AnalysisProjection, ProjectedBoundaryFace},
};

/// Largest angle between a symmetry plane's normal and a model axis, as a sine.
const AXIS_TOLERANCE: f64 = 1e-6;

pub(super) struct TranslatedStudy {
    pub model: ImpactModel,
    pub controls: ImpactControls,
    pub body_names: Vec<String>,
    pub initial_state: StructuralInitialStateEvidence,
}

fn invalid(message: impl Into<String>) -> FeaRunError {
    FeaRunError::InvalidModel(message.into())
}

pub(super) fn translate(
    compiled: &CompiledAnalysisStudy,
    mesh: &SolverMeshArtifact,
    projection: &AnalysisProjection,
    step: &ProcedureStep,
) -> Result<TranslatedStudy, FeaRunError> {
    let model = &compiled.model;
    let settings = step
        .structural_impact_settings()
        .ok_or_else(|| invalid("the study's analysis is not a `structural impact`"))?;
    let IndependentDomain::TimeSeconds {
        start,
        end,
        interval_count,
        ..
    } = step.independent_domain
    else {
        return Err(invalid("a `structural impact` runs over a time range"));
    };
    let coordinates: Vec<[f64; 3]> = projection
        .nodes
        .iter()
        .map(|node| node.coordinates_m.canonical_value())
        .collect();
    let parts = parts(model, projection);
    let (materials, element_material) = materials(compiled, projection)?;
    let exterior = faces(projection, &parts, |face| {
        face.role != BoundaryFaceRole::ConformalInterface
    });
    let (mut initial_velocity, mut initial_state) = initial_motion(model, mesh, projection, step)?;
    let (mut floor, mut gravity) = (None, [0.0; 3]);
    if let Some(drop) = settings.drop {
        let normal = drop.down.map(|component| -component);
        let offset = coordinates
            .iter()
            .map(|x| x[0] * normal[0] + x[1] * normal[1] + x[2] * normal[2])
            .fold(f64::INFINITY, f64::min);
        floor = Some(RigidFloor {
            normal,
            offset,
            friction: drop.friction,
        });
        gravity = drop.down.map(|component| component * drop.gravity_m_per_s2);
        for velocity in &mut initial_velocity {
            for (component, down) in velocity.iter_mut().zip(drop.down) {
                *component += down * drop.speed_m_per_s;
            }
        }
        // The drop sets the velocity of every node.
        initial_state.authored_velocity_dof_count = initial_state.total_dof_count;
        initial_state.constraint_derived_velocity_dof_count = 0;
        initial_state.zero_default_velocity_dof_count = 0;
    }
    let held = held_nodes(model, mesh, projection)?;
    let (interfaces, bonded) = interfaces(
        model,
        projection,
        &parts,
        &exterior,
        settings.part_contact_friction,
    )?;
    Ok(TranslatedStudy {
        model: ImpactModel {
            coordinates,
            elements: elements(projection)?,
            element_material,
            element_body: parts.of_element,
            materials,
            body_count: parts.names.len(),
            initial_velocity,
            gravity,
            floor,
            exterior,
            interfaces,
            bonded,
            held,
        },
        controls: ImpactControls {
            end_time: end - start,
            output_intervals: interval_count,
            added_mass_limit: settings.added_mass_limit,
        },
        body_names: parts.names,
        initial_state,
    })
}

fn elements(projection: &AnalysisProjection) -> Result<ImpactElements, FeaRunError> {
    fn nodes<const N: usize>(projection: &AnalysisProjection) -> Option<Vec<[u32; N]>> {
        projection
            .elements
            .iter()
            .map(|element| {
                let nodes: [usize; N] = element.node_indices.as_slice().try_into().ok()?;
                Some(nodes.map(|node| node as u32))
            })
            .collect()
    }
    let quadratic = projection
        .elements
        .first()
        .is_some_and(|element| element.order == ElementOrder::Tet10);
    if quadratic {
        nodes(projection).map(ImpactElements::Quadratic)
    } else {
        nodes(projection).map(ImpactElements::Linear)
    }
    .ok_or_else(|| invalid("an impact mesh uses one element order throughout"))
}

/// Outward faces that `select` accepts, with the part each belongs to.
fn faces(
    projection: &AnalysisProjection,
    parts: &Parts,
    mut select: impl FnMut(&ProjectedBoundaryFace) -> bool,
) -> Vec<SurfaceFace> {
    projection
        .boundary_faces
        .iter()
        .filter(|face| select(face))
        .filter_map(|face| {
            let element = *face.adjacent_element_indices.first()?;
            Some(SurfaceFace {
                nodes: outward(projection, face),
                body: parts.of_element[element],
            })
        })
        .collect()
}

/// The face's nodes, ordered so that its corners turn counterclockwise seen from outside.
fn outward(projection: &AnalysisProjection, face: &ProjectedBoundaryFace) -> Vec<u32> {
    let node = |local: usize| face.node_indices[local] as u32;
    let x = |local: usize| {
        projection.nodes[face.node_indices[local]]
            .coordinates_m
            .canonical_value()
    };
    let (a, b, c) = (x(0), x(1), x(2));
    let edge = |p: [f64; 3]| -> [f64; 3] { std::array::from_fn(|axis| p[axis] - a[axis]) };
    let (u, v) = (edge(b), edge(c));
    let normal = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    let outward = face.oriented_area_vector_m2;
    let flip = (0..3).map(|axis| normal[axis] * outward[axis]).sum::<f64>() < 0.0;
    match (face.order, flip) {
        (BoundaryTriangleOrder::Tri3, false) => vec![node(0), node(1), node(2)],
        (BoundaryTriangleOrder::Tri3, true) => vec![node(0), node(2), node(1)],
        (BoundaryTriangleOrder::Tri6, false) => (0..6).map(node).collect(),
        // Midsides follow edges 01, 12, 20; reversed corners 0, 2, 1 have edges 02, 21, 10.
        (BoundaryTriangleOrder::Tri6, true) => {
            vec![node(0), node(2), node(1), node(5), node(4), node(3)]
        }
    }
}

fn materials(
    compiled: &CompiledAnalysisStudy,
    projection: &AnalysisProjection,
) -> Result<(Vec<ImpactMaterial>, Vec<u32>), FeaRunError> {
    let mut index: BTreeMap<&str, u32> = BTreeMap::new();
    let mut materials = Vec::new();
    let mut of_element = Vec::with_capacity(projection.elements.len());
    for element in &projection.elements {
        let owner = compiled
            .properties
            .solid_material(element.stable_identity)
            .ok_or_else(|| {
                invalid(format!(
                    "element {} has no solid material",
                    element.element_id
                ))
            })?;
        let material = owner.material.as_ref();
        let next = materials.len() as u32;
        let id = *index.entry(material.material_id.as_str()).or_insert(next);
        if id == next {
            materials.push(impact_material(material)?);
        }
        of_element.push(id);
    }
    Ok((materials, of_element))
}

/// The solver's constants of one material.
pub(super) fn impact_material(material: &MaterialModel) -> Result<ImpactMaterial, FeaRunError> {
    let name = &material.material_id;
    let density = material
        .mass_density_kg_per_m3
        .ok_or_else(|| invalid(format!("material `{name}` needs a density for an impact")))?
        .canonical_value();
    let Some(MaterialElasticityModel::IsotropicLinear(elastic)) = &material.elasticity else {
        return Err(invalid(format!(
            "material `{name}` needs isotropic elasticity for an impact"
        )));
    };
    let mut out = ImpactMaterial::elastic(
        density,
        elastic.youngs_modulus_pa.canonical_value(),
        elastic.poisson_ratio.canonical_value(),
    );
    if let Some(MechanicalDampingModel::Rayleigh {
        mass_coefficient,
        stiffness_coefficient,
    }) = material.damping
    {
        out.mass_damping = mass_coefficient.canonical_value();
        out.stiffness_damping = stiffness_coefficient.canonical_value();
    }
    out.flow = material.plastic.as_ref().map(|law| flow_law(law, density));
    Ok(out)
}

fn flow_law(law: &MaterialPlasticModel, density: f64) -> FlowLaw {
    match law {
        MaterialPlasticModel::J2IsotropicLinearHardening {
            yield_stress_pa,
            isotropic_hardening_modulus_pa,
        } => FlowLaw {
            hardening: Hardening::Linear {
                yield_stress: yield_stress_pa.canonical_value(),
                modulus: isotropic_hardening_modulus_pa.canonical_value(),
            },
            rate: RateLaw::Independent,
            thermal: None,
        },
        MaterialPlasticModel::CowperSymonds {
            yield_stress_pa,
            isotropic_hardening_modulus_pa,
            reference_strain_rate_per_s,
            rate_exponent,
        } => FlowLaw {
            hardening: Hardening::Linear {
                yield_stress: yield_stress_pa.canonical_value(),
                modulus: isotropic_hardening_modulus_pa.canonical_value(),
            },
            rate: RateLaw::CowperSymonds {
                reference: *reference_strain_rate_per_s,
                exponent: *rate_exponent,
            },
            thermal: None,
        },
        MaterialPlasticModel::JohnsonCook {
            yield_stress_pa,
            hardening_coefficient_pa,
            hardening_exponent,
            rate_coefficient,
            reference_strain_rate_per_s,
            softening,
        } => FlowLaw {
            hardening: Hardening::Power {
                a: yield_stress_pa.canonical_value(),
                b: hardening_coefficient_pa.canonical_value(),
                n: *hardening_exponent,
            },
            rate: RateLaw::JohnsonCook {
                coefficient: *rate_coefficient,
                reference: *reference_strain_rate_per_s,
            },
            thermal: softening.as_ref().map(|softening| ThermalSoftening {
                exponent: softening.exponent,
                reference_temperature: softening.reference_temperature_k,
                melting_temperature: softening.melting_temperature_k,
                heat_capacity: density * softening.specific_heat_j_per_kgk,
                heat_fraction: softening.heat_fraction,
            }),
        },
    }
}

/// Velocities of the study's own initial conditions, one per node.
fn initial_motion(
    model: &AnalysisModel,
    mesh: &SolverMeshArtifact,
    projection: &AnalysisProjection,
    step: &ProcedureStep,
) -> Result<(Vec<[f64; 3]>, StructuralInitialStateEvidence), FeaRunError> {
    let layout = StructuralDofLayout::from_node_sets(vec![
        StructuralNodeDofSet::translational();
        projection.nodes.len()
    ]);
    let state = initial_state::realize_with_fields(
        model,
        Some(mesh),
        &layout,
        initial_state::StructuralInitialStateRealizationBasis::CanonicalTopology,
        initial_state::StructuralInitialConstraintView {
            displacement_constraints: None,
            velocity_constraints: None,
            affine_reduction: None,
            direct_constrained_dofs: &[],
            direct_prescribed_displacement: &[],
        },
        step.step_id.as_str(),
        &[],
    )
    .map_err(|error| invalid(error.to_string()))?;
    let velocity = state.velocity.as_chunks::<3>().0.to_vec();
    Ok((velocity, state.evidence))
}

/// Directions held by `structural.fixed` and `structural.symmetry`.
fn held_nodes(
    model: &AnalysisModel,
    mesh: &SolverMeshArtifact,
    projection: &AnalysisProjection,
) -> Result<Vec<HeldNode>, FeaRunError> {
    let index: BTreeMap<_, u32> = projection
        .nodes
        .iter()
        .enumerate()
        .map(|(node, projected)| (projected.stable_identity, node as u32))
        .collect();
    let mut held: BTreeMap<u32, [bool; 3]> = BTreeMap::new();
    for constraint in model.constraints.iter().filter_map(|c| c.structural()) {
        let (target, axes) = match &constraint.kind {
            StructuralConstraintKind::Fixed { target } => (target, [true; 3]),
            StructuralConstraintKind::Symmetry { target } => {
                (target, symmetry_axis(projection, constraint, target)?)
            }
            StructuralConstraintKind::Tie(_) => continue,
            _ => {
                return Err(invalid(format!(
                    "constraint `{}` is not one an impact solves",
                    constraint.constraint_id
                )))
            }
        };
        let resolved = resolve_nodal_target(mesh, target, &constraint.constraint_id)
            .map_err(|error| invalid(error.to_string()))?;
        for identity in &resolved.matched_node_identities {
            let node = *index.get(identity).ok_or_else(|| {
                invalid(format!(
                    "constraint `{}` names a node outside the mesh",
                    constraint.constraint_id
                ))
            })?;
            let entry = held.entry(node).or_default();
            for axis in 0..3 {
                entry[axis] |= axes[axis];
            }
        }
    }
    Ok(held
        .into_iter()
        .map(|(node, axes)| HeldNode { node, axes })
        .collect())
}

/// The model axis normal to a symmetry face.
fn symmetry_axis(
    projection: &AnalysisProjection,
    constraint: &StructuralConstraint,
    target: &RegionTarget,
) -> Result<[bool; 3], FeaRunError> {
    let mut axis: Option<usize> = None;
    for face in projection.boundary_faces_for_target(target) {
        let area = face.oriented_area_vector_m2;
        let size = area.iter().map(|a| a * a).sum::<f64>().sqrt();
        let along = (0..3)
            .find(|&axis| {
                (0..3).all(|other| other == axis || area[other].abs() <= AXIS_TOLERANCE * size)
            })
            .filter(|found| axis.is_none_or(|held| held == *found));
        axis = Some(along.ok_or_else(|| {
            invalid(format!(
                "constraint `{}`: an impact takes symmetry planes normal to a model axis",
                constraint.constraint_id
            ))
        })?);
    }
    let axis = axis.ok_or_else(|| {
        invalid(format!(
            "constraint `{}` selects no face",
            constraint.constraint_id
        ))
    })?;
    Ok(std::array::from_fn(|other| other == axis))
}

fn target_faces(
    projection: &AnalysisProjection,
    parts: &Parts,
    target: &RegionTarget,
    name: &str,
) -> Result<Vec<SurfaceFace>, FeaRunError> {
    let found = faces(projection, parts, |face| {
        face.role != BoundaryFaceRole::ConformalInterface
            && face
                .provenance
                .iter()
                .any(|entity| target.matches_persistent_entity(entity))
    });
    if found.is_empty() {
        return Err(invalid(format!(
            "`{name}`: region `{}` has no free face; parts whose touching faces share one mesh are already bonded there",
            target.region_id
        )));
    }
    Ok(found)
}

fn interfaces(
    model: &AnalysisModel,
    projection: &AnalysisProjection,
    parts: &Parts,
    exterior: &[SurfaceFace],
    part_contact_friction: Option<f64>,
) -> Result<(Vec<ImpactInterface>, Vec<[u32; 2]>), FeaRunError> {
    let mut out = Vec::new();
    let mut bonded = sharing_nodes(projection, &parts.of_element);
    // Faces with their own interface; contact between all parts leaves them alone.
    let mut claimed: BTreeSet<Vec<u32>> = BTreeSet::new();
    for constraint in model.constraints.iter().filter_map(|c| c.structural()) {
        let StructuralConstraintKind::Tie(pair) = &constraint.kind else {
            continue;
        };
        let name = &constraint.constraint_id;
        let primary = target_faces(projection, parts, &pair.primary, name)?;
        let secondary = target_faces(projection, parts, &pair.secondary, name)?;
        let bodies = |faces: &[SurfaceFace]| -> BTreeSet<u32> {
            faces.iter().map(|face| face.body).collect()
        };
        for &a in &bodies(&primary) {
            for &b in &bodies(&secondary) {
                if a != b {
                    bonded.insert([a.min(b), a.max(b)]);
                }
            }
        }
        out.push(ImpactInterface {
            name: name.clone(),
            law: InterfaceLaw::Tied {
                reach: match &pair.pairing {
                    PairingPolicy::Matching => None,
                    PairingPolicy::GeometricTolerance(length) => Some(length.canonical_value()),
                },
            },
            primary,
            secondary,
        });
    }
    for interface in &model.interfaces {
        let AnalysisInterfaceKind::Contact(contact) = &interface.kind else {
            return Err(invalid(format!(
                "interface `{}` is not a contact",
                interface.interface_id
            )));
        };
        let name = &interface.interface_id;
        let primary = target_faces(projection, parts, &interface.primary, name)?;
        let secondary = target_faces(projection, parts, &interface.secondary, name)?;
        claimed.extend(
            primary
                .iter()
                .chain(&secondary)
                .map(|face| face.nodes.clone()),
        );
        out.push(ImpactInterface {
            name: name.clone(),
            law: InterfaceLaw::Contact {
                friction: match contact.friction {
                    ContactFriction::Frictionless => 0.0,
                    ContactFriction::Coulomb { coefficient } => coefficient.canonical_value(),
                },
            },
            primary,
            secondary,
        });
    }
    if let Some(friction) = part_contact_friction {
        // Two parts that are joined directly never meet; parts joined only through a third can.
        let count = parts.names.len();
        if bonded.len() < count * (count - 1) / 2 {
            let faces = exterior
                .iter()
                .filter(|face| !claimed.contains(&face.nodes))
                .cloned()
                .collect();
            out.push(ImpactInterface {
                name: "part_contact".into(),
                law: InterfaceLaw::Contact { friction },
                primary: faces,
                secondary: Vec::new(),
            });
        }
    }
    Ok((out, bonded.into_iter().collect()))
}
