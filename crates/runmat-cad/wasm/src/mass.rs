//! Mass properties of parts and assemblies, from their exact bodies and materials.
//!
//! A part's mass is its first output's bodies (the part the file defines; a fluid volume
//! output is left out) at the output's density: its `density` property, else its material's
//! ([`runmat_cad::model::materials`]). The kernel integrates each body's volume, centroid and inertia
//! at unit density, and the density scales them.
//!
//! An assembly's mass properties add every placed part occurrence, each regenerated once per
//! file and configuration and moved to its world placement: the centre of gravity is the
//! mass-weighted centroid, and the inertia tensor about it (world axes) sums each part's
//! rotated tensor and its parallel-axis term.
//!
//! No density is assumed. A part with no density (no `density` property and a material the
//! table doesn't know, or no material) is listed with its volume and the reason, carries no mass
//! and no centre of mass, and leaves the total's mass, centre of mass and inertia unknown.
//!
//! [`assembly_mass_at`] with a density weighs every part occurrence's solids at that density in
//! place of its own (and its occurrence's material override): every part with a solid body
//! then has a mass, so the total is known unless the kernel can't integrate a part.
//!
//! A component at the envelope representation (a sub-assembly's, everything under it) weighs
//! its parts as above: the envelope changes what is drawn and checked for interference.
//!
//! A circuit board occurrence weighs what its layout holds ([`runmat_circuit::mass`]): the
//! stackup's laminate, copper and mask, and its placed components (each at the mass its part
//! gives, else its package's default), in the board's 3D frame.

pub mod script;

use crate::configured::regenerate_configured;
use crate::runtime::{regenerate_part_in, resolve_assembly_in, Files};
use runmat_cad::assembly::model::DefinitionKind;
use runmat_cad::assembly::source::ConfigKey;
use runmat_cad::display::part_display;
use runmat_cad::evaluate::{AnalysisRequest, AnalysisResult};
use runmat_cad::model::materials::{part_density, DensitySource};
use runmat_cad::model::PartDocument;
use runmat_cad::regen::kernel::{TessellationOptions, Transform};
use runmat_cad::regen::RegenResult;
use serde::Serialize;
use std::collections::BTreeMap;

/// Mass properties in SI: kg, m, kg·m².
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Mass {
    pub volume: f64,
    pub mass: f64,
    pub center: [f64; 3],
    /// About `center`, rows.
    pub inertia: [[f64; 3]; 3],
}

/// One part occurrence's share of an assembly's mass.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PartMass {
    /// The occurrence path (the part file for a part on its own).
    pub path: String,
    /// What selecting the occurrence selects (`occurrence:<uuid>`, as the Outline and canvas
    /// name it); none for a part on its own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub item: Option<String>,
    pub file: String,
    pub configuration: String,
    pub material: Option<String>,
    /// kg/m³, when known.
    pub density: Option<f64>,
    pub density_source: Option<DensitySource>,
    pub mass: Option<f64>,
    /// Why `mass` (and `center`) are unknown: the part's density is unknown, naming the material
    /// it looked for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mass_unknown: Option<String>,
    pub volume: f64,
    /// The occurrence's centre of mass in the assembly's frame (m), so a balance check can
    /// read which parts move the CG; none when its mass is unknown.
    pub center: Option<[f64; 3]>,
}

/// A part occurrence whose gauge or bend table can't be read: its size, so its volume and mass,
/// are unknown.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Unweighed {
    /// As in [`PartMass`].
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub item: Option<String>,
    pub file: String,
    pub configuration: String,
    pub material: Option<String>,
    /// Names the part and the table.
    pub reason: String,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct MassReport {
    /// Every part's volume (m³), known with or without densities; none when a part's size is
    /// unknown (`unweighed`).
    pub volume: Option<f64>,
    /// The mass, centre of mass and inertia of the whole; none when any part's mass is unknown
    /// (`unknown` says why), so a partial sum never reads as the total.
    pub total: Option<Mass>,
    /// Why `total` is unknown.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unknown: Option<String>,
    pub parts: Vec<PartMass>,
    /// Parts of unknown size, which `parts` leaves out.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unweighed: Vec<Unweighed>,
    /// Parts without a density, or whose bodies the kernel could not integrate, each naming
    /// the part (and the material it looked for).
    pub problems: Vec<String>,
}

impl MassReport {
    /// Whether every part carried a mass.
    pub fn complete(&self) -> bool {
        self.problems.is_empty()
    }

    /// Sets the total from the placed masses, or leaves it unknown with the reason when a part
    /// has no mass.
    fn finish(&mut self, masses: &[Mass]) {
        self.volume =
            (self.unweighed.is_empty()).then(|| self.parts.iter().map(|p| p.volume).sum());
        match self.problems.as_slice() {
            [] => self.total = Some(combine(masses)),
            [only] => self.unknown = Some(only.clone()),
            [first, rest @ ..] => {
                self.unknown = Some(format!(
                    "{} parts have no known mass; {first} (and {} more)",
                    rest.len() + 1,
                    rest.len()
                ))
            }
        }
    }
}

/// A part's integrated bodies at unit density in its own frame, and its density.
#[derive(Clone)]
struct Integrated {
    surface: script::Surface,
    unit: Mass,
    material: Option<String>,
    density: Result<(f64, DensitySource), String>,
}

/// Each part's integration, kept between calls on this thread by content (the part's text,
/// the files it reads and its configuration: [`crate::evaluate::content_key`]), so an
/// assembly's mass after a seating integrates only the parts the seating added or changed.
mod kept {
    use super::Integrated;
    use std::cell::RefCell;
    use std::collections::HashMap;

    /// Integrations kept; a few hundred numbers each, so the whole set is cleared past this.
    const KEPT: usize = 512;

    thread_local! {
        static KEPT_PARTS: RefCell<HashMap<u64, Integrated>> = RefCell::new(HashMap::new());
    }

    pub fn get(key: u64) -> Option<Integrated> {
        KEPT_PARTS.with(|k| k.borrow().get(&key).cloned())
    }

    pub fn put(key: u64, part: Integrated) {
        KEPT_PARTS.with(|k| {
            let mut k = k.borrow_mut();
            if k.len() >= KEPT {
                k.clear();
            }
            k.insert(key, part);
        });
    }
}

/// The first output's solid bodies of a regenerated part (all of them when it has one output).
/// Surface bodies (sheets, with laminar edges) hold no volume and are left out.
fn output_bodies<'a>(
    document: &PartDocument,
    result: &'a RegenResult,
    kernel: &dyn crate::kernel::DesignKernel,
) -> Vec<&'a runmat_cad::regen::engine::LiveBody> {
    let display = part_display(result, kernel, &TessellationOptions::default());
    let first = document.parts.first().map(|o| o.body.to_string());
    let single = (document.parts.len() < 2)
        .then(|| crate::exchange::single_output_bodies(document, &display));
    display
        .bodies
        .iter()
        .filter(|b| match &single {
            Some(bodies) => bodies.contains(&b.index),
            None => b.reference.as_deref() == first.as_deref(),
        })
        .filter_map(|b| result.state.bodies.get(b.index as usize))
        .filter(|s| !s.topology.edges.iter().any(|e| e.laminar))
        .collect()
}

/// The densities the module materials a part file imports give, by material name
/// ([`runmat_cad::modules::shared`]); empty when the file reads on its own.
use runmat_cad::model::materials::Declared;

fn declared(file: &str, files: &Files) -> Declared {
    let Some(text) = files.get(file) else {
        return Declared::new();
    };
    let scope = crate::runtime::module_scope(file, text, files);
    let parsed: runmat_cad::syntax::Parsed<PartDocument> =
        runmat_cad::syntax::grammar_parse_in(&runmat_cad::syntax::PART, file, text, &scope);
    runmat_cad::modules::shared::densities(&parsed.materials)
}

/// `Ok` for a part whose gauge and bend tables can be read. Without them its bodies have the
/// sizes written in its features, so what it weighs is unknown, and the reason names both files.
fn weighable(file: &str, document: &PartDocument, files: &Files) -> Result<(), String> {
    let faults = crate::runtime::table_faults(file, document, files);
    if faults.is_empty() {
        return Ok(());
    }
    Err(faults.join(". "))
}

fn integrate(
    document: &PartDocument,
    result: &RegenResult,
    kernel: &dyn crate::kernel::DesignKernel,
    declared: &Declared,
) -> Result<Integrated, String> {
    let bodies = output_bodies(document, result, kernel);
    if bodies.is_empty() {
        return Err("it has no solid body".into());
    }
    let surface = script::Surface::of(&bodies);
    let bodies: Vec<_> = bodies.iter().map(|b| &b.handle).collect();
    let unit = match kernel.analyze(&AnalysisRequest::MassProperties { density: 1.0 }, &bodies) {
        Ok(AnalysisResult::MassProperties(m)) => Mass {
            volume: m.volume,
            mass: m.volume,
            center: m.centroid,
            inertia: m.inertia,
        },
        Ok(other) => return Err(format!("the kernel answered {other:?}")),
        Err(e) => return Err(format!("the kernel could not integrate it: {e:?}")),
    };
    let output = document.parts.first();
    Ok(Integrated {
        surface,
        unit,
        material: output
            .and_then(|o| o.material.as_ref())
            .map(|m| m.as_str().to_owned()),
        density: output
            .ok_or_else(|| "it has no output".to_owned())
            .and_then(|o| part_density(o, declared)),
    })
}

fn scaled(m: &Mass, density: f64) -> Mass {
    Mass {
        volume: m.volume,
        mass: m.volume * density,
        center: m.center,
        inertia: m.inertia.map(|row| row.map(|v| v * density)),
    }
}

/// `m` moved by `t`: centre placed, tensor rotated (R I Rᵀ).
fn placed(m: &Mass, t: &Transform) -> Mass {
    let r = t.rotation;
    let mut inertia = [[0.0; 3]; 3];
    for (i, row) in inertia.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = (0..3)
                .flat_map(|k| (0..3).map(move |l| (k, l)))
                .map(|(k, l)| r[i][k] * m.inertia[k][l] * r[j][l])
                .sum();
        }
    }
    Mass {
        volume: m.volume,
        mass: m.mass,
        center: t.apply(m.center),
        inertia,
    }
}

/// The sum of masses about their common centre (parallel axis theorem).
pub fn combine(parts: &[Mass]) -> Mass {
    let mass: f64 = parts.iter().map(|m| m.mass).sum();
    let volume: f64 = parts.iter().map(|m| m.volume).sum();
    if mass <= 0.0 {
        return Mass {
            volume,
            ..Mass::default()
        };
    }
    let mut center = [0.0; 3];
    for m in parts {
        for (c, x) in center.iter_mut().zip(m.center) {
            *c += m.mass * x / mass;
        }
    }
    let mut inertia = [[0.0; 3]; 3];
    for m in parts {
        let d = [
            m.center[0] - center[0],
            m.center[1] - center[1],
            m.center[2] - center[2],
        ];
        let d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        for i in 0..3 {
            for j in 0..3 {
                let delta = if i == j { 1.0 } else { 0.0 };
                inertia[i][j] += m.inertia[i][j] + m.mass * (d2 * delta - d[i] * d[j]);
            }
        }
    }
    Mass {
        volume,
        mass,
        center,
        inertia,
    }
}

fn share(
    path: String,
    item: Option<String>,
    file: String,
    configuration: String,
    part: &Integrated,
    center: [f64; 3],
) -> PartMass {
    let known = part.density.as_ref().ok();
    PartMass {
        path,
        item,
        file,
        configuration,
        material: part.material.clone(),
        density: known.map(|d| d.0),
        density_source: known.map(|d| d.1),
        mass: known.map(|d| part.unit.volume * d.0),
        mass_unknown: part.density.as_ref().err().cloned(),
        volume: part.unit.volume,
        center: known.map(|_| center),
    }
}

/// The diagnostic for a part occurrence without a density: the part and why (the material it
/// looked for).
fn no_density(path: &str, reason: &str) -> String {
    format!("{path}: mass unknown: {reason}")
}

/// The mass properties of the part `path` in its named configuration (the default for `None`).
pub fn part_mass(
    path: &str,
    text: &str,
    files: &Files,
    configuration: Option<&str>,
) -> Result<MassReport, String> {
    let part =
        crate::runtime::regenerate_part_configured_in_files(path, text, files, configuration)
            .map_err(|d| d.first().map(|d| d.message.clone()).unwrap_or_default())?;
    part_report(path, text, files, configuration, &part).map(|(report, _)| report)
}

fn part_report(
    path: &str,
    text: &str,
    files: &Files,
    configuration: Option<&str>,
    part: &crate::runtime::RegeneratedPart,
) -> Result<(MassReport, script::Surface), String> {
    weighable(path, &part.document, files)?;
    let mut with_self = files.clone();
    with_self.insert(path.to_owned(), text.to_owned());
    let integrated = integrate(
        &part.document,
        &part.result,
        part.kernel.as_ref(),
        &declared(path, &with_self),
    )?;
    let mut report = MassReport::default();
    let configuration = configuration.unwrap_or("default").to_owned();
    let mut masses = Vec::new();
    match &integrated.density {
        Ok((d, _)) => masses.push(scaled(&integrated.unit, *d)),
        Err(reason) => report.problems.push(no_density(path, reason)),
    }
    report.parts.push(share(
        path.to_owned(),
        None,
        path.to_owned(),
        configuration,
        &integrated,
        integrated.unit.center,
    ));
    report.finish(&masses);
    Ok((report, integrated.surface))
}

/// The volume (m³) of every solid body the part makes, whichever output it belongs to: the
/// display's bodies without a flat pattern, a sheet or a surface (a laminar edge). A part with
/// several outputs (cells, pads and a plate) counts all of them, where [`part_mass`] reports
/// the first output.
pub fn solid_volume(path: &str, text: &str) -> Result<f64, String> {
    let part = regenerate_part_in(path, text, None, &TessellationOptions::default())
        .map_err(|d| d.first().map(|d| d.message.clone()).unwrap_or_default())?;
    let display = part_display(
        &part.result,
        part.kernel.as_ref(),
        &TessellationOptions::default(),
    );
    let bodies: Vec<_> = display
        .bodies
        .iter()
        .filter(|b| !b.flat_pattern)
        .filter_map(|b| part.result.state.bodies.get(b.index as usize))
        .filter(|s| !s.topology.edges.iter().any(|e| e.laminar))
        .map(|s| &s.handle)
        .collect();
    if bodies.is_empty() {
        return Err("it has no solid body".into());
    }
    match part
        .kernel
        .analyze(&AnalysisRequest::MassProperties { density: 1.0 }, &bodies)
    {
        Ok(AnalysisResult::MassProperties(m)) => Ok(m.volume),
        Ok(other) => Err(format!("the kernel answered {other:?}")),
        Err(e) => Err(format!("the kernel could not integrate it: {e:?}")),
    }
}

/// What a board's row names as its material: its mass is the layout's, item by item.
pub const BOARD_MATERIAL: &str = "board stackup and components";

/// A board's mass properties in its 3D frame (metres), from its compiled layout in `pose`
/// (empty for flat).
fn board_mass(file: &str, files: &Files, pose: &str) -> Result<Mass, String> {
    let session = crate::board::compiled_board(file, files)?;
    let m = session.posed_mass(pose).ok_or("no board")??;
    if m.mass <= 0.0 {
        return Err("the board has no mass (no outline or stackup)".into());
    }
    Ok(Mass {
        volume: 0.0,
        mass: m.mass,
        center: m.center,
        inertia: m.inertia,
    })
}

/// The mass properties of the assembly `path` in its named configuration, over every placed
/// part occurrence.
/// Writes each placed part's mass, centre of mass and inertia (about the centre, part axes)
/// into its configured summary in `source`, the facts a dynamic motion study reads
/// ([`runmat_cad::assembly::motion::dynamics`]). Each part is integrated once per file and
/// configuration (and kept by content); a part with no density, or whose bodies the kernel
/// can't integrate, keeps no mass, and the study names it.
pub fn fill_part_masses(
    resolved: &runmat_cad::assembly::resolve::ResolvedAssembly,
    documents: &BTreeMap<String, PartDocument>,
    source: &mut runmat_cad::assembly::source::MemorySource,
    files: &Files,
) {
    use std::sync::Arc;
    let mut done = std::collections::BTreeSet::new();
    for node in &resolved.nodes {
        if node.parent.is_none() || node.failed || node.definition.kind != DefinitionKind::Part {
            continue;
        }
        let file = node.definition.file.0.clone();
        let digest = node.configuration.digest();
        if !done.insert((
            node.definition.clone(),
            node.revision.clone(),
            digest.clone(),
        )) {
            continue;
        }
        if documents
            .get(&file)
            .is_some_and(|d| weighable(&file, d, files).is_err())
        {
            continue;
        }
        let content = crate::evaluate::content_key(&file, &digest, files);
        let found = match content.and_then(kept::get) {
            Some(found) => found,
            None => {
                let Some(document) = documents.get(&file) else {
                    continue;
                };
                let configured = document.in_configuration(node.configuration.name.as_ref());
                let (result, kernel) = regenerate_configured(&file, document, &node.configuration);
                let Ok(found) = integrate(
                    &configured,
                    &result,
                    kernel.as_ref(),
                    &declared(&file, files),
                ) else {
                    continue;
                };
                if let Some(k) = content {
                    kept::put(k, found.clone());
                }
                found
            }
        };
        let Ok((density, _)) = found.density else {
            continue;
        };
        let m = scaled(&found.unit, density);
        let Some(part) = source
            .parts
            .get_mut(&(node.definition.clone(), node.revision.clone()))
        else {
            continue;
        };
        let Some(summary) = part.configured.get(&digest) else {
            continue;
        };
        let mut filled = (**summary).clone();
        filled.mass = Some(m.mass);
        filled.center_of_mass = Some(m.center);
        filled.inertia = Some(m.inertia);
        part.configured.insert(digest, Arc::new(filled));
    }
}

pub fn assembly_mass(
    path: &str,
    text: &str,
    files: &Files,
    configuration: Option<&str>,
) -> Result<MassReport, String> {
    assembly_mass_at(path, text, files, configuration, None)
}

/// [`assembly_mass`], with every part occurrence's solids at `density` (kg/m³) when given, in
/// place of each part's own density and its occurrence's material. Parts in sub-assemblies at
/// any depth take it too. A circuit board keeps the mass its layout gives.
pub fn assembly_mass_at(
    path: &str,
    text: &str,
    files: &Files,
    configuration: Option<&str>,
    density: Option<f64>,
) -> Result<MassReport, String> {
    let resolution = resolve_assembly_in(path, text, files, configuration)
        .map_err(|d| d.first().map(|d| d.message.clone()).unwrap_or_default())?;
    Ok(assembly_report(&resolution, files, density, |_, _| {}))
}

fn assembly_report(
    resolution: &crate::runtime::AssemblyResolution,
    files: &Files,
    density: Option<f64>,
    mut on_part: impl FnMut(usize, script::Surface),
) -> MassReport {
    let resolved = &resolution.resolved;
    let mut integrated: BTreeMap<(String, String), Result<Integrated, String>> = BTreeMap::new();
    let mut report = MassReport::default();
    let mut placed_masses = Vec::new();
    for (id, node) in resolved.nodes.iter().enumerate() {
        // A component drawn as its envelope still weighs what its parts weigh: the envelope
        // stands in for its geometry in the view and in interference, not for its mass.
        // A reference component (a skeleton) weighs nothing in the product.
        if node.parent.is_none() || node.failed || node.reference {
            continue;
        }
        if node.definition.kind == DefinitionKind::Circuit {
            let file = node.source_key();
            let occurrence = resolved.path(id as u32);
            let pose = crate::board_pose::pose_of(&node.configuration);
            match board_mass(&file, files, pose) {
                Err(e) => report.problems.push(format!("{occurrence}: {e}")),
                Ok(m) => {
                    let placed_mass = placed(&m, &node.world);
                    report.parts.push(PartMass {
                        path: occurrence,
                        item: Some(format!("occurrence:{}", node.uuid)),
                        file,
                        configuration: if pose.is_empty() { "default" } else { pose }.into(),
                        material: Some(BOARD_MATERIAL.into()),
                        density: None,
                        density_source: None,
                        mass: Some(m.mass),
                        mass_unknown: None,
                        volume: m.volume,
                        center: Some(placed_mass.center),
                    });
                    placed_masses.push(placed_mass);
                }
            }
            continue;
        }
        if node.definition.kind != DefinitionKind::Part {
            continue;
        }
        let file = node.source_key();
        let occurrence = resolved.path(id as u32);
        let configuration = || {
            if node.configuration == ConfigKey::default() {
                "default".into()
            } else {
                node.configuration.label()
            }
        };
        let item = Some(format!("occurrence:{}", node.uuid));
        let document = resolution.documents.get(&file);
        if let Some(Err(reason)) = document.map(|d| weighable(&file, d, files)) {
            report.problems.push(format!("{occurrence}: {reason}"));
            let output = document.and_then(|d| d.parts.first());
            report.unweighed.push(Unweighed {
                path: occurrence,
                item,
                configuration: configuration(),
                material: output
                    .and_then(|o| o.material.as_ref())
                    .map(|m| m.as_str().to_owned()),
                file,
                reason,
            });
            continue;
        }
        let key = (file.clone(), node.configuration.digest());
        let content = crate::evaluate::content_key(&file, &key.1, files);
        let entry = integrated.entry(key).or_insert_with(|| {
            if let Some(found) = content.and_then(kept::get) {
                return Ok(found);
            }
            let Some(document) = resolution.documents.get(&file) else {
                return Err("its file isn't in the workspace".into());
            };
            let configured = document.in_configuration(node.configuration.name.as_ref());
            let (result, kernel) = regenerate_configured(&file, document, &node.configuration);
            let found = integrate(
                &configured,
                &result,
                kernel.as_ref(),
                &declared(&file, files),
            );
            if let (Some(k), Ok(part)) = (content, &found) {
                kept::put(k, part.clone());
            }
            found
        });
        let overridden = entry.as_ref().ok().and_then(|part| match density {
            Some(d) => Some(Integrated {
                density: Ok((d, DensitySource::Input)),
                ..part.clone()
            }),
            None => occurrence_material(node, part, resolution.documents.get(&file), files),
        });
        let entry = overridden.map(Ok).unwrap_or_else(|| entry.clone());
        match &entry {
            Err(e) => report.problems.push(format!("{occurrence}: {e}")),
            Ok(part) => {
                on_part(id, part.surface);
                report.parts.push(share(
                    occurrence.clone(),
                    item,
                    file.clone(),
                    configuration(),
                    part,
                    node.world.apply(part.unit.center),
                ));
                match &part.density {
                    Ok((d, _)) => placed_masses.push(placed(&scaled(&part.unit, *d), &node.world)),
                    Err(reason) => report.problems.push(no_density(&occurrence, reason)),
                }
            }
        }
    }
    report.finish(&placed_masses);
    report
}

/// `part` weighed in the material its occurrence `node` takes, when that is another
/// declaration than the part's own (an assembly's material override, or the same name from
/// another module): the declaration's `mass_density`, unless the part states its own `density`
/// property. `None` when the occurrence keeps the part's material.
fn occurrence_material(
    node: &runmat_cad::assembly::resolve::OccNode,
    part: &Integrated,
    document: Option<&PartDocument>,
    files: &Files,
) -> Option<Integrated> {
    let declaration = node.material_declaration.as_ref()?;
    let own = document.and_then(|d| {
        runmat_cad::appearance::material_declaration(
            d.parts
                .first()
                .and_then(|o| o.material.as_ref())
                .map(|m| m.0.as_str()),
            &d.material_looks,
        )
    });
    if own.as_ref() == Some(declaration) || matches!(part.density, Ok((_, DensitySource::Property)))
    {
        return None;
    }
    let density = match files.get(&declaration.module) {
        Some(text) => {
            let scope = crate::runtime::module_scope(&declaration.module, text, files);
            runmat_language::shared::resolve::material(
                &scope,
                &declaration.module,
                &declaration.name,
            )
            .and_then(|m| m.quantity(None, "mass_density"))
            .map(|d| (d, DensitySource::Material))
        }
        None => Err(format!(
            "material {declaration}: its module isn't in the workspace"
        )),
    };
    Some(Integrated {
        surface: part.surface,
        unit: part.unit.clone(),
        material: node.material.as_ref().map(|m| m.as_str().to_owned()),
        density,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_point_masses_combine_about_their_centre() {
        let a = Mass {
            volume: 1.0,
            mass: 1.0,
            center: [-1.0, 0.0, 0.0],
            inertia: [[0.0; 3]; 3],
        };
        let b = Mass {
            center: [1.0, 0.0, 0.0],
            ..a.clone()
        };
        let m = combine(&[a, b]);
        assert_eq!(m.mass, 2.0);
        assert_eq!(m.center, [0.0, 0.0, 0.0]);
        // Two unit masses 1 m either side of the centre: 2 kg·m² about y and z, none about x.
        assert_eq!(m.inertia[0][0], 0.0);
        assert_eq!(m.inertia[1][1], 2.0);
        assert_eq!(m.inertia[2][2], 2.0);
    }

    #[test]
    fn a_rotated_part_turns_its_tensor() {
        let m = Mass {
            volume: 1.0,
            mass: 1.0,
            center: [0.0; 3],
            inertia: [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]],
        };
        // A quarter turn about z swaps the x and y moments.
        let t = Transform {
            rotation: [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            translation: [0.0, 0.0, 0.0],
        };
        let r = placed(&m, &t);
        assert_eq!(r.inertia[0][0], 2.0);
        assert_eq!(r.inertia[1][1], 1.0);
    }

    const BLOCK: &str = "import { steel } from \"./materials.module\"\n\npart block {\n    sketch s1 on origin.xy {\n        l1 = line(start = [0 mm, 0 mm], end = [100 mm, 0 mm])\n        l2 = line(start = [100 mm, 0 mm], end = [100 mm, 10 mm])\n        l3 = line(start = [100 mm, 10 mm], end = [0 mm, 10 mm])\n        l4 = line(start = [0 mm, 10 mm], end = [0 mm, 0 mm])\n    }\n    feature body = extrude(profile = sketch.s1, distance = 10 mm)\n    output block = { body = feature.body.body, material = material.steel }\n}\n";

    #[test]
    fn a_module_material_gives_the_density_and_nothing_else_does() {
        let mut files = crate::test_materials::files();
        files.insert(
            "/p/lib/shop.module".into(),
            "material steel = { mass_density = 7.8 g/cm^3 }\nmaterial foam = { color = \"#ffffff\" }\nprivate material scrap = { mass_density = 1 kg/m^3 }\n".into(),
        );
        // The block without its own import of the project's steel.
        let body = BLOCK.split_once("\n\n").unwrap().1;
        let text = format!("import {{ steel }} from \"./lib/shop.module\"\n\n{body}");
        let report = part_mass("/p/block.part", &text, &files, None).unwrap();
        let one = report.total.clone().expect("the module gives a density");
        assert!((one.mass - 0.078).abs() < 1e-6, "{one:?}");
        // A module material without `mass_density` has no mass: the name table is not read.
        let foam = text.replace("{ steel }", "{ foam as steel }");
        let report = part_mass("/p/block.part", &foam, &files, None).unwrap();
        assert_eq!(report.total, None);
        assert!(
            report.problems[0]
                .contains("material `foam` (/p/lib/shop.module) has no `mass_density`"),
            "{:?}",
            report.problems
        );
        // A private material can't be imported.
        let scope = crate::runtime::module_scope("/p/block.part", &text, &files);
        let private = text.replace("{ steel }", "{ scrap as steel }");
        let parsed: runmat_cad::syntax::Parsed<PartDocument> = runmat_cad::syntax::grammar_parse_in(
            &runmat_cad::syntax::PART,
            "/p/block.part",
            &private,
            &scope,
        );
        assert!(
            parsed
                .diagnostics
                .iter()
                .any(|d| d.message.contains("`scrap` is private")
                    && d.stable_code() == "cad.import.invalid"),
            "{:?}",
            parsed.diagnostics
        );
    }

    #[test]
    fn a_steel_block_and_two_placed_copies() {
        let part = part_mass(
            "/p/block.part",
            BLOCK,
            &crate::test_materials::files(),
            None,
        )
        .unwrap();
        assert!(part.complete(), "{:?}", part.problems);
        // 100 × 10 × 10 mm of steel: 1e-5 m³ at 7850 kg/m³.
        let one = part.total.clone().expect("steel has a density");
        assert!((one.mass - 0.0785).abs() < 1e-3, "{one:?}");
        let assembly = "import { block } from \".\"\n\nassembly pair {\n    instance a : block\n    instance b : block = {\n        placement = offset(translation = [0 mm, 100 mm, 0 mm])\n    }\n}\n";
        let mut files = crate::test_materials::files();
        files.insert("/p/block.part".into(), BLOCK.into());
        let report = assembly_mass("/p/pair.assembly", assembly, &files, None).unwrap();
        assert_eq!(report.parts.len(), 2, "{report:?}");
        let both = report.total.clone().expect("both copies are steel");
        assert!((both.mass - 2.0 * one.mass).abs() < 1e-9);
        let custom =
            assembly_mass_at("/p/pair.assembly", assembly, &files, None, Some(1000.0)).unwrap();
        assert_eq!(custom.parts.len(), 2);
        assert!(custom.parts.iter().all(|part| part.density == Some(1000.0)));
        assert!((custom.total.unwrap().mass - both.mass * 1000.0 / 7850.0).abs() < 1e-9);
        // The centre sits halfway between the copies.
        assert!(
            (both.center[1] - (one.center[1] + 0.05)).abs() < 1e-6,
            "{both:?}"
        );
    }

    /// Two modules that declare `steel` differently: the project's (7850 kg/m³, no color) and a
    /// shop's (1000 kg/m³, red). Each part and occurrence keeps the declaration its file names.
    #[test]
    fn one_name_from_two_modules_keeps_each_declaration_per_occurrence() {
        let mut files = crate::test_materials::files();
        files.insert(
            "/p/lib/shop.module".into(),
            "material steel = { mass_density = 1000 kg/m^3, color = \"#ff0000\" }\n".into(),
        );
        files.insert("/p/block.part".into(), BLOCK.into());
        let shop_block = BLOCK
            .replace("\"./materials.module\"", "\"./lib/shop.module\"")
            .replace("part block", "part shop_block")
            .replace("output block", "output shop_block");
        files.insert("/p/shop_block.part".into(), shop_block);
        let assembly = "import { block, shop_block } from \".\"\nimport { steel } from \"./lib/shop.module\"\n\nassembly pair {\n    instance a : block\n    instance b : shop_block = {\n        placement = offset(translation = [0 mm, 100 mm, 0 mm])\n    }\n    instance c : block = {\n        placement = offset(translation = [0 mm, 200 mm, 0 mm])\n        material = material.steel\n    }\n}\n";
        let resolution =
            crate::runtime::resolve_assembly_in("/p/pair.assembly", assembly, &files, None)
                .expect("it resolves");
        let declared: Vec<_> = resolution
            .resolved
            .nodes
            .iter()
            .skip(1)
            .map(|n| n.material_declaration.clone().map(|d| d.module))
            .collect();
        assert_eq!(
            declared,
            [
                Some("/p/materials.module".to_owned()),
                Some("/p/lib/shop.module".to_owned()),
                Some("/p/lib/shop.module".to_owned()),
            ]
        );
        // 1e-5 m³ each: a at 7850 kg/m³, b and c at the shop's 1000 kg/m³ (c's occurrence names
        // the shop's steel, which the assembly imports).
        let report = assembly_mass("/p/pair.assembly", assembly, &files, None).unwrap();
        let masses: Vec<f64> = report.parts.iter().map(|p| p.mass.unwrap()).collect();
        assert!((masses[0] - 0.0785).abs() < 1e-6, "{masses:?}");
        assert!((masses[1] - 0.01).abs() < 1e-6, "{masses:?}");
        assert!((masses[2] - 0.01).abs() < 1e-6, "{masses:?}");
        // The display draws a in the CAD grey and b and c in the shop's red: three prototypes,
        // since c is the block in another declaration's look.
        let (_, display, _) =
            crate::runtime::compile_assembly("/p/pair.assembly", assembly, &files).unwrap();
        let looks: Vec<Vec<f64>> = display["prototypes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| serde_json::from_value(p["appearance"].clone()).unwrap())
            .collect();
        assert_eq!(looks.len(), 3, "{looks:?}");
        let grey = runmat_cad::appearance::CAD_FACE_RGBA
            .map(f64::from)
            .to_vec();
        assert_eq!(looks[0], grey);
        assert_eq!(looks[1], [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(looks[2], [1.0, 0.0, 0.0, 1.0]);
    }

    /// A part that imports `steel` from two modules names two declarations under one name: the
    /// later import is reported, with the alias its quick fix writes.
    #[test]
    fn a_part_importing_one_name_from_two_modules_is_told_to_alias_one() {
        let mut files = crate::test_materials::files();
        files.insert(
            "/p/lib/shop.module".into(),
            "material steel = { mass_density = 1000 kg/m^3 }\n".into(),
        );
        let text = format!("import {{ steel }} from \"./lib/shop.module\"\n{BLOCK}");
        let scope = crate::runtime::module_scope("/p/block.part", &text, &files);
        let parsed: runmat_cad::syntax::Parsed<PartDocument> = runmat_cad::syntax::grammar_parse_in(
            &runmat_cad::syntax::PART,
            "/p/block.part",
            &text,
            &scope,
        );
        let duplicate = parsed
            .diagnostics
            .iter()
            .find(|d| d.stable_code() == runmat_cad::syntax::DUPLICATE_IMPORT)
            .expect("the second import is reported");
        assert!(
            duplicate
                .message
                .contains("\"./lib/shop.module\" and from \"./materials.module\"")
                && duplicate
                    .message
                    .contains("import { steel as steel_materials } from \"./materials.module\""),
            "{}",
            duplicate.message
        );
    }

    #[test]
    fn a_part_without_a_material_has_an_unknown_mass() {
        let text = BLOCK.replace(", material = material.steel", "");
        let report = part_mass(
            "/p/block.part",
            &text,
            &crate::test_materials::files(),
            None,
        )
        .unwrap();
        assert!(!report.complete());
        assert_eq!(
            report.problems,
            ["/p/block.part: mass unknown: it has no material and no `density` property"]
        );
        assert_eq!(report.total, None, "no density is assumed");
        assert_eq!(report.unknown.as_deref(), Some(report.problems[0].as_str()));
        // The volume is still measured; the mass and centre of mass are not.
        let volume = report.volume.unwrap();
        assert!((volume - 1e-5).abs() < 1e-9, "{volume}");
        let row = &report.parts[0];
        assert_eq!((row.mass, row.density, row.center), (None, None, None));
    }

    #[test]
    fn an_unknown_material_names_itself_and_leaves_the_mass_unknown() {
        let text = BLOCK
            .replace("material.steel", "material.unobtainium")
            .replace("{ steel }", "{ unobtainium }");
        let report = part_mass(
            "/p/block.part",
            &text,
            &crate::test_materials::files(),
            None,
        )
        .unwrap();
        assert_eq!(report.total, None, "no steel density is assumed");
        assert_eq!(
            report.problems,
            ["/p/block.part: mass unknown: material `unobtainium` (/p/materials.module) has no `mass_density`"]
        );
        let row = &report.parts[0];
        assert_eq!(row.material.as_deref(), Some("material.unobtainium"));
        assert_eq!(row.mass, None);
        assert!(row
            .mass_unknown
            .as_deref()
            .unwrap()
            .contains("material `unobtainium`"));
        // A `density` property on the same part gives it a mass.
        let stated = text.replace(
            "material = material.unobtainium }",
            "material = material.unobtainium, properties = [{ name = density, value = { type = quantity, value = 2000 kg/m^3 } }] }",
        );
        let report = part_mass(
            "/p/block.part",
            &stated,
            &crate::test_materials::files(),
            None,
        )
        .unwrap();
        assert!(report.complete(), "{:?}", report.problems);
        assert!((report.total.unwrap().mass - 0.02).abs() < 1e-9);
    }

    #[test]
    fn one_unknown_part_leaves_the_assembly_total_unknown() {
        let mut files = crate::test_materials::files();
        files.insert("/p/block.part".into(), BLOCK.into());
        files.insert(
            "/p/odd.part".into(),
            BLOCK
                .replace("block", "odd")
                .replace("material.steel", "material.unobtainium")
                .replace("{ steel }", "{ unobtainium }"),
        );
        let text = "import { block, odd } from \".\"\n\nassembly pair {\n    instance a : block\n    instance b : odd = {\n        placement = offset(translation = [0 mm, 100 mm, 0 mm])\n    }\n}\n";
        let report = assembly_mass("/p/pair.assembly", text, &files, None).unwrap();
        assert_eq!(report.parts.len(), 2, "{report:?}");
        // The steel copy's mass is not passed off as the assembly's.
        assert_eq!(report.total, None);
        let reason = report.unknown.as_deref().unwrap();
        assert!(
            reason.contains("b: mass unknown") && reason.contains("material `unobtainium`"),
            "{reason}"
        );
        assert!(report.parts[0].mass.is_some() && report.parts[1].mass.is_none());
        assert!((report.volume.unwrap() - 2e-5).abs() < 1e-9);
    }

    #[test]
    fn a_board_occurrence_weighs_its_stackup_and_components() {
        // The daq board, 90 x 60 mm, placed 10 mm up: its laminate alone is about 90 x 60 x 1.6 mm
        // of FR-4 (about 16 g), and its components add to that.
        let mut files = crate::test_materials::files();
        let daq = format!(
            "{}/../../runmat-circuit/tests/projects/daq",
            env!("CARGO_MANIFEST_DIR")
        );
        for name in ["daq.circuit", "daq.circuit.layout", "daq.circuit.lock"] {
            files.insert(
                format!("/p/{name}"),
                std::fs::read_to_string(format!("{daq}/{name}")).unwrap(),
            );
        }
        let text = "import { daq } from \".\"\n\nassembly box {\n    instance board : daq = {\n        placement = offset(translation = [0 mm, 0 mm, 10 mm])\n    }\n}\n";
        files.insert("/p/box.assembly".into(), text.into());
        let report = assembly_mass("/p/box.assembly", text, &files, None).unwrap();
        assert!(report.complete(), "{:?}", report.problems);
        let board = &report.parts[0];
        assert_eq!(board.material.as_deref(), Some(BOARD_MATERIAL));
        let m = board.mass.unwrap();
        assert!((0.016..0.08).contains(&m), "{m} kg");
        let total = report.total.clone().unwrap();
        assert!((total.mass - m).abs() < 1e-12);
        // The centre sits over the board and above its 10 mm placement, components on top.
        let c = total.center;
        assert!(
            (0.0..0.09).contains(&c[0]) && (0.0..0.06).contains(&c[1]),
            "{c:?}"
        );
        assert!(c[2] > 0.010 && c[2] < 0.015, "{c:?}");
    }
}
