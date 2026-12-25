//! Exact STEP AP242 of parts and assemblies on the installed kernel.
//!
//! - **Parts.** One product: the regenerated bodies' exact B-rep, the part's material, every
//!   named face under its name (the first face region that holds it, `region root : face = …`,
//!   which is what a simulation's `select name "root"` reads; else its reference text,
//!   `feature.body.face.side(s1.l1)`), and the part's
//!   semantic PMI (datums, geometric tolerances, sizes and locations on those faces; [`pmi`]).
//! - **Assemblies.** The resolved tree as written: each sub-assembly is its own assembly
//!   product holding its occurrences, each at its placement in its parent, so the hierarchy
//!   reads back as authored; a sub-assembly placed twice is one product used twice. A part file placed in several configurations is one product per
//!   configuration, regenerated in it.
//!
//! - **Boards.** A `.circuit` or `.circuit.layout` as the 3D tab shows it, one named product
//!   per solid ([`board`]). A board placed in an assembly is a sub-assembly of those products,
//!   in the pose its occurrence names.
//!
//! The kernel that cannot write STEP (the grid test double) gives `None`.

use crate::runtime::Diagnostic;
use runmat_cad::display::PartDisplay;
use runmat_cad::model::PartDocument;
use runmat_cad::regen::kernel::{
    BodyHandle, ExchangeDocument, ExchangeFaceName, ExchangeFormat, ExchangePart,
};
use runmat_cad::regen::RegenResult;

pub mod assembly;
pub mod board;
pub mod export;
pub mod flat;
pub mod meshes;
pub mod notes;
pub mod pmi;
pub mod study;

pub use assembly::{assembly_step, assembly_step_in, AssemblyStep};

fn stem(path: &str) -> String {
    let name = path.rsplit('/').next().unwrap_or(path);
    name.split('.').next().unwrap_or(name).to_string()
}

/// The name a face of `body` travels under in STEP, which carries one name per face: the first
/// of its face regions that takes faces of that body (a region with `body = …` takes only that
/// body's copy of a shared face), under the region's `label` when it has one; else the face's
/// reference text.
pub fn exported_face_name(
    doc: &PartDocument,
    body: &runmat_cad::display::BodyDisplay,
    face: &runmat_cad::display::FaceDisplay,
) -> Option<String> {
    let region = face.regions.iter().find_map(|name| {
        match doc.regions.iter().find(|r| r.name.as_str() == name) {
            Some(r) => match &r.body {
                Some(scope) if body.reference.as_deref() != Some(scope.to_string().as_str()) => {
                    None
                }
                _ => Some(r.label.clone().unwrap_or_else(|| name.clone())),
            },
            None => Some(name.clone()),
        }
    });
    region.or_else(|| face.reference.clone())
}

/// Every face the display names, under its exported name, for the bodies `bodies` (by their
/// index in the regeneration), each renumbered to its position in that list.
fn face_names_of(
    doc: &PartDocument,
    display: &PartDisplay,
    bodies: &[u32],
) -> Vec<ExchangeFaceName> {
    display
        .bodies
        .iter()
        .filter_map(|b| {
            bodies
                .iter()
                .position(|i| *i == b.index)
                .map(|at| (at as u32, b))
        })
        .flat_map(|(at, b)| {
            b.faces.iter().filter_map(move |f| {
                exported_face_name(doc, b, f).map(|name| ExchangeFaceName {
                    body: at,
                    face: f.index,
                    name,
                })
            })
        })
        .collect()
}

/// One exported product: a name, its material and the bodies (by index) it holds.
struct Group {
    name: String,
    material: Option<String>,
    bodies: Vec<u32>,
}

/// The bodies (by index) a part with one output (or none) is made of: the bodies its output's
/// `body` names when it names some of them (one side of a split), else every body the part
/// is made of ([`PartDisplay::model_bodies`]).
pub(crate) fn single_output_bodies(doc: &PartDocument, display: &PartDisplay) -> Vec<u32> {
    let all = || display.model_bodies().iter().map(|b| b.index).collect();
    let Some(text) = doc
        .parts
        .first()
        .and_then(|o| runmat_cad::syntax::refs::print_reference(&o.body))
    else {
        return all();
    };
    let named: Vec<u32> = display
        .bodies
        .iter()
        .filter(|b| b.reference.as_deref() == Some(text.as_str()))
        .map(|b| b.index)
        .collect();
    if named.is_empty() {
        all()
    } else {
        named
    }
}

/// The products a regenerated part exports as. A part with one output is one product named by
/// the output's `label` or identifier, so a study selects the body by the output's name; a part
/// with no output is one product named `name`. A part with several outputs (a block and the fluid
/// that fills its passages) is one product per output, named by its `label` or identifier and
/// holding the output's body; bodies no output claims stay under `name`.
fn groups(doc: &PartDocument, display: &PartDisplay, name: &str) -> Vec<Group> {
    let all: Vec<u32> = display.model_bodies().iter().map(|b| b.index).collect();
    let material = |o: Option<&runmat_cad::model::PartOutput>| {
        o.and_then(|o| o.material.as_ref())
            .or_else(|| doc.parts.first().and_then(|o| o.material.as_ref()))
            .map(|m| m.0.clone())
    };
    if doc.parts.len() < 2 {
        let output = doc.parts.first();
        return vec![Group {
            name: output
                .map(|o| o.label.clone().unwrap_or_else(|| o.name.to_string()))
                .unwrap_or_else(|| name.to_owned()),
            material: material(output),
            bodies: single_output_bodies(doc, display),
        }];
    }
    let mut out = Vec::new();
    let mut claimed = Vec::new();
    for o in &doc.parts {
        let text = o.body.to_string();
        let bodies: Vec<u32> = display
            .bodies
            .iter()
            .filter(|b| {
                b.reference.as_deref() == Some(text.as_str()) && !claimed.contains(&b.index)
            })
            .map(|b| b.index)
            .collect();
        claimed.extend(bodies.iter().copied());
        out.push(Group {
            name: o.label.clone().unwrap_or_else(|| o.name.to_string()),
            material: material(Some(o)),
            bodies,
        });
    }
    let rest: Vec<u32> = all.into_iter().filter(|i| !claimed.contains(i)).collect();
    if !rest.is_empty() {
        out.push(Group {
            name: name.to_owned(),
            material: material(None),
            bodies: rest,
        });
    }
    out.retain(|g| !g.bodies.is_empty());
    out
}

struct Product {
    groups: Vec<Group>,
    document: PartDocument,
    result: RegenResult,
    display: PartDisplay,
    kernel: Box<dyn crate::kernel::DesignKernel>,
}

impl Product {
    fn new(
        name: &str,
        document: PartDocument,
        result: RegenResult,
        display: PartDisplay,
        kernel: Box<dyn crate::kernel::DesignKernel>,
    ) -> Self {
        let groups = groups(&document, &display, name);
        Product {
            groups,
            document,
            result,
            display,
            kernel,
        }
    }

    fn parts(&self) -> Vec<ExchangePart<'_>> {
        self.groups
            .iter()
            .map(|g| ExchangePart {
                name: g.name.clone(),
                bodies: g
                    .bodies
                    .iter()
                    .filter_map(|i| self.result.state.bodies.get(*i as usize))
                    .map(|b| &b.handle as &BodyHandle)
                    .collect(),
                color: None,
                material: g.material.clone(),
                face_names: face_names_of(&self.document, &self.display, &g.bodies),
                face_colors: Vec::new(),
            })
            .collect()
    }
}

fn first_message(d: &[Diagnostic]) -> String {
    d.first().map(|d| d.message.clone()).unwrap_or_default()
}

/// The part at `path` as exact STEP AP242, or `None` when the kernel writes no STEP.
pub fn part_step(path: &str, text: &str) -> Result<Option<Vec<u8>>, String> {
    part_step_in(path, text, None)
}

/// [`part_step`] in the named configuration `configuration`.
pub fn part_step_in(
    path: &str,
    text: &str,
    configuration: Option<&str>,
) -> Result<Option<Vec<u8>>, String> {
    let part = crate::runtime::regenerate_part_in(path, text, configuration, &Default::default())
        .map_err(|d| first_message(&d))?;
    part_step_of(path, part)
}

/// [`part_step_in`] with `files` as the workspace, so the part's module imports resolve.
pub fn part_step_in_files(
    path: &str,
    text: &str,
    files: &crate::runtime::Files,
    configuration: Option<&str>,
) -> Result<Option<Vec<u8>>, String> {
    let part =
        crate::runtime::regenerate_part_configured_in_files(path, text, files, configuration)
            .map_err(|d| first_message(&d))?;
    notes::tables_read(path, &part.document, files)?;
    part_step_of(path, part)
}

/// A part as one exported file: its bytes, and what they may lack and why ([`notes`]).
#[derive(Clone, Debug)]
pub struct PartFile {
    pub bytes: Vec<u8>,
    pub notes: Vec<String>,
}

/// [`part_step_in_files`] for the Export command: refuses a part with no shape or with a
/// gauge or bend table that can't be read, and notes an error of the part.
pub fn part_export(
    path: &str,
    text: &str,
    files: &crate::runtime::Files,
    configuration: Option<&str>,
    format: ExchangeFormat,
) -> Result<Option<PartFile>, String> {
    let part =
        crate::runtime::regenerate_part_configured_in_files(path, text, files, configuration)
            .map_err(|d| first_message(&d))?;
    notes::tables_read(path, &part.document, files)?;
    notes::has_shape(path, Some(text), &part.result)?;
    let note = notes::part_note(path, Some(text), configuration, &part.result);
    let bytes = match format {
        ExchangeFormat::Iges => part_iges_of(path, part),
        _ => part_step_of(path, part)?,
    };
    Ok(bytes.map(|bytes| PartFile {
        bytes,
        notes: Vec::from_iter(note),
    }))
}

/// [`part_step_in_files`] for a simulation study: a part whose regeneration reports an error is
/// refused with that error, so a study never analyzes the bodies its failed features left, and so
/// is a part whose gauge or bend table can't be read.
pub fn part_study_step_in(
    path: &str,
    text: &str,
    files: &crate::runtime::Files,
    configuration: Option<&str>,
) -> Result<Option<Vec<u8>>, String> {
    let part =
        crate::runtime::regenerate_part_configured_in_files(path, text, files, configuration)
            .map_err(|d| first_message(&d))?;
    let refusal = regeneration_error(path, Some(text), &part.result)
        .or_else(|| unread_table(path, &part.document, files));
    match refusal {
        Some(error) => Err(error),
        None => part_step_of(path, part),
    }
}

/// Why the part at `path` (`text`, when it is at hand) can't be a study's geometry: the first
/// error its regeneration reports, with the part's file and line.
fn regeneration_error(path: &str, text: Option<&str>, result: &RegenResult) -> Option<String> {
    let mut report = result.diagnostics.clone();
    // A part regenerated for an assembly has no places in its file yet.
    if let Some(text) = text.filter(|_| report.errors().next().is_some_and(|e| e.span.is_none())) {
        report.attach_spans(&runmat_cad::syntax::parse_part(path, text).spans);
    }
    let error = report.errors().next()?;
    let line = text
        .zip(error.span.as_ref())
        .map(|(text, span)| format!(" (line {})", line_of(text, span.start)))
        .unwrap_or_default();
    Some(format!(
        "`{}` doesn't regenerate{line}: {}",
        file_name(path),
        error.message
    ))
}

/// Why the part `document` at `path` can't be a study's geometry although it regenerates: a gauge
/// or bend table it names isn't in `files`, or lacks its gauge, so its sheet would have the
/// thickness, radius and bends written in its features.
fn unread_table(
    path: &str,
    document: &runmat_cad::model::PartDocument,
    files: &crate::runtime::Files,
) -> Option<String> {
    let problems = crate::runtime::unread_tables(path, document, files);
    (!problems.is_empty()).then(|| format!("`{}`: {}", file_name(path), problems.join("; ")))
}

/// The last component of `path`.
fn file_name(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

/// The 1-based line of byte `offset` in `text`.
pub(crate) fn line_of(text: &str, offset: u32) -> usize {
    let end = (offset as usize).min(text.len());
    text.as_bytes()[..end]
        .iter()
        .filter(|b| **b == b'\n')
        .count()
        + 1
}

fn part_step_of(
    path: &str,
    part: crate::runtime::RegeneratedPart,
) -> Result<Option<Vec<u8>>, String> {
    let product = Product::new(
        &stem(path),
        part.document.clone(),
        part.result,
        part.display,
        part.kernel,
    );
    let doc = ExchangeDocument {
        name: stem(path),
        parts: product.parts(),
        occurrences: Vec::new(),
    };
    let Ok(step) = product.kernel.export(&doc, ExchangeFormat::Ap242) else {
        return Ok(None);
    };
    if part.document.pmi.is_empty() {
        return Ok(Some(step));
    }
    // A PMI item that can't be written refuses the export: a STEP file missing a tolerance
    // the part declares would pass for the complete definition.
    let (semantic, mut lost) = pmi::step_pmi(&part.document, &product.result, &product.display);
    let text =
        String::from_utf8(step).map_err(|_| "the kernel's STEP file is not text".to_owned())?;
    let (text, missing) = runmat_cad::step::pmi::embed(&text, &semantic)?;
    lost.extend(missing);
    if !lost.is_empty() {
        return Err(format!(
            "the part's PMI can't be written to STEP: {}",
            lost.join("; ")
        ));
    }
    Ok(Some(text.into_bytes()))
}

/// `part` as IGES 5.3 (the exact B-rep as trimmed surfaces, with the part's and its faces'
/// names); `None` when the kernel writes no IGES. IGES has no semantic PMI, so the part's
/// tolerances stay in STEP AP242.
fn part_iges_of(path: &str, part: crate::runtime::RegeneratedPart) -> Option<Vec<u8>> {
    let product = Product::new(
        &stem(path),
        part.document,
        part.result,
        part.display,
        part.kernel,
    );
    let doc = ExchangeDocument {
        name: stem(path),
        parts: product.parts(),
        occurrences: Vec::new(),
    };
    product.kernel.export(&doc, ExchangeFormat::Iges).ok()
}
