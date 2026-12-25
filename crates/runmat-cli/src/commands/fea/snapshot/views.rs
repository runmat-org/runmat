use anyhow::Result;
use runmat_analysis_fea::results::field::RecoveredFieldSample;
use runmat_runtime::analysis::field_scene::legend::DrawnFrequency;
use serde::Serialize;
use std::path::Path;
mod camera;
mod memory;
mod outputs;
mod presentation;
mod profiles;
pub(super) use memory::peak_resident_memory;
pub(super) use outputs::OutputNames;
pub(super) use presentation::Presentation;

/// What a view's legend is written in terms of: the study's display of each field output
/// (unit, fixed range, precision) and each run's assessment results (by run id).
#[derive(Default)]
pub(super) struct LegendTerms {
    pub displays: Vec<runmat_analysis_core::AuthoredOutputDisplay>,
    pub assessments: std::collections::BTreeMap<
        String,
        Vec<runmat_runtime::analysis::assessment::PublishedStudyAssessment>,
    >,
    /// Each run's solved bodies (the study regions its model assigns materials to).
    pub regions: std::collections::BTreeMap<
        String,
        Vec<runmat_runtime::analysis::field_scene::regions::AnalysisStudyRegion>,
    >,
    /// Each run's published field locations, by field id.
    pub locations: std::collections::BTreeMap<
        String,
        std::collections::BTreeMap<String, runmat_runtime::analysis::AnalysisFieldLocation>,
    >,
    /// Each run's published fields, by field id.
    pub fields: std::collections::BTreeMap<
        String,
        std::collections::BTreeMap<String, runmat_runtime::analysis::AnalysisFieldDescriptor>,
    >,
    /// What each assessed output of the study reads of its field. Empty for a redraw, which has
    /// no study source.
    pub assessed: Vec<runmat_analysis_core::AssessedOutput>,
}

impl LegendTerms {
    /// The terms of a view of `field_id` in the run: the study's display, and the assessments
    /// set on the quantity the view shows.
    fn of_view(
        &self,
        run_id: &str,
        field_id: Option<&str>,
        display: Option<&runmat_analysis_core::AuthoredOutputDisplay>,
    ) -> runmat_runtime::analysis::field_scene::legend::FieldLegendTerms {
        use runmat_runtime::analysis::field_scene::legend::ShownQuantity;
        let study = runmat_runtime::analysis::field_scene::legend::FieldLegendTerms {
            display: display.cloned(),
            assessments: self.assessments.get(run_id).cloned().unwrap_or_default(),
            assessed: self.assessed.clone(),
            component: None,
        };
        let field = |field_id: &str| self.fields.get(run_id)?.get(field_id).cloned();
        let shown = field_id
            .and_then(field)
            .and_then(|field| ShownQuantity::unpicked(&field));
        match shown {
            Some(shown) => study.applying_to(shown, &field),
            None => study,
        }
    }
}

/// Where a view's deformation scale comes from.
#[derive(Serialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "snake_case")]
pub(super) enum DeformationSource {
    /// Chosen from the run's own displacement.
    Data,
    /// The study's `display <output> { deformation = … }`, the same for every run.
    Study,
}
pub(super) use profiles::CaptureProfile;

#[derive(Serialize)]
pub(super) struct View {
    pub id: String,
    /// The run whose original fields this view shows.
    pub run_id: String,
    pub label: String,
    /// The study output this view draws, as the study declares it (`temperature`,
    /// `current_density`, `buckled_shapes`); null for the solver mesh and for a field no
    /// authored output republishes. Section and arrow views of an output follow its plain view.
    pub output: Option<String>,
    /// A mode shape's 1-based mode index.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mode: Option<usize>,
    pub field: Option<String>,
    /// The sample of `field` shown (a frequency, a mode, a time), when the field has several.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample: Option<runmat_analysis_fea::results::field::RecoveredFieldSample>,
    /// The published field that displaces the shape, when it is not `field` itself.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub deformation_field: Option<String>,
    pub scalar_scale: f64,
    pub unit: String,
    /// The unit the legend is written in when it differs from `unit`: the study's display unit
    /// of this output. `minimum` and `maximum` stay in `unit`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub display_unit: Option<String>,
    /// Where the legend's range comes from: `data` (the field's extrema) or `study` (the fixed
    /// range of the study's `display` statement, canonical in `minimum` and `maximum`).
    pub range_source: runmat_plot::geometry_scene::ScalarRangeSource,
    pub scene: String,
    pub poster: String,
    /// The light-theme poster beside `poster`, when one is drawn.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub poster_light: Option<String>,
    pub deformation_scale: f64,
    /// Where `deformation_scale` comes from.
    pub deformation_source: DeformationSource,
    /// Solid regions the view leaves out and draws as grey context (the study's display); the
    /// legend's extremes are taken over the other bodies.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub hidden_regions: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub context_regions: Vec<String>,
    pub minimum: Option<f64>,
    pub maximum: Option<f64>,
    /// The field's true extrema over every stored value of the bodies the view draws in field
    /// colour, with where they occur; the legend range above is the same range unless the
    /// study fixes it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extrema: Option<runmat_runtime::analysis::field_scene::extrema::FieldExtrema>,
    /// The largest distance between a saved surface position and the solver's, from the
    /// scene's position quantization; the surface is otherwise the exact solver boundary.
    pub position_error_m: f64,
    /// How the boundary surface is drawn and what that leaves out of the solution.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub surface: Option<runmat_runtime::analysis::field_scene::SurfaceApproximation>,
    /// A view inside the part: what it draws and its stated error.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub volume: Option<VolumeView>,
    /// One camera shared by every view, framed on the union of their bounds; serialized as
    /// the state itself (always set before the views are returned).
    pub initial_camera: Option<runmat_runtime::builtins::plotting::PlotSurfaceCameraState>,
    /// The scene's title: what the view's result is of.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub caption: Option<String>,
    /// CAD files drawn around the result as translucent context geometry. They show shape
    /// only; the result covers only the solved mesh.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub context: Vec<presentation::ContextRecord>,
}

/// A cropped context part keeps this share of the frame clear at each edge.
const CROP_EDGE_MARGIN: f32 = 0.02;

/// A view whose scene is already written: what its poster pass still needs.
#[derive(Serialize)]
pub(super) struct VolumeView {
    pub kind: runmat_runtime::analysis::field_scene::volume::VolumeViewKind,
    /// What is drawn of the field: its magnitude (amplitude of a phasor), its value (the
    /// instantaneous value at phase 0 of a phasor), or its sound pressure level.
    pub drawn: &'static str,
    pub error: runmat_runtime::analysis::field_scene::volume::VolumeViewError,
}

struct Encoded {
    /// The scene draws a scalar legend with `note_lines` lines under its range.
    legend: bool,
    note_lines: usize,
    minimum: Option<f64>,
    maximum: Option<f64>,
    display_unit: Option<String>,
    range_source: runmat_plot::geometry_scene::ScalarRangeSource,
    position_error_m: f64,
    bounds: runmat_plot::core::BoundingBox,
    result_bounds: runmat_plot::core::BoundingBox,
    bytes: Vec<u8>,
    deformation_scale: f64,
    scalar_scale: f64,
    surface: Option<runmat_runtime::analysis::field_scene::SurfaceApproximation>,
    volume: Option<runmat_runtime::analysis::field_scene::volume::VolumeViewError>,
}

/// How finely one view is drawn.
#[derive(Clone, Copy)]
struct Detail {
    surface: runmat_runtime::analysis::SurfaceDetail,
    cap_triangle_budget: usize,
}

/// Encoding within a payload budget. A limit miss can retry at lower detail;
/// fatal encoding failures use the outer runtime result.
type EncodingAttempt = std::result::Result<Encoded, ScenePayloadLimit>;

struct ScenePayloadLimit {
    required: usize,
    maximum: usize,
    /// The section cap drawn (triangles, evaluation grid) for a section view.
    cap: Option<(usize, usize)>,
}

/// The next lighter drawing of a view whose scene is `required` bytes against a `maximum`
/// budget, or `None` when the view is already at its lightest. A surface view drops to corner
/// triangles. A section view scales its cap's triangle budget by the share of the payload that
/// must go (with a 10% margin); bytes outside the cap stay, so the loop repeats until the cap is
/// one polygon per cut element.
fn lighter(
    detail: Detail,
    volume: bool,
    required: usize,
    maximum: usize,
    cap: Option<(usize, usize)>,
) -> Option<Detail> {
    use runmat_runtime::analysis::SurfaceDetail;
    if !volume {
        return (detail.surface == SurfaceDetail::Full).then_some(Detail {
            surface: SurfaceDetail::Corners,
            ..detail
        });
    }
    let (triangles, subdivisions) = cap?;
    if subdivisions <= 1 {
        return None;
    }
    let scale = 0.9 * maximum as f64 / required as f64;
    Some(Detail {
        cap_triangle_budget: ((triangles as f64 * scale) as usize).min(triangles.saturating_sub(1)),
        ..detail
    })
}

struct Written {
    view: View,
    legend: bool,
    note_lines: usize,
    /// The whole scene, context geometry included.
    bounds: runmat_plot::core::BoundingBox,
    /// The result alone.
    result_bounds: runmat_plot::core::BoundingBox,
}

/// Mesh coordinates and element corners of one run, kept only while its views are captured.
type MeshEntities = (Vec<[f64; 3]>, Vec<Vec<usize>>);

/// One run's solver mesh entities and solved bodies, kept while its views are captured.
type RunMesh = (
    Option<MeshEntities>,
    Option<std::sync::Arc<runmat_runtime::analysis::field_scene::regions::BodyRegions>>,
);

/// `solver_mesh` gives each captured run's canonical solver mesh artifact; it places each
/// field's extrema.
///
/// Views stream: each scene is built, encoded and written before the next one is built, so
/// at most one view's geometry is in memory. Posters are drawn in a second pass from the
/// written scenes (the persisted representation, the same one the live viewer loads) with one
/// camera framed on the union of every view's bounds (or of their results alone).
pub(super) async fn capture(
    output: &Path,
    profile: CaptureProfile,
    solver_mesh: impl Fn(&str) -> Option<String>,
    presentation: &Presentation,
    terms: &LegendTerms,
    outputs: &OutputNames,
) -> Result<Vec<View>> {
    use runmat_runtime::analysis::field_scene::extrema;
    use runmat_runtime::analysis::field_scene::regions::{BodyRegions, ViewRegions};
    use runmat_runtime::builtins::plotting;
    let mut mesh: Option<(String, RunMesh)> = None;
    let mut written = Vec::new();
    let view_count = profile.views.len();
    for (position, spec) in profile.views.into_iter().enumerate() {
        let run_id = spec.run_id.as_str();
        let mesh_path = solver_mesh(run_id);
        // Views are grouped by run in capture order only loosely; reload when the run changes
        // rather than holding every run's mesh at once.
        if mesh.as_ref().is_none_or(|(loaded, _)| loaded != run_id) {
            // Release the previous run's mesh before loading the next.
            drop(mesh.take());
            let entities = mesh_path
                .as_deref()
                .map(extrema::solver_mesh_entities)
                .transpose()
                .map_err(anyhow::Error::msg)?;
            let study_regions = terms
                .regions
                .get(run_id)
                .filter(|regions| !regions.is_empty());
            let bodies = mesh_path
                .as_deref()
                .zip(study_regions)
                .map(|(path, regions)| BodyRegions::load(path, regions))
                .transpose()
                .map_err(anyhow::Error::msg)?
                .map(std::sync::Arc::new);
            mesh = Some((run_id.to_string(), (entities, bodies)));
        }
        let (entities, bodies) = mesh
            .as_ref()
            .map(|(_, (entities, bodies))| (entities.as_ref(), bodies.clone()))
            .unwrap_or_default();
        let output_name = outputs.name(&spec);
        let display = output_name.as_deref().and_then(|output| {
            runmat_analysis_core::AuthoredOutputDisplay::of(&terms.displays, output)
        });
        // The study's display of the output leaves bodies out of the view or greys them; a mode
        // shape has no display. Extremes are taken over the bodies drawn in field colour.
        let regions = ViewRegions::of_display(bodies, display.filter(|_| !spec.relative));
        let counted = entities.and_then(|(_, elements)| regions.counted_entities(elements));
        let extrema = spec
            .field
            .as_ref()
            .map(|field| {
                extrema::field_extrema_counted(
                    run_id,
                    field,
                    entities.map(|(nodes, _)| nodes.as_slice()),
                    entities.map(|(_, elements)| elements.as_slice()),
                    counted.as_ref(),
                    mesh_path.as_deref(),
                )
            })
            .transpose()
            .map_err(anyhow::Error::msg)?;
        let fixed_deformation = display
            .filter(|_| !spec.relative)
            .and_then(|display| display.deformation);
        // The study's display of this view's output, and its run's assessments. A mode shape's
        // relative amplitude has no unit, range or limit.
        let legend_terms = if spec.relative {
            Default::default()
        } else {
            let field = spec.field.as_ref().map(|field| field.field_id.as_str());
            terms.of_view(run_id, field, display)
        };
        let fixed = legend_terms.fixed_range();
        let true_extremes = extrema
            .as_ref()
            .map(|extrema| (extrema.minimum.value, extrema.maximum.value));
        let encode = |detail: Detail| -> Result<EncodingAttempt> {
            let (mut scene, deformation_scale, surface, volume) = match spec.volume {
                Some(volume) => {
                    let solver_mesh = mesh_path.as_deref().ok_or_else(|| {
                        anyhow::anyhow!("view '{}' needs the solver mesh", spec.id)
                    })?;
                    let field = spec
                        .field
                        .clone()
                        .ok_or_else(|| anyhow::anyhow!("view '{}' has no field", spec.id))?;
                    let request =
                        runmat_runtime::analysis::field_scene::volume::VolumeViewRequest {
                            field,
                            kind: volume.kind,
                            reduction: volume.reduction,
                            range: fixed.or(true_extremes.filter(|_| volume.true_extrema)),
                            legend: spec.legend.clone(),
                            unit: spec.unit.clone(),
                            plane: presentation.section,
                            cap_triangle_budget: detail.cap_triangle_budget,
                        };
                    let (mut scene, error) =
                        runmat_runtime::analysis::field_scene::volume::build_volume_scene(
                            run_id,
                            solver_mesh,
                            &request,
                        )
                        .map_err(anyhow::Error::msg)?;
                    if let (Some(legend), Some(_), Some(extremes)) = (
                        scene
                            .overlay
                            .as_mut()
                            .and_then(|overlay| overlay.scalar_legend.as_mut()),
                        fixed,
                        true_extremes,
                    ) {
                        runmat_runtime::analysis::field_scene::legend::mark_fixed_range(
                            legend, extremes,
                        );
                    }
                    (scene, 0.0, None, Some(error))
                }
                None => {
                    let (scene, deformation_scale, surface) =
                        runmat_runtime::analysis::field_scene::build_scene(
                            run_id,
                            mesh_path.as_deref(),
                            spec.field.as_ref(),
                            spec.deformation.as_ref(),
                            runmat_runtime::analysis::field_scene::legend::ScalarScale {
                                extremes: true_extremes,
                                fixed,
                            },
                            runmat_runtime::analysis::field_scene::SceneShape {
                                mode: spec.shape,
                                exaggeration: 1.0,
                                deformation: fixed_deformation,
                                // Posters show the deformed body alone; an undeformed overlay
                                // drawn over a shape a few micrometres away only fights it for
                                // depth.
                                show_undeformed_outline: false,
                            },
                            &regions,
                            detail.surface,
                        )
                        .map_err(anyhow::Error::msg)?;
                    let mut scene = scene;
                    // A result view shows its field with feature edges, not the whole mesh.
                    if spec.field.is_some() {
                        runmat_runtime::analysis::field_scene::use_result_view_edges(&mut scene);
                    }
                    (scene, deformation_scale, Some(surface), None)
                }
            };
            let result_bounds = scene.bounds;
            presentation.dress(&mut scene);
            let mut scalar_scale = 1.0;
            let mut range = None;
            let mut display_unit = None;
            let mut range_source = runmat_plot::geometry_scene::ScalarRangeSource::Data;
            let (mut has_legend, mut note_lines) = (false, 0);
            if let Some(legend) = scene
                .overlay
                .as_mut()
                .and_then(|overlay| overlay.scalar_legend.as_mut())
            {
                legend.label = spec.legend.clone();
                legend.unit = spec.unit.clone();
                if spec.relative {
                    scalar_scale =
                        runmat_runtime::analysis::field_scene::legend::present_relative_amplitude(
                            legend,
                            spec.legend.clone(),
                            None,
                        )
                        .map_err(anyhow::Error::msg)?;
                }
                range = Some((legend.minimum, legend.maximum));
                range_source = legend.range_source;
                if !spec.relative {
                    let locations = terms.locations.get(run_id);
                    let locate = |field_id: &str| locations?.get(field_id).copied();
                    let shown = spec.field.as_ref().and_then(|field| {
                        Some(runmat_runtime::analysis::field_scene::legend::ShownField {
                            field_id: &field.field_id,
                            location: locate(&field.field_id)?,
                            frequency: match field.sample {
                                Some(RecoveredFieldSample::FrequencyHertz(hertz)) => {
                                    Some(DrawnFrequency {
                                        hertz,
                                        extremes: true_extremes,
                                    })
                                }
                                _ => None,
                            },
                        })
                    });
                    display_unit = runmat_runtime::analysis::field_scene::legend::present(
                        legend,
                        &spec.unit,
                        &legend_terms,
                        shown,
                        &locate,
                    )
                    .map_err(anyhow::Error::msg)?;
                }
                has_legend = true;
                note_lines = presentation.legend_lines(legend);
            }
            let bytes = match plotting::encode_geometry_figure_scene_within(
                &runmat_plot::event::FigureScene::from_geometry_scene(&scene),
                presentation.max_scene_bytes,
            ) {
                Ok(bytes) => bytes,
                Err(error) => {
                    if let plotting::GeometrySceneEncodeErrorKind::PayloadTooLarge {
                        required,
                        maximum,
                    } = error.kind()
                    {
                        return Ok(Err(ScenePayloadLimit {
                            required,
                            maximum,
                            cap: volume.as_ref().and_then(|volume| {
                                volume.cap_triangles.zip(volume.cap_subdivisions)
                            }),
                        }));
                    }
                    return Err(anyhow::Error::new(error));
                }
            };
            Ok(Ok(Encoded {
                legend: has_legend,
                note_lines,
                minimum: range.map(|range| range.0),
                maximum: range.map(|range| range.1),
                display_unit,
                range_source,
                position_error_m: runmat_plot::event::FigureScene::geometry_position_error_m(
                    &scene,
                ),
                bounds: scene.bounds,
                result_bounds,
                bytes,
                deformation_scale,
                scalar_scale,
                surface,
                volume,
            }))
        };
        // A scene larger than the consumer's budget (`--max-scene-bytes`) is drawn lighter until
        // it fits: a dense quadratic surface with one triangle per quadratic face, a section cap
        // on a coarser evaluation grid (down to one polygon per cut element). The view states
        // what that leaves out; values, legend and extrema stay those of the full solution.
        use runmat_runtime::analysis::SurfaceDetail;
        let Encoded {
            legend,
            note_lines,
            minimum,
            maximum,
            display_unit,
            range_source,
            position_error_m,
            bounds,
            result_bounds,
            bytes,
            deformation_scale,
            scalar_scale,
            surface,
            volume,
        } = {
            let mut detail = Detail {
                surface: SurfaceDetail::Full,
                cap_triangle_budget:
                    runmat_runtime::analysis::field_scene::volume::DEFAULT_CAP_TRIANGLE_BUDGET,
            };
            loop {
                let (required, maximum, cap) = match encode(detail)? {
                    Ok(encoded) => break encoded,
                    Err(ScenePayloadLimit {
                        required,
                        maximum,
                        cap,
                    }) => (required, maximum, cap),
                };
                detail = match lighter(detail, spec.volume.is_some(), required, maximum, cap) {
                    Some(lighter) => lighter,
                    None => anyhow::bail!(
                        "snapshot view '{}': its lightest scene is {required} bytes and the \
                         scene budget is {maximum} bytes; raise --max-scene-bytes or select \
                         other views with --view",
                        spec.id
                    ),
                };
                log::info!(
                    "snapshot view '{}': scene is {required} bytes, budget {maximum}; drawing \
                     {:?} surface, section cap of at most {} triangles",
                    spec.id,
                    detail.surface,
                    detail.cap_triangle_budget
                );
            }
        };
        let id = spec.id;
        let scene_path = format!("{id}.scene.json");
        std::fs::write(output.join(&scene_path), bytes)?;
        log::info!(
            "snapshot view {}/{view_count} '{id}' written; peak resident {}",
            position + 1,
            peak_resident_memory()
        );
        let deformation_field = spec
            .deformation
            .filter(|deformation| spec.field.as_ref() != Some(deformation))
            .filter(|_| deformation_scale != 0.0)
            .map(|deformation| deformation.field_id);
        written.push(Written {
            legend,
            note_lines,
            bounds,
            result_bounds,
            view: View {
                poster: format!("{id}.png"),
                poster_light: presentation
                    .themes
                    .iter()
                    .find(|theme| !theme.suffix.is_empty())
                    .map(|theme| format!("{id}{}.png", theme.suffix)),
                id,
                run_id: spec.run_id,
                label: spec.label,
                output: output_name,
                mode: spec.mode,
                sample: spec.field.as_ref().and_then(|field| field.sample),
                field: spec.field.map(|field| field.field_id),
                deformation_field,
                scalar_scale,
                unit: spec.unit,
                display_unit,
                range_source,
                scene: scene_path,
                deformation_scale,
                deformation_source: match fixed_deformation {
                    Some(_) if deformation_scale != 0.0 => DeformationSource::Study,
                    _ => DeformationSource::Data,
                },
                hidden_regions: regions.hide.clone(),
                context_regions: regions.context.clone(),
                minimum,
                maximum,
                extrema: extrema.filter(|_| {
                    !spec.relative && spec.volume.is_none_or(|volume| volume.true_extrema)
                }),
                position_error_m,
                surface,
                volume: spec.volume.zip(volume).map(|(spec, error)| VolumeView {
                    kind: spec.kind,
                    drawn: match spec.reduction {
                        runmat_plot::field_volume::Reduction::Magnitude => "magnitude",
                        runmat_plot::field_volume::Reduction::InstantaneousAt { .. } => {
                            "value_at_phase_0"
                        }
                        runmat_plot::field_volume::Reduction::SoundPressureLevel { .. } => {
                            "sound_pressure_level"
                        }
                    },
                    error,
                }),
                // Set once every view's bounds are known.
                initial_camera: None,
                caption: presentation.caption.clone(),
                context: presentation.records(),
            },
        });
    }
    drop(mesh);
    // The posters keep the result clear of the legend when there is room; one camera serves
    // every view, so it plans for the largest legend any view draws.
    let legend = written
        .iter()
        .filter(|view| view.legend)
        .map(|view| presentation.legend_footprint(view.note_lines))
        .reduce(|a, b| {
            if b.height_share > a.height_share {
                b
            } else {
                a
            }
        })
        .map(|footprint| (footprint.width_share, footprint.height_share));
    let layout = camera::Layout {
        legend,
        width_share: presentation.frame_width,
        ..camera::Layout::default()
    };
    let mut camera = camera::shared_camera(
        written.iter().map(|view| match presentation.frame {
            presentation::Frame::All => view.bounds,
            presentation::Frame::Result => view.result_bounds,
        }),
        written.iter().map(|view| view.bounds),
        presentation.frame_padding,
        presentation
            .view_angle
            .map(|(azimuth, elevation)| camera::view_direction(azimuth, elevation)),
        presentation.aspect_ratio(),
        &layout,
    );
    // A cropped context keeps the parts that lie wholly inside the frame, clear of its edges;
    // they are added to every saved scene, so the live view shows the same context.
    let cropped = if presentation.crop_context {
        let kept = presentation
            .cropped_context(|bounds| camera::inside_frame(&camera, *bounds, CROP_EDGE_MARGIN))?;
        let parts = presentation.context_parts().count();
        if let Some(bounds) =
            kept.iter()
                .map(|chunk| chunk.bounds)
                .reduce(|a, b| runmat_plot::core::BoundingBox {
                    min: a.min.min(b.min),
                    max: a.max.max(b.max),
                })
        {
            camera::widen_saved_clip_planes(&mut camera, bounds);
        }
        log::info!(
            "snapshot context cropped to the frame: {} merged chunks from {parts} parts",
            kept.len()
        );
        Some(kept)
    } else {
        None
    };
    let mut result = Vec::with_capacity(written.len());
    for Written { mut view, .. } in written {
        // Render the persisted representation: the poster and live view must share
        // the same geometry, field colours, edges, and legend after cold decoding.
        let bytes = std::fs::read(output.join(&view.scene))?;
        let handle = plotting::import_geometry_scene_payload(&bytes)?
            .ok_or_else(|| anyhow::anyhow!("snapshot scene did not contain geometry"))?;
        drop(bytes);
        if let Some(context) = &cropped {
            plotting::append_geometry_scene_chunks(handle, context.clone(), None)?;
            let scene = plotting::clone_geometry_scene(handle)
                .ok_or_else(|| anyhow::anyhow!("snapshot scene closed while cropping"))?;
            let bytes = plotting::encode_geometry_figure_scene_within(
                &runmat_plot::event::FigureScene::from_geometry_scene(&scene),
                presentation.max_scene_bytes,
            )
            .map_err(|error| {
                anyhow::anyhow!(
                    "snapshot view '{}' with its cropped context: {error}; raise \
                     --max-scene-bytes",
                    view.id
                )
            })?;
            std::fs::write(output.join(&view.scene), bytes)?;
        }
        for theme in &presentation.themes {
            let poster = plotting::render_geometry_scene_snapshot_with_camera_state_scaled(
                handle,
                presentation.poster_width,
                presentation.poster_height,
                camera.clone(),
                presentation.pixels_per_point(),
                Some(Presentation::theme_config(theme.variant)),
            )
            .await;
            let poster = match poster {
                Ok(poster) => poster,
                Err(error) => {
                    plotting::close_geometry_scene(handle);
                    return Err(error.into());
                }
            };
            let path = format!("{}{}.png", view.id, theme.suffix);
            std::fs::write(output.join(path), poster)?;
        }
        plotting::close_geometry_scene(handle);
        view.initial_camera = Some(camera.clone());
        result.push(view);
    }
    log::info!(
        "snapshot posters drawn; peak resident {}",
        peak_resident_memory()
    );
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::profiles::tests::published;
    use super::{lighter, Detail, LegendTerms};
    use runmat_runtime::analysis::SurfaceDetail;

    const FULL: Detail = Detail {
        surface: SurfaceDetail::Full,
        cap_triangle_budget: 600_000,
    };

    #[test]
    fn a_surface_view_drops_to_corner_triangles_once() {
        let corners = lighter(FULL, false, 30, 16, None).unwrap();
        assert_eq!(corners.surface, SurfaceDetail::Corners);
        assert!(lighter(corners, false, 20, 16, None).is_none());
    }

    #[test]
    fn a_section_view_scales_its_cap_to_the_budget_until_one_polygon_per_element() {
        // The six-bolt busbar section: 29.7 MB against the 16 MiB app limit.
        let next = lighter(FULL, true, 29_675_503, 16_777_216, Some((500_000, 2))).unwrap();
        assert!(next.cap_triangle_budget < 500_000 * 16_777_216 / 29_675_503);
        // A cap already one polygon per cut element is the lightest section.
        assert!(lighter(next, true, 20_000_000, 16_777_216, Some((120_000, 1))).is_none());
        // The budget always shrinks, even when the payload is barely over.
        let barely = lighter(FULL, true, 101, 100, Some((1_000, 4))).unwrap();
        assert!(barely.cap_triangle_budget < 1_000);
    }

    /// A von Mises limit is stated on the poster of the von Mises stress and not on the poster
    /// of a contact pressure, which is in the same unit.
    #[test]
    fn a_poster_states_the_limit_of_its_own_quantity() {
        use runmat_analysis_core::{
            AnalysisFieldLayout, AssessmentEvidenceRequirement, AssessmentQuantity, AssessmentRule,
            AssessmentStatus, FieldLocation as L, ObservationQuantity as Quantity,
        };
        let zeros = "0".repeat(64);
        let pressure = runmat_types::PhysicalDimension::PRESSURE;
        let bound = AssessmentQuantity::try_from_descriptor(pressure.into(), 184e6).unwrap();
        let limit = serde_json::json!([{
            "definition": {
                "assessment_id": "strength", "output_id": "peak_stress",
                "rule": AssessmentRule::Maximum { bound },
                "evidence": AssessmentEvidenceRequirement::AuthoredSamples
            },
            "result": {
                "assessment_id": "strength", "output_id": "peak_stress",
                "status": AssessmentStatus::Passed, "measured": null, "issue": null
            },
            "study_definition": format!("sha256:{zeros}"),
            "run_id": "run",
            "evidence": {
                "observation_id": "peak_stress", "value": 76.32e6,
                "source_identity": format!("sha256:{zeros}"),
                "sample": null, "entity": null, "source_field_id": "structural.von_mises"
            }
        }]);
        let field = |id: &str, layout| (id.to_string(), published(id, layout, vec![1]));
        let scalar = AnalysisFieldLayout::scalar;
        let displacement = "structural.displacement";
        let mut terms = LegendTerms {
            assessments: [("run".to_string(), serde_json::from_value(limit).unwrap())].into(),
            fields: [(
                "run".to_string(),
                [
                    field(
                        "structural.von_mises",
                        scalar(Quantity::VonMisesStress, L::Element),
                    ),
                    field(
                        "structural.nodal_von_mises",
                        scalar(Quantity::VonMisesStress, L::Node),
                    ),
                    field(
                        "contact.pressure",
                        scalar(Quantity::ContactPressure, L::Node),
                    ),
                    (
                        displacement.to_string(),
                        published(
                            displacement,
                            AnalysisFieldLayout::vector3(Quantity::Displacement, L::Node),
                            vec![1, 3],
                        ),
                    ),
                ]
                .into(),
            )]
            .into(),
            ..Default::default()
        };
        let stated =
            |terms: &LegendTerms, field| terms.of_view("run", Some(field), None).assessments.len();
        assert_eq!(stated(&terms, "structural.von_mises"), 1);
        assert_eq!(stated(&terms, "structural.nodal_von_mises"), 1);
        assert_eq!(stated(&terms, "contact.pressure"), 0);
        // A poster shows a displacement's magnitude: a limit on that is drawn, one on z is not.
        let limits = terms.assessments.get_mut("run").unwrap();
        limits[0].evidence.as_mut().unwrap().source_field_id = Some(displacement.into());
        for (projection, drawn) in [
            (serde_json::json!("magnitude"), 1),
            (serde_json::json!({ "component": "z" }), 0),
        ] {
            let read = serde_json::json!([
                { "output_id": "peak_stress", "quantity": "displacement", "projection": projection }
            ]);
            terms.assessed = serde_json::from_value(read).unwrap();
            assert_eq!(stated(&terms, displacement), drawn, "{projection}");
        }
        // A redraw of a saved snapshot has no study to say which.
        terms.assessed.clear();
        assert_eq!(stated(&terms, displacement), 0);
    }
}
