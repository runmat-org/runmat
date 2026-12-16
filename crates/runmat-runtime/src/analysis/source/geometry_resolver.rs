use std::path::Path;

use runmat_analysis_language::{
    GeometryInspection, GeometryInspectionCapability, GeometryInspectionRequest,
    SourceAvailability, SourceDiagnostic, SourceDigest,
};
use runmat_geometry_core::{Ap242Capability, Ap242CapabilityDisposition, Ap242ExchangeInventory};
use runmat_geometry_io::import::GeometryImportError;
use runmat_geometry_io::{
    detect_geometry_format, import_exact_cad, import_geometry, ExactCadImportOptions,
    GeometryFormat, GeometryImportContext, GeometryImportOptions, SourceUnitsAuthority,
};
use sha2::{Digest, Sha256};

use super::host::{diagnostic, source_digest};

pub(super) fn inspect_geometry(
    path: &Path,
    request: &GeometryInspectionRequest,
) -> Result<GeometryInspection, SourceDiagnostic> {
    // A RunMat MCAD part or assembly stands for the exact geometry its regeneration writes.
    if crate::geometry::design_source::is_design_geometry(request.logical_path.as_str()) {
        let bytes =
            crate::geometry::design_source::read_design_geometry(path).map_err(|error| {
                diagnostic(
                    "fea.host.design_geometry_failed",
                    error,
                    SourceAvailability::Available,
                )
            })?;
        return inspect_geometry_bytes(&bytes, request);
    }
    let bytes = runmat_filesystem::read(path).map_err(|error| {
        diagnostic(
            "fea.host.geometry_unavailable",
            format!("cannot read geometry {}: {error}", path.display()),
            SourceAvailability::Unavailable,
        )
    })?;
    inspect_geometry_bytes(&bytes, request)
}

pub(super) fn inspect_geometry_bytes(
    bytes: &[u8],
    request: &GeometryInspectionRequest,
) -> Result<GeometryInspection, SourceDiagnostic> {
    let logical_path = request.logical_path.as_str();
    let content_digest = source_digest(bytes);
    if request
        .expected_content_digest
        .is_some_and(|expected| expected != content_digest)
    {
        return Err(diagnostic(
            "fea.host.geometry_digest_mismatch",
            format!("geometry `{logical_path}` differs from its expected digest"),
            SourceAvailability::Available,
        ));
    }
    // A check runs on every edit and every agent check; the CAD import and
    // exact closure dominate it. Identical bytes, units and path inspect
    // identically, so reuse the result until the file changes.
    let key = (
        logical_path.to_string(),
        content_digest,
        format!("{:?}/{}", request.source_units, request.shared_interfaces),
    );
    if let Some(cached) = inspection_cache::get(&key) {
        return Ok(cached);
    }
    let inspection = inspect_uncached(bytes, request, logical_path, content_digest)?;
    inspection_cache::insert(key, inspection.clone());
    Ok(inspection)
}

fn inspect_uncached(
    bytes: &[u8],
    request: &GeometryInspectionRequest,
    logical_path: &str,
    content_digest: SourceDigest,
) -> Result<GeometryInspection, SourceDiagnostic> {
    // Authored `units` are authoritative: they reinterpret a file declaring a different single
    // length unit (the declaration stays in the evidence as provenance). Without authored units
    // the file's own single declared unit applies.
    let inspected = runmat_geometry_io::source_unit_evidence(logical_path, bytes);
    let unit_evidence = match request.source_units {
        Some(authored) => inspected
            .apply_authored(authored, "authored geometry units")
            .unwrap_or_else(|unresolved| *unresolved),
        None => inspected,
    };
    let units = match request.source_units {
        Some(authored) => authored,
        None => unit_evidence
            .uniform_unit()
            .ok_or_else(|| undeclared_units(bytes, logical_path))?,
    };
    let imported = import_geometry(
        logical_path,
        bytes,
        GeometryImportOptions {
            units,
            source_units: request.source_units,
            ..GeometryImportOptions::default()
        },
    )
    .map_err(|error| {
        diagnostic(
            "fea.host.geometry_inspection_failed",
            format!("cannot inspect geometry `{logical_path}`: {error}"),
            SourceAvailability::Available,
        )
    })?;
    let exchange = imported.asset.source_geometry.exchange.clone();
    let format = detect_geometry_format(logical_path, bytes);
    let exact = matches!(
        format,
        GeometryFormat::Step | GeometryFormat::Iges | GeometryFormat::Brep
    )
    .then(|| {
        import_exact_cad(
            logical_path,
            bytes,
            format,
            &{
                let mut options = ExactCadImportOptions {
                    source_units: Some(units),
                    source_units_authority: SourceUnitsAuthority::Authored,
                    ..ExactCadImportOptions::default()
                };
                options.analysis.healing.shared_interfaces = request.shared_interfaces;
                options
            },
            &GeometryImportContext::new(),
        )
    })
    .transpose();
    let mut authored_names = std::collections::BTreeMap::<String, Vec<String>>::new();
    let mut shared_faces = Vec::new();
    let (topology_digest, exact_topology) = match exact {
        Ok(Some(exact)) => {
            // The same table `select name` resolves against and the study preview names
            // faces and bodies from.
            authored_names = exact.authored_names_by_role();
            shared_faces = shared_face_inspections(&exact);
            let closure = exact.build_closure().map_err(|error| {
                diagnostic(
                    "fea.host.geometry_inspection_failed",
                    format!("cannot close exact geometry `{logical_path}`: {error}"),
                    SourceAvailability::Available,
                )
            })?;
            (
                SourceDigest(*closure.manifest.topology.digest.bytes()),
                true,
            )
        }
        Ok(None) => (preview_topology_digest(&imported.asset)?, false),
        Err(error) if preview_stands_without_exact(&error, &imported.asset) => {
            (preview_topology_digest(&imported.asset)?, false)
        }
        Err(error) => {
            return Err(diagnostic(
                "fea.host.geometry_inspection_failed",
                format!("cannot inspect exact geometry `{logical_path}`: {error}"),
                SourceAvailability::Available,
            ));
        }
    };
    let mut capabilities = capabilities(&imported.asset, exchange.as_ref(), exact_topology);
    // Authored names come only from the exact import. Without it (no exact backend on this
    // host) the names are unknown, and the check says it cannot confirm `select name` regions.
    if exact_topology {
        capabilities.push(GeometryInspectionCapability::AuthoredNames);
    }
    Ok(GeometryInspection {
        preview_extent_m: preview_extent_m(&imported.asset),
        preview_measure: runmat_geometry_core::PreviewMeasure::measure(&imported.asset),
        content_digest,
        topology_digest,
        capabilities,
        exchange,
        resolved_units: Some(units),
        authored_names,
        shared_faces,
        unit_evidence,
    })
}

/// Whether the preview's facts stand when the exact import failed with `error`. They do on a
/// browser host without an exact-BREP backend, and for a preview with no CAD topology to
/// confirm; the inspection then advertises no exact topology or persistent ids. A cancelled
/// import says nothing about the geometry (the browser language server cancels an import its
/// geometry host has not answered yet): the check reports it and keeps no inspection, so the
/// next check imports again.
fn preview_stands_without_exact(
    error: &GeometryImportError,
    asset: &runmat_geometry_core::GeometryAsset,
) -> bool {
    match error {
        GeometryImportError::Cancelled => false,
        GeometryImportError::BackendUnavailable(_) => true,
        _ => {
            asset.source_geometry.cad_evaluators.is_empty()
                && asset.region_entity_mappings.is_empty()
        }
    }
}

/// Every face two solids share, with the authored names of the face and of each side's solid.
fn shared_face_inspections(
    exact: &runmat_geometry_io::ImportedExactCad,
) -> Vec<runmat_analysis_language::SharedFaceInspection> {
    let names = |id: &runmat_geometry_core::PersistentEntityId| {
        exact.entity_names.get(id).cloned().unwrap_or_default()
    };
    let solid_names = |region: &runmat_geometry_core::PersistentEntityId| {
        exact
            .topology
            .regions
            .iter()
            .find(|r| &r.id == region)
            .map(|r| names(&r.solid_id))
            .unwrap_or_default()
    };
    exact
        .topology
        .interfaces
        .iter()
        .map(|interface| runmat_analysis_language::SharedFaceInspection {
            face: interface.face_id.source_topology_id.clone(),
            face_names: names(&interface.face_id),
            solid_names: [
                solid_names(&interface.side_a_region_id),
                solid_names(&interface.side_b_region_id),
            ],
        })
        .collect()
}

/// An imported geometry without authored `units` uses the single length unit its STEP or IGES
/// file declares. A BREP must state its unit; an exchange file without one declared length unit
/// cannot be read in any authored unit either and must be re-exported with one.
fn undeclared_units(bytes: &[u8], logical_path: &str) -> SourceDiagnostic {
    let exchange = matches!(
        detect_geometry_format(logical_path, bytes),
        GeometryFormat::Step | GeometryFormat::Iges
    );
    diagnostic(
        "fea.host.geometry_units_undeclared",
        if exchange {
            format!(
                "geometry `{logical_path}` does not declare a single length unit (none, or several different ones); re-export it with one declared unit"
            )
        } else {
            format!(
                "geometry `{logical_path}` declares no length unit; add `units = mm`, `m`, or `in`"
            )
        },
        SourceAvailability::Available,
    )
}

fn preview_extent_m(asset: &runmat_geometry_core::GeometryAsset) -> Option<[f64; 3]> {
    let scale = asset.coordinate_units?.meters_per_unit();
    let mut points = asset
        .surface_meshes
        .iter()
        .flat_map(|mesh| mesh.vertices.iter());
    let first = *points.next()?;
    let (mut min, mut max) = (first, first);
    for point in points {
        for axis in 0..3 {
            min[axis] = min[axis].min(point[axis]);
            max[axis] = max[axis].max(point[axis]);
        }
    }
    let extent: [f64; 3] = std::array::from_fn(|axis| (max[axis] - min[axis]) * scale);
    // A flat sheet has one zero extent and still sizes its shell mesh.
    (extent.iter().all(|x| x.is_finite() && *x >= 0.0) && extent.iter().any(|x| *x > 0.0))
        .then_some(extent)
}

fn preview_topology_digest(
    asset: &runmat_geometry_core::GeometryAsset,
) -> Result<SourceDigest, SourceDiagnostic> {
    let bytes = serde_json::to_vec(&(
        &asset.source_geometry,
        &asset.regions,
        &asset.region_entity_mappings,
    ))
    .map_err(|error| {
        diagnostic(
            "fea.host.geometry_fingerprint_failed",
            format!("cannot fingerprint inspected geometry topology: {error}"),
            SourceAvailability::Available,
        )
    })?;
    Ok(SourceDigest(Sha256::digest(bytes).into()))
}

fn capabilities(
    asset: &runmat_geometry_core::GeometryAsset,
    exchange: Option<&Ap242ExchangeInventory>,
    exact_topology: bool,
) -> Vec<GeometryInspectionCapability> {
    let mut capabilities = Vec::new();
    if exact_topology
        || !asset.source_geometry.cad_evaluators.is_empty()
        || asset
            .regions
            .iter()
            .any(|region| region.cad_ownership.is_some())
    {
        capabilities.push(GeometryInspectionCapability::Topology);
    }
    if exact_topology {
        capabilities.push(GeometryInspectionCapability::PersistentIds);
    }
    let Some(exchange) = exchange else {
        return capabilities;
    };
    if (supported(exchange, Ap242Capability::PersistentIds) || !exchange.persistent_ids.is_empty())
        && !capabilities.contains(&GeometryInspectionCapability::PersistentIds)
    {
        capabilities.push(GeometryInspectionCapability::PersistentIds);
    }
    if supported(exchange, Ap242Capability::Parameters) && !exchange.parameters.is_empty() {
        capabilities.push(GeometryInspectionCapability::Parameters);
    }
    if supported(exchange, Ap242Capability::EngineeringProperties)
        && !exchange.engineering_properties.is_empty()
    {
        capabilities.push(GeometryInspectionCapability::EngineeringProperties);
    }
    if supported(exchange, Ap242Capability::Materials) && !exchange.materials.is_empty() {
        capabilities.push(GeometryInspectionCapability::MaterialCandidates);
    }
    if exchange.capability(Ap242Capability::Regeneration) == Ap242CapabilityDisposition::Regenerable
    {
        capabilities.push(GeometryInspectionCapability::Regeneration);
    }
    capabilities
}

fn supported(exchange: &Ap242ExchangeInventory, capability: Ap242Capability) -> bool {
    matches!(
        exchange.capability(capability),
        Ap242CapabilityDisposition::ReadOnly
            | Ap242CapabilityDisposition::ReadWrite
            | Ap242CapabilityDisposition::Regenerable
    )
}

mod inspection_cache {
    use std::collections::VecDeque;
    use std::sync::{Mutex, OnceLock};

    use runmat_analysis_language::{GeometryInspection, SourceDigest};

    pub(super) type Key = (String, SourceDigest, String);
    const CAPACITY: usize = 32;

    fn entries() -> &'static Mutex<VecDeque<(Key, GeometryInspection)>> {
        static ENTRIES: OnceLock<Mutex<VecDeque<(Key, GeometryInspection)>>> = OnceLock::new();
        ENTRIES.get_or_init(|| Mutex::new(VecDeque::new()))
    }

    pub(super) fn get(key: &Key) -> Option<GeometryInspection> {
        let mut entries = entries().lock().unwrap_or_else(|error| error.into_inner());
        let index = entries.iter().position(|(candidate, _)| candidate == key)?;
        let entry = entries.remove(index)?;
        let inspection = entry.1.clone();
        entries.push_back(entry);
        Some(inspection)
    }

    pub(super) fn insert(key: Key, inspection: GeometryInspection) {
        let mut entries = entries().lock().unwrap_or_else(|error| error.into_inner());
        entries.retain(|(candidate, _)| candidate != &key);
        if entries.len() == CAPACITY {
            entries.pop_front();
        }
        entries.push_back((key, inspection));
    }
}

#[cfg(test)]
mod exact_fallback_tests {
    use runmat_geometry_io::import::GeometryImportError;

    fn faceted_preview() -> runmat_geometry_core::GeometryAsset {
        runmat_geometry_io::import_geometry(
            "tetra.obj",
            b"v 0 0 0\nv 10 0 0\nv 0 20 0\nv 0 0 30\nf 1 2 3\nf 1 4 2\nf 1 3 4\nf 2 4 3\n",
            runmat_geometry_io::GeometryImportOptions {
                units: runmat_geometry_core::LengthUnit::Millimeter,
                source_units: Some(runmat_geometry_core::LengthUnit::Millimeter),
                ..Default::default()
            },
        )
        .unwrap()
        .asset
    }

    #[test]
    fn a_cancelled_exact_import_keeps_no_preview_only_inspection() {
        let preview = faceted_preview();
        assert!(!super::preview_stands_without_exact(
            &GeometryImportError::Cancelled,
            &preview
        ));
        assert!(super::preview_stands_without_exact(
            &GeometryImportError::BackendUnavailable("no exact backend".into()),
            &preview
        ));
        // A preview with regions waits for the exact import that confirms them.
        assert!(!preview.region_entity_mappings.is_empty());
        assert!(!super::preview_stands_without_exact(
            &GeometryImportError::ParseFailed("unreadable".into()),
            &preview
        ));
        // A preview with no CAD topology has nothing an exact import would confirm.
        let mut bare = preview;
        bare.region_entity_mappings.clear();
        bare.source_geometry.cad_evaluators = Default::default();
        assert!(super::preview_stands_without_exact(
            &GeometryImportError::ParseFailed("unreadable".into()),
            &bare
        ));
        assert!(!super::preview_stands_without_exact(
            &GeometryImportError::Cancelled,
            &bare
        ));
    }
}

#[cfg(test)]
mod preflight_extent_tests {
    #[test]
    fn preview_extents_use_resolved_physical_scale() {
        let imported = runmat_geometry_io::import_geometry(
            "tetra.obj",
            b"v 0 0 0\nv 10 0 0\nv 0 20 0\nv 0 0 30\nf 1 2 3\nf 1 4 2\nf 1 3 4\nf 2 4 3\n",
            runmat_geometry_io::GeometryImportOptions {
                units: runmat_geometry_core::LengthUnit::Millimeter,
                source_units: Some(runmat_geometry_core::LengthUnit::Millimeter),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            super::preview_extent_m(&imported.asset),
            Some([0.01, 0.02, 0.03])
        );
        let flat = runmat_geometry_io::import_geometry(
            "sheet.obj",
            b"v 0 0 0\nv 10 0 0\nv 0 20 0\nf 1 2 3\n",
            runmat_geometry_io::GeometryImportOptions {
                units: runmat_geometry_core::LengthUnit::Millimeter,
                source_units: Some(runmat_geometry_core::LengthUnit::Millimeter),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            super::preview_extent_m(&flat.asset),
            Some([0.01, 0.02, 0.0])
        );
        let mut empty = imported.asset;
        empty.surface_meshes.clear();
        assert_eq!(super::preview_extent_m(&empty), None);
    }
}
