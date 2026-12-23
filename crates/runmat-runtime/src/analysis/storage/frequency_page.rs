mod selection;

use runmat_analysis_fea::execution::{
    AnalysisObjectManifest, FrequencySamplePublicationManifest,
    StructuralFrequencyPublicationManifest,
};
use runmat_analysis_fea::results::field::{
    RecoveredFieldArtifactEntry, RecoveredFieldNumericRepresentation, RecoveredFieldPartition,
    RecoveredFieldPartitionDescriptor,
};
use runmat_execution::Digest;

use crate::analysis::{
    AnalysisArtifactRoot, AnalysisFieldDescriptor, AnalysisFieldPageValues,
    AnalysisFieldRequestOptions, AnalysisFieldSelection, FrequencySampleArtifactRoots,
    StructuralFrequencyArtifactRootIndex,
};

use super::AnalysisFieldPageLookup;
#[cfg(test)]
use selection::select_candidates;
use selection::{
    empty_values, page_result, select_field, select_sample_field, LogicalPage, SelectedField,
};

pub(super) fn load_page(
    run_id: &str,
    artifact_roots: &StructuralFrequencyArtifactRootIndex,
    publication: &StructuralFrequencyPublicationManifest,
    selection: &AnalysisFieldSelection,
    options: AnalysisFieldRequestOptions,
    read: impl FnMut(Digest) -> Result<Option<Vec<u8>>, String>,
) -> Result<AnalysisFieldPageLookup, String> {
    let selected = match select_field(publication, selection) {
        Ok(selected) => selected,
        Err(lookup) => return Ok(lookup),
    };
    load_selected_page(run_id, selected, artifact_roots.samples(), options, read)
}

pub(in crate::analysis) fn load_sample_page(
    run_id: &str,
    artifact_roots: &[FrequencySampleArtifactRoots],
    publication: &FrequencySamplePublicationManifest,
    selection: &AnalysisFieldSelection,
    options: AnalysisFieldRequestOptions,
    read: impl FnMut(Digest) -> Result<Option<Vec<u8>>, String>,
) -> Result<AnalysisFieldPageLookup, String> {
    let selected = match select_sample_field(publication, selection) {
        Ok(selected) => selected,
        Err(lookup) => return Ok(lookup),
    };
    load_selected_page(run_id, selected, artifact_roots, options, read)
}

fn load_selected_page(
    run_id: &str,
    selected: SelectedField<'_>,
    artifact_roots: &[FrequencySampleArtifactRoots],
    options: AnalysisFieldRequestOptions,
    mut read: impl FnMut(Digest) -> Result<Option<Vec<u8>>, String>,
) -> Result<AnalysisFieldPageLookup, String> {
    let descriptor = AnalysisFieldDescriptor::from_recovered_entry(selected.entry)?;
    let page = LogicalPage::new(descriptor.value_count, options)?;
    let representation = selected.entry.definition.numeric_representation();
    if page.count == 0 {
        return Ok(page_result(
            run_id,
            selected.entry,
            descriptor,
            page,
            empty_values(representation),
        ));
    }

    let root = artifact_roots
        .get(selected.sample_index)
        .ok_or_else(|| "frequency sample has no artifact root".to_string())?
        .fields();
    let object_manifest = read_root_manifest(root, &mut read)?;
    let values = read_logical_values(selected.entry, &object_manifest, page, &mut read)?;
    Ok(page_result(
        run_id,
        selected.entry,
        descriptor,
        page,
        match representation {
            RecoveredFieldNumericRepresentation::Real => AnalysisFieldPageValues::Real(values),
            RecoveredFieldNumericRepresentation::ComplexInterleaved => {
                AnalysisFieldPageValues::ComplexInterleaved(values)
            }
        },
    ))
}

fn read_logical_values(
    entry: &RecoveredFieldArtifactEntry,
    object_manifest: &AnalysisObjectManifest,
    page: LogicalPage,
    read: &mut impl FnMut(Digest) -> Result<Option<Vec<u8>>, String>,
) -> Result<Vec<f64>, String> {
    let components = entry
        .definition
        .value_shape()
        .component_count()
        .ok_or_else(|| "recovered field has an invalid value shape".to_string())?;
    let storage_width = match entry.definition.numeric_representation() {
        RecoveredFieldNumericRepresentation::Real => 1,
        RecoveredFieldNumericRepresentation::ComplexInterleaved => 2,
    };
    let storage_capacity = page
        .count
        .checked_mul(storage_width)
        .ok_or_else(|| "analysis field page storage size overflow".to_string())?;
    let mut values = Vec::with_capacity(storage_capacity);
    for partition_descriptor in &entry.partitions {
        let Some(overlap) = partition_overlap(partition_descriptor, components, page)? else {
            continue;
        };
        let payload = read_payload_partition(
            object_manifest,
            partition_descriptor.partition.digest(),
            read,
        )?;
        let partition = RecoveredFieldPartition::from_canonical_bytes(&payload)
            .map_err(|error| error.to_string())?;
        validate_field_partition(entry, partition_descriptor, &partition)?;
        let partition_values = partition
            .storage
            .as_host_f64()
            .ok_or_else(|| "recovered field partition is not host-resident f64".to_string())?;
        let local_start = overlap
            .start
            .checked_mul(storage_width)
            .ok_or_else(|| "recovered field page offset overflow".to_string())?;
        let local_end = overlap
            .end
            .checked_mul(storage_width)
            .ok_or_else(|| "recovered field page end overflow".to_string())?;
        values.extend_from_slice(partition_values.get(local_start..local_end).ok_or_else(
            || "recovered field partition does not contain its declared logical range".to_string(),
        )?);
    }
    if values.len() != storage_capacity {
        return Err(format!(
            "recovered field page is incomplete: expected {storage_capacity} storage values, found {}",
            values.len()
        ));
    }
    Ok(values)
}

struct PartitionOverlap {
    start: usize,
    end: usize,
}

fn partition_overlap(
    descriptor: &RecoveredFieldPartitionDescriptor,
    components: usize,
    page: LogicalPage,
) -> Result<Option<PartitionOverlap>, String> {
    let partition_start = descriptor
        .first_source_index
        .checked_mul(components)
        .ok_or_else(|| "recovered field partition range overflow".to_string())?;
    let partition_count = descriptor
        .entity_count
        .checked_mul(components)
        .ok_or_else(|| "recovered field partition range overflow".to_string())?;
    let partition_end = partition_start
        .checked_add(partition_count)
        .ok_or_else(|| "recovered field partition range overflow".to_string())?;
    let overlap_start = page.offset.max(partition_start);
    let overlap_end = page.end().min(partition_end);
    if overlap_start >= overlap_end {
        return Ok(None);
    }
    Ok(Some(PartitionOverlap {
        start: overlap_start - partition_start,
        end: overlap_end - partition_start,
    }))
}

fn read_root_manifest(
    root: &AnalysisArtifactRoot,
    read: &mut impl FnMut(Digest) -> Result<Option<Vec<u8>>, String>,
) -> Result<AnalysisObjectManifest, String> {
    let reference = root.reference();
    let bytes = read(reference.logical_digest)?
        .ok_or_else(|| "frequency field root is missing".to_string())?;
    if bytes.len() as u64 != reference.encoded_length
        || Digest::sha256(&bytes) != reference.logical_digest
    {
        return Err("frequency field root failed content verification".into());
    }
    let manifest =
        AnalysisObjectManifest::from_canonical_bytes(&bytes).map_err(|error| error.to_string())?;
    if manifest.kind != root.expected_kind()
        || manifest.logical_identity != root.expected_logical_identity()
        || manifest.payload_digest != root.expected_payload_digest()
    {
        return Err("frequency field root differs from its typed expectation".into());
    }
    Ok(manifest)
}

use super::object_payload::read_payload_partition;
fn validate_field_partition(
    entry: &RecoveredFieldArtifactEntry,
    descriptor: &RecoveredFieldPartitionDescriptor,
    partition: &RecoveredFieldPartition,
) -> Result<(), String> {
    let expected_indices = descriptor.first_source_index
        ..descriptor
            .first_source_index
            .checked_add(descriptor.entity_count)
            .ok_or_else(|| "recovered field partition index range overflow".to_string())?;
    if partition.identity != descriptor.partition
        || partition.source_field != entry.field
        || partition.definition != entry.definition
        || partition.sample != entry.sample
        || !partition
            .source_indices
            .iter()
            .copied()
            .eq(expected_indices)
    {
        return Err("recovered field partition differs from its semantic manifest".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests;
