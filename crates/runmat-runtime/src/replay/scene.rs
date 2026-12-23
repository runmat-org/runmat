use chrono::Utc;
use futures::executor;
use serde::{Deserialize, Serialize};
#[cfg(feature = "plot-core")]
use serde_json::Value;

use crate::replay::limits::ReplayLimits;
use crate::runtime_error::{replay_error, replay_error_with_source, ReplayErrorKind};
use crate::RuntimeError;

const SCENE_SCHEMA_VERSION: u32 = 1;
const SCENE_KIND: &str = "figure-scene";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct FigureScenePayload<T = runmat_plot::event::FigureScene> {
    schema_version: u32,
    kind: String,
    created_at: String,
    figure: T,
}

#[cfg(feature = "plot-core")]
pub fn encode_figure_scene_payload(
    scene: &runmat_plot::event::FigureScene,
) -> Result<Vec<u8>, RuntimeError> {
    encode_figure_scene_payload_with_limits(scene, ReplayLimits::default())
}

#[cfg(feature = "plot-core")]
pub fn encode_figure_scene_payload_with_limits(
    scene: &runmat_plot::event::FigureScene,
    limits: ReplayLimits,
) -> Result<Vec<u8>, RuntimeError> {
    if scene.plots.len() > limits.max_scene_plots {
        return Err(replay_error(
            ReplayErrorKind::ImportRejected,
            format!(
                "figure scene contains {} plots, exceeding limit {}",
                scene.plots.len(),
                limits.max_scene_plots
            ),
        ));
    }
    let payload = FigureScenePayload {
        schema_version: SCENE_SCHEMA_VERSION,
        kind: SCENE_KIND.to_string(),
        created_at: Utc::now().to_rfc3339(),
        figure: scene,
    };
    let encoded = serde_json::to_vec(&payload).map_err(|err| {
        replay_error_with_source(
            ReplayErrorKind::DecodeFailed,
            "failed to encode figure replay payload",
            err,
        )
    })?;
    if encoded.len() > limits.max_scene_payload_bytes {
        return Err(replay_error(
            ReplayErrorKind::PayloadTooLarge,
            format!(
                "figure scene payload is {} bytes, exceeding limit {}",
                encoded.len(),
                limits.max_scene_payload_bytes
            ),
        ));
    }
    Ok(encoded)
}

#[cfg(feature = "plot-core")]
pub fn decode_figure_scene_payload(
    bytes: &[u8],
) -> Result<runmat_plot::event::FigureScene, RuntimeError> {
    decode_figure_scene_payload_with_limits(bytes, ReplayLimits::default())
}

#[cfg(feature = "plot-core")]
pub fn decode_figure_scene_payload_with_limits(
    bytes: &[u8],
    limits: ReplayLimits,
) -> Result<runmat_plot::event::FigureScene, RuntimeError> {
    executor::block_on(decode_figure_scene_payload_with_limits_async(bytes, limits))
}

#[cfg(feature = "plot-core")]
pub async fn decode_figure_scene_payload_async(
    bytes: &[u8],
) -> Result<runmat_plot::event::FigureScene, RuntimeError> {
    decode_figure_scene_payload_with_limits_async(bytes, ReplayLimits::default()).await
}

#[cfg(feature = "plot-core")]
pub async fn decode_figure_scene_payload_with_limits_async(
    bytes: &[u8],
    limits: ReplayLimits,
) -> Result<runmat_plot::event::FigureScene, RuntimeError> {
    if bytes.len() > limits.max_scene_payload_bytes {
        return Err(replay_error(
            ReplayErrorKind::PayloadTooLarge,
            format!(
                "figure scene payload is {} bytes, exceeding limit {}",
                bytes.len(),
                limits.max_scene_payload_bytes
            ),
        ));
    }
    let mut payload_json: Value = serde_json::from_slice(bytes).map_err(|err| {
        replay_error_with_source(
            ReplayErrorKind::DecodeFailed,
            "failed to decode figure replay payload",
            err,
        )
    })?;
    hydrate_scene_data_refs_async(&mut payload_json).await?;
    let payload: FigureScenePayload = serde_json::from_value(payload_json).map_err(|err| {
        replay_error_with_source(
            ReplayErrorKind::DecodeFailed,
            format!("failed to decode hydrated figure replay payload: {err}"),
            err,
        )
    })?;
    if payload.schema_version != SCENE_SCHEMA_VERSION {
        return Err(replay_error(
            ReplayErrorKind::UnsupportedSchema,
            format!(
                "unsupported figure replay schema version {}",
                payload.schema_version
            ),
        ));
    }
    if payload.kind != SCENE_KIND {
        return Err(replay_error(
            ReplayErrorKind::ImportRejected,
            format!("unexpected replay payload kind '{}'", payload.kind),
        ));
    }
    if payload.figure.plots.len() > limits.max_scene_plots {
        return Err(replay_error(
            ReplayErrorKind::ImportRejected,
            format!(
                "figure scene contains {} plots, exceeding limit {}",
                payload.figure.plots.len(),
                limits.max_scene_plots
            ),
        ));
    }
    Ok(payload.figure)
}

#[cfg(feature = "plot-core")]
async fn hydrate_scene_data_refs_async(payload: &mut Value) -> Result<(), RuntimeError> {
    let Some(plots) = payload
        .get_mut("figure")
        .and_then(Value::as_object_mut)
        .and_then(|figure| figure.get_mut("plots"))
        .and_then(Value::as_array_mut)
    else {
        return Ok(());
    };
    for plot in plots.iter_mut() {
        let Some(kind) = plot.get("kind").and_then(Value::as_str) else {
            continue;
        };
        match kind {
            "surface" => {
                hydrate_plot_field_async(plot, "x").await?;
                hydrate_plot_field_async(plot, "y").await?;
                hydrate_plot_field_async(plot, "z").await?;
            }
            "scatter3" => {
                hydrate_plot_field_async(plot, "points").await?;
                hydrate_plot_field_async(plot, "colorsRgba").await?;
                hydrate_plot_field_async(plot, "pointSizes").await?;
            }
            "mesh" => {
                hydrate_plot_field_async(plot, "vertices").await?;
            }
            _ => {}
        }
    }
    Ok(())
}

#[cfg(feature = "plot-core")]
async fn hydrate_plot_field_async(plot: &mut Value, field: &str) -> Result<(), RuntimeError> {
    let Some(obj) = plot.as_object_mut() else {
        return Ok(());
    };
    let Some(value) = obj.get(field).cloned() else {
        return Ok(());
    };
    let Some(data_ref) = parse_data_ref(&value) else {
        return Ok(());
    };
    let payload = read_scene_array_payload_async(&data_ref).await?;
    let target_shape = if data_ref.shape.is_empty() {
        payload.shape.as_slice()
    } else {
        data_ref.shape.as_slice()
    };
    let hydrated = shape_values_to_json(&payload.values.to_f64_vec(), target_shape)?;
    obj.insert(field.to_string(), hydrated);
    Ok(())
}

async fn read_scene_array_payload_async(
    data_ref: &SceneDataRef,
) -> Result<crate::data::DataArrayPayload, RuntimeError> {
    let dataset_root = crate::data::dataset_root(&data_ref.dataset_path);
    match crate::data::read_manifest_async(&dataset_root).await {
        Ok(manifest) => {
            let meta = manifest.arrays.get(&data_ref.array).ok_or_else(|| {
                replay_error(
                    ReplayErrorKind::ImportRejected,
                    format!(
                        "scene dataset '{}' missing array '{}'",
                        data_ref.dataset_path, data_ref.array
                    ),
                )
            })?;
            crate::data::read_array_payload_async(&dataset_root, meta)
                .await
                .map_err(|err| {
                    replay_error(
                        ReplayErrorKind::ImportRejected,
                        format!(
                            "failed reading scene dataset array '{}.{}': {}",
                            data_ref.dataset_path, data_ref.array, err
                        ),
                    )
                })
        }
        Err(manifest_err) => {
            if data_ref.chunks.is_empty() {
                return Err(replay_error(
                    ReplayErrorKind::ImportRejected,
                    format!(
                        "failed to read scene dataset manifest '{}': {}",
                        data_ref.dataset_path, manifest_err
                    ),
                ));
            }
            let dtype = data_ref.dtype.clone().unwrap_or_else(|| "f64".to_string());
            let mut values = crate::data::DataArrayValues::zeros(&dtype, 0).map_err(|error| {
                replay_error(
                    ReplayErrorKind::ImportRejected,
                    format!("invalid scene data dtype '{dtype}': {error}"),
                )
            })?;
            let mut imaginary_values: Option<crate::data::DataArrayValues> = None;
            let mut complex_chunks = None;
            let chunk_payloads = read_scene_chunks_bytes_async(&data_ref.chunks, data_ref)
                .await
                .map_err(|err| {
                    replay_error(
                        ReplayErrorKind::ImportRejected,
                        format!("failed reading scene data chunks: {}", err),
                    )
                })?;
            for (chunk, bytes) in data_ref.chunks.iter().zip(chunk_payloads.into_iter()) {
                let payload: crate::data::DataArrayPayload = serde_json::from_slice(&bytes)
                    .map_err(|err| {
                        replay_error(
                            ReplayErrorKind::ImportRejected,
                            format!(
                                "failed decoding scene data chunk '{}': {}",
                                chunk
                                    .src
                                    .as_deref()
                                    .or(chunk.artifact_id.as_deref())
                                    .unwrap_or("<unknown>"),
                                err
                            ),
                        )
                    })?;
                let payload = payload.normalize_for_dtype(&dtype).map_err(|error| {
                    replay_error(
                        ReplayErrorKind::ImportRejected,
                        format!("scene data chunk has incompatible dtype: {error}"),
                    )
                })?;
                let payload_is_complex = payload.imaginary_values.is_some();
                if complex_chunks
                    .replace(payload_is_complex)
                    .is_some_and(|previous| previous != payload_is_complex)
                {
                    return Err(replay_error(
                        ReplayErrorKind::ImportRejected,
                        "scene data chunks cannot mix real and complex payloads",
                    ));
                }
                if payload_is_complex && imaginary_values.is_none() {
                    imaginary_values = Some(
                        crate::data::DataArrayValues::zeros(&dtype, 0).map_err(|error| {
                            replay_error(
                                ReplayErrorKind::ImportRejected,
                                format!("invalid scene data dtype '{dtype}': {error}"),
                            )
                        })?,
                    );
                }
                for index in 0..payload.values.len() {
                    values.push(payload.values.get(index)?).map_err(|error| {
                        replay_error(
                            ReplayErrorKind::ImportRejected,
                            format!("scene data chunk has incompatible values: {error}"),
                        )
                    })?;
                    if let (Some(source), Some(target)) =
                        (&payload.imaginary_values, &mut imaginary_values)
                    {
                        target.push(source.get(index)?).map_err(|error| {
                            replay_error(
                                ReplayErrorKind::ImportRejected,
                                format!("scene data chunk has incompatible values: {error}"),
                            )
                        })?;
                    }
                }
            }
            Ok(crate::data::DataArrayPayload {
                dtype,
                shape: vec![values.len()],
                values,
                imaginary_values,
            })
        }
    }
}

#[cfg(feature = "plot-core")]
#[cfg(test)]
fn read_scene_chunk_bytes(
    chunk: &SceneDataChunkRef,
    data_ref: &SceneDataRef,
) -> std::io::Result<Vec<u8>> {
    let chunks = vec![chunk.clone()];
    let mut batch = executor::block_on(read_scene_chunks_bytes_async(&chunks, data_ref))?;
    batch
        .pop()
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::NotFound, "scene chunk missing"))
}

async fn read_scene_chunks_bytes_async(
    chunks: &[SceneDataChunkRef],
    data_ref: &SceneDataRef,
) -> std::io::Result<Vec<Vec<u8>>> {
    let per_chunk_candidates = chunks
        .iter()
        .map(|chunk| build_scene_chunk_candidates(chunk, data_ref))
        .collect::<std::io::Result<Vec<_>>>()?;

    let mut unique_paths = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for candidates in &per_chunk_candidates {
        for candidate in candidates {
            if seen.insert(candidate.clone()) {
                unique_paths.push(candidate.clone());
            }
        }
    }

    let request_paths = unique_paths
        .iter()
        .map(std::path::PathBuf::from)
        .collect::<Vec<_>>();
    let batch = runmat_filesystem::read_many_async(&request_paths).await?;
    let mut resolved = std::collections::HashMap::new();
    let mut failures = std::collections::HashMap::new();
    for (index, entry) in batch.into_iter().enumerate() {
        if let Some(path) = unique_paths.get(index) {
            let error = entry.error().map(|value| value.to_string());
            resolved.insert(path.clone(), entry.into_bytes());
            failures.insert(path.clone(), error);
        }
    }

    let mut out = Vec::with_capacity(chunks.len());
    for (chunk, candidates) in chunks.iter().zip(per_chunk_candidates.into_iter()) {
        let mut found = None;
        for candidate in &candidates {
            if let Some(Some(bytes)) = resolved.get(candidate) {
                found = Some(bytes.clone());
                break;
            }
        }
        let bytes = found.ok_or_else(|| {
            let attempted = candidates.join(", ");
            let failure_details = candidates
                .iter()
                .filter_map(|candidate| {
                    failures
                        .get(candidate)
                        .and_then(|value| value.as_ref())
                        .map(|err| format!("{candidate} => {err}"))
                })
                .collect::<Vec<_>>()
                .join(" | ");
            std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!(
                    "unable to resolve scene chunk from refs {} (attempted: {}){}",
                    chunk
                        .src
                        .as_deref()
                        .or(chunk.artifact_id.as_deref())
                        .unwrap_or("<unknown>"),
                    attempted,
                    if failure_details.is_empty() {
                        String::new()
                    } else {
                        format!("; failures: {failure_details}")
                    }
                ),
            )
        })?;
        out.push(bytes);
    }
    Ok(out)
}

fn build_scene_chunk_candidates(
    chunk: &SceneDataChunkRef,
    data_ref: &SceneDataRef,
) -> std::io::Result<Vec<String>> {
    let mut base_paths: Vec<String> = Vec::new();
    if let Some(src) = &chunk.src {
        let normalized = src.trim();
        if !normalized.is_empty() {
            base_paths.push(normalized.to_string());
        }
    }
    if let Some(artifact_id) = &chunk.artifact_id {
        let artifact_root = artifact_root_from_dataset_path(&data_ref.dataset_path);
        base_paths.extend(chunk_paths_from_artifact_id(
            artifact_id,
            data_ref.dtype.as_deref(),
            artifact_root.as_deref(),
        ));
    }
    if base_paths.is_empty() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "empty scene chunk reference",
        ));
    }

    let mut candidates: Vec<String> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut push = |candidate: String| {
        if candidate.is_empty() {
            return;
        }
        if seen.insert(candidate.clone()) {
            candidates.push(candidate);
        }
    };

    for base in &base_paths {
        let normalized = normalize_scene_chunk_ref(base);
        push(normalized.clone());
        if !normalized.starts_with('/') {
            push(format!("/{normalized}"));
        }
    }

    Ok(candidates)
}

fn chunk_paths_from_artifact_id(
    artifact_id: &str,
    dtype: Option<&str>,
    artifact_root: Option<&str>,
) -> Vec<String> {
    let Some(hash_hex) = artifact_id.strip_prefix("sha256:") else {
        return Vec::new();
    };
    if hash_hex.len() < 2 {
        return Vec::new();
    }
    let prefix = &hash_hex[..2];
    let mut suffixes = Vec::new();
    match dtype {
        Some("f32") => {
            suffixes.push("f32.chunk.json");
            suffixes.push("f64.chunk.json");
        }
        _ => {
            suffixes.push("f64.chunk.json");
            suffixes.push("f32.chunk.json");
        }
    }
    suffixes.push("chunk.json");
    suffixes.push("json");
    suffixes.push("bin");
    let root = normalize_scene_artifact_root(artifact_root.unwrap_or(".artifacts"));
    suffixes
        .into_iter()
        .map(|suffix| format!("{root}/objects/{prefix}/{hash_hex}.{suffix}"))
        .collect()
}

fn artifact_root_from_dataset_path(dataset_path: &str) -> Option<String> {
    let normalized = normalize_scene_chunk_ref(dataset_path);
    let marker = "/datasets/";
    let idx = normalized.find(marker)?;
    if idx == 0 {
        return None;
    }
    Some(normalized[..idx].to_string())
}

fn normalize_scene_artifact_root(root: &str) -> String {
    let normalized = normalize_scene_chunk_ref(root);
    if normalized.is_empty() {
        return ".artifacts".to_string();
    }
    normalized.trim_end_matches('/').to_string()
}

fn normalize_scene_chunk_ref(path: &str) -> String {
    let normalized = path.trim().replace('\\', "/");
    let collapsed = normalized
        .split('/')
        .filter(|segment| !segment.is_empty() && *segment != ".")
        .collect::<Vec<_>>()
        .join("/");
    collapsed
        .trim_start_matches("./")
        .trim_start_matches('/')
        .to_string()
}

#[cfg(feature = "plot-core")]
fn shape_values_to_json(values: &[f64], shape: &[usize]) -> Result<Value, RuntimeError> {
    if shape.is_empty() {
        return Ok(Value::from(values.first().copied().unwrap_or(0.0)));
    }
    if shape.len() == 1 {
        return Ok(Value::Array(
            values.iter().copied().map(Value::from).collect(),
        ));
    }
    if shape.len() == 2 {
        let rows = shape[0];
        let cols = shape[1];
        if rows * cols != values.len() {
            return Err(replay_error(
                ReplayErrorKind::ImportRejected,
                format!(
                    "scene dataset shape mismatch: {:?} has {} values",
                    shape,
                    values.len()
                ),
            ));
        }
        let mut matrix = Vec::with_capacity(rows);
        for r in 0..rows {
            let mut row = Vec::with_capacity(cols);
            for c in 0..cols {
                let idx = r + c * rows;
                row.push(Value::from(values[idx]));
            }
            matrix.push(Value::Array(row));
        }
        return Ok(Value::Array(matrix));
    }
    Err(replay_error(
        ReplayErrorKind::ImportRejected,
        format!("unsupported scene ref rank {}", shape.len()),
    ))
}

#[cfg(feature = "plot-core")]
struct SceneDataRef {
    dataset_path: String,
    array: String,
    shape: Vec<usize>,
    dtype: Option<String>,
    chunks: Vec<SceneDataChunkRef>,
}

#[derive(Clone, Debug)]
struct SceneDataChunkRef {
    src: Option<String>,
    artifact_id: Option<String>,
}

#[cfg(feature = "plot-core")]
fn parse_data_ref(value: &Value) -> Option<SceneDataRef> {
    let obj = value.as_object()?;
    let ref_kind = obj.get("refKind")?.as_str()?;
    if ref_kind != "runmat-data-array-v1" {
        return None;
    }
    let dataset_path = obj.get("datasetPath")?.as_str()?.to_string();
    let array = obj.get("array")?.as_str()?.to_string();
    let shape = obj
        .get("shape")
        .and_then(Value::as_array)
        .map(|dims| {
            dims.iter()
                .filter_map(Value::as_u64)
                .map(|dim| dim as usize)
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let dtype = obj
        .get("dtype")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    let chunks = obj
        .get("chunks")
        .and_then(Value::as_array)
        .map(|entries| {
            entries
                .iter()
                .filter_map(|entry| {
                    let obj = entry.as_object()?;
                    let src = obj
                        .get("src")
                        .and_then(Value::as_str)
                        .map(ToOwned::to_owned);
                    let artifact_id = obj
                        .get("artifactId")
                        .and_then(Value::as_str)
                        .map(ToOwned::to_owned);
                    if src.is_none() && artifact_id.is_none() {
                        return None;
                    }
                    Some(SceneDataChunkRef { src, artifact_id })
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    Some(SceneDataRef {
        dataset_path,
        array,
        shape,
        dtype,
        chunks,
    })
}

#[cfg(test)]
mod tests;
