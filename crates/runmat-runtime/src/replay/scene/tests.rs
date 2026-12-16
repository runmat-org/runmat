use super::*;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

struct CurrentDirGuard {
    previous: PathBuf,
}

impl CurrentDirGuard {
    fn change_to(path: &Path) -> Self {
        let previous = runmat_filesystem::current_dir().expect("current dir");
        runmat_filesystem::set_current_dir(path).expect("set cwd");
        Self { previous }
    }
}

impl Drop for CurrentDirGuard {
    fn drop(&mut self) {
        runmat_filesystem::set_current_dir(&self.previous).expect("restore current directory");
    }
}

#[cfg(feature = "plot-core")]
fn write_scene_dataset(root_path: &str, arrays: &[(&str, Vec<f64>)]) -> Result<(), RuntimeError> {
    let root = crate::data::dataset_root(root_path);
    let mut manifest = crate::data::DataManifest {
        schema_version: 1,
        format: "runmat-data-scene-v1".to_string(),
        dataset_id: "scene_ds".to_string(),
        name: None,
        created_at: crate::data::now_rfc3339(),
        updated_at: crate::data::now_rfc3339(),
        arrays: BTreeMap::new(),
        attrs: BTreeMap::new(),
        txn_sequence: 0,
    };
    for (array_name, values) in arrays {
        let payload = crate::data::DataArrayPayload {
            dtype: "f64".to_string(),
            shape: vec![values.len()],
            values: crate::data::DataArrayValues::F64(values.clone()),
            imaginary_values: None,
        };
        let chunk = vec![std::cmp::max(1usize, values.len())];
        let (payload_path, chunk_index_path) = futures::executor::block_on(
            crate::data::write_array_payload_async(&root, array_name, &payload, &chunk),
        )?;
        let data_path = payload_path
            .strip_prefix(&root)
            .map_err(|err| replay_error(ReplayErrorKind::ImportRejected, err.to_string()))?
            .to_string_lossy()
            .to_string();
        let chunk_index_rel = chunk_index_path
            .strip_prefix(&root)
            .map_err(|err| replay_error(ReplayErrorKind::ImportRejected, err.to_string()))?
            .to_string_lossy()
            .to_string();
        manifest.arrays.insert(
            (*array_name).to_string(),
            crate::data::DataArrayMeta {
                dtype: "f64".to_string(),
                shape: vec![values.len()],
                chunk_shape: chunk,
                order: "column_major".to_string(),
                codec: "none".to_string(),
                chunk_index_path: Some(chunk_index_rel),
                data_path,
            },
        );
    }
    futures::executor::block_on(crate::data::write_manifest_async(&root, &manifest))?;
    Ok(())
}

#[cfg(feature = "plot-core")]
fn published_scene_chunk(dataset: &Path, array: &str) -> PathBuf {
    let manifest = futures::executor::block_on(crate::data::read_manifest_async(dataset))
        .expect("read published scene manifest");
    let index_path = manifest.arrays[array]
        .chunk_index_path
        .as_ref()
        .expect("published array has a chunk index");
    let bytes =
        futures::executor::block_on(runmat_filesystem::read_async(dataset.join(index_path)))
            .expect("read published chunk index");
    let index: crate::data::DataChunkIndex =
        serde_json::from_slice(&bytes).expect("decode published chunk index");
    assert_eq!(index.chunks.len(), 1, "fixture writes one complete chunk");
    dataset.join(&index.chunks[0].data_path)
}

#[cfg(feature = "plot-core")]
fn make_surface_ref_payload(dataset_path: &str) -> Vec<u8> {
    let surface = runmat_plot::plots::SurfacePlot::new(
        vec![0.0, 1.0],
        vec![0.0, 1.0],
        vec![vec![0.0, 1.0], vec![1.0, 2.0]],
    )
    .expect("surface");
    let mut figure = runmat_plot::plots::Figure::new();
    figure.add_surface_plot(surface);
    let scene = runmat_plot::event::FigureScene::capture(&figure);

    let mut payload = serde_json::to_value(FigureScenePayload {
        schema_version: SCENE_SCHEMA_VERSION,
        kind: SCENE_KIND.to_string(),
        created_at: "2026-01-01T00:00:00Z".to_string(),
        figure: scene,
    })
    .expect("serialize payload");

    let plot = payload["figure"]["plots"]
        .as_array_mut()
        .and_then(|plots| plots.get_mut(0))
        .expect("first plot");
    plot["x"] = serde_json::json!({
        "refKind": "runmat-data-array-v1",
        "datasetPath": dataset_path,
        "array": "x",
        "shape": [2]
    });
    plot["y"] = serde_json::json!({
        "refKind": "runmat-data-array-v1",
        "datasetPath": dataset_path,
        "array": "y",
        "shape": [2]
    });
    plot["z"] = serde_json::json!({
        "refKind": "runmat-data-array-v1",
        "datasetPath": dataset_path,
        "array": "z",
        "shape": [2, 2]
    });
    serde_json::to_vec(&payload).expect("payload bytes")
}

#[cfg(feature = "plot-core")]
#[test]
fn scene_schema_mismatch_rejects() {
    let scene = runmat_plot::event::FigureScene::capture(&runmat_plot::plots::Figure::new());
    let mut payload = serde_json::to_value(FigureScenePayload {
        schema_version: SCENE_SCHEMA_VERSION,
        kind: SCENE_KIND.to_string(),
        created_at: "2026-01-01T00:00:00Z".to_string(),
        figure: scene,
    })
    .expect("serialize payload");
    payload["schemaVersion"] = serde_json::json!(99u32);
    let bytes = serde_json::to_vec(&payload).expect("serialize bytes");

    let err = decode_figure_scene_payload_with_limits(&bytes, ReplayLimits::default())
        .expect_err("expected schema rejection");
    assert_eq!(
        err.identifier(),
        Some(ReplayErrorKind::UnsupportedSchema.identifier())
    );
}

#[cfg(feature = "plot-core")]
#[test]
fn scene_payload_too_large_rejects() {
    let scene = runmat_plot::event::FigureScene::capture(&runmat_plot::plots::Figure::new());
    let err = encode_figure_scene_payload_with_limits(
        &scene,
        ReplayLimits {
            max_scene_payload_bytes: 1,
            ..ReplayLimits::default()
        },
    )
    .expect_err("expected encode payload rejection");
    assert_eq!(
        err.identifier(),
        Some(ReplayErrorKind::PayloadTooLarge.identifier())
    );

    let bytes = encode_figure_scene_payload_with_limits(
        &scene,
        ReplayLimits {
            max_scene_payload_bytes: 1024,
            ..ReplayLimits::default()
        },
    )
    .expect("encode scene");
    let err = decode_figure_scene_payload_with_limits(
        &bytes,
        ReplayLimits {
            max_scene_payload_bytes: 1,
            ..ReplayLimits::default()
        },
    )
    .expect_err("expected payload rejection");
    assert_eq!(
        err.identifier(),
        Some(ReplayErrorKind::PayloadTooLarge.identifier())
    );
}

#[cfg(feature = "plot-core")]
#[test]
fn scene_data_refs_hydrate_via_runtime_data_store() {
    let root = std::env::temp_dir().join(format!(
        "runmat_scene_ref_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("unix epoch")
            .as_nanos()
    ));
    futures::executor::block_on(runmat_filesystem::create_dir_all_async(&root))
        .expect("create temp root");
    let dataset_path = root.join("surface_values.data");
    let dataset_str = dataset_path.to_string_lossy().to_string();
    write_scene_dataset(
        &dataset_str,
        &[
            ("x", vec![0.0, 1.0]),
            ("y", vec![0.0, 1.0]),
            ("z", vec![0.0, 1.0, 1.0, 2.0]),
        ],
    )
    .expect("write scene dataset");

    let bytes = make_surface_ref_payload(&dataset_str);
    let hydrated = decode_figure_scene_payload_with_limits(&bytes, ReplayLimits::default())
        .expect("decode with hydrated refs");
    match hydrated.plots.first() {
        Some(runmat_plot::event::ScenePlot::Surface { x, y, z, .. }) => {
            assert_eq!(x, &vec![0.0, 1.0]);
            assert_eq!(y, &vec![0.0, 1.0]);
            assert_eq!(z, &vec![vec![0.0, 1.0], vec![1.0, 2.0]]);
        }
        other => panic!("unexpected hydrated plot: {other:?}"),
    }
}

#[cfg(feature = "plot-core")]
#[test]
fn scene_data_refs_missing_chunk_rejects_import() {
    let root = std::env::temp_dir().join(format!(
        "runmat_scene_ref_missing_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("unix epoch")
            .as_nanos()
    ));
    futures::executor::block_on(runmat_filesystem::create_dir_all_async(&root))
        .expect("create temp root");
    let dataset_path = root.join("surface_values.data");
    let dataset_str = dataset_path.to_string_lossy().to_string();
    write_scene_dataset(
        &dataset_str,
        &[
            ("x", vec![0.0, 1.0]),
            ("y", vec![0.0, 1.0]),
            ("z", vec![0.0, 1.0, 1.0, 2.0]),
        ],
    )
    .expect("write scene dataset");
    let missing_chunk = published_scene_chunk(&dataset_path, "z");
    futures::executor::block_on(runmat_filesystem::remove_file_async(&missing_chunk))
        .expect("remove z chunk");
    let bytes = make_surface_ref_payload(&dataset_str);
    let err = decode_figure_scene_payload_with_limits(&bytes, ReplayLimits::default())
        .expect_err("expected import rejection");
    assert_eq!(
        err.identifier(),
        Some(ReplayErrorKind::ImportRejected.identifier())
    );
}

#[cfg(feature = "plot-core")]
#[test]
fn scene_data_refs_corrupt_chunk_rejects_import() {
    let root = std::env::temp_dir().join(format!(
        "runmat_scene_ref_corrupt_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("unix epoch")
            .as_nanos()
    ));
    futures::executor::block_on(runmat_filesystem::create_dir_all_async(&root))
        .expect("create temp root");
    let dataset_path = root.join("surface_values.data");
    let dataset_str = dataset_path.to_string_lossy().to_string();
    write_scene_dataset(
        &dataset_str,
        &[
            ("x", vec![0.0, 1.0]),
            ("y", vec![0.0, 1.0]),
            ("z", vec![0.0, 1.0, 1.0, 2.0]),
        ],
    )
    .expect("write scene dataset");
    let corrupt_chunk = published_scene_chunk(&dataset_path, "z");
    futures::executor::block_on(runmat_filesystem::write_async(&corrupt_chunk, b"not-json"))
        .expect("corrupt z chunk");
    let bytes = make_surface_ref_payload(&dataset_str);
    let err = decode_figure_scene_payload_with_limits(&bytes, ReplayLimits::default())
        .expect_err("expected import rejection");
    assert_eq!(
        err.identifier(),
        Some(ReplayErrorKind::ImportRejected.identifier())
    );
}

#[cfg(feature = "plot-core")]
#[test]
fn scene_data_refs_chunk_fallback_without_manifest_succeeds() {
    let root = std::env::temp_dir().join(format!(
        "runmat_scene_ref_chunk_fallback_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("unix epoch")
            .as_nanos()
    ));
    futures::executor::block_on(runmat_filesystem::create_dir_all_async(&root))
        .expect("create temp root");

    let chunk_path = root.join("z_chunk.json");
    let chunk_payload = serde_json::json!({
        "dtype": "f64",
        "shape": [4],
        "values": [0.0, 1.0, 1.0, 2.0]
    });
    futures::executor::block_on(runmat_filesystem::write_async(
        &chunk_path,
        serde_json::to_vec(&chunk_payload).expect("chunk json"),
    ))
    .expect("write chunk");

    let mut payload = serde_json::from_slice::<serde_json::Value>(&make_surface_ref_payload(
        ".artifacts/datasets/missing",
    ))
    .expect("payload json");
    let plot = payload["figure"]["plots"]
        .as_array_mut()
        .and_then(|plots| plots.get_mut(0))
        .expect("first plot");
    plot["z"] = serde_json::json!({
        "refKind": "runmat-data-array-v1",
        "datasetPath": ".artifacts/datasets/missing",
        "array": "z",
        "shape": [2, 2],
        "dtype": "f64",
        "chunks": [
            { "src": chunk_path.to_string_lossy() }
        ]
    });
    plot["x"] = serde_json::json!([0.0, 1.0]);
    plot["y"] = serde_json::json!([0.0, 1.0]);

    let bytes = serde_json::to_vec(&payload).expect("payload bytes");
    let hydrated = decode_figure_scene_payload_with_limits(&bytes, ReplayLimits::default())
        .expect("decode with chunk fallback");
    match hydrated.plots.first() {
        Some(runmat_plot::event::ScenePlot::Surface { z, .. }) => {
            assert_eq!(z, &vec![vec![0.0, 1.0], vec![1.0, 2.0]]);
        }
        other => panic!("unexpected hydrated plot: {other:?}"),
    }
}

#[cfg(feature = "plot-core")]
#[test]
fn scene_chunk_reader_resolves_provider_relative_paths() {
    let _fs_lock = runmat_filesystem::provider_override_lock();
    let root = std::env::temp_dir().join(format!(
        "runmat_scene_relpath_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("unix epoch")
            .as_nanos()
    ));
    let chunk_rel = ".artifacts/objects/ab/test_chunk.f64.chunk.json";
    let chunk_path = root.join(chunk_rel);
    futures::executor::block_on(runmat_filesystem::create_dir_all_async(
        chunk_path.parent().expect("chunk parent"),
    ))
    .expect("create chunk dir");
    futures::executor::block_on(runmat_filesystem::write_async(
        &chunk_path,
        b"{\"values\":[1,2,3]}",
    ))
    .expect("write chunk");

    let _cwd = CurrentDirGuard::change_to(&root);
    let chunk = SceneDataChunkRef {
        src: Some(".artifacts/objects/ab/test_chunk.f64.chunk.json".to_string()),
        artifact_id: None,
    };
    let data_ref = SceneDataRef {
        dataset_path: ".artifacts/datasets/unused".to_string(),
        array: "values".to_string(),
        shape: vec![3],
        dtype: Some("f64".to_string()),
        chunks: vec![chunk.clone()],
    };
    let bytes = read_scene_chunk_bytes(&chunk, &data_ref).expect("read chunk via relative path");
    assert_eq!(bytes, b"{\"values\":[1,2,3]}");
}

#[cfg(feature = "plot-core")]
#[test]
fn scene_chunk_paths_from_artifact_id_includes_expected_candidates() {
    let hash_hex = "7af8faff9e5fe6ba87fec8e4ce6d79dca7f29bbee9f9809a36119346b411ee36";
    let candidates = chunk_paths_from_artifact_id(
        &format!("sha256:{hash_hex}"),
        Some("f64"),
        Some(".artifacts"),
    );
    assert!(candidates.iter().any(|path| {
            path == ".artifacts/objects/7a/7af8faff9e5fe6ba87fec8e4ce6d79dca7f29bbee9f9809a36119346b411ee36.f64.chunk.json"
        }));
}

#[cfg(feature = "plot-core")]
#[test]
fn scene_chunk_paths_from_artifact_id_uses_dataset_artifact_root() {
    let hash_hex = "7af8faff9e5fe6ba87fec8e4ce6d79dca7f29bbee9f9809a36119346b411ee36";
    let candidates = chunk_paths_from_artifact_id(
        &format!("sha256:{hash_hex}"),
        Some("f64"),
        Some("custom-artifacts"),
    );
    assert!(candidates
            .iter()
            .any(|path| path == "custom-artifacts/objects/7a/7af8faff9e5fe6ba87fec8e4ce6d79dca7f29bbee9f9809a36119346b411ee36.f64.chunk.json"));
}

#[cfg(feature = "plot-core")]
#[test]
fn scene_chunk_candidates_include_dot_slash_artifact_prefix() {
    let chunk = SceneDataChunkRef {
            src: Some(
                ".artifacts/objects/6a/6ac838c06809d12de7c81db7dbf1f17a7fcf7cb21d30a7288f5ad71d3a5b520d.f64.chunk.json"
                    .to_string(),
            ),
            artifact_id: None,
        };
    let data_ref = SceneDataRef {
        dataset_path: ".artifacts/datasets/unused".to_string(),
        array: "values".to_string(),
        shape: vec![1],
        dtype: Some("f64".to_string()),
        chunks: vec![chunk.clone()],
    };
    let candidates = build_scene_chunk_candidates(&chunk, &data_ref).expect("chunk candidates");
    assert!(candidates
            .iter()
            .any(|path| path == ".artifacts/objects/6a/6ac838c06809d12de7c81db7dbf1f17a7fcf7cb21d30a7288f5ad71d3a5b520d.f64.chunk.json"));
    assert!(candidates
            .iter()
            .any(|path| path == "/.artifacts/objects/6a/6ac838c06809d12de7c81db7dbf1f17a7fcf7cb21d30a7288f5ad71d3a5b520d.f64.chunk.json"));
}

#[cfg(feature = "plot-core")]
#[test]
fn scene_switch_decode_distinguishes_runs() {
    let root = std::env::temp_dir().join(format!(
        "runmat_scene_switch_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("unix epoch")
            .as_nanos()
    ));
    futures::executor::block_on(runmat_filesystem::create_dir_all_async(&root))
        .expect("create temp root");
    let dataset_a = root.join("surface_a.data");
    let dataset_b = root.join("surface_b.data");
    let dataset_a_str = dataset_a.to_string_lossy().to_string();
    let dataset_b_str = dataset_b.to_string_lossy().to_string();
    write_scene_dataset(
        &dataset_a_str,
        &[
            ("x", vec![0.0, 1.0]),
            ("y", vec![0.0, 1.0]),
            ("z", vec![0.0, 1.0, 1.0, 2.0]),
        ],
    )
    .expect("write dataset a");
    write_scene_dataset(
        &dataset_b_str,
        &[
            ("x", vec![0.0, 1.0]),
            ("y", vec![0.0, 1.0]),
            ("z", vec![2.0, 3.0, 3.0, 4.0]),
        ],
    )
    .expect("write dataset b");

    let bytes_a = make_surface_ref_payload(&dataset_a_str);
    let bytes_b = make_surface_ref_payload(&dataset_b_str);
    let scene_a = decode_figure_scene_payload_with_limits(&bytes_a, ReplayLimits::default())
        .expect("decode scene a");
    let scene_b = decode_figure_scene_payload_with_limits(&bytes_b, ReplayLimits::default())
        .expect("decode scene b");

    let z_a = match scene_a.plots.first() {
        Some(runmat_plot::event::ScenePlot::Surface { z, .. }) => z.clone(),
        other => panic!("unexpected scene a plot: {other:?}"),
    };
    let z_b = match scene_b.plots.first() {
        Some(runmat_plot::event::ScenePlot::Surface { z, .. }) => z.clone(),
        other => panic!("unexpected scene b plot: {other:?}"),
    };
    assert_ne!(z_a, z_b);
}

#[cfg(feature = "plot-core")]
#[test]
#[ignore = "benchmark sanity check"]
fn bench_scene_ref_hydration_large_surface() {
    let root = std::env::temp_dir().join(format!(
        "runmat_scene_bench_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("unix epoch")
            .as_nanos()
    ));
    futures::executor::block_on(runmat_filesystem::create_dir_all_async(&root))
        .expect("create temp root");
    let dataset_path = root.join("surface_bench.data");
    let dataset_str = dataset_path.to_string_lossy().to_string();
    let n = 512usize;
    let x = (0..n).map(|i| i as f64).collect::<Vec<_>>();
    let y = (0..n).map(|i| i as f64).collect::<Vec<_>>();
    let mut z = Vec::with_capacity(n * n);
    for row in 0..n {
        for col in 0..n {
            z.push((row as f64 * 0.01).sin() + (col as f64 * 0.01).cos());
        }
    }
    write_scene_dataset(&dataset_str, &[("x", x), ("y", y), ("z", z)])
        .expect("write bench dataset");
    let mut payload =
        serde_json::from_slice::<serde_json::Value>(&make_surface_ref_payload(&dataset_str))
            .expect("bench payload json");
    let plot = payload["figure"]["plots"]
        .as_array_mut()
        .and_then(|plots| plots.get_mut(0))
        .expect("bench plot");
    plot["x"]["shape"] = serde_json::json!([n]);
    plot["y"]["shape"] = serde_json::json!([n]);
    plot["z"]["shape"] = serde_json::json!([n, n]);
    let bytes = serde_json::to_vec(&payload).expect("bench payload bytes");
    let start = Instant::now();
    let _scene = decode_figure_scene_payload_with_limits(&bytes, ReplayLimits::default())
        .expect("decode bench scene");
    let elapsed = start.elapsed();
    eprintln!(
        "scene bench: {}x{} surface decode+hydrate took {} ms",
        n,
        n,
        elapsed.as_millis()
    );
}
