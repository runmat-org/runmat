//! The bounded reader against files written by the HDF5 library itself.
#![cfg(not(target_arch = "wasm32"))]
use super::*;
use hdf5::types::{FixedAscii, VarLenAscii, VarLenUnicode};

fn write(latest: bool) -> Vec<u8> {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.h5");
    {
        let mut builder = hdf5::File::with_options();
        if latest {
            builder.with_fapl(|fapl| fapl.libver_latest());
        }
        // Close-on-exec, like every libhdf5 open: a program a concurrent test
        // starts must not inherit this file's descriptor and lock.
        let file = super::super::hdf5_descriptors::with_close_on_exec(&path, |path| {
            builder.create(path)
        })
        .unwrap();
        file.new_attr::<VarLenUnicode>()
            .create("model_config")
            .unwrap()
            .write_scalar(
                &"{\"class_name\": \"Model\", \"é\": 1}"
                    .parse::<VarLenUnicode>()
                    .unwrap(),
            )
            .unwrap();
        file.new_attr::<FixedAscii<16>>()
            .create("backend")
            .unwrap()
            .write_scalar(&FixedAscii::<16>::from_ascii("tensorflow").unwrap())
            .unwrap();
        let weights = file.create_group("model_weights").unwrap();
        weights
            .new_attr::<VarLenAscii>()
            .shape([2])
            .create("layer_names")
            .unwrap()
            .write_raw(&[
                VarLenAscii::from_ascii("dense_1").unwrap(),
                VarLenAscii::from_ascii("flatten_1").unwrap(),
            ])
            .unwrap();
        let layer = weights.create_group("dense_1").unwrap();
        layer
            .new_dataset::<f32>()
            .shape([2, 3])
            .create("kernel:0")
            .unwrap()
            .write_raw(&[1.0f32, 2., 3., 4., 5., 6.])
            .unwrap();
        layer
            .new_dataset::<f64>()
            .shape([3])
            .create("bias:0")
            .unwrap()
            .write_raw(&[0.5f64, -0.0, 7.25])
            .unwrap();
        weights.create_group("flatten_1").unwrap();
    }
    std::fs::read(&path).unwrap()
}

#[test]
fn bounded_reader_reads_library_written_variable_and_fixed_text_groups_and_weights() {
    for latest in [false, true] {
        let archive = Archive::from_bytes(write(latest)).unwrap();
        let root = archive.root().unwrap();
        let mut names = root.attribute_names().unwrap();
        names.sort();
        assert_eq!(names, ["backend", "model_config"]);
        assert_eq!(
            String::from_utf8(root.scalar_text("model_config", 1024).unwrap()).unwrap(),
            "{\"class_name\": \"Model\", \"é\": 1}"
        );
        assert_eq!(root.scalar_text("backend", 32).unwrap(), b"tensorflow");
        // The declared variable length is checked against the limit before reading.
        assert!(matches!(
            root.scalar_text("model_config", 8),
            Err(Error::Invalid(_))
        ));
        assert_eq!(root.links().unwrap(), ["model_weights"]);
        let weights = root.group("model_weights").unwrap();
        assert_eq!(
            weights.names("layer_names", 4).unwrap(),
            ["dense_1", "flatten_1"]
        );
        assert!(weights.names("layer_names", 1).is_err());
        let mut links = weights.links().unwrap();
        links.sort();
        assert_eq!(links, ["dense_1", "flatten_1"]);
        let layer = weights.group("dense_1").unwrap();
        let kernel = layer.floating("kernel:0", &[2, 3]).unwrap();
        assert_eq!(kernel.class, FloatClass::Single);
        let Words::Single(words) = kernel.read().unwrap() else {
            panic!("single")
        };
        assert_eq!(words, [1.0, 2., 3., 4., 5., 6.]);
        let Words::Double(bias) = layer.floating("bias:0", &[3]).unwrap().read().unwrap() else {
            panic!("double")
        };
        assert_eq!(bias[0], 0.5);
        assert_eq!(bias[1].to_bits(), (-0.0f64).to_bits());
        assert!(layer.floating("kernel:0", &[3, 2]).is_err());
        assert!(weights.group("missing").is_err());
    }
}

#[test]
fn bounded_reader_rejects_truncated_and_foreign_files() {
    let bytes = write(false);
    assert!(Archive::from_bytes(b"not an hdf5 file".to_vec()).is_err());
    for cut in [16usize, 200, bytes.len() / 2] {
        let truncated = bytes[..cut].to_vec();
        let outcome = Archive::from_bytes(truncated).and_then(|archive| {
            let root = archive.root()?;
            root.scalar_text("model_config", 1024)?;
            let weights = root.group("model_weights")?;
            weights
                .group("dense_1")?
                .floating("kernel:0", &[2, 3])?
                .read()?;
            Ok(())
        });
        assert!(outcome.is_err(), "truncated at {cut}");
    }
}
