//! Admit inline legacy HDF5 metadata without reading VLEN strings.
use super::{
    network::{archive_error, model_error, open_archive},
    *,
};
use crate::builtins::io::hdf5::local_archive::{Archive, Group};
use serde_json::Value as Json;

const MAX_IDENTITY_BYTES: usize = 32;

pub(super) struct Source {
    pub(super) document: Json,
    pub(super) loss: Option<Output>,
    archive: Option<Archive>,
    inline_weights: bool,
}

impl Source {
    pub(super) fn inline_weights(
        &self,
        function: &'static str,
    ) -> BuiltinResult<Option<Group<'_>>> {
        if !self.inline_weights {
            return Ok(None);
        }
        let archive = self
            .archive
            .as_ref()
            .expect("inline weights belong to the opened model");
        archive
            .root()
            .and_then(|group| group.group("model_weights"))
            .map(Some)
            .map_err(|error| archive_error(function, "model_weights", error))
    }

    pub(super) fn check(&self, function: &'static str) -> BuiltinResult<()> {
        if let Some(archive) = &self.archive {
            archive
                .check()
                .map_err(|error| archive_error(function, "Keras model", error))?;
        }
        Ok(())
    }
}

pub(super) async fn read(
    filename: &str,
    runtime: Option<&RuntimeContext>,
    function: &'static str,
) -> BuiltinResult<Source> {
    if !is_hdf5(filename) {
        require_json(filename, function)?;
        let bytes = read_json(filename, runtime, function).await?;
        cancellation(runtime, function)?;
        return Ok(Source {
            document: json::decode(&bytes).map_err(|error| model_error(function, error))?,
            loss: None,
            archive: None,
            inline_weights: false,
        });
    }
    cancellation(runtime, function)?;
    let archive = open_archive(filename, runtime, function)?;
    let (document, loss, inline_weights) = {
        let root = archive
            .root()
            .map_err(|error| archive_error(function, "Keras model", error))?;
        let attributes = root
            .attribute_names()
            .map_err(|error| archive_error(function, "Keras model", error))?;
        let required = |name: &str, limit: usize| {
            if !attributes.iter().any(|value| value == name) {
                return Err(invalid_for(
                    function,
                    format!("HDF5 model is missing {name}"),
                ));
            }
            root.fixed_scalar_bytes(name, limit)
                .map_err(|error| archive_error(function, name, error))
        };
        let bytes = required("model_config", MAX_CONFIG_BYTES)?;
        let mut document = json::decode(&bytes).map_err(|error| model_error(function, error))?;
        let fields = document
            .as_object_mut()
            .ok_or_else(|| invalid_for(function, "HDF5 model_config must contain an object"))?;
        if fields.len() != 2 || !fields.contains_key("class_name") || !fields.contains_key("config")
        {
            return Err(invalid_for(
                function,
                "HDF5 model_config must contain class_name and config",
            ));
        }
        for name in ["keras_version", "backend"] {
            let bytes = required(name, MAX_IDENTITY_BYTES)?;
            let value = String::from_utf8(bytes)
                .map_err(|_| invalid_for(function, format!("HDF5 {name} must be UTF-8")))?;
            fields.insert(name.into(), value.into());
        }
        let loss = if attributes.iter().any(|name| name == "training_config") {
            read_loss(&required("training_config", MAX_CONFIG_BYTES)?, function)?
        } else {
            None
        };
        let children = root
            .links()
            .map_err(|error| archive_error(function, "Keras model root", error))?;
        if children
            .iter()
            .any(|name| !matches!(name.as_str(), "model_weights" | "optimizer_weights"))
        {
            return Err(unsupported_for(
                function,
                "unexpected member in the legacy HDF5 model root",
            ));
        }
        (
            document,
            loss,
            children.iter().any(|name| name == "model_weights"),
        )
    };
    cancellation(runtime, function)?;
    Ok(Source {
        document,
        loss,
        archive: Some(archive),
        inline_weights,
    })
}

fn read_loss(bytes: &[u8], function: &'static str) -> BuiltinResult<Option<Output>> {
    let document = json::decode(bytes).map_err(|error| model_error(function, error))?;
    let fields = document
        .as_object()
        .ok_or_else(|| invalid_for(function, "training_config must contain an object"))?;
    if ["loss_weights", "sample_weight_mode"]
        .into_iter()
        .any(|key| fields.get(key).is_some_and(|value| !value.is_null()))
    {
        return Err(unsupported_for(
            function,
            "weighted or temporal saved loss metadata is unsupported",
        ));
    }
    // Optimizer and metric metadata do not alter inference and are never
    // instantiated. The loss class, unlike the optimizer, defines the
    // public output layer selected by this import.
    match fields.get("loss") {
        None | Some(Json::Null) => Ok(None),
        Some(Json::String(loss)) => match loss.as_str() {
            "categorical_crossentropy" | "sparse_categorical_crossentropy" => {
                Ok(Some(Output::Classification))
            }
            "mean_squared_error" | "mse" | "MSE" => Ok(Some(Output::Regression)),
            _ => Err(unsupported_for(
                function,
                format!("saved Keras loss '{loss}' is unsupported"),
            )),
        },
        _ => Err(unsupported_for(
            function,
            "serialized loss objects and multiple loss values are unsupported",
        )),
    }
}
