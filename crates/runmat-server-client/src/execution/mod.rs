mod accelerator;
mod cluster;
mod evidence;
mod host;
mod transfer;
mod trust;

use anyhow::Result;

use crate::public_api;

pub use accelerator::{
    accelerator_device_from_api, accelerator_device_to_api, accelerator_request_from_api,
    accelerator_request_to_api,
};
pub use cluster::{org_cluster_by_name, project_cluster_by_name};
pub use evidence::endpoint_evidence;
pub use host::{execution_host_inventory_from_api, execution_host_inventory_to_api};
pub use transfer::{ExecutionArtifactUpload, ExecutionClient};
pub use trust::RemoteEndpointTrust;

pub type RunResponse = public_api::types::RunResponse;

/// What a person reads about a refused request: the sentence of the server, if it sent one.
pub fn public_error<T: std::fmt::Debug + serde::Serialize>(
    error: public_api::Error<T>,
) -> anyhow::Error {
    match error {
        public_api::Error::ErrorResponse(answer) => {
            let status = answer.status();
            let body = serde_json::to_value(answer.into_inner()).unwrap_or_default();
            match body["error"]["message"].as_str() {
                Some(message) if !message.is_empty() => anyhow::anyhow!("{message}"),
                _ => anyhow::anyhow!("the server answered {status}"),
            }
        }
        public_api::Error::UnexpectedResponse(answer) => {
            anyhow::anyhow!("the server answered {}", answer.status())
        }
        error => crate::auth::map_public_error(error),
    }
}

pub(crate) fn to_i64(value: u64, field: &str) -> Result<i64> {
    i64::try_from(value).map_err(|_| anyhow::anyhow!("{field} exceeds the public API range"))
}
