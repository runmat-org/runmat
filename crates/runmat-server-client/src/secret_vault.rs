//! Request routes of the account secret vault behind getSecret, setSecret and
//! the related functions. Both take the runtime's secret request JSON
//! (`runmat_runtime::context::secret_vault_wire`).

use crate::endpoint::{ServerEndpoint, ServerEndpointError};
use crate::ids::{ExecutionDriverLeaseId, OrgId};

/// A signed-in person's own vault in `org` (bearer authentication).
pub fn person_request_url(server: &str, org: &OrgId) -> Result<String, ServerEndpointError> {
    let base = ServerEndpoint::parse(server)?;
    Ok(format!(
        "{}/v1/orgs/{org}/secret-vault/requests",
        base.as_str()
    ))
}

/// The vault of the person who submitted a cluster run, reached with the run's
/// driver credential (`X-RunMat-Driver-Credential`) and current fencing token.
pub fn driver_request_url(
    server: &str,
    lease: &ExecutionDriverLeaseId,
    fencing_token: u64,
) -> Result<String, ServerEndpointError> {
    let base = ServerEndpoint::parse(server)?;
    Ok(format!(
        "{}/v1/execution/drivers/{lease}/secret-vault/requests?fencingToken={fencing_token}",
        base.as_str()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routes_follow_the_server_paths() {
        let org = OrgId::parse("org_00000000000000000000000000000001").unwrap();
        assert_eq!(
            person_request_url("https://api.runmat.com/", &org).unwrap(),
            "https://api.runmat.com/v1/orgs/org_00000000000000000000000000000001/secret-vault/requests"
        );
        let lease = ExecutionDriverLeaseId::parse("drv_00000000000000000000000000000002").unwrap();
        assert_eq!(
            driver_request_url("http://127.0.0.1:9000", &lease, 4).unwrap(),
            "http://127.0.0.1:9000/v1/execution/drivers/drv_00000000000000000000000000000002/secret-vault/requests?fencingToken=4"
        );
        assert!(driver_request_url("http://api.runmat.com", &lease, 4).is_err());
    }
}
