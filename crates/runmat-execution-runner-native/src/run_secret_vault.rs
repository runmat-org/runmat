//! The secret store of a cluster run. A run reads secrets from the account
//! vault of the person who submitted it, through the run-scoped driver route;
//! it never reads the runner machine's credential store (frozen-environment
//! sessions install none).

use runmat_execution_transport_native::control::DriverAuthority;

#[derive(Clone)]
pub(crate) struct RunSecretVault {
    request_url: String,
    credential: String,
}

impl RunSecretVault {
    pub(crate) fn for_driver(authority: &DriverAuthority) -> Result<Self, String> {
        let request_url = runmat_server_client::secret_vault::driver_request_url(
            &authority.server_url,
            &authority.driver_lease_id,
            authority.fencing_token,
        )
        .map_err(|error| format!("secret vault route: {error}"))?;
        Ok(Self {
            request_url,
            credential: authority.credential.clone(),
        })
    }

    pub(crate) fn install(&self, session: &mut runmat_core::RunMatSession) -> Result<(), String> {
        session
            .install_server_secret_vault(
                &self.request_url,
                runmat_runtime::context::ServerSecretVaultAuthority::Driver(
                    zeroize::Zeroizing::new(self.credential.clone()),
                ),
            )
            .map_err(|error| format!("failed to install the run's secret vault: {error}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn driver_runs_use_the_driver_secret_route() {
        let authority = DriverAuthority {
            server_url: "https://api.example.test".into(),
            run_id: "run".into(),
            org_id: crate::remote::test_ids::test_org_id(),
            project_id: "project".into(),
            allocation_lease_id: "allocation".into(),
            driver_lease_id: crate::remote::test_ids::test_driver_lease_id(3),
            fencing_token: 3,
            credential: "driver-credential".into(),
        };
        let vault = RunSecretVault::for_driver(&authority).unwrap();
        assert_eq!(
            vault.request_url,
            "https://api.example.test/v1/execution/drivers/drv_00000000000000000000000000000003/secret-vault/requests?fencingToken=3"
        );
        let mut session =
            runmat_core::RunMatSession::with_frozen_environment(false, false, Vec::new()).unwrap();
        vault.install(&mut session).unwrap();
    }
}
