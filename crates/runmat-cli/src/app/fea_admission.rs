//! Organization selection for FEA. Local runs are admitted offline by the runtime and need no
//! organization; `--org` matters only where a command talks to RunMat Server.
#[cfg(test)]
use uuid::Uuid;

#[cfg(test)]
fn organization(cli: &crate::cli::Cli) -> Option<Uuid> {
    use crate::cli::Commands;
    match &cli.command {
        Some(Commands::Run { execution, .. } | Commands::Mesh { execution, .. }) => execution.org,
        _ => cli.execution.org,
    }
}

/// `--org` on a local run or mesh has no effect: local simulation needs no organization.
pub(super) fn local_organization_ignored(cli: &crate::cli::Cli) -> bool {
    use crate::cli::Commands;
    let execution = match &cli.command {
        Some(Commands::Run { execution, .. } | Commands::Mesh { execution, .. }) => execution,
        _ => &cli.execution,
    };
    execution.org.is_some() && execution.cluster.is_none()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn local_frontdoors_accept_and_ignore_org_without_changing_login_or_cluster_flags() {
        use crate::cli::{Cli, ClusterCommand, Commands};
        use clap::Parser;
        let id = "org_00000000000000000000000000000001";
        for args in [
            vec!["runmat", "main.m", "--org", id],
            vec!["runmat", "run", "main.m", "--org", id],
            vec!["runmat", "mesh", "part.step", "--org", id],
            vec!["runmat", "run", "main.fea", "--org", id],
        ] {
            let cli = Cli::try_parse_from(args).unwrap();
            assert_eq!(organization(&cli), Some(Uuid::from_u128(1)));
            assert!(local_organization_ignored(&cli));
        }
        let plain = Cli::try_parse_from(["runmat", "run", "main.fea"]).unwrap();
        assert!(!local_organization_ignored(&plain));
        let login = Cli::try_parse_from(["runmat", "login", "--org", id]).unwrap();
        assert!(
            matches!(login.command, Some(Commands::Login { org: Some(value), .. }) if value == Uuid::from_u128(1))
        );
        let cluster = Cli::try_parse_from(["runmat", "cluster", "list", "--org", id]).unwrap();
        assert!(
            matches!(cluster.command, Some(Commands::Cluster { cluster_command: ClusterCommand::List { org: Some(value), .. } }) if value == Uuid::from_u128(1))
        );
    }
}
