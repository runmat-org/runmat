mod geometry;
mod output;

pub use geometry::geometry_operation_extension;
pub use output::output_operation_extension;
pub(crate) use output::OutputOperation;

#[cfg(test)]
mod tests {
    use crate::{
        AnalysisOperationCatalog, BorrowedAnalysisOperationCatalog, OperationResolutionRequest,
    };
    use runmat_types::{
        OperationDistribution, OperationEffectFacts, OperationFrontend, OperationLoweringId,
        OperationOverloadIdentity, OperationQuantityRule, OperationSignature,
        TopologyApplicability,
    };
    use runmat_types::{OperationFacts, OperationIdentity};

    fn operation() -> OperationFacts {
        OperationFacts {
            identity: OperationIdentity::new("maximum").unwrap(),
            category: "reduction".to_string(),
            summary: "Find the maximum value.".to_string(),
            overloads: vec![runmat_types::OperationOverloadFacts {
                identity: OperationOverloadIdentity::new("maximum:fea-field").unwrap(),
                frontends: vec![OperationFrontend::Fea],
                signature: OperationSignature {
                    inputs: Vec::new(),
                    outputs: Vec::new(),
                },
                quantity: OperationQuantityRule::CheckedByLowering,
                topology: TopologyApplicability::Region,
                effects: OperationEffectFacts::default(),
                distribution: OperationDistribution::DeterministicReduction,
                lowering: OperationLoweringId::new("fea.maximum").unwrap(),
            }],
        }
    }

    // witness: FEA-AUTHORING-OUTPUT-002/shared_catalog_lowering @
    //   shared_infrastructure/mesh_independent/source_check; coverage: partial;
    //   boundary: The read-only catalog resolves without runtime bindings.
    #[test]
    fn read_only_catalog_resolves_without_runtime_bindings() {
        let operations = [operation()];
        let catalog = BorrowedAnalysisOperationCatalog::new([7; 32], &operations);
        let request = OperationResolutionRequest {
            operation: OperationIdentity::new("maximum").unwrap(),
        };
        let resolved = catalog.resolve(&request).unwrap();
        assert_eq!(resolved.operation.identity.as_str(), "maximum");
        assert_eq!(catalog.fingerprint(), [7; 32]);
    }

    #[test]
    fn unknown_operations_are_bounded_diagnostics() {
        let catalog = BorrowedAnalysisOperationCatalog::new([0; 32], &[]);
        let error = catalog
            .resolve(&OperationResolutionRequest {
                operation: OperationIdentity::new("missing").unwrap(),
            })
            .unwrap_err();
        assert_eq!(error.code, "fea.operation.unknown");
    }
}
