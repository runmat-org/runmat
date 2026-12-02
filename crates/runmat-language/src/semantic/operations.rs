use crate::OperationDiagnostic;
use runmat_types::{OperationFacts, OperationIdentity, OperationOverloadFacts};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OperationResolutionRequest {
    pub operation: OperationIdentity,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedOperationFacts {
    pub operation: OperationFacts,
}

pub trait AnalysisOperationCatalog {
    fn fingerprint(&self) -> [u8; 32];

    fn resolve(
        &self,
        request: &OperationResolutionRequest,
    ) -> Result<ResolvedOperationFacts, OperationDiagnostic>;
}

pub struct BorrowedAnalysisOperationCatalog<'a> {
    fingerprint: [u8; 32],
    operations: &'a [OperationFacts],
}

impl<'a> BorrowedAnalysisOperationCatalog<'a> {
    pub fn new(fingerprint: [u8; 32], operations: &'a [OperationFacts]) -> Self {
        Self {
            fingerprint,
            operations,
        }
    }

    pub fn overloads(&self, operation: &OperationIdentity) -> Option<&[OperationOverloadFacts]> {
        self.operations
            .iter()
            .find(|candidate| &candidate.identity == operation)
            .map(|candidate| candidate.overloads.as_slice())
    }
}

impl AnalysisOperationCatalog for BorrowedAnalysisOperationCatalog<'_> {
    fn fingerprint(&self) -> [u8; 32] {
        self.fingerprint
    }

    fn resolve(
        &self,
        request: &OperationResolutionRequest,
    ) -> Result<ResolvedOperationFacts, OperationDiagnostic> {
        self.operations
            .iter()
            .find(|candidate| candidate.identity == request.operation)
            .cloned()
            .map(|operation| ResolvedOperationFacts { operation })
            .ok_or_else(|| OperationDiagnostic {
                code: "fea.operation.unknown".to_string(),
                message: format!("unknown analysis operation `{}`", request.operation),
            })
    }
}
