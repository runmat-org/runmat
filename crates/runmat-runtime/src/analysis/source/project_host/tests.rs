use runmat_analysis_language::{
    ExecutionPlacement, FunctionRequest, RunMatFunctionSource, SourceDigest,
};
use runmat_types::{CapabilityRequirement, CapabilitySet, EffectSet};

use super::*;

#[test]
fn project_host_resolves_only_exact_frozen_facts() {
    let _filesystem = runmat_filesystem::provider_override_lock();
    let temporary = tempfile::tempdir().unwrap();
    let module_path = LogicalSourcePath::new("design_curve.m").unwrap();
    let symbol = SourceSymbol::new("designCurve").unwrap();
    let function = FunctionFacts {
        module_path: module_path.clone(),
        symbol: symbol.clone(),
        source_digest: SourceDigest([7; 32]),
        declaration_span: runmat_types::Span::default(),
        inputs: Vec::new(),
        outputs: Vec::new(),
        effects: EffectSet::default(),
        cooperative_suspension: false,
        interop_digest: None,
        capabilities: CapabilitySet::default(),
    };
    let profile_id = ExecutionProfileIdentity::new("engineering").unwrap();
    let profile = ExecutionProfileFacts {
        profile: profile_id.clone(),
        placement: ExecutionPlacement::Remote,
        capabilities: CapabilitySet([CapabilityRequirement::DistributedRuntime].into()),
    };
    let host =
        ProjectFeaHost::new(temporary.path(), [function.clone()], [profile.clone()]).unwrap();

    assert_eq!(
        RunMatFunctionSource::resolve(
            &host,
            &FunctionRequest {
                module_path,
                symbol,
            },
        )
        .unwrap(),
        function
    );
    assert_eq!(
        ExecutionProfileSource::resolve(
            &host,
            &ExecutionProfileRequest {
                profile: profile_id,
            },
        )
        .unwrap(),
        profile
    );
    assert!(RunMatFunctionSource::resolve(
        &host,
        &FunctionRequest {
            module_path: LogicalSourcePath::new("other.m").unwrap(),
            symbol: SourceSymbol::new("other").unwrap(),
        },
    )
    .is_err());
}
