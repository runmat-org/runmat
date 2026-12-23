use super::*;

fn runtime() -> crate::context::RuntimeContext {
    crate::context::RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
}

#[test]
fn nested_sessions_restore_the_outer_collector() {
    let runtime = runtime();
    futures::executor::block_on(runtime.scope(async {
        let outer = CoverageSession::start(&runtime);
        hit_sites(&[0]);
        {
            let inner = CoverageSession::start(&runtime);
            hit_sites(&[1]);
            assert_eq!(inner.counts(), BTreeMap::from([(1, 1)]));
        }
        hit_sites(&[0]);
        assert_eq!(outer.counts(), BTreeMap::from([(0, 2)]));
    }));
}

#[test]
fn independently_scoped_collectors_do_not_share_hits() {
    let first = runtime();
    let second = runtime();
    let first_coverage = CoverageSession::start(&first);
    let second_coverage = CoverageSession::start(&second);
    hit_sites_in(&first, &[1]);
    hit_sites_in(&second, &[2]);
    assert_eq!(first_coverage.counts(), BTreeMap::from([(1, 1)]));
    assert_eq!(second_coverage.counts(), BTreeMap::from([(2, 1)]));
}
