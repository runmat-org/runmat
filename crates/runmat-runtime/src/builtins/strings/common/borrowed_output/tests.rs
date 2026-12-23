use super::*;
use crate::context::host_effect::ManagedHostEffectLedger;
use crate::context::{
    ParallelCapability, RuntimeParallelResources, RuntimeParallelService, RuntimeServicePorts,
};
use std::rc::Rc;

struct ManagedParallel(ManagedHostEffectLedger);

impl RuntimeParallelService for ManagedParallel {
    fn supports(&self, _: ParallelCapability) -> bool {
        false
    }

    fn placement_resources(&self) -> RuntimeParallelResources {
        let snapshot = self.0.snapshot();
        RuntimeParallelResources {
            memory_available_bytes: Some(snapshot.free_bytes()),
            epoch: snapshot.epoch,
            ..RuntimeParallelResources::default()
        }
    }

    fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
        Some(self.0.clone())
    }
}

#[test]
fn borrowed_substrings_hold_exact_claims_until_last_alias_and_refuse_before_output() {
    let source = StringArray::from_elements_unbounded(
        vec![
            StringElement::text("  text  "),
            StringElement::text("<missing>"),
            StringElement::text("<Missing>"),
            StringElement::text(""),
            StringElement::Missing,
        ],
        vec![1, 5],
    )
    .unwrap();
    let map_error = |_: &RuntimeContext, cause: HostAllocationError| {
        crate::build_runtime_error(format!("borrowed text: {cause}"))
            .with_source(cause)
            .build()
    };
    let invalid = |detail: String| crate::build_runtime_error(detail).build();
    let context = |ledger: &ManagedHostEffectLedger| {
        RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
            .with_service_ports(
                RuntimeServicePorts::default()
                    .with_parallel(Rc::new(ManagedParallel(ledger.clone()))),
            )
    };
    let denied = ManagedHostEffectLedger::new(1);
    assert!(transform_string_array_borrowed(
        Some(&context(&denied)),
        source.clone(),
        |text| text.trim(),
        map_error,
        invalid,
    )
    .is_err());
    assert_eq!(denied.snapshot().live_reserved_bytes, 0);

    let ledger = ManagedHostEffectLedger::new(1 << 20);
    let output = transform_string_array_borrowed(
        Some(&context(&ledger)),
        source,
        |text| text.trim(),
        map_error,
        invalid,
    )
    .unwrap();
    assert_eq!(output.data()[0].as_str(), Some("text"));
    assert_eq!(output.data()[1].as_str(), Some("<missing>"));
    assert_eq!(output.data()[2].as_str(), Some("<Missing>"));
    assert_eq!(output.data()[3].as_str(), Some(""));
    assert!(output.data()[4].is_missing());
    assert!(!output.data()[4].has_retained_claim());
    let retained = ledger.snapshot().live_reserved_bytes;
    assert!(retained > 0);
    let alias = output.clone();
    drop(output);
    assert_eq!(ledger.snapshot().live_reserved_bytes, retained);
    drop(alias);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);

    let rank_zero = transform_string_array_borrowed(
        Some(&context(&ledger)),
        StringArray::new(vec!["  one  ".to_owned()], vec![]).unwrap(),
        |text| text.trim(),
        map_error,
        invalid,
    )
    .unwrap();
    assert!(rank_zero.shape().is_empty());
    assert_eq!(rank_zero.data()[0].as_str(), Some("one"));
    drop(rank_zero);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);

    let input =
        StringArray::new(vec!["first".to_owned(), "second".to_owned()], vec![2, 1]).unwrap();
    let error = try_transform_string_array_borrowed_indexed(
        Some(&context(&ledger)),
        input,
        |index, text| {
            if index == 0 {
                Ok(&text[..1])
            } else {
                Err(crate::build_runtime_error("position exceeds text length")
                    .with_identifier("RunMat:extract:InvalidArgument")
                    .build())
            }
        },
        map_error,
        invalid,
    )
    .expect_err("invalid selection");
    assert_eq!(error.identifier(), Some("RunMat:extract:InvalidArgument"));
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}
