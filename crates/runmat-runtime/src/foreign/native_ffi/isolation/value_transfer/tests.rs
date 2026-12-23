use super::*;
use crate::execution::RootedValuesBuilder;

#[test]
fn decoded_batch_retains_earlier_managed_member_until_terminal_owner_retires() {
    runmat_gc::gc_test_context(|| {
        let source = runmat_gc::gc_allocate_rooted(Value::Num(41.0)).unwrap();
        let target = source.handle();
        let mut decoded = RootedValuesBuilder::with_capacity(2);
        decoded.push_rooted(
            root_plain_value(Value::HandleObject(runmat_value::HandleRef {
                class_name: "NativeDecoded".into(),
                target,
                valid: true,
            }))
            .unwrap(),
        );
        source.unroot().unwrap();
        runmat_gc::gc_collect_major().unwrap();
        assert!(runmat_gc::gc_with_value(&target, |_| ()).is_ok());

        decoded.push_rooted(root_plain_value(Value::Num(1.0)).unwrap());
        let completed = decoded.finish().unwrap();
        assert_eq!(completed.values().len(), 2);
        runmat_gc::gc_collect_major().unwrap();
        assert!(runmat_gc::gc_with_value(&target, |_| ()).is_ok());

        drop(completed);
        runmat_gc::gc_collect_major().unwrap();
        assert!(runmat_gc::gc_with_value(&target, |_| ()).is_err());
    });
}
