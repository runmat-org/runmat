use crate::builtin::{RuntimeBuiltinBinding, RuntimeBuiltinFuture, RuntimeBuiltinInvocation};
use crate::context::{RuntimeBuiltinService, RuntimeContext, RuntimeServicePorts};
use runmat_value::{HandleRef, Tensor, Value};
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};

thread_local! {
    static FIRST_COLUMN: RefCell<Option<HandleRef>> = const { RefCell::new(None) };
    static FIRST_COLUMN_LIVE: Cell<Option<bool>> = const { Cell::new(None) };
}

struct FreshHandles;
impl RuntimeBuiltinService for FreshHandles {
    fn bindings_by_name(&self, name: &str) -> Vec<RuntimeBuiltinBinding> {
        if name != "vertcat" {
            return Vec::new();
        }
        vec![RuntimeBuiltinBinding::new(
            runmat_builtins::BuiltinBindingIdentity {
                builtin: runmat_builtins::BuiltinCatalogIdentity { name: "vertcat" },
                variant: "default",
            },
            fresh_handle,
        )]
    }
}

fn fresh_handle(_: RuntimeBuiltinInvocation<'_>) -> RuntimeBuiltinFuture {
    crate::builtin::admitted_builtin_future(None, "fixture", async move {
        if let Some(first) = FIRST_COLUMN.with(|slot| slot.borrow().clone()) {
            runmat_gc::gc_collect_major().unwrap();
            let live = runmat_gc::gc_with_value(&first.target, |_| ()).is_ok();
            FIRST_COLUMN_LIVE.with(|slot| slot.set(Some(live)));
            return crate::user_functions::test_support::rooted_single_value_sequence(Value::Num(
                0.,
            ));
        }
        let owner = runmat_gc::gc_allocate_rooted(Value::Num(1.)).unwrap();
        let handle = HandleRef {
            class_name: "StackedColumnFixture".into(),
            target: owner.handle(),
            valid: true,
        };
        FIRST_COLUMN.with(|slot| *slot.borrow_mut() = Some(handle.clone()));
        let result = crate::user_functions::test_support::rooted_single_value_sequence(
            Value::HandleObject(handle),
        );
        owner.unroot().unwrap();
        result
    })
}

#[test]
fn stacked_table_columns_stay_rooted_while_later_columns_are_built() {
    runmat_gc::gc_test_context(|| {
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                .with_service_ports(
                    RuntimeServicePorts::default().with_builtin(Rc::new(FreshHandles)),
                );
        let _entry = runtime.enter();
        let column = || Value::Tensor(Tensor::new(vec![1., 2.], vec![2, 1]).unwrap());
        let table = crate::builtins::table::table_from_columns_with_properties(
            vec!["a".into(), "b".into()],
            vec![column(), column()],
            None,
        )
        .unwrap();
        let operands = [table.clone(), table];
        let _ = futures::executor::block_on(super::vertcat_tables(
            Some(&runtime),
            crate::call::FunctionArgumentView::from_slice(&operands),
        ));
        assert_eq!(FIRST_COLUMN_LIVE.with(Cell::get), Some(true));
        FIRST_COLUMN.with(|slot| slot.borrow_mut().take());
    });
}
