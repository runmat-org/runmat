use super::*;

const STORE_RECEIVER: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "store",
    description: "Value store of a local pool.",
    ..POOL_PARAMETER
};
const STORE_KEY: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "key",
    description: "Text key or indexing expression.",
    ..POOL_PARAMETER
};
const STORE_VALUE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "value",
    description: "Value shared with the pool.",
    ..POOL_PARAMETER
};
const STORE_RESULT: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "result",
    description: "Result of the store operation.",
    ..POOL_PARAMETER
}];
macro_rules! store_entry {
    ($id:ident,$desc:ident,$name:literal,$examples:expr,$summary:literal,$label:literal,$inputs:expr,$outputs:expr) => {
        pub const $desc: BuiltinDescriptor = BuiltinDescriptor {
            signatures: &[BuiltinSignatureDescriptor {
                label: $label,
                inputs: $inputs,
                outputs: $outputs,
            }],
            output_mode: BuiltinOutputMode::Fixed,
            completion_policy: BuiltinCompletionPolicy::Public,
            errors: &[],
        };
        parallel_entry!(
            $id,
            $name,
            BuiltinInferenceRule::Identity(crate::IdentityInferenceRule::new(
                inference::infer_store
            )),
            super::super::documentation::store_documentation($examples, $name, $summary),
            $desc,
            BuiltinContractMaturity::Incomplete,
            BuiltinAsyncBehavior::MaySuspend,
            BuiltinPurity::Impure,
            &MESSAGE_EFFECTS
        );
    };
}
store_entry!(
    STORE_CURRENT_CATALOG_ENTRY,
    STORE_CURRENT_DESCRIPTOR,
    "getCurrentValueStore",
    &[crate::BuiltinExample::checked(
        "Return the current worker’s value store.",
        "v = getCurrentValueStore();",
        "assert(isempty(v));",
        crate::BuiltinExampleHarness::Native
    )],
    "Return the current worker’s value store.",
    "store = getCurrentValueStore()",
    &[],
    &STORE_RESULT
);
store_entry!(
    STORE_SUBSREF_CATALOG_ENTRY,
    STORE_SUBSREF_DESCRIPTOR,
    "parallel.ValueStore.subsref",
    &[crate::BuiltinExample::checked(
        "Read a value by key.",
        "p = parpool('Threads',2); store = p.ValueStore; store('score') = 42; v = store('score');",
        "assert(v==42); delete(p);",
        crate::BuiltinExampleHarness::Native
    )],
    "Read a value by key.",
    "value = store(key)",
    &[STORE_RECEIVER, STORE_KEY],
    &STORE_RESULT
);
store_entry!(
    STORE_SUBSASGN_CATALOG_ENTRY,
    STORE_SUBSASGN_DESCRIPTOR,
    "parallel.ValueStore.subsasgn",
    &[crate::BuiltinExample::checked(
        "Write a value by key.",
        "p = parpool('Threads',2); store = p.ValueStore; store('score') = 42; store('score') = 9;",
        "assert(store('score')==9); delete(p);",
        crate::BuiltinExampleHarness::Native
    )],
    "Write a value by key.",
    "store(key) = value",
    &[STORE_RECEIVER, STORE_KEY, STORE_VALUE],
    &STORE_RESULT
);
store_entry!(
    STORE_GET_CATALOG_ENTRY,
    STORE_GET_DESCRIPTOR,
    "parallel.ValueStore.get",
    &[crate::BuiltinExample::checked("Read one stored value.","p = parpool('Threads',2); store = p.ValueStore; store('score') = 42; v = get(store,'score');","assert(v==42); delete(p);",crate::BuiltinExampleHarness::Native)],
    "Read one stored value.",
    "value = get(store,key)",
    &[STORE_RECEIVER, STORE_KEY],
    &STORE_RESULT
);
store_entry!(
    STORE_PUT_CATALOG_ENTRY,
    STORE_PUT_DESCRIPTOR,
    "parallel.ValueStore.put",
    &[crate::BuiltinExample::checked("Add or replace an entry.","p = parpool('Threads',2); store = p.ValueStore; store('score') = 42; put(store,'score',7);","assert(store('score')==7); delete(p);",crate::BuiltinExampleHarness::Native)],
    "Add or replace an entry.",
    "put(store,key,value)",
    &[STORE_RECEIVER, STORE_KEY, STORE_VALUE],
    &[]
);
store_entry!(
    STORE_KEYS_CATALOG_ENTRY,
    STORE_KEYS_DESCRIPTOR,
    "parallel.ValueStore.keys",
    &[crate::BuiltinExample::checked(
        "List the keys in the store.",
        "p = parpool('Threads',2); store = p.ValueStore; store('score') = 42; names = keys(store);",
        "assert(numel(names)==1); delete(p);",
        crate::BuiltinExampleHarness::Native
    )],
    "List the keys in the store.",
    "names = keys(store)",
    &[STORE_RECEIVER],
    &STORE_RESULT
);
store_entry!(
    STORE_ISKEY_CATALOG_ENTRY,
    STORE_ISKEY_DESCRIPTOR,
    "parallel.ValueStore.isKey",
    &[crate::BuiltinExample::checked("Test for an existing key.","p = parpool('Threads',2); store = p.ValueStore; store('score') = 42; found = isKey(store,'score');","assert(found); delete(p);",crate::BuiltinExampleHarness::Native)],
    "Test for an existing key.",
    "tf = isKey(store,key)",
    &[STORE_RECEIVER, STORE_KEY],
    &STORE_RESULT
);
store_entry!(
    STORE_REMOVE_CATALOG_ENTRY,
    STORE_REMOVE_DESCRIPTOR,
    "parallel.ValueStore.remove",
    &[crate::BuiltinExample::checked("Delete the entry for a key.","p = parpool('Threads',2); store = p.ValueStore; store('score') = 42; remove(store,'score');","assert(~isKey(store,'score')); delete(p);",crate::BuiltinExampleHarness::Native)],
    "Delete the entry for a key.",
    "remove(store,key)",
    &[STORE_RECEIVER, STORE_KEY],
    &[]
);
