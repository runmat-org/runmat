use runmat_types::{standard, MemberAccess};
use runmat_value::Value;
use std::collections::HashMap;

use super::object::default_properties_for_class;
use super::{
    ARRAY_DATASTORE_CLASS, CATEGORICAL_CLASS, DICTIONARY_CLASS, FILE_DATASTORE_CLASS,
    NOMINAL_CLASS, PARQUET_DATASTORE_CLASS, PROPERTIES_MEMBER, ROWFILTER_CLASS, TABLE_CLASS,
    TIMERANGE_CLASS, TIMETABLE_CLASS, UITABLE_CLASS, VARTYPE_CLASS,
};

static TABLE_CLASS_REGISTERED: crate::class_registry::ClassRegistration =
    crate::class_registry::ClassRegistration::new(TABLE_CLASS);

pub fn ensure_table_class_registered() {
    TABLE_CLASS_REGISTERED.ensure(|| {
        crate::class_registry::register_abstract_builtin_class(
            standard::TABULAR,
            crate::class_registry::RuntimeClass {
                display: None,
                events: Default::default(),
                name: standard::TABULAR.into(),
                parent: None,
                properties: HashMap::new(),
                methods: HashMap::new(),
            },
        );
        register_tabular_class(TABLE_CLASS);
        register_tabular_class(TIMETABLE_CLASS);
        register_plain_object_class(CATEGORICAL_CLASS, &["Codes", "Categories", "Ordinal"]);
        register_nominal_class();
        register_dictionary_class();
        register_plain_object_class(TIMERANGE_CLASS, &["Start", "End", "Inclusivity"]);
        register_plain_object_class(VARTYPE_CLASS, &["Type"]);
        register_plain_object_class(ROWFILTER_CLASS, &["Variables", "Predicate"]);
        register_plain_object_class(runmat_builtins::ROWFILTER_STANDARD_CLASS, &[]);
        register_plain_object_class(
            ARRAY_DATASTORE_CLASS,
            &["Data", "ReadSize", "IterationDimension", "OutputType"],
        );
        register_plain_object_class(
            FILE_DATASTORE_CLASS,
            &[
                "Files",
                "ReadFcn",
                "FileExtensions",
                "IncludeSubfolders",
                "ReadMode",
                "UniformRead",
            ],
        );
        let mut parquet_properties = vec!["Files", "Folders"];
        parquet_properties
            .extend(runmat_builtins::ParquetDatastoreControl::ALL.map(|field| field.label()));
        register_descriptor_class(
            PARQUET_DATASTORE_CLASS,
            &parquet_properties,
            Some(standard::HANDLE),
        );
        register_descriptor_class(runmat_builtins::FILE_SET_CLASS, &[], Some(standard::HANDLE));
        register_plain_object_class(UITABLE_CLASS, &["Data", "ColumnName", "RowName"]);
    });
}

fn register_nominal_class() {
    crate::class_registry::register_builtin_class(
        NOMINAL_CLASS,
        crate::class_registry::RuntimeClass {
            display: None,
            events: Default::default(),
            name: NOMINAL_CLASS.into(),
            parent: None,
            properties: HashMap::new(),
            methods: crate::class_registry::standard_runtime_methods(NOMINAL_CLASS),
        },
    );
}

fn register_tabular_class(name: runmat_types::StaticClassIdentity) {
    let mut properties = HashMap::new();
    properties.insert(
        PROPERTIES_MEMBER.into(),
        crate::class_registry::RuntimeProperty {
            display: None,
            name: PROPERTIES_MEMBER.into(),
            is_static: false,
            is_constant: false,
            is_dependent: false,
            get_access: MemberAccess::Public,
            set_access: MemberAccess::Public,
            default_value: Some(Value::Struct(default_properties_for_class(
                name,
                Vec::new(),
                None,
            ))),
        },
    );

    let methods = crate::class_registry::standard_runtime_methods(name);

    crate::class_registry::register_builtin_class(
        name,
        crate::class_registry::RuntimeClass {
            display: None,
            events: Default::default(),
            name: name.into(),
            parent: Some(standard::TABULAR.owned()),
            properties,
            methods,
        },
    );
}

fn register_plain_object_class(name: runmat_types::StaticClassIdentity, property_names: &[&str]) {
    register_descriptor_class(name, property_names, None);
}

fn register_descriptor_class(
    name: runmat_types::StaticClassIdentity,
    property_names: &[&str],
    parent: Option<runmat_types::StaticClassIdentity>,
) {
    let mut properties = HashMap::new();
    for property_name in property_names {
        properties.insert(
            (*property_name).into(),
            crate::class_registry::RuntimeProperty {
                display: None,
                name: (*property_name).into(),
                is_static: false,
                is_constant: false,
                is_dependent: false,
                get_access: MemberAccess::Public,
                set_access: if name == PARQUET_DATASTORE_CLASS
                    && matches!(
                        *property_name,
                        "Folders" | "FileExtensions" | "IncludeSubfolders"
                    ) {
                    MemberAccess::Private
                } else {
                    MemberAccess::Public
                },
                default_value: None,
            },
        );
    }
    crate::class_registry::register_builtin_class(
        name,
        crate::class_registry::RuntimeClass {
            display: None,
            events: Default::default(),
            name: name.into(),
            parent: parent.map(runmat_types::StaticClassIdentity::owned),
            properties,
            methods: if name == ARRAY_DATASTORE_CLASS || name == FILE_DATASTORE_CLASS {
                super::builtins::datastores::methods(&[
                    "read", "hasdata", "readall", "reset", "preview",
                ])
            } else if name == PARQUET_DATASTORE_CLASS
                || name == runmat_builtins::ROWFILTER_STANDARD_CLASS
                || name == CATEGORICAL_CLASS
            {
                crate::class_registry::standard_runtime_methods(name)
            } else {
                HashMap::new()
            },
        },
    );
}

fn register_dictionary_class() {
    use crate::{OBJECT_SUBSASGN_METHOD, OBJECT_SUBSREF_METHOD};
    let mut properties = HashMap::new();
    for property_name in ["Keys", "Values"] {
        properties.insert(
            property_name.into(),
            crate::class_registry::RuntimeProperty {
                display: None,
                name: property_name.into(),
                is_static: false,
                is_constant: false,
                is_dependent: false,
                get_access: MemberAccess::Public,
                set_access: MemberAccess::Public,
                default_value: None,
            },
        );
    }
    let mut methods = HashMap::new();
    // keys, isKey and numEntries are callable as functions, as in
    // www.mathworks.com/help/matlab/ref/dictionary.html (Object Functions).
    for method_name in [
        OBJECT_SUBSREF_METHOD,
        OBJECT_SUBSASGN_METHOD,
        runmat_types::StaticMethodName::new("keys"),
        runmat_types::StaticMethodName::new("isKey"),
        runmat_types::StaticMethodName::new("numEntries"),
        runmat_types::StaticMethodName::new("isConfigured"),
        runmat_types::StaticMethodName::new("types"),
        runmat_types::StaticMethodName::new("values"),
        runmat_types::StaticMethodName::new("lookup"),
        runmat_types::StaticMethodName::new("insert"),
        runmat_types::StaticMethodName::new("remove"),
        runmat_types::StaticMethodName::new("entries"),
    ] {
        methods.insert(
            method_name.into(),
            crate::class_registry::RuntimeMethod {
                display: None,
                name: method_name.into(),
                is_static: false,
                is_abstract: false,
                is_sealed: false,
                access: MemberAccess::Public,
                function_name: format!("{DICTIONARY_CLASS}.{method_name}"),
                implicit_class_argument: None,
                role: runmat_types::ClassMethodRole::Ordinary,
            },
        );
    }
    crate::class_registry::register_builtin_class(
        DICTIONARY_CLASS,
        crate::class_registry::RuntimeClass {
            display: None,
            events: Default::default(),
            name: DICTIONARY_CLASS.into(),
            parent: None,
            properties,
            methods,
        },
    );
}
