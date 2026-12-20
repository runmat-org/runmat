//! Table indexing and unary method declarations share the runtime registry.
use super::*;

pub const DATASTORE_METHODS: [&str; 5] = ["hasdata", "preview", "read", "readall", "reset"];

pub(super) fn declaration(identity: &ClassIdentity) -> Option<ExternalClassDeclaration> {
    if identity.is(crate::FILE_SET_CLASS) {
        return Some(ExternalClassDeclaration {
            name: identity.qualified_name(),
            parent: Some(standard::HANDLE.owned().qualified_name()),
            kind: ClassKind::Handle,
            is_sealed: false,
            is_abstract: false,
            properties: Vec::new(),
            methods: Vec::new(),
            array_shape: None,
        });
    }
    if identity.is(crate::ROWFILTER_STANDARD_CLASS) {
        return Some(ExternalClassDeclaration {
            name: identity.qualified_name(),
            parent: None,
            kind: ClassKind::Value,
            is_sealed: false,
            is_abstract: false,
            properties: Vec::new(),
            methods: [
                "subsref", "eq", "ne", "lt", "le", "gt", "ge", "and", "or", "not",
            ]
            .into_iter()
            .map(|method| {
                public_instance_method(
                    crate::ROWFILTER_STANDARD_CLASS,
                    StaticMethodName::new(method),
                )
            })
            .collect(),
            array_shape: None,
        });
    }
    if identity.is(crate::ARRAY_DATASTORE_CLASS)
        || identity.is(crate::TEXT_DATASTORE_CLASS)
        || identity.is(StaticClassIdentity::new("fileDatastore"))
    {
        let fields: &[&str] = if identity.is(crate::ARRAY_DATASTORE_CLASS) {
            &["Data", "ReadSize", "IterationDimension", "OutputType"]
        } else if identity.is(crate::TEXT_DATASTORE_CLASS) {
            &["Files", "ReadSize", "IncludeSubfolders"]
        } else {
            &[
                "Files",
                "ReadFcn",
                "FileExtensions",
                "IncludeSubfolders",
                "ReadMode",
                "UniformRead",
            ]
        };
        return Some(ExternalClassDeclaration {
            name: identity.qualified_name(),
            parent: None,
            kind: ClassKind::Value,
            is_sealed: false,
            is_abstract: false,
            array_shape: None,
            properties: fields
                .iter()
                .map(|&name| ExternalPropertyDeclaration {
                    name: name.into(),
                    attributes: PropertyAttributes::default(),
                })
                .collect(),
            methods: DATASTORE_METHODS
                .into_iter()
                .map(|method| {
                    public_instance_method(
                        StaticClassIdentity::new("datastore"),
                        StaticMethodName::new(method),
                    )
                })
                .collect(),
        });
    }
    if identity.is(crate::PARQUET_DATASTORE_CLASS) {
        return Some(ExternalClassDeclaration {
            name: identity.qualified_name(),
            parent: Some(standard::HANDLE.owned().qualified_name()),
            kind: ClassKind::Handle,
            is_sealed: false,
            is_abstract: false,
            properties: ["Files", "Folders"]
                .into_iter()
                .chain(crate::ParquetDatastoreControl::ALL.map(|control| control.label()))
                .map(|name| ExternalPropertyDeclaration {
                    name: name.into(),
                    attributes: PropertyAttributes {
                        set_access: if matches!(
                            name,
                            "Folders" | "FileExtensions" | "IncludeSubfolders"
                        ) {
                            MemberAccess::Private
                        } else {
                            MemberAccess::Public
                        },
                        ..PropertyAttributes::default()
                    },
                })
                .collect(),
            methods: DATASTORE_METHODS
                .into_iter()
                .map(|method| {
                    public_instance_method(
                        crate::PARQUET_DATASTORE_CLASS,
                        StaticMethodName::new(method),
                    )
                })
                .collect(),
            array_shape: None,
        });
    }
    if identity.is(standard::TABULAR) {
        return Some(ExternalClassDeclaration {
            name: identity.qualified_name(),
            parent: None,
            kind: ClassKind::Value,
            is_sealed: false,
            is_abstract: true,
            properties: Vec::new(),
            methods: Vec::new(),
            array_shape: None,
        });
    }
    let class = if identity.is(standard::TABLE) {
        standard::TABLE
    } else if identity.is(standard::TIMETABLE) {
        standard::TIMETABLE
    } else {
        return None;
    };
    Some(ExternalClassDeclaration {
        name: identity.qualified_name(),
        parent: Some(standard::TABULAR.owned().qualified_name()),
        kind: ClassKind::Value,
        is_sealed: false,
        is_abstract: false,
        properties: vec![ExternalPropertyDeclaration {
            name: "Properties".into(),
            attributes: PropertyAttributes::default(),
        }],
        methods: vec![
            // Timetable indexing intentionally shares table's lived protocol.
            public_instance_method(standard::TABLE, StaticMethodName::new("subsref")),
            public_instance_method(standard::TABLE, StaticMethodName::new("subsasgn")),
            public_instance_method(class, StaticMethodName::new("uplus")),
            public_instance_method(class, StaticMethodName::new("uminus")),
        ],
        array_shape: None,
    })
}
