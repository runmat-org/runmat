//! Table indexing and unary method declarations share the runtime registry.
use super::*;

pub(super) fn declaration(identity: &ClassIdentity) -> Option<ExternalClassDeclaration> {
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
