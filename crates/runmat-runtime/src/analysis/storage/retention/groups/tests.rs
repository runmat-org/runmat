use super::*;
fn unit(id: &str, counts: &[(&str, usize)]) -> Unit<String> {
    Unit {
        id: id.into(),
        counts: counts.iter().map(|(k, n)| ((*k).into(), *n)).collect(),
    }
}
#[test]
fn mixed_kind_studies_are_evicted_as_whole_inventories() {
    let incoming = unit("new", &[("thermal", 2)]);
    let older = [
        unit("mixed", &[("thermal", 1), ("structural", 2)]),
        unit("structural", &[("structural", 1)]),
    ];
    assert_eq!(
        evictions(
            Limits {
                total: 4,
                per_kind: 2
            },
            &incoming,
            &older
        )
        .unwrap(),
        ["mixed"]
    );
    assert_eq!(
        evictions(
            Limits {
                total: 5,
                per_kind: 0
            },
            &incoming,
            &older
        )
        .unwrap(),
        ["structural"]
    );
}
#[test]
fn required_publication_must_fit_without_splitting_or_eviction() {
    let incoming = unit("new", &[("thermal", 3), ("structural", 2)]);
    assert!(evictions(
        Limits {
            total: 4,
            per_kind: 0
        },
        &incoming,
        &[]
    )
    .is_err());
    assert!(evictions(
        Limits {
            total: 0,
            per_kind: 2
        },
        &incoming,
        &[]
    )
    .is_err());
    assert!(evictions(
        Limits {
            total: 0,
            per_kind: 0
        },
        &incoming,
        &[]
    )
    .unwrap()
    .is_empty());
}
#[test]
fn malformed_or_overflowed_inventories_reject_before_selection() {
    let incoming = unit("new", &[("a", 1)]);
    assert!(evictions(
        Limits {
            total: 0,
            per_kind: 0
        },
        &incoming,
        &[unit("new", &[("a", 1)])]
    )
    .is_err());
    assert!(evictions(
        Limits {
            total: 0,
            per_kind: 0
        },
        &incoming,
        &[unit("old", &[])]
    )
    .is_err());
    assert!(evictions(
        Limits {
            total: 0,
            per_kind: 0
        },
        &incoming,
        &[unit("old", &[("a", usize::MAX)])]
    )
    .is_err());
}
