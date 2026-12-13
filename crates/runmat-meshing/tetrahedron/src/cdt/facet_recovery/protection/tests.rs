use super::*;
use conforming_split::ProtectedFacetSplit;

fn triangle(indices: [u8; 3]) -> DelaunayRecoveredFacetTriangle {
    DelaunayRecoveredFacetTriangle {
        node_identities: indices.map(|index| StableDigest::from_bytes([index; 32])),
    }
}
fn check(protection: &FacetProtection, expected: &[DelaunayRecoveredFacetTriangle]) {
    assert_eq!(protection.triangles, expected);
    assert_eq!(protection.index.triangles(), expected);
    let faces = expected
        .iter()
        .map(|triangle| {
            let mut face = triangle.node_identities;
            face.sort_unstable();
            face
        })
        .collect::<BTreeSet<_>>();
    assert_eq!(protection.faces, faces);
    assert_eq!(
        protection.ordered_faces(),
        faces.into_iter().collect::<Vec<_>>()
    );
}

#[test]
fn oriented_lineage_and_duplicate_split_children_keep_exact_protection() {
    let [forward, reverse, first, second, final_child] =
        [[1, 2, 3], [1, 3, 2], [1, 2, 4], [1, 3, 4], [1, 2, 5]].map(triangle);
    let mut protection = FacetProtection::default();
    for value in [forward, reverse, forward] {
        protection.insert(value);
    }
    check(&protection, &[forward, reverse]);
    protection.apply_splits(
        &mut [],
        vec![ProtectedFacetSplit {
            source: forward,
            children: vec![first, second],
        }],
    );
    check(&protection, &[first, second, reverse]);
    protection.apply_splits(
        &mut [],
        vec![ProtectedFacetSplit {
            source: reverse,
            children: vec![first],
        }],
    );
    check(&protection, &[first, second, first]);
    protection.apply_splits(
        &mut [],
        vec![ProtectedFacetSplit {
            source: first,
            children: vec![final_child],
        }],
    );
    check(&protection, &[final_child, second, first]);
    protection.insert(first);
    check(&protection, &[final_child, second, first]);
}

#[test]
fn capped_faces_borrow_the_maintained_set_and_restore_it() {
    let [kept, facet, also_kept] = [[1, 2, 3], [4, 6, 5], [3, 2, 1]].map(triangle);
    let mut protection = FacetProtection::default();
    protection.insert(kept);
    let before = protection.faces.clone();
    let sorted = |triangle: DelaunayRecoveredFacetTriangle| {
        let mut face = triangle.node_identities;
        face.sort_unstable();
        face
    };
    {
        // A cap face already protected (in another orientation) stays protected after the step.
        let mut capped = CappedFaces::new(
            &mut protection.faces,
            [facet.node_identities, also_kept.node_identities],
        );
        let with_cap = capped.with_cap().clone();
        assert_eq!(
            with_cap,
            before
                .iter()
                .copied()
                .chain([sorted(facet)])
                .collect::<BTreeSet<_>>()
        );
        assert_eq!(*capped.without_cap(), before);
        assert_eq!(*capped.with_cap(), with_cap);
    }
    assert_eq!(protection.faces, before);
    check(&protection, &[kept]);
}

/// Splitting the same spot again and again exhausts the key gap there; the index relabels and
/// keeps list order, and a removal takes the last occurrence as the list does.
#[test]
fn edge_index_keeps_list_order_through_relabels_and_removals() {
    let mut protection = FacetProtection::default();
    let [low, high] = [[1, 2, 3], [7, 8, 9]].map(triangle);
    protection.insert(low);
    protection.insert(high);
    let mut expected = vec![low, high];
    let mut source = low;
    for round in 0..120_u8 {
        let children = [[10, 11, round], [12, 13, round], [14, 15, round]].map(triangle);
        protection.apply_splits(
            &mut [],
            vec![ProtectedFacetSplit {
                source,
                children: children.to_vec(),
            }],
        );
        let position = expected.iter().position(|entry| *entry == source).unwrap();
        expected.splice(position..=position, children);
        // The middle child is split next, so the gap keeps shrinking at one place.
        source = children[1];
        check(&protection, &expected);
    }
    let last = expected[expected.len() - 2];
    assert!(protection.remove(last));
    let position = expected.iter().rposition(|entry| *entry == last).unwrap();
    expected.remove(position);
    check(&protection, &expected);
}
