use super::NetworkOutputLayout;

#[test]
fn unformatted_output_layout_depends_on_rank_not_tape_state() {
    assert_eq!(
        NetworkOutputLayout::MatchInputRank.resolve(3, 3),
        NetworkOutputLayout::Preserve
    );
    assert_eq!(
        NetworkOutputLayout::MatchInputRank.resolve(3, 2),
        NetworkOutputLayout::ObservationMajor
    );
}
