use super::*;

#[test]
fn complex_integer_order_is_exact_at_uint64_limits() {
    let maximum = IntValue::U64(u64::MAX);
    let below = IntValue::U64(u64::MAX - 1);
    let one = IntValue::U64(1);
    let zero = IntValue::U64(0);
    assert_eq!(
        compare_complex((&below, &one), (&maximum, &zero), false, false),
        Ordering::Less
    );
}

#[test]
fn complex_integer_magnitude_ties_follow_phase_on_open_closed_interval() {
    let negative = IntValue::I64(-5);
    let positive = IntValue::I64(5);
    let zero = IntValue::I64(0);
    let values = [
        (&zero, &negative),
        (&positive, &zero),
        (&zero, &positive),
        (&negative, &zero),
    ];
    for pair in values.windows(2) {
        assert_eq!(
            compare_complex(pair[0], pair[1], false, false),
            Ordering::Less
        );
    }
    assert_eq!(
        compare_complex((&positive, &zero), (&negative, &zero), false, false),
        Ordering::Less
    );
}

#[test]
fn complex_integer_real_method_and_descending_reverse_both_components() {
    let one = IntValue::I32(1);
    let two = IntValue::I32(2);
    let three = IntValue::I32(3);
    assert_eq!(
        compare_complex((&one, &three), (&two, &one), false, true),
        Ordering::Less
    );
    assert_eq!(
        compare_complex((&one, &three), (&one, &two), true, true),
        Ordering::Less
    );
}
