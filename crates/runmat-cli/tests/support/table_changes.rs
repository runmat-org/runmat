//! Loads from tables that are constant between their times, or that end beside a value that isn't
//! zero. Every table here holds its value until 4.5 steps have passed and drops to zero.

use super::*;

/// The three tables that say "`on` until `at`, then `off`", up to `end`.
fn tables(on: &str, off: &str, at: &str, end: &str) -> [String; 3] {
    let table = |middle: &str, last: &str, policy: &str| {
        format!(
            "
        samples = [{{ at = 0 s, value = {on} }}, {{ at = {at}, value = {middle} }}{last}]
        {policy}
    "
        )
    };
    let last = format!(", {{ at = {end}, value = {off} }}");
    [
        table(
            off,
            &last,
            "interpolation = left_endpoint; extrapolation = reject",
        ),
        table(
            on,
            &last,
            "interpolation = right_endpoint; extrapolation = reject",
        ),
        table(on, "", "interpolation = linear; extrapolation = zero"),
    ]
}

#[test]
fn a_current_from_a_table_that_ends_between_steps_heats_until_then() {
    for table in tables("18000 A", "0 A", "4.5 s", "20 s") {
        assert_stored(
            &seconds(ELECTROTHERMAL, &current_signal(&table)).0,
            off_at(4.5),
        );
    }
}

#[test]
fn a_voltage_from_a_table_that_ends_between_steps_heats_until_then() {
    let ground = sampled("{ at = 0 s, value = 0 V }, { at = 20 s, value = 0 V }", "");
    for table in tables("0.3 V", "0 V", "4.5 s", "20 s") {
        let model = voltages(&table, &ground);
        assert_stored(&seconds(ELECTROTHERMAL, &model).0, off_at(4.5));
    }
}

#[test]
fn a_heat_source_from_a_table_that_ends_between_steps_heats_until_then() {
    for table in tables("540000 W/m^3", "0 W/m^3", "4.5 s", "20 s") {
        let model = format!(
            "
    signal source : heat_generation_density over time {{ {table} }}
    excitation source {{ heat_generation {{ target = geometry.bar.region.body; signal = signal.source }} }}
    load insulated {{ thermal.heat_flux {{ target = geometry.bar.region.end_b; value = 0 W/m^2 }} }}
    load_case heated {{ include excitation.source; include excitation.rising }}{RISING_FLUX}"
        );
        assert_stored(&seconds("thermal transient", &model).0, |second| {
            off_at(4.5)(second) + risen(second)
        });
    }
}

#[test]
fn a_heat_source_that_a_table_ends_on_a_step_heats_that_step() {
    for table in tables("540000 W/m^3", "0 W/m^3", "5 s", "20 s") {
        let model = format!(
            "
    signal source : heat_generation_density over time {{ {table} }}
    excitation source {{ heat_generation {{ target = geometry.bar.region.body; signal = signal.source }} }}
    load insulated {{ thermal.heat_flux {{ target = geometry.bar.region.end_b; value = 0 W/m^2 }} }}
    load_case heated {{ include excitation.source }}"
        );
        assert_stored(&seconds("thermal transient", &model).0, off_at(5.0));
    }
}

/// Pushes the whole bar sideways, without bending it, by a force with the signal `brief` beside
/// one of 78.5 kN/m³ that lasts. On 7850 kg/m³ each gives 10 m/s². Compares every node after 1 ms.
fn assert_pushed(brief: &str, expected_m: f64) {
    let model = format!(
        "
    constraint slide {{ structural.symmetry {{ target = geometry.bar.region.end_a }} }}
    signal brief : body_force_density over time {{ {brief} frame = global }}
    signal lasting : body_force_density over constant {{ value = [0, 78500, 0] N/m^3; frame = global }}
    excitation brief {{ body_force {{ target = geometry.bar.region.body; signal = signal.brief }} }}
    excitation lasting {{ body_force {{ target = geometry.bar.region.body; signal = signal.lasting }} }}
    load_case pushed {{ include excitation.brief; include excitation.lasting }}
    initial at_rest {{
        structural.velocity {{ target = whole_model; uniform = [0 m/s, 0 m/s, 0 m/s]; frame = global }}
    }}"
    );
    let end = 1.0e-3;
    let study = push("", "")
        .replace("end_time = 2 ms", "end_time = 1 ms")
        .replace("time_step = 0.2 ms", "time_step = 0.1 ms");
    let expected = expected_m + 10.0 * end * end / 2.0;
    for node in displacements(&bar(&model, &study), &[end]).remove(0) {
        assert_close(node[1], expected, 1.0e-6 * expected);
    }
}

#[test]
fn a_force_from_a_table_that_ends_between_steps_pushes_until_then() {
    let (on, end) = (4.5e-4, 1.0e-3);
    for table in tables("[0, 78500, 0] N/m^3", "[0, 0, 0] N/m^3", "0.45 ms", "2 ms") {
        assert_pushed(&table, 10.0 * (on * on / 2.0 + on * (end - on)));
    }
}

#[test]
fn a_force_that_a_table_begins_just_after_the_start_acts_from_the_start() {
    // A right-endpoint table has its first value only at 0 s and the next one right after it.
    let table = "
        samples = [{ at = 0 s, value = [0, 0, 0] N/m^3 }, { at = 2 ms, value = [0, 78500, 0] N/m^3 }]
        interpolation = right_endpoint
        extrapolation = reject
    ";
    let end = 1.0e-3;
    assert_pushed(table, 10.0 * end * end / 2.0);
}
