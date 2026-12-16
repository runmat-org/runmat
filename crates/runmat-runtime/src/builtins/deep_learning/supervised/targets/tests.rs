use super::*;
use runmat_value::{IntegerStorage, Tensor};

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn numeric_label_columns_keep_rank_zero_and_rank_one_admission() {
    let wide = (1_u64 << 53) + 1;
    for (shape, admitted) in [
        (vec![], false),
        (vec![1], true),
        (vec![2], false),
        (vec![2, 1], true),
        (vec![2, 0], false),
        (vec![1, 1, 1], false),
    ] {
        let len = shape.iter().product::<usize>();
        let integers = (0..len)
            .map(|index| if index == 0 { wide } else { 2 })
            .collect();
        let integer = Value::Tensor(
            Tensor::new_integer(IntegerStorage::U64(integers), shape.clone()).unwrap(),
        );
        let integer_labels = label_strings(&integer, "trainnet").unwrap();
        assert_eq!(
            integer_labels,
            admitted.then(|| {
                (0..len)
                    .map(|index| {
                        if index == 0 {
                            wide.to_string()
                        } else {
                            "2".into()
                        }
                    })
                    .collect()
            })
        );

        let floats = (0..len).map(|index| (index + 1) as f64).collect();
        let float = Value::Tensor(Tensor::new(floats, shape).unwrap());
        let float_labels = label_strings(&float, "trainnet").unwrap();
        assert_eq!(
            float_labels,
            admitted.then(|| (1..=len).map(|value| value.to_string()).collect())
        );
    }
}
