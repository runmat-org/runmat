use super::*;
use runmat_analysis_core::{AnalysisFieldLayout, FieldLocation, ObservationQuantity};

#[test]
fn page_values_preserve_real_and_complex_numeric_semantics() {
    let Value::Tensor(real) =
        page_values_to_value(AnalysisFieldPageValues::Real(vec![1.0, 2.0]), 2).expect("real page")
    else {
        panic!("real page must be a tensor")
    };
    assert_eq!(real.shape(), vec![2, 1]);
    assert_eq!(real.materialize_f64(), vec![1.0, 2.0]);

    let Value::ComplexTensor(complex) = page_values_to_value(
        AnalysisFieldPageValues::ComplexInterleaved(vec![1.0, -2.0, 3.0, 4.0]),
        2,
    )
    .expect("complex page") else {
        panic!("complex page must be a complex tensor")
    };
    assert_eq!(complex.shape(), vec![2, 1]);
    assert_eq!(complex.materialize_f64(), vec![(1.0, -2.0), (3.0, 4.0)]);
}

#[test]
fn page_values_reject_storage_count_mismatches() {
    assert!(page_values_to_value(AnalysisFieldPageValues::Real(vec![1.0]), 2).is_err());
    assert!(page_values_to_value(
        AnalysisFieldPageValues::ComplexInterleaved(vec![1.0, 2.0, 3.0]),
        2,
    )
    .is_err());
}

#[test]
fn complex_page_exposes_one_based_progress_without_flattening_phase() {
    let mut descriptor = crate::analysis::AnalysisFieldDescriptor::from_field(
        &runmat_analysis_core::AnalysisField::host_f64(
            "structural.displacement",
            AnalysisFieldLayout::scalar(ObservationQuantity::Displacement, FieldLocation::Global),
            vec![4],
            vec![0.0; 4],
        ),
    );
    descriptor.numeric_representation = Some(
            runmat_analysis_fea::results::field::RecoveredFieldNumericRepresentation::ComplexInterleaved,
        );
    let sample = super::super::values::quantity_to_value(
        FIELD_PAGE_NAME,
        super::super::values::FREQUENCY_CLASS,
        "hertz",
        40.0,
    )
    .expect("frequency sample");
    let page = page_to_value(
        AnalysisFieldPageResult {
            run_id: "run-frequency".into(),
            field_id: "structural.displacement".into(),
            descriptor,
            values: AnalysisFieldPageValues::ComplexInterleaved(vec![1.0, -2.0, 3.0, 4.0]),
            offset: 1,
            count: 2,
            total_count: 4,
            truncated: true,
        },
        sample,
    )
    .expect("complex field page");
    let Value::Object(page) = page else {
        panic!("expected page object")
    };
    assert_eq!(
        page.properties().get("start"),
        Some(&Value::Int(IntValue::U64(2)))
    );
    assert_eq!(
        page.properties().get("next_start"),
        Some(&Value::Int(IntValue::U64(4)))
    );
    assert_eq!(page.properties().get("has_more"), Some(&Value::Bool(true)));
    assert_eq!(
        page.properties().get("numeric_representation"),
        Some(&Value::String("complex".into()))
    );
    let Some(Value::ComplexTensor(values)) = page.properties().get("values") else {
        panic!("expected native complex values")
    };
    assert_eq!(values.materialize_f64(), vec![(1.0, -2.0), (3.0, 4.0)]);
}
