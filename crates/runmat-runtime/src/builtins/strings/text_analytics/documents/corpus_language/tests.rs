use super::*;
use runmat_value::{CellArray, StringArray};

fn char_row(text: &str) -> Value {
    Value::CharArray(CharArray::new_row(text))
}

#[test]
fn corpus_language_classifies_the_whole_text_and_returns_character_codes() {
    let jp = Value::StringArray(
        StringArray::new(
            vec![
                "これから日本語で文章を書きます。".to_owned(),
                "来週の会議で研究の結果を説明します。".to_owned(),
            ],
            vec![2, 1],
        )
        .unwrap(),
    );
    let ko = Value::Cell(
        CellArray::new(
            vec![
                char_row("안녕하세요. 오늘은 날씨가 좋아서 친구와 산책을 했습니다."),
                char_row("다음 주에는 집에서 책을 읽을 계획입니다."),
            ],
            1,
            2,
        )
        .unwrap(),
    );
    let cases = [
        (char_row("The data from our experiment confirms that the temperature rose overnight."), "en"),
        (Value::string("Die Ergebnisse der Untersuchung zeigen, dass die Temperatur über Nacht gestiegen ist."), "de"),
        (jp, "ja"),
        (ko, "ko"),
    ];
    for (input, code) in cases {
        let output = futures::executor::block_on(corpus_language_builtin(None, input)).unwrap();
        assert_eq!(output, char_row(code));
    }
    for input in [Value::Num(42.0), char_row("! 1234 ...")] {
        let error = futures::executor::block_on(corpus_language_builtin(None, input)).unwrap_err();
        assert_eq!(
            error.identifier(),
            Some("RunMat:corpusLanguage:InvalidInput")
        );
    }
}
