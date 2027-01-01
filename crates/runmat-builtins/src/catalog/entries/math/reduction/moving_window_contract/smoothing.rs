//! Positions are relative to the controls following the data argument.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SmoothingToken {
    Unknown,
    Value,
    Mean,
    Median,
    Missing,
    Factor,
    Points,
    Other,
}

impl SmoothingToken {
    pub fn keyword(word: &str) -> Self {
        match word.to_ascii_lowercase().as_str() {
            "movmean" => Self::Mean,
            "movmedian" => Self::Median,
            "omitmissing" | "omitnan" | "includenan" | "includemissing" => Self::Missing,
            "smoothingfactor" => Self::Factor,
            "samplepoints" => Self::Points,
            _ => Self::Other,
        }
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct SmoothingControls {
    pub dimension: Option<usize>,
    pub median: bool,
    pub window: Option<usize>,
    pub flag: Option<usize>,
    pub factor: Option<usize>,
    pub points: Option<usize>,
}

impl SmoothingControls {
    pub const MAX_CONTROLS: usize = 7; // dimension, method, flag and two name/value pairs
    pub fn factor_value(value: Option<f64>) -> Result<f64, &'static str> {
        value
            .filter(|x| (0.0..=1.0).contains(x))
            .ok_or("SmoothingFactor must lie in [0,1]")
    }

    /// An unknown positional argument may change how the entire suffix binds.
    /// The value after a known name never changes the next option's position.
    pub fn bind(tokens: &[SmoothingToken]) -> Result<Option<Self>, &'static str> {
        use SmoothingToken::*;
        if tokens.len() > Self::MAX_CONTROLS {
            return Err("too many smoothing controls");
        }
        let mut plan = Self::default();
        let mut i = 0;
        if tokens.first() == Some(&Value) {
            plan.dimension = Some(i);
            i += 1;
        }
        if let Some(method @ (Mean | Median)) = tokens.get(i) {
            plan.median = *method == Median;
            i += 1;
            if tokens.get(i) == Some(&Value) {
                plan.window = Some(i);
                i += 1;
            }
        }
        while let Some(token) = tokens.get(i) {
            match token {
                Unknown => return Ok(None),
                Missing if plan.flag.is_none() => plan.flag = Some(i),
                Factor | Points => {
                    i += 1;
                    if i == tokens.len() {
                        return Err("expected a value after the smoothing option");
                    }
                    if *token == Factor {
                        if plan.window.is_some() || plan.factor.replace(i).is_some() {
                            return Err("specify one window or SmoothingFactor");
                        }
                    } else if plan.points.replace(i).is_some() {
                        return Err("specify SamplePoints only once");
                    }
                }
                _ => return Err("expected movmean, movmedian or a supported smoothing option"),
            }
            i += 1;
        }
        Ok(Some(plan))
    }
}
