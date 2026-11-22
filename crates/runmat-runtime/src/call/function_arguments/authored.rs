use runmat_value::ExactArrayStorage;

/// Retained marks on the physical supplied argument slots. Presence with
/// no pairs proves that this call was authored positionally.
pub(super) type RetainedAuthoredArguments = ExactArrayStorage<usize>;

/// The authored named pair starts in the current logical argument window.
#[derive(Clone, Copy, Debug)]
pub struct AuthoredArgumentWindow<'a> {
    starts: &'a [usize],
    supplied_start: usize,
    prefix: usize,
}

impl<'a> AuthoredArgumentWindow<'a> {
    pub(super) fn selected(
        starts: &'a [usize],
        range: std::ops::Range<usize>,
        prefix: usize,
    ) -> Result<Self, crate::RuntimeError> {
        let first = starts.partition_point(|&slot| slot < range.start);
        let end = starts.partition_point(|&slot| slot < range.end);
        if !range.is_empty()
            && ((first > 0 && starts[first - 1] + 1 == range.start)
                || (end > first && starts[end - 1] + 1 == range.end))
        {
            return Err(invalid_authored_arguments());
        }
        Ok(Self {
            starts: &starts[first..end],
            supplied_start: range.start,
            prefix,
        })
    }

    pub fn named_pair_starts(self) -> impl ExactSizeIterator<Item = usize> + 'a {
        self.starts
            .iter()
            .map(move |&slot| self.prefix + (slot - self.supplied_start))
    }
}

pub(super) fn invalid_authored_arguments() -> crate::RuntimeError {
    crate::runtime_error::semantic_error(
        "RunMat:Call:AuthoredArguments",
        "authored argument positions do not match the retained call inputs",
    )
}
