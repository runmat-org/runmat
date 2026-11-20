//! Immutable RGBA pixels for the shared overlay. No file or URL authority lives here.

use serde::{de, Deserialize, Deserializer, Serialize};

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "RasterWire", rename_all = "camelCase")]
pub struct UiTableRasterIcon {
    width: u16,
    height: u16,
    rgba: Box<[u8]>,
}

impl UiTableRasterIcon {
    pub const MAX_SIDE: usize = 128;
    pub(crate) const MAX_RGBA_BYTES: usize = Self::MAX_SIDE * Self::MAX_SIDE * 4;

    /// Accept already prepared RGBA8 pixels from a bounded ingress.
    pub fn from_rgba8(width: u16, height: u16, rgba: Box<[u8]>) -> Result<Self, &'static str> {
        let [w, h] = [usize::from(width), usize::from(height)];
        if !(1..=Self::MAX_SIDE).contains(&w)
            || !(1..=Self::MAX_SIDE).contains(&h)
            || rgba.len() != w * h * 4
        {
            return Err(
                "overlay icon must have bounded nonzero dimensions and exact RGBA8 storage",
            );
        }
        Ok(Self {
            width,
            height,
            rgba,
        })
    }

    pub fn size(&self) -> [usize; 2] {
        [usize::from(self.width), usize::from(self.height)]
    }

    pub fn rgba8(&self) -> &[u8] {
        &self.rgba
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RasterWire {
    width: u16,
    height: u16,
    #[serde(deserialize_with = "bounded_rgba")]
    rgba: Box<[u8]>,
}

impl TryFrom<RasterWire> for UiTableRasterIcon {
    type Error = &'static str;

    fn try_from(wire: RasterWire) -> Result<Self, Self::Error> {
        Self::from_rgba8(wire.width, wire.height, wire.rgba)
    }
}

fn bounded_rgba<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Box<[u8]>, D::Error> {
    bounded_sequence::<D, u8, { UiTableRasterIcon::MAX_RGBA_BYTES }>(deserializer)
        .map(Vec::into_boxed_slice)
}

pub(crate) fn bounded_sequence<'de, D, T, const MAX: usize>(
    deserializer: D,
) -> Result<Vec<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    struct BoundedSequence<T, const MAX: usize>(std::marker::PhantomData<T>);

    impl<'de, T: Deserialize<'de>, const MAX: usize> de::Visitor<'de> for BoundedSequence<T, MAX> {
        type Value = Vec<T>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "an array of at most {MAX} elements")
        }

        fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let capacity = seq.size_hint().unwrap_or(0);
            if capacity > MAX {
                return Err(de::Error::invalid_length(capacity, &self));
            }
            let mut items = Vec::with_capacity(capacity);
            while items.len() < MAX {
                let Some(item) = seq.next_element()? else {
                    return Ok(items);
                };
                if items.len() == items.capacity() {
                    items.reserve_exact(items.len().max(16).min(MAX - items.len()));
                }
                items.push(item);
            }
            if seq.next_element::<de::IgnoredAny>()?.is_some() {
                return Err(de::Error::invalid_length(MAX + 1, &self));
            }
            Ok(items)
        }
    }

    deserializer.deserialize_seq(BoundedSequence::<T, MAX>(std::marker::PhantomData))
}
