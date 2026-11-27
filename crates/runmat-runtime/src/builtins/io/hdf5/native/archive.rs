//! Selected-file admission for bounded native consumers of HDF5 archives.
//!
//! H5READ can follow normal HDF5 name resolution. Archive import instead
//! uses one opened file, verified hard links, and exact in-file datasets.
use hdf5::{
    dataset::Layout,
    types::{FixedAscii, FixedUnicode, TypeDescriptor, VarLenAscii, VarLenUnicode},
    Attribute, Dataset, Datatype, File, H5Type, LinkType,
};
use runmat_filesystem::{CapturedNativePath, NativePathIntent};
use std::{fmt, io, path::Path};

const NAME_BYTES: usize = 256;
const MAX_GROUP_LINKS: usize = 1024;
const MAX_ATTRIBUTES: usize = 32;
const MAX_FIXED_SCALAR_BYTES: usize = 64 * 1024;

#[derive(Debug)]
pub(in crate::builtins) enum Error {
    Io(io::Error),
    Hdf(hdf5::Error),
    Unsupported(&'static str),
    Invalid(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "{error}"),
            Self::Hdf(error) => write!(f, "{error}"),
            Self::Unsupported(message) | Self::Invalid(message) => f.write_str(message),
        }
    }
}

impl From<io::Error> for Error {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

impl From<hdf5::Error> for Error {
    fn from(error: hdf5::Error) -> Self {
        Self::Hdf(error)
    }
}

pub(in crate::builtins) struct Archive {
    // The native file closes before the captured authority is released.
    file: File,
    lease: CapturedNativePath,
    extent: u64,
}

impl Archive {
    pub(in crate::builtins) fn open(path: &Path, limit: u64) -> Result<Self, Error> {
        if usize::BITS < 64 {
            return Err(Error::Unsupported(
                "native HDF5 archive admission requires a 64-bit target",
            ));
        }
        let lease = runmat_filesystem::capture_native_path(path, NativePathIntent::Read)?.ok_or(
            Error::Unsupported("the filesystem has no native HDF5 path authority"),
        )?;
        lease.check_current()?;
        let metadata = std::fs::metadata(lease.path())?;
        if !metadata.is_file() || metadata.len() == 0 || metadata.len() > limit {
            return Err(Error::Invalid(
                "HDF5 archive has an inadmissible file extent",
            ));
        }
        lease.check_current()?;
        // Require a single ordinary file VFD, not family, multi-file or a
        // remote driver. HDF5 handles remain scoped to this grant.
        let mut builder = File::with_options();
        builder.with_fapl(|access| access.sec2());
        let file = super::descriptors::with_close_on_exec(lease.path(), |path| builder.open(path))?;
        let extent = file.size();
        if extent != metadata.len() {
            return Err(Error::Invalid("HDF5 file extent changed during open"));
        }
        lease.check_current()?;
        Ok(Self {
            file,
            lease,
            extent,
        })
    }

    pub(in crate::builtins) fn check(&self) -> Result<(), Error> {
        self.lease.check_current()?;
        if self.file.size() != self.extent {
            return Err(Error::Invalid(
                "HDF5 file extent changed during archive use",
            ));
        }
        Ok(())
    }

    pub(in crate::builtins) fn root(&self) -> Result<Group<'_>, Error> {
        self.check()?;
        Ok(Group {
            archive: self,
            group: self.file.group("/")?,
        })
    }
}

pub(in crate::builtins) struct Group<'a> {
    archive: &'a Archive,
    group: hdf5::Group,
}

fn name_is_local(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= NAME_BYTES
        && name != "."
        && name != ".."
        && name
            .bytes()
            .all(|byte| byte.is_ascii_graphic() && !matches!(byte, b'/' | b'\\'))
}

fn read_fixed_text<const N: usize, R>(
    archive: &Archive,
    attribute: &Attribute,
    dtype: &Datatype,
    count: usize,
    width: usize,
    decode: impl Fn(&[u8]) -> Result<R, Error>,
) -> Result<Vec<R>, Error> {
    fn read<T: H5Type, R>(
        archive: &Archive,
        attribute: &Attribute,
        count: usize,
        width: usize,
        bytes: impl Fn(&T) -> &[u8],
        decode: impl Fn(&[u8]) -> Result<R, Error>,
    ) -> Result<Vec<R>, Error> {
        let values = attribute.read_raw::<T>()?;
        archive.check()?;
        if values.len() != count {
            return Err(Error::Invalid("HDF5 fixed text changed extent during read"));
        }
        values
            .iter()
            .map(|value| {
                let value = bytes(value);
                if value.is_empty() || value.len() > width || value.contains(&0) {
                    return Err(Error::Invalid("invalid fixed-width HDF5 text"));
                }
                decode(value)
            })
            .collect()
    }

    // Equality includes padding and character set, so HDF5 can only widen a
    // fixed, null-padded string of the same encoding into our fixed buffer.
    if dtype == &Datatype::from_descriptor(&TypeDescriptor::FixedAscii(width))? {
        read(
            archive,
            attribute,
            count,
            width,
            FixedAscii::<N>::as_bytes,
            decode,
        )
    } else if dtype == &Datatype::from_descriptor(&TypeDescriptor::FixedUnicode(width))? {
        read(
            archive,
            attribute,
            count,
            width,
            FixedUnicode::<N>::as_bytes,
            |bytes| {
                // The library's text view assumes valid UTF-8; check the actual
                // file bytes before turning them into a Rust string.
                std::str::from_utf8(bytes)
                    .map_err(|_| Error::Invalid("invalid UTF-8 in fixed-width HDF5 text"))?;
                decode(bytes)
            },
        )
    } else {
        Err(Error::Unsupported(
            "expected null-padded fixed-width ASCII or UTF-8 HDF5 text",
        ))
    }
}

impl<'a> Group<'a> {
    pub(in crate::builtins) fn attribute_names(&self) -> Result<Vec<String>, Error> {
        self.archive.check()?;
        if self.group.loc_info()?.num_attrs > MAX_ATTRIBUTES {
            return Err(Error::Unsupported(
                "HDF5 group has too many archive attributes",
            ));
        }
        let names = self.group.attr_names()?;
        self.archive.check()?;
        if names.len() > MAX_ATTRIBUTES || !names.iter().all(|name| name_is_local(name)) {
            return Err(Error::Unsupported(
                "HDF5 archive attribute names exceed limits",
            ));
        }
        Ok(names)
    }

    /// Read only fixed-width scalar metadata. H5Aread has no caller-supplied
    /// transfer property list, and HDF5 sizes its VLEN conversion scratch
    /// from the serialized length before validating the heap object.
    pub(in crate::builtins) fn fixed_scalar_bytes(
        &self,
        name: &str,
        limit: usize,
    ) -> Result<Vec<u8>, Error> {
        self.archive.check()?;
        let attribute = self.group.attr(name)?;
        let space = attribute.space()?;
        if !space.is_scalar() {
            return Err(Error::Invalid("expected a scalar HDF5 metadata attribute"));
        }
        let dtype = attribute.dtype()?;
        if dtype.is::<VarLenAscii>() || dtype.is::<VarLenUnicode>() {
            return Err(Error::Unsupported(
                "stock variable-length HDF5 metadata has no bounded read route",
            ));
        }
        let width = dtype.size();
        if width == 0 || width > limit.min(MAX_FIXED_SCALAR_BYTES) {
            return Err(Error::Invalid(
                "HDF5 metadata exceeds its admitted byte extent",
            ));
        }
        read_fixed_text::<MAX_FIXED_SCALAR_BYTES, _>(
            self.archive,
            &attribute,
            &dtype,
            1,
            width,
            |bytes| Ok(bytes.to_vec()),
        )?
        .pop()
        .ok_or(Error::Invalid(
            "HDF5 scalar metadata changed extent during read",
        ))
    }

    pub(in crate::builtins) fn links(&self) -> Result<Vec<String>, Error> {
        self.archive.check()?;
        let initial: Result<Vec<String>, Error> = Ok(Vec::new());
        let result = self
            .group
            .iter_visit_default(initial, |_, name, info, state| {
                let Ok(names) = state else { return false };
                if info.link_type != LinkType::Hard {
                    *state = Err(Error::Unsupported(
                        "non-hard HDF5 links are outside archive admission",
                    ));
                    return false;
                }
                if names.len() == MAX_GROUP_LINKS || !name_is_local(name) {
                    *state = Err(Error::Invalid("HDF5 group exceeds archive link limits"));
                    return false;
                }
                names.push(name.to_owned());
                true
            })??;
        self.archive.check()?;
        Ok(result)
    }

    fn hard_child(&self, name: &str) -> Result<(), Error> {
        if !name_is_local(name) {
            return Err(Error::Invalid("invalid HDF5 archive member name"));
        }
        self.archive.check()?;
        let (_, link) =
            self.group
                .iter_visit_default((0usize, None), |_, candidate, info, (seen, link)| {
                    if *seen == MAX_GROUP_LINKS {
                        return false;
                    }
                    *seen += 1;
                    if candidate == name {
                        *link = Some(info.link_type);
                        return false;
                    }
                    true
                })?;
        let Some(link) = link else {
            return Err(Error::Invalid("missing named HDF5 archive member"));
        };
        if link != LinkType::Hard {
            return Err(Error::Unsupported(
                "non-hard HDF5 links are outside archive admission",
            ));
        }
        let loc = self.group.loc_info_by_name(name)?;
        if loc.num_links != 1 || loc.fileno != self.group.loc_info()?.fileno {
            return Err(Error::Unsupported(
                "HDF5 archive members must have one local owner",
            ));
        }
        self.archive.check()
    }

    pub(in crate::builtins) fn group(&self, name: &str) -> Result<Self, Error> {
        self.hard_child(name)?;
        Ok(Self {
            archive: self.archive,
            group: self.group.group(name)?,
        })
    }

    pub(in crate::builtins) fn fixed_names(
        &self,
        name: &str,
        limit: usize,
    ) -> Result<Vec<String>, Error> {
        self.archive.check()?;
        let attribute = self.group.attr(name)?;
        let shape = attribute.space()?.shape();
        let [count] = shape.as_slice() else {
            return Err(Error::Invalid(
                "expected a one-dimensional HDF5 name attribute",
            ));
        };
        if *count > limit {
            return Err(Error::Invalid("HDF5 name attribute has too many names"));
        }
        if *count == 0 {
            // Legacy Keras writes an empty numeric vector for a layer
            // without parameters. No data transfer is required.
            return Ok(Vec::new());
        }
        let dtype = attribute.dtype()?;
        if dtype.is::<VarLenAscii>() || dtype.is::<VarLenUnicode>() {
            return Err(Error::Unsupported(
                "variable-length HDF5 names have no bounded read route",
            ));
        }
        let width = dtype.size();
        if !(1..=NAME_BYTES).contains(&width) {
            return Err(Error::Unsupported(
                "expected bounded fixed-width HDF5 names",
            ));
        }
        read_fixed_text::<NAME_BYTES, _>(self.archive, &attribute, &dtype, *count, width, |bytes| {
            // A Unicode storage type does not widen the archive link grammar.
            if !bytes.iter().all(u8::is_ascii_graphic) {
                return Err(Error::Invalid("invalid HDF5 name attribute text"));
            }
            std::str::from_utf8(bytes)
                .map(str::to_owned)
                .map_err(|_| Error::Invalid("invalid HDF5 name attribute text"))
        })
    }

    pub(in crate::builtins) fn floating(
        &self,
        name: &str,
        expected: &[usize],
    ) -> Result<Floating<'a>, Error> {
        self.hard_child(name)?;
        let dataset = self.group.dataset(name)?;
        if dataset.space()?.shape().as_slice() != expected {
            return Err(Error::Invalid(
                "HDF5 parameter shape disagrees with the model",
            ));
        }
        let dtype = dataset.dtype()?;
        let class = if dtype.is::<f32>() {
            FloatClass::Single
        } else if dtype.is::<f64>() {
            FloatClass::Double
        } else {
            return Err(Error::Unsupported(
                "HDF5 weights require native IEEE single or double",
            ));
        };
        let elements = expected
            .iter()
            .try_fold(1usize, |total, &dim| total.checked_mul(dim))
            .filter(|len| *len > 0)
            .ok_or(Error::Invalid("HDF5 weight extent overflows"))?;
        let bytes = (elements as u64)
            .checked_mul(match class {
                FloatClass::Single => 4,
                FloatClass::Double => 8,
            })
            .ok_or(Error::Invalid("HDF5 weight extent overflows"))?;
        let create = dataset.dcpl()?;
        if create.get_layout()? != Layout::Contiguous || !create.get_filters()?.is_empty() {
            return Err(Error::Unsupported(
                "HDF5 weights must use unfiltered contiguous storage",
            ));
        }
        let offset = dataset
            .offset()
            .filter(|&offset| offset > 0)
            .ok_or(Error::Unsupported(
                "HDF5 weights require allocated in-file storage",
            ))?;
        // The offset is necessary, and also reject external data explicitly.
        if !create.get_external()?.is_empty() {
            return Err(Error::Unsupported(
                "external HDF5 weight data are not admitted",
            ));
        }
        if dataset.storage_size() != bytes
            || offset
                .checked_add(bytes)
                .is_none_or(|end| end > self.archive.extent)
        {
            return Err(Error::Invalid(
                "HDF5 dataset bytes exceed the opened file extent",
            ));
        }
        self.archive.check()?;
        Ok(Floating {
            archive: self.archive,
            dataset,
            class,
            elements,
            offset,
            bytes,
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::builtins) enum FloatClass {
    Single,
    Double,
}

pub(in crate::builtins) enum Words {
    Single(Vec<f32>),
    Double(Vec<f64>),
}

pub(in crate::builtins) struct Floating<'a> {
    archive: &'a Archive,
    dataset: Dataset,
    pub(in crate::builtins) class: FloatClass,
    elements: usize,
    offset: u64,
    bytes: u64,
}

impl Floating<'_> {
    pub(in crate::builtins) fn range(&self) -> std::ops::Range<u64> {
        self.offset..self.offset + self.bytes
    }

    pub(in crate::builtins) fn read(&self) -> Result<Words, Error> {
        self.archive.check()?;
        let (words, count) = match self.class {
            FloatClass::Single => {
                let words = self.dataset.read_raw::<f32>()?;
                let count = words.len();
                (Words::Single(words), count)
            }
            FloatClass::Double => {
                let words = self.dataset.read_raw::<f64>()?;
                let count = words.len();
                (Words::Double(words), count)
            }
        };
        self.archive.check()?;
        if count != self.elements {
            return Err(Error::Invalid(
                "HDF5 dataset length changed after admission",
            ));
        }
        Ok(words)
    }
}
