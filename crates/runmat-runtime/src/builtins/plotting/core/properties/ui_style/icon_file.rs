//! Prepared table icon from one bounded file selected by the invoking workspace.

use image::{io::Reader as ImageReader, ImageFormat};
use runmat_filesystem as fs;
use runmat_plot::plots::figure::{UiTableIcon, UiTableRasterIcon};
use std::{
    borrow::Cow,
    future::{poll_fn, Future},
    io::{self, Cursor},
    path::{Component, Path, PathBuf},
    sync::Arc,
    task::Poll,
};

use super::icon_svg;
use crate::builtins::{
    common::path_state::PathEntry,
    plotting::{coordinate_admission::CoordinateWork, plotting_error, plotting_error_with_source},
};
use crate::{
    context::selected_file_input::CapturedFileInput, context::RuntimeContext, BuiltinResult,
    RuntimeError,
};

/// Largest Icon file read.
pub(super) const MAX_FILE_BYTES: usize = 8 * 1024 * 1024;
const MAX_DECODE_ALLOCATION: u64 = 256 * 1024 * 1024;
const MAX_SEARCH_ROOTS: usize = 256;
const MAX_SEARCH_ROOT_BYTES: usize = 4096;

#[derive(Debug, PartialEq)]
pub(super) struct IconFile<'a> {
    name: Cow<'a, str>,
    format: IconFormat,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum IconFormat {
    Raster(ImageFormat),
    Svg,
}

impl<'a> IconFile<'a> {
    pub(super) fn parse(name: Cow<'a, str>) -> BuiltinResult<Self> {
        if !literal_file_path(&name) {
            return Err(plotting_error(
                "uistyle",
                "uistyle: Icon expects a workspace filename, not a URL or device path",
            ));
        }
        let extension = Path::new(&*name).extension();
        let format = if extension
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("svg"))
        {
            IconFormat::Svg
        } else {
            match extension.and_then(ImageFormat::from_extension) {
                Some(format @ (ImageFormat::Png | ImageFormat::Gif | ImageFormat::Jpeg)) => {
                    IconFormat::Raster(format)
                }
                _ => {
                    return Err(plotting_error(
                        "uistyle",
                        "uistyle: Icon filenames must use a PNG, JPEG, GIF or SVG extension",
                    ))
                }
            }
        };
        Ok(Self { name, format })
    }

    pub(super) async fn prepare(
        &self,
        runtime: &RuntimeContext,
        work: &CoordinateWork<'_>,
        check_table: &impl Fn() -> BuiltinResult<()>,
    ) -> BuiltinResult<UiTableIcon> {
        work.check()?;
        check_table()?;
        runtime
            .service_ports()
            .require_selected_local_effect(runmat_types::EffectKind::FilesystemRead)?;
        let requested = Path::new(&*self.name);
        let mut components = requested.components();
        let is_bare = matches!(components.next(), Some(Component::Normal(_)))
            && components.next().is_none()
            && !self.name.contains(['/', '\\']);
        let (input, cwd, namespace) = {
            let _scope = runtime.enter();
            let (provider, cwd) =
                fs::capture_provider_for_paths(&[requested]).map_err(file_error)?;
            let namespace = provider.path_namespace();
            let path =
                absolute_candidate(namespace, cwd.as_deref(), requested).map_err(file_error)?;
            (
                CapturedFileInput::from_selected(provider, path, "table Icon")
                    .map_err(file_error)?,
                cwd,
                namespace,
            )
        };
        let search = if is_bare { runtime.search_path() } else { None };
        let captured_search = search
            .map(|path| path.snapshot_bounded(MAX_SEARCH_ROOTS, MAX_SEARCH_ROOT_BYTES))
            .transpose()
            .map_err(file_error)?;
        let revision = captured_search.as_ref().map(|(revision, _)| *revision);
        let check = || {
            work.check()?;
            check_table()?;
            if search.is_some_and(|path| {
                Some(path.generation()) != revision || !path.source_authority_current()
            }) {
                return Err(plotting_error(
                    "addStyle",
                    "addStyle: selected Icon search path changed during read",
                ));
            }
            input.check().map_err(file_error)
        };

        let read = async {
            let check_io = || check().map_err(|_| io::Error::from(io::ErrorKind::Interrupted));
            match input
                .read_direct_at(input.path(), MAX_FILE_BYTES, &check_io)
                .await
            {
                Ok(bytes) => return Ok(bytes),
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(error),
            }
            if let Some((_, roots)) = &captured_search {
                for PathEntry { path: root, .. } in roots {
                    check_io()?;
                    if !literal_file_path(root) {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "selected Icon search root is not a literal workspace path",
                        ));
                    }
                    let root = absolute_candidate(namespace, cwd.as_deref(), Path::new(root))?;
                    let candidate = root.join(requested);
                    if candidate == input.path() {
                        continue;
                    }
                    match input
                        .read_direct_at(&candidate, MAX_FILE_BYTES, &check_io)
                        .await
                    {
                        Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                        result => return result,
                    }
                }
            }
            Err(io::Error::new(
                io::ErrorKind::NotFound,
                "Icon was not found in the selected workspace",
            ))
        };
        let mut read = std::pin::pin!(read);
        let budget = runtime.cpu_cooperation();
        let bytes = budget
            .await_cancellable(runtime.scope(poll_fn(|cx| {
                if let Err(error) = check() {
                    return Poll::Ready(Err(error));
                }
                match read.as_mut().poll(cx) {
                    Poll::Pending => Poll::Pending,
                    Poll::Ready(result) => {
                        Poll::Ready(check().and_then(|()| result.map_err(file_error)))
                    }
                }
            })))
            .await
            .map_err(|error| error.into_runtime_error_in_context(Some(runtime)))??;
        check()?;
        let pixels = match self.format {
            IconFormat::Raster(format) => decode(&bytes, format)?,
            IconFormat::Svg => icon_svg::render(&bytes)?,
        };
        check()?;
        Ok(UiTableIcon::Raster(Arc::new(pixels)))
    }
}

fn absolute_candidate(
    namespace: fs::FsPathNamespace,
    cwd: Option<&Path>,
    candidate: &Path,
) -> io::Result<PathBuf> {
    if namespace.is_absolute(candidate) {
        return Ok(candidate.to_owned());
    }
    if candidate.has_root() || matches!(candidate.components().next(), Some(Component::Prefix(_))) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid path in selected Icon filesystem namespace",
        ));
    }
    Ok(cwd
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::PermissionDenied,
                "selected Icon filesystem has no working directory",
            )
        })?
        .join(candidate))
}

fn literal_file_path(name: &str) -> bool {
    if name.is_empty()
        || name.contains('\0')
        || name.starts_with('~')
        || matches!(name.as_bytes(), [b'/' | b'\\', b'/' | b'\\', ..])
        || matches!(
            Path::new(name).components().next(),
            Some(Component::Prefix(prefix))
                if !matches!(prefix.kind(), std::path::Prefix::Disk(_))
        )
    {
        return false;
    }
    match name.split_once(':') {
        None => true,
        Some((drive, rest)) => {
            cfg!(windows)
                && drive.len() == 1
                && drive.as_bytes()[0].is_ascii_alphabetic()
                && rest.starts_with(['/', '\\'])
                && !rest.contains(':')
        }
    }
}

/// Largest Icon file side decoded before scaling down.
const MAX_DECODE_SIDE: u32 = 8_192;

fn decode(bytes: &[u8], expected: ImageFormat) -> BuiltinResult<UiTableRasterIcon> {
    if image::guess_format(bytes).ok() != Some(expected) {
        return Err(plotting_error(
            "addStyle",
            "addStyle: Icon file contents do not match its PNG, JPEG or GIF extension",
        ));
    }
    let mut limits = image::io::Limits::default();
    limits.max_image_width = Some(MAX_DECODE_SIDE);
    limits.max_image_height = limits.max_image_width;
    limits.max_alloc = Some(MAX_DECODE_ALLOCATION);
    let mut reader = ImageReader::with_format(Cursor::new(bytes), expected);
    reader.limits(limits);
    let pixels = reader
        .decode()
        .map_err(|source| {
            plotting_error_with_source(
                "addStyle",
                "addStyle: could not decode a bounded Icon file",
                source,
            )
        })?
        .into_rgba8();
    fit_to_renderer_bound(pixels)
}

/// Scale an image larger than the renderer bound down to it, keeping the
/// aspect ratio, and wrap it as a raster icon. Files and image arrays share
/// this rule; the painter scales the icon again to fit its cell or button and
/// never scales it up.
pub(super) fn fit_to_renderer_bound(pixels: image::RgbaImage) -> BuiltinResult<UiTableRasterIcon> {
    let (width, height) = pixels.dimensions();
    let bound = UiTableRasterIcon::MAX_SIDE as u32;
    let pixels = if width > bound || height > bound {
        let (width, height) = bounded_size(f64::from(width), f64::from(height));
        image::imageops::resize(
            &pixels,
            width,
            height,
            image::imageops::FilterType::Triangle,
        )
    } else {
        pixels
    };
    let (width, height) = pixels.dimensions();
    let size_error = |_| {
        plotting_error(
            "addStyle",
            "addStyle: Icon dimensions exceed the renderer bound",
        )
    };
    UiTableRasterIcon::from_rgba8(
        u16::try_from(width).map_err(size_error)?,
        u16::try_from(height).map_err(size_error)?,
        pixels.into_raw().into_boxed_slice(),
    )
    .map_err(|error| plotting_error("addStyle", error))
}

/// Pixel size of a `width` by `height` image after scaling it down to fit the
/// renderer bound; sizes within the bound round to whole pixels unchanged.
pub(super) fn bounded_size(width: f64, height: f64) -> (u32, u32) {
    let bound = UiTableRasterIcon::MAX_SIDE as f64;
    let scale = (bound / width.max(height)).min(1.0);
    let fit = |side: f64| ((side * scale).round() as u32).clamp(1, bound as u32);
    (fit(width), fit(height))
}

fn file_error(source: io::Error) -> RuntimeError {
    plotting_error_with_source(
        "addStyle",
        format!("addStyle: selected Icon file read failed: {source}"),
        source,
    )
}
