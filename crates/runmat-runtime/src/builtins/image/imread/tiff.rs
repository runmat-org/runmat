//! Local read handles own a decoded snapshot. Repeated reads retain the same
//! pixels if the path changes, and closing any alias releases the snapshot.
use super::*;
use runmat_types::StaticClassIdentity;
use runmat_value::{HandleRef, UnboundedObjectBuilder};
const CLASS: StaticClassIdentity = StaticClassIdentity::new("Tiff");
const PIXELS: &str = "__runmat_tiff_pixels";
fn invalid(message: impl std::fmt::Display) -> RuntimeError {
    build_runtime_error(format!("Tiff: {message}"))
        .with_identifier("RunMat:Tiff:InvalidArgument")
        .build()
}
#[runtime_builtin(
    name = "Tiff",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::image::imread::tiff"
)]
async fn tiff_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    filename: Value,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    if args.len() > 1 || (args.len() == 1 && string_arg("mode", &args[0])? != "r") {
        return Err(invalid("expected read mode 'r'"));
    }
    let path = string_arg("filename", &filename)?;
    crate::context::host_allocation::require_unbounded_workspace(
        runtime.as_ref(),
        "Tiff",
        "decoding a TIFF image requires host storage",
    )?;
    let mut cooperation = ImageCooperation::new(runtime.as_ref(), "Tiff");
    cooperation.completed(0).await?;
    let bytes = runmat_filesystem::read_async(Path::new(&path))
        .await
        .map_err(invalid)?;
    cooperation.completed(0).await?;
    let decoded = decode_image_bytes(&bytes, Some(ImageFormat::Tiff))?;
    drop(bytes);
    if decoded.color().has_alpha() {
        return Err(invalid("images with extra channels are unsupported"));
    }
    let pixels = materialize_image(decoded, &mut cooperation).await?.image;
    let mut object = UnboundedObjectBuilder::new(CLASS);
    object.insert(PIXELS.into(), Value::Tensor(pixels));
    static REGISTRATION: crate::class_registry::ClassRegistration =
        crate::class_registry::ClassRegistration::new(CLASS);
    REGISTRATION.ensure_declared_object()?;
    let target = runmat_gc::gc_allocate(Value::Object(object.finish())).map_err(invalid)?;
    Ok(Value::HandleObject(HandleRef {
        class_name: CLASS.into(),
        target,
        valid: true,
    }))
}
fn receiver(value: &Value) -> BuiltinResult<&HandleRef> {
    match value {
        Value::HandleObject(h) if h.valid && h.class_name.is(CLASS) => Ok(h),
        _ => Err(invalid("expected an open TIFF handle")),
    }
}
fn pixels(target: &Value) -> BuiltinResult<&Value> {
    if let Value::Object(obj) = target {
        if obj.is_class(CLASS) {
            if let Some(value @ Value::Tensor(_)) = obj.property(PIXELS) {
                return Ok(value);
            }
        }
    }
    Err(invalid("the image is closed"))
}
#[runtime_builtin(
    name = "Tiff.read",
    binding_variant = "default",
    builtin_path = "crate::builtins::image::imread::tiff"
)]
async fn tiff_read_builtin(image: Value) -> BuiltinResult<Value> {
    runmat_gc::gc_with_value(&receiver(&image)?.target, |target| pixels(target).cloned())
        .map_err(invalid)?
}
#[runtime_builtin(
    name = "Tiff.close",
    binding_variant = "default",
    builtin_path = "crate::builtins::image::imread::tiff"
)]
async fn tiff_close_builtin(image: Value) -> BuiltinResult<Value> {
    runmat_gc::gc_with_value_mut(&receiver(&image)?.target, |target| {
        pixels(target)?;
        *target = Value::Object(UnboundedObjectBuilder::new(CLASS).finish());
        Ok(Value::output_list(Vec::new()))
    })
    .map_err(invalid)?
}
