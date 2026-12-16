use super::*;

#[test]
fn native_pixels_move_into_dynamic_image_without_a_second_buffer() {
    let pixels = vec![1_u8, 2, 3, 4, 5, 6];
    let original = pixels.as_ptr();
    let image = MaterializedImage {
        rows: 1,
        cols: 2,
        channels: 3,
        data: PixelData::U8(pixels),
        alpha_applied: false,
        indexed_source: false,
    };
    let dynamic = futures::executor::block_on(image_to_dynamic(
        image,
        true,
        &mut ImageCooperation::new(None, BUILTIN_NAME),
    ))
    .unwrap();
    let DynamicImage::ImageRgb8(buffer) = dynamic else {
        panic!("expected native RGB8 image")
    };
    assert_eq!(buffer.as_raw().as_ptr(), original);
    assert_eq!(buffer.as_raw(), &[1, 2, 3, 4, 5, 6]);
}

#[test]
fn eight_bit_conversion_reuses_native_pixels() {
    let pixels = vec![7_u8, 8, 9];
    let original = pixels.as_ptr();
    let image = MaterializedImage {
        rows: 1,
        cols: 1,
        channels: 3,
        data: PixelData::U8(pixels),
        alpha_applied: false,
        indexed_source: false,
    };
    let converted = futures::executor::block_on(image_as_8bit(
        image,
        &mut ImageCooperation::new(None, BUILTIN_NAME),
    ))
    .unwrap();
    let PixelData::U8(data) = converted.data else {
        panic!("expected eight-bit pixels")
    };
    assert_eq!(data.as_ptr(), original);
}

#[test]
fn explicit_sixteen_bit_to_byte_conversion_keeps_scaling() {
    let image = MaterializedImage {
        rows: 1,
        cols: 3,
        channels: 1,
        data: PixelData::U16(vec![0, 257, u16::MAX]),
        alpha_applied: false,
        indexed_source: false,
    };
    let converted = futures::executor::block_on(image_as_8bit(
        image,
        &mut ImageCooperation::new(None, BUILTIN_NAME),
    ))
    .unwrap();
    let PixelData::U8(data) = converted.data else {
        panic!("expected eight-bit pixels")
    };
    assert_eq!(data, vec![0, 1, u8::MAX]);
}

#[test]
fn gif_append_rejects_invalid_new_frame_before_reading_old_file() {
    let image = MaterializedImage {
        rows: usize::MAX,
        cols: 2,
        channels: 1,
        data: PixelData::U8(Vec::new()),
        alpha_applied: false,
        indexed_source: false,
    };
    let invocation = Invocation {
        image: Value::Num(0.0),
        map: None,
        alpha: None,
        path: PathBuf::from("nonexistent-gif-append-before-read.gif"),
        format: ImageFormat::Gif,
        options: ImwriteOptions {
            write_mode: WriteMode::Append,
            ..ImwriteOptions::default()
        },
    };
    let error = futures::executor::block_on(encode_gif(
        &image,
        &invocation,
        &mut ImageCooperation::new(None, BUILTIN_NAME),
    ))
    .expect_err("invalid new frame must precede missing append source");
    assert_eq!(error.identifier(), IMWRITE_ERROR_INVALID_IMAGE.identifier);
}
