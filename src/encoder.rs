//! Image encoding utilities for PNG and WebP output.

use crate::error::{IconFontError, Result};
use image::ImageEncoder;
use std::io::Cursor;
use std::path::Path;

/// Image output format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ImageFormat {
    /// Lossless PNG
    #[default]
    Png,
    /// Lossless WebP
    WebP,
}

impl ImageFormat {
    /// File extension without the leading dot.
    #[must_use]
    pub const fn extension(&self) -> &'static str {
        match self {
            ImageFormat::Png => "png",
            ImageFormat::WebP => "webp",
        }
    }

    /// MIME type of encoded images.
    #[must_use]
    pub const fn mime_type(&self) -> &'static str {
        match self {
            ImageFormat::Png => "image/png",
            ImageFormat::WebP => "image/webp",
        }
    }
}

/// PNG compression presets for balancing encode speed and output size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PngCompression {
    /// Fastest encoding with the largest files
    Fast,
    /// Balance between speed and file size
    Default,
    /// Smallest files with the slowest encoding
    #[default]
    Best,
}

impl PngCompression {
    #[inline]
    const fn settings(
        self,
    ) -> (
        image::codecs::png::CompressionType,
        image::codecs::png::FilterType,
    ) {
        match self {
            PngCompression::Fast => (
                image::codecs::png::CompressionType::Fast,
                image::codecs::png::FilterType::NoFilter,
            ),
            PngCompression::Default => (
                image::codecs::png::CompressionType::Default,
                image::codecs::png::FilterType::Adaptive,
            ),
            PngCompression::Best => (
                image::codecs::png::CompressionType::Best,
                image::codecs::png::FilterType::Adaptive,
            ),
        }
    }
}

/// Encode RGBA pixels to PNG with best compression.
///
/// # Errors
///
/// Returns `InvalidDimensions` if `pixels` does not hold exactly `width * height` RGBA values, or
/// `ImageEncodingError` if the format does not support the image size.
pub fn encode_png(pixels: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
    encode_png_with_compression(pixels, width, height, PngCompression::Best)
}

/// Encode RGBA pixels to PNG with a configurable compression preset.
///
/// # Errors
///
/// Returns `InvalidDimensions` if `pixels` does not hold exactly `width * height` RGBA values, or
/// `ImageEncodingError` if the format does not support the image size.
pub fn encode_png_with_compression(
    pixels: &[u8],
    width: u32,
    height: u32,
    compression: PngCompression,
) -> Result<Vec<u8>> {
    check_buffer_size(pixels, width, height)?;
    let mut output = Cursor::new(Vec::new());
    let (compression_type, filter_type) = compression.settings();

    let encoder = image::codecs::png::PngEncoder::new_with_quality(
        &mut output,
        compression_type,
        filter_type,
    );

    encoder
        .write_image(pixels, width, height, image::ExtendedColorType::Rgba8)
        .map_err(|e| IconFontError::ImageEncodingError(format!("PNG encoding failed: {e}")))?;

    Ok(output.into_inner())
}

/// Encode RGBA pixels to lossless WebP.
///
/// # Errors
///
/// Returns `InvalidDimensions` if `pixels` does not hold exactly `width * height` RGBA values, or
/// `ImageEncodingError` if the format does not support the image size.
pub fn encode_webp(pixels: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
    check_buffer_size(pixels, width, height)?;
    let mut output = Cursor::new(Vec::new());
    let encoder = image::codecs::webp::WebPEncoder::new_lossless(&mut output);

    encoder
        .write_image(pixels, width, height, image::ExtendedColorType::Rgba8)
        .map_err(|e| IconFontError::ImageEncodingError(format!("WebP encoding failed: {e}")))?;

    Ok(output.into_inner())
}

/// Encode RGBA pixels to the specified format.
///
/// # Errors
///
/// Returns `InvalidDimensions` if `pixels` does not hold exactly `width * height` RGBA values, or
/// `ImageEncodingError` if the format does not support the image size.
pub fn encode(pixels: &[u8], width: u32, height: u32, format: ImageFormat) -> Result<Vec<u8>> {
    match format {
        ImageFormat::Png => encode_png(pixels, width, height),
        ImageFormat::WebP => encode_webp(pixels, width, height),
    }
}

/// Save RGBA pixels to a file.
///
/// The format is determined by the extension, ignoring case, and defaults to PNG without one.
///
/// # Errors
///
/// Returns an error if the extension is not supported, the pixels cannot be encoded, or the file
/// cannot be written.
pub fn save_to_file<P: AsRef<Path>>(pixels: &[u8], width: u32, height: u32, path: P) -> Result<()> {
    let path = path.as_ref();
    let format = match path.extension() {
        None => ImageFormat::Png,
        Some(extension) if extension.eq_ignore_ascii_case("png") => ImageFormat::Png,
        Some(extension) if extension.eq_ignore_ascii_case("webp") => ImageFormat::WebP,
        Some(extension) => {
            return Err(IconFontError::ImageEncodingError(format!(
                "Unsupported format: {}",
                extension.display()
            )));
        }
    };

    let data = encode(pixels, width, height, format)?;
    std::fs::write(path, data)?;
    Ok(())
}

/// Check that `pixels` holds exactly one RGBA value per pixel, as the encoders panic otherwise.
fn check_buffer_size(pixels: &[u8], width: u32, height: u32) -> Result<()> {
    let expected = u128::from(width) * u128::from(height) * 4;
    if pixels.len() as u128 != expected {
        return Err(IconFontError::InvalidDimensions(format!(
            "a {width}x{height} RGBA image needs {expected} bytes, got {}",
            pixels.len()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_format_extension() {
        assert_eq!(ImageFormat::Png.extension(), "png");
        assert_eq!(ImageFormat::WebP.extension(), "webp");
    }

    #[test]
    fn test_format_mime_type() {
        assert_eq!(ImageFormat::Png.mime_type(), "image/png");
        assert_eq!(ImageFormat::WebP.mime_type(), "image/webp");
    }

    #[test]
    fn test_png_compression_settings() {
        let (fast_c, fast_f) = PngCompression::Fast.settings();
        let (default_c, default_f) = PngCompression::Default.settings();
        let (best_c, best_f) = PngCompression::Best.settings();

        assert_eq!(fast_c, image::codecs::png::CompressionType::Fast);
        assert_eq!(fast_f, image::codecs::png::FilterType::NoFilter);
        assert_eq!(default_c, image::codecs::png::CompressionType::Default);
        assert_eq!(default_f, image::codecs::png::FilterType::Adaptive);
        assert_eq!(best_c, image::codecs::png::CompressionType::Best);
        assert_eq!(best_f, image::codecs::png::FilterType::Adaptive);
    }

    #[test]
    fn test_png_compression_default_is_best() {
        assert_eq!(PngCompression::default(), PngCompression::Best);
    }

    #[test]
    fn test_encode_small_image() {
        // Create a 2x2 red image
        let pixels = vec![
            255, 0, 0, 255, // red
            255, 0, 0, 255, // red
            255, 0, 0, 255, // red
            255, 0, 0, 255, // red
        ];

        let png_data = encode_png(&pixels, 2, 2).unwrap();
        assert!(!png_data.is_empty());
        // PNG magic bytes
        assert_eq!(&png_data[0..4], &[0x89, 0x50, 0x4E, 0x47]);

        let webp_data = encode_webp(&pixels, 2, 2).unwrap();
        assert!(!webp_data.is_empty());
        // WebP magic bytes (RIFF....WEBP)
        assert_eq!(&webp_data[0..4], b"RIFF");
    }

    #[test]
    fn test_mismatched_buffer_size_is_an_error() {
        for format in [ImageFormat::Png, ImageFormat::WebP] {
            for (len, width, height) in [(3, 10, 10), (404, 10, 10), (0, u32::MAX, u32::MAX)] {
                assert!(matches!(
                    encode(&vec![0; len], width, height, format),
                    Err(IconFontError::InvalidDimensions(_))
                ));
            }
            assert!(encode(&[], 0, 0, format).is_err());
        }
    }

    #[test]
    fn test_save_format_follows_extension() {
        let dir = std::env::temp_dir().join(format!("icon-to-image-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (name, magic) in [
            ("icon.png", &b"\x89PNG"[..]),
            ("icon.PNG", b"\x89PNG"),
            ("icon", b"\x89PNG"),
            ("icon.WebP", b"RIFF"),
        ] {
            save_to_file(&[0; 4], 1, 1, dir.join(name)).unwrap();
            assert!(std::fs::read(dir.join(name)).unwrap().starts_with(magic));
        }
        assert!(save_to_file(&[0; 4], 1, 1, dir.join("icon.jpg")).is_err());
        assert!(!dir.join("icon.jpg").exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
