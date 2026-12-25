//! Icon rendering engine using ab_glyph.
//!
//! Handles looking up, rasterizing, and caching icon glyphs from font files, and composites them
//! with supersampling for high-quality antialiased output.

use crate::color::Color;
use crate::compositor::Compositor;
use crate::css_parser::{CssParser, FontStyle, IconMapping};
use crate::embedded;
use crate::error::{IconFontError, Result};
use crate::mask::GlyphMask;
use crate::rotation::RotatedMask;
use ab_glyph::{Font, FontArc, GlyphId, PxScale};
use rustc_hash::FxHashMap;
use std::fmt;
use std::path::Path;
use std::sync::{Arc, RwLock};

/// Horizontal anchor position for icon placement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HorizontalAnchor {
    /// Align to the left edge
    Left,
    /// Center horizontally
    #[default]
    Center,
    /// Align to the right edge
    Right,
}

/// Vertical anchor position for icon placement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VerticalAnchor {
    /// Align to the top edge
    Top,
    /// Center vertically
    #[default]
    Center,
    /// Align to the bottom edge
    Bottom,
}

/// Configuration for rendering an icon.
#[derive(Debug, Clone)]
pub struct RenderConfig {
    /// Canvas width in pixels
    pub canvas_width: u32,
    /// Canvas height in pixels
    pub canvas_height: u32,
    /// Icon size in pixels (height of the icon)
    pub icon_size: u32,
    /// Supersampling factor for antialiasing (default: 2)
    pub supersample_factor: u32,
    /// Icon foreground color
    pub icon_color: Color,
    /// Background color (use transparent for no background)
    pub background_color: Color,
    /// Horizontal anchor position
    pub horizontal_anchor: HorizontalAnchor,
    /// Vertical anchor position
    pub vertical_anchor: VerticalAnchor,
    /// Horizontal pixel offset from anchor
    pub offset_x: i32,
    /// Vertical pixel offset from anchor
    pub offset_y: i32,
    /// Rotation angle in degrees (positive = clockwise, negative = counter-clockwise)
    pub rotate: f64,
}

impl Default for RenderConfig {
    fn default() -> Self {
        Self {
            canvas_width: 512,
            canvas_height: 512,
            // Default to 486px (about 95% of 512px canvas) for margin between icon and edges
            icon_size: 486,
            supersample_factor: 2,
            icon_color: Color::black(),
            background_color: Color::white(),
            horizontal_anchor: HorizontalAnchor::Center,
            vertical_anchor: VerticalAnchor::Center,
            offset_x: 0,
            offset_y: 0,
            rotate: 0.0,
        }
    }
}

impl RenderConfig {
    /// Create a new config with default values.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set canvas dimensions.
    #[must_use]
    pub fn canvas_size(mut self, width: u32, height: u32) -> Self {
        self.canvas_width = width;
        self.canvas_height = height;
        self
    }

    /// Set icon size.
    #[must_use]
    pub fn icon_size(mut self, size: u32) -> Self {
        self.icon_size = size;
        self
    }

    /// Set supersampling factor.
    #[must_use]
    pub fn supersample(mut self, factor: u32) -> Self {
        self.supersample_factor = factor.max(1);
        self
    }

    /// Set icon color.
    #[must_use]
    pub fn icon_color(mut self, color: Color) -> Self {
        self.icon_color = color;
        self
    }

    /// Set background color.
    #[must_use]
    pub fn background_color(mut self, color: Color) -> Self {
        self.background_color = color;
        self
    }

    /// Set anchor positions.
    #[must_use]
    pub fn anchor(mut self, horizontal: HorizontalAnchor, vertical: VerticalAnchor) -> Self {
        self.horizontal_anchor = horizontal;
        self.vertical_anchor = vertical;
        self
    }

    /// Set pixel offset from anchor.
    #[must_use]
    pub fn offset(mut self, x: i32, y: i32) -> Self {
        self.offset_x = x;
        self.offset_y = y;
        self
    }

    /// Set rotation angle in degrees.
    ///
    /// Positive values rotate clockwise, negative values rotate counter-clockwise.
    /// The rotation is applied around the center of the icon before compositing.
    ///
    /// # Arguments
    ///
    /// * `degrees` - Rotation angle in degrees
    ///
    /// # Examples
    ///
    /// ```
    /// use icon_to_image::RenderConfig;
    ///
    /// // Rotate 45 degrees clockwise
    /// let config = RenderConfig::new().rotate(45.0);
    ///
    /// // Rotate 90 degrees counter-clockwise
    /// let config = RenderConfig::new().rotate(-90.0);
    /// ```
    #[must_use]
    pub fn rotate(mut self, degrees: f64) -> Self {
        self.rotate = degrees;
        self
    }

    /// Apply sanity check to icon_size, clamping to 95% of smaller canvas dimension
    /// if it exceeds either canvas dimension.
    ///
    /// This prevents icons from being larger than the canvas, which would cause
    /// rendering issues.
    #[must_use]
    pub fn sanitize_icon_size(mut self) -> Self {
        let smaller_dim = self.canvas_width.min(self.canvas_height);
        if self.icon_size > smaller_dim {
            // Clamp to 95% of smaller dimension
            self.icon_size = ((smaller_dim as f64) * 0.95) as u32;
            self.icon_size = self.icon_size.max(1);
        }
        self
    }

    /// Check that all supersampled dimensions are small enough to be rendered.
    fn check_dimensions(&self) -> Result<()> {
        let ss_factor = self.supersample_factor.max(1);
        if ss_factor > MAX_SUPERSAMPLE {
            return Err(IconFontError::InvalidDimensions(format!(
                "supersampling factor {ss_factor} exceeds the maximum of {MAX_SUPERSAMPLE}"
            )));
        }
        for (name, size, limit) in [
            ("icon size", self.icon_size, MAX_SUPERSAMPLED_ICON_SIZE),
            ("canvas width", self.canvas_width, i32::MAX as u32),
            ("canvas height", self.canvas_height, i32::MAX as u32),
        ] {
            let max_size = limit / ss_factor;
            if size > max_size {
                return Err(IconFontError::InvalidDimensions(format!(
                    "{name} {size} exceeds the maximum of {max_size} at {ss_factor}x supersampling"
                )));
            }
        }
        Ok(())
    }
}

/// Largest supported supersampling factor, for which sums of 8-bit samples still fit 32 bits.
const MAX_SUPERSAMPLE: u32 = 4096;
/// Largest supported icon size after supersampling. Beyond this, pixel indices of rotated glyphs
/// could exceed 32 bits.
const MAX_SUPERSAMPLED_ICON_SIZE: u32 = 1 << 15;

/// Icon font renderer that loads fonts and renders icons to images.
///
/// Uses ab_glyph for high-quality curve rendering. Font data is stored
/// as parsed `FontArc` handles so glyph lookup does not reparse font tables
/// on each render call. Embedded assets are cached globally and shared
/// across instances.
pub struct IconRenderer {
    /// Parsed CSS icon mappings
    css_parser: CssParser,
    /// Parsed solid font (fa-solid.otf)
    font_solid: FontArc,
    /// Parsed regular font (fa-regular.otf)
    font_regular: FontArc,
    /// Parsed brands font (fa-brands.otf)
    font_brands: FontArc,
    /// Cache of rasterized glyph alpha masks by style/codepoint/size.
    /// Uses RwLock to allow concurrent cache reads (the common path in benchmarks).
    glyph_cache: RwLock<FxHashMap<GlyphCacheKey, Arc<GlyphMask>>>,
}

impl fmt::Debug for IconRenderer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IconRenderer")
            .field("icon_count", &self.icon_count())
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct GlyphCacheKey {
    style: FontStyle,
    codepoint: u32,
    ss_icon_size: u32,
}

impl IconRenderer {
    /// Create a new renderer using embedded Font Awesome assets.
    ///
    /// This is the recommended constructor for most use cases. The Font Awesome
    /// font files and CSS are compiled directly into the binary, so no external
    /// asset files are needed. This provides better portability at the cost of
    /// increased binary size (~700KB).
    ///
    /// # Returns
    ///
    /// A configured `IconRenderer` ready to render icons.
    ///
    /// # Errors
    ///
    /// Returns error if the embedded fonts cannot be parsed (should never happen
    /// with valid embedded data).
    ///
    /// # Examples
    ///
    /// ```
    /// use icon_to_image::IconRenderer;
    ///
    /// let renderer = IconRenderer::new()?;
    /// # Ok::<(), icon_to_image::IconFontError>(())
    /// ```
    pub fn new() -> Result<Self> {
        let css_parser = CssParser::parse(embedded::FONTAWESOME_CSS)?;
        let font_solid = FontArc::try_from_slice(embedded::FONT_SOLID).map_err(|err| {
            IconFontError::FontLoadError(format!("Failed to parse embedded fa-solid.otf: {err}"))
        })?;
        let font_regular = FontArc::try_from_slice(embedded::FONT_REGULAR).map_err(|err| {
            IconFontError::FontLoadError(format!("Failed to parse embedded fa-regular.otf: {err}"))
        })?;
        let font_brands = FontArc::try_from_slice(embedded::FONT_BRANDS).map_err(|err| {
            IconFontError::FontLoadError(format!("Failed to parse embedded fa-brands.otf: {err}"))
        })?;

        Ok(Self {
            css_parser,
            font_solid,
            font_regular,
            font_brands,
            glyph_cache: RwLock::default(),
        })
    }

    /// Create a new renderer by loading fonts and CSS from a directory.
    ///
    /// Use this constructor when you need to use custom or updated Font Awesome
    /// assets instead of the embedded ones. The directory must contain:
    /// - `fa-solid.otf`
    /// - `fa-regular.otf`
    /// - `fa-brands.otf`
    /// - `fontawesome.css`
    ///
    /// # Arguments
    ///
    /// * `assets_dir` - Path to directory containing font files and CSS
    ///
    /// # Returns
    ///
    /// A configured `IconRenderer` ready to render icons.
    ///
    /// # Errors
    ///
    /// Returns error if fonts or CSS cannot be loaded.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use icon_to_image::IconRenderer;
    ///
    /// let renderer = IconRenderer::from_path("./assets")?;
    /// # Ok::<(), icon_to_image::IconFontError>(())
    /// ```
    pub fn from_path<P: AsRef<Path>>(assets_dir: P) -> Result<Self> {
        let assets_dir = assets_dir.as_ref();

        let font_solid = Self::load_font(assets_dir.join("fa-solid.otf"), "fa-solid.otf")?;
        let font_regular = Self::load_font(assets_dir.join("fa-regular.otf"), "fa-regular.otf")?;
        let font_brands = Self::load_font(assets_dir.join("fa-brands.otf"), "fa-brands.otf")?;

        // Parse CSS
        let css_path = assets_dir.join("fontawesome.css");
        let css_content = std::fs::read_to_string(&css_path)
            .map_err(|e| IconFontError::CssParseError(format!("Failed to read CSS file: {e}")))?;
        let css_parser = CssParser::parse(&css_content)?;

        Ok(Self {
            css_parser,
            font_solid,
            font_regular,
            font_brands,
            glyph_cache: RwLock::default(),
        })
    }

    /// Load and parse a font file.
    fn load_font<P: AsRef<Path>>(path: P, name: &str) -> Result<FontArc> {
        let path = path.as_ref();
        let data = std::fs::read(path).map_err(|e| {
            IconFontError::FontLoadError(format!(
                "Failed to read font file {}: {}",
                path.display(),
                e
            ))
        })?;
        FontArc::try_from_vec(data)
            .map_err(|e| IconFontError::FontLoadError(format!("Failed to parse font {name}: {e}")))
    }

    /// Get a parsed font handle for the given style.
    fn get_font(&self, style: FontStyle) -> &FontArc {
        match style {
            FontStyle::Solid => &self.font_solid,
            FontStyle::Regular => &self.font_regular,
            FontStyle::Brands => &self.font_brands,
        }
    }

    /// Get a cached rasterized glyph mask, generating it if needed.
    #[inline]
    fn get_or_rasterized_glyph_mask(
        &self,
        style: FontStyle,
        codepoint: char,
        ss_icon_size: u32,
    ) -> Option<Arc<GlyphMask>> {
        let key = GlyphCacheKey {
            style,
            codepoint: codepoint as u32,
            ss_icon_size,
        };

        // Fast path: read lock for cache hits (no contention with other readers)
        if let Some(mask) = self
            .glyph_cache
            .read()
            .expect("glyph cache rwlock poisoned")
            .get(&key)
            .map(Arc::clone)
        {
            return Some(mask);
        }

        let font = self.get_font(style);
        let glyph_id = font.glyph_id(codepoint);
        if glyph_id == GlyphId(0) {
            return None;
        }

        let glyph = glyph_id.with_scale_and_position(
            PxScale::from(ss_icon_size as f32),
            ab_glyph::point(0.0, 0.0),
        );
        let mask = Arc::new(GlyphMask::rasterize(&font.outline_glyph(glyph)?)?);
        let mut cache = self
            .glyph_cache
            .write()
            .expect("glyph cache rwlock poisoned");
        if cache.len() >= 2048 {
            cache.clear();
        }
        let cached = cache.entry(key).or_insert(mask);
        Some(Arc::clone(cached))
    }

    /// Check if an icon exists.
    pub fn has_icon(&self, name: &str) -> bool {
        self.css_parser.has_icon(name)
    }

    /// Get the number of available icons.
    pub fn icon_count(&self) -> usize {
        self.css_parser.icon_count()
    }

    /// List all available icon names.
    pub fn list_icons(&self) -> Vec<&str> {
        self.css_parser.list_icons()
    }

    /// Render an icon to an RGBA pixel buffer.
    ///
    /// # Arguments
    ///
    /// * `icon_name` - Name of the icon (with or without "fa-" prefix)
    /// * `config` - Rendering configuration
    ///
    /// # Returns
    ///
    /// A tuple of (width, height, rgba_pixels) where rgba_pixels is a `Vec<u8>`
    /// containing width * height * 4 bytes in RGBA order.
    ///
    /// # Errors
    ///
    /// Returns `IconNotFound` for unknown icons and `InvalidDimensions` if the canvas, icon or
    /// supersampling factor is too large.
    #[inline]
    pub fn render(&self, icon_name: &str, config: &RenderConfig) -> Result<(u32, u32, Vec<u8>)> {
        // Look up the icon
        let mapping = self
            .css_parser
            .get_icon(icon_name)
            .ok_or_else(|| IconFontError::IconNotFound(icon_name.to_string()))?;

        self.render_mapping(mapping, config)
    }

    /// Render an icon with explicit style override.
    ///
    /// # Arguments
    ///
    /// * `icon_name` - Name of the icon
    /// * `style` - Font style to use
    /// * `config` - Rendering configuration
    ///
    /// # Returns
    ///
    /// Rendered pixel buffer as (width, height, rgba_pixels).
    ///
    /// # Errors
    ///
    /// Same as [`render`](Self::render).
    pub fn render_with_style(
        &self,
        icon_name: &str,
        style: FontStyle,
        config: &RenderConfig,
    ) -> Result<(u32, u32, Vec<u8>)> {
        let mapping = self
            .css_parser
            .get_icon_with_style(icon_name, style)
            .ok_or_else(|| IconFontError::IconNotFound(icon_name.to_string()))?;

        self.render_mapping(&mapping, config)
    }

    /// Render an icon mapping to pixels.
    #[inline]
    fn render_mapping(
        &self,
        mapping: &IconMapping,
        config: &RenderConfig,
    ) -> Result<(u32, u32, Vec<u8>)> {
        config.check_dimensions()?;
        let pixels = match self.fitted_glyph_mask(mapping, config) {
            Some(mask) if config.rotate.abs() > 0.001 => {
                composite_rotated(&RotatedMask::new(&mask, config.rotate), config)
            }
            Some(mask) => {
                let position = calculate_position(mask.width(), mask.height(), config);
                composite(&mask, position, config)
            }
            // Missing glyphs render as background only.
            None => composite(&GlyphMask::empty(), (0, 0), config),
        }?;
        Ok((config.canvas_width, config.canvas_height, pixels))
    }

    /// Get the supersampled glyph mask for an icon, shrunk if necessary to fit the canvas.
    ///
    /// Some glyphs in newer font versions exceed the requested em size and would otherwise be
    /// clipped by the canvas.
    #[inline]
    fn fitted_glyph_mask(
        &self,
        mapping: &IconMapping,
        config: &RenderConfig,
    ) -> Option<Arc<GlyphMask>> {
        let ss_factor = config.supersample_factor.max(1);
        let mut ss_icon_size = config.icon_size * ss_factor;
        loop {
            let mask =
                self.get_or_rasterized_glyph_mask(mapping.style, mapping.codepoint, ss_icon_size)?;
            match scaled_icon_size_to_fit_canvas(
                ss_icon_size,
                mask.width(),
                mask.height(),
                config.canvas_width * ss_factor,
                config.canvas_height * ss_factor,
            ) {
                Some(fitted_size) => ss_icon_size = fitted_size,
                None => return Some(mask),
            }
        }
    }
}

/// Composite a glyph mask onto the configured canvas at a supersampled position.
#[inline]
fn composite(mask: &GlyphMask, position: (i32, i32), config: &RenderConfig) -> Result<Vec<u8>> {
    Compositor {
        width: config.canvas_width,
        height: config.canvas_height,
        supersample: config.supersample_factor.max(1),
        origin: position,
        icon_color: config.icon_color,
        background_color: config.background_color,
    }
    .compose(mask)
    .map_err(|e| {
        IconFontError::InvalidDimensions(format!(
            "cannot allocate a {}x{} canvas: {e}",
            config.canvas_width, config.canvas_height
        ))
    })
}

/// Composite the part of a rotated glyph mask that is visible on the configured canvas.
fn composite_rotated(rotated: &RotatedMask, config: &RenderConfig) -> Result<Vec<u8>> {
    let ss_factor = config.supersample_factor.max(1);
    let (x, y) = calculate_position(rotated.width(), rotated.height(), config);
    let visible = |position: i32, size: u32, canvas_size: u32| {
        let start = position.min(0).unsigned_abs().min(size);
        let end = (canvas_size as i64 * ss_factor as i64 - position as i64).clamp(0, size as i64);
        start..end as u32
    };
    let mask = rotated.render(
        visible(x, rotated.width(), config.canvas_width),
        visible(y, rotated.height(), config.canvas_height),
    );
    composite(&mask, (x.max(0), y.max(0)), config)
}

/// Calculate the supersampled icon position based on anchors and offsets.
#[inline]
fn calculate_position(width: u32, height: u32, config: &RenderConfig) -> (i32, i32) {
    let ss_factor = config.supersample_factor.max(1);
    let free_x = (config.canvas_width * ss_factor) as i32 - width as i32;
    let free_y = (config.canvas_height * ss_factor) as i32 - height as i32;

    let x = match config.horizontal_anchor {
        HorizontalAnchor::Left => 0,
        HorizontalAnchor::Center => free_x / 2,
        HorizontalAnchor::Right => free_x,
    };
    let y = match config.vertical_anchor {
        VerticalAnchor::Top => 0,
        VerticalAnchor::Center => free_y / 2,
        VerticalAnchor::Bottom => free_y,
    };

    let shift = |position: i32, offset: i32| {
        position.saturating_add(offset.saturating_mul(ss_factor as i32))
    };
    (shift(x, config.offset_x), shift(y, config.offset_y))
}

/// Compute a reduced supersampled icon size that fits the canvas bounds.
///
/// Returns `None` if no downscale is needed or if no further reduction is possible.
#[inline]
fn scaled_icon_size_to_fit_canvas(
    ss_icon_size: u32,
    glyph_width: u32,
    glyph_height: u32,
    canvas_width: u32,
    canvas_height: u32,
) -> Option<u32> {
    if glyph_width <= canvas_width && glyph_height <= canvas_height {
        return None;
    }

    let fit_x = canvas_width as f64 / glyph_width as f64;
    let fit_y = canvas_height as f64 / glyph_height as f64;
    let fit_scale = fit_x.min(fit_y) * 0.95;
    let scaled = ((ss_icon_size as f64) * fit_scale).floor().max(1.0) as u32;

    if scaled < ss_icon_size {
        Some(scaled)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_render_config_builder() {
        let config = RenderConfig::new()
            .canvas_size(512, 512)
            .icon_size(256)
            .supersample(4)
            .icon_color(Color::rgb(255, 0, 0))
            .background_color(Color::transparent())
            .anchor(HorizontalAnchor::Left, VerticalAnchor::Top)
            .offset(10, 20)
            .rotate(45.0);

        assert_eq!(config.canvas_width, 512);
        assert_eq!(config.canvas_height, 512);
        assert_eq!(config.icon_size, 256);
        assert_eq!(config.supersample_factor, 4);
        assert_eq!(config.icon_color, Color::rgb(255, 0, 0));
        assert!(config.background_color.is_transparent());
        assert_eq!(config.horizontal_anchor, HorizontalAnchor::Left);
        assert_eq!(config.vertical_anchor, VerticalAnchor::Top);
        assert_eq!(config.offset_x, 10);
        assert_eq!(config.offset_y, 20);
        assert!((config.rotate - 45.0).abs() < 0.001);
    }

    #[test]
    fn test_render_config_rotate_default() {
        let config = RenderConfig::default();
        assert!((config.rotate - 0.0).abs() < 0.001);
    }

    #[test]
    fn test_render_config_rotate_negative() {
        let config = RenderConfig::new().rotate(-90.0);
        assert!((config.rotate - (-90.0)).abs() < 0.001);
    }

    #[test]
    fn test_scaled_icon_size_to_fit_canvas_no_change_when_fit() {
        let scaled = scaled_icon_size_to_fit_canvas(1024, 800, 700, 1024, 1024);
        assert_eq!(scaled, None);
    }

    #[test]
    fn test_scaled_icon_size_to_fit_canvas_downscales_oversized_glyph() {
        let scaled = scaled_icon_size_to_fit_canvas(1000, 1200, 800, 1000, 1000);
        let scaled_value = scaled.expect("oversized glyph should trigger downscaling");
        assert!(scaled_value < 1000);
    }

    #[test]
    fn test_icons_outside_of_canvas_render_background() {
        let renderer = IconRenderer::new().expect("embedded assets are valid");
        for rotate in [0.0, 45.0] {
            for supersample in [1, 2] {
                let config = RenderConfig::new()
                    .canvas_size(40, 30)
                    .icon_size(20)
                    .supersample(supersample)
                    .rotate(rotate)
                    .offset(-500, 500);
                let (width, height, pixels) =
                    renderer.render("heart", &config).expect("heart exists");
                assert_eq!((width, height), (40, 30));
                assert_eq!(pixels, [255; 40 * 30 * 4]);
            }
        }
    }

    #[test]
    fn test_all_embedded_icons_render() {
        let renderer = IconRenderer::new().expect("embedded assets are valid");
        let config = RenderConfig::new()
            .canvas_size(32, 32)
            .icon_size(30)
            .supersample(1);
        for name in renderer.list_icons() {
            let (_, _, pixels) = renderer.render(name, &config).expect("icon is listed");
            assert!(
                pixels.iter().any(|&channel| channel != 255),
                "icon '{name}' is blank"
            );
        }
    }

    #[test]
    fn test_oversized_dimensions_are_errors() {
        let renderer = IconRenderer::new().expect("embedded assets are valid");
        let config = || RenderConfig::new().canvas_size(8, 8).icon_size(8);
        for config in [
            config().canvas_size(u32::MAX, u32::MAX),
            config().canvas_size(u32::MAX, 1),
            config().canvas_size(1 << 30, 1 << 30).supersample(1),
            config().icon_size(u32::MAX),
            config().icon_size(MAX_SUPERSAMPLED_ICON_SIZE / 2 + 1),
            config().supersample(u32::MAX),
            config().supersample(MAX_SUPERSAMPLE + 1).icon_size(1),
        ] {
            for config in [config.clone(), config.rotate(30.0)] {
                assert!(
                    matches!(
                        renderer.render("heart", &config),
                        Err(IconFontError::InvalidDimensions(_))
                    ),
                    "{config:?} should be rejected"
                );
            }
        }
    }

    #[test]
    fn test_maximum_supersampling_matches_regular_supersampling() {
        let renderer = IconRenderer::new().expect("embedded assets are valid");
        let render = |factor| {
            let config = RenderConfig::new()
                .canvas_size(3, 3)
                .icon_size(1)
                .supersample(factor);
            renderer.render("square", &config).expect("size is valid").2
        };
        for (actual, expected) in render(MAX_SUPERSAMPLE).into_iter().zip(render(64)) {
            assert!(actual.abs_diff(expected) <= 4, "{actual} vs {expected}");
        }
    }

    #[test]
    fn test_extreme_offsets_move_icon_off_canvas() {
        let renderer = IconRenderer::new().expect("embedded assets are valid");
        for offset in [i32::MIN, i32::MIN / 2, i32::MAX / 2 + 1, i32::MAX] {
            for (x, y) in [(offset, 0), (0, offset)] {
                for degrees in [0.0, 30.0] {
                    let config = RenderConfig::new()
                        .canvas_size(32, 32)
                        .icon_size(30)
                        .offset(x, y)
                        .rotate(degrees);
                    let (_, _, pixels) = renderer.render("heart", &config).expect("size is valid");
                    assert!(
                        pixels.iter().all(|&channel| channel == 255),
                        "offset ({x}, {y}) rotated by {degrees}"
                    );
                }
            }
        }
    }
}
