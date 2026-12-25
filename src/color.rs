//! Color parsing and representation.
//!
//! Supports hex colors (#RGB, #RGBA, #RRGGBB, #RRGGBBAA) and RGB tuples.

use crate::error::{IconFontError, Result};
use smallvec::SmallVec;

/// RGBA color with values 0-255.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Color {
    /// Red channel
    pub r: u8,
    /// Green channel
    pub g: u8,
    /// Blue channel
    pub b: u8,
    /// Alpha channel (0 = transparent, 255 = opaque)
    pub a: u8,
}

impl Color {
    /// Create an opaque color.
    #[inline]
    #[must_use]
    pub const fn rgb(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b, a: 255 }
    }

    /// Create a color with an alpha channel.
    #[inline]
    #[must_use]
    pub const fn rgba(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self { r, g, b, a }
    }

    /// Fully transparent black.
    #[inline]
    #[must_use]
    pub const fn transparent() -> Self {
        Self {
            r: 0,
            g: 0,
            b: 0,
            a: 0,
        }
    }

    /// Opaque black.
    #[inline]
    #[must_use]
    pub const fn black() -> Self {
        Self::rgb(0, 0, 0)
    }

    /// Opaque white.
    #[inline]
    #[must_use]
    pub const fn white() -> Self {
        Self::rgb(255, 255, 255)
    }

    /// Parse a color from a hex string (with or without '#').
    ///
    /// # Errors
    ///
    /// Returns `InvalidColor` unless `hex` has 3, 4, 6 or 8 hexadecimal digits.
    ///
    /// # Examples
    ///
    /// ```
    /// use icon_to_image::Color;
    /// let red = Color::from_hex("#FF0000").unwrap();
    /// let blue = Color::from_hex("0000FF").unwrap();
    /// let semi_transparent = Color::from_hex("#FF000080").unwrap();
    /// ```
    pub fn from_hex(hex: &str) -> Result<Self> {
        let nibbles = hex
            .strip_prefix('#')
            .unwrap_or(hex)
            .chars()
            .map(|c| c.to_digit(16).map(|digit| digit as u8))
            .collect::<Option<SmallVec<[u8; 8]>>>()
            .ok_or_else(|| IconFontError::InvalidColor(hex.to_string()))?;

        match nibbles[..] {
            [r, g, b] => Ok(Self::rgb(r * 17, g * 17, b * 17)),
            [r, g, b, a] => Ok(Self::rgba(r * 17, g * 17, b * 17, a * 17)),
            [r1, r0, g1, g0, b1, b0] => Ok(Self::rgb(r1 << 4 | r0, g1 << 4 | g0, b1 << 4 | b0)),
            [r1, r0, g1, g0, b1, b0, a1, a0] => Ok(Self::rgba(
                r1 << 4 | r0,
                g1 << 4 | g0,
                b1 << 4 | b0,
                a1 << 4 | a0,
            )),
            _ => Err(IconFontError::InvalidColor(format!(
                "Invalid hex length: {}. Expected 3, 4, 6, or 8 characters.",
                nibbles.len()
            ))),
        }
    }

    /// Color channels in RGBA order.
    #[inline]
    #[must_use]
    pub const fn to_rgba(&self) -> [u8; 4] {
        [self.r, self.g, self.b, self.a]
    }

    /// Whether the color is fully transparent.
    #[inline]
    #[must_use]
    pub const fn is_transparent(&self) -> bool {
        self.a == 0
    }
}

impl Default for Color {
    fn default() -> Self {
        Self::black()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hex_parsing() {
        assert_eq!(Color::from_hex("#FF0000").unwrap(), Color::rgb(255, 0, 0));
        assert_eq!(Color::from_hex("00FF00").unwrap(), Color::rgb(0, 255, 0));
        assert_eq!(Color::from_hex("#F00").unwrap(), Color::rgb(255, 0, 0));
        assert_eq!(
            Color::from_hex("#FF000080").unwrap(),
            Color::rgba(255, 0, 0, 128)
        );
    }

    #[test]
    fn test_short_hex_matches_long_hex() {
        assert_eq!(
            Color::from_hex("#1aF8").unwrap(),
            Color::from_hex("11AAFF88").unwrap()
        );
    }

    #[test]
    fn test_invalid_hex_is_rejected() {
        for hex in [
            "",
            "#",
            "12345",
            "123456789",
            "12345g",
            "+1+2+3",
            "€€",
            "1é",
            "##123",
        ] {
            assert!(
                matches!(Color::from_hex(hex), Err(IconFontError::InvalidColor(_))),
                "{hex:?} should be invalid"
            );
        }
    }

    #[test]
    fn test_rgb_constructor() {
        let c = Color::rgb(100, 150, 200);
        assert_eq!(c.r, 100);
        assert_eq!(c.g, 150);
        assert_eq!(c.b, 200);
        assert_eq!(c.a, 255);
    }
}
