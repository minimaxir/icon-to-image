"""Type stubs for the native extension module."""

from typing import ClassVar, TypeAlias, final

from PIL.Image import Image

__all__ = [
    "IconRenderer",
    "HorizontalAnchor",
    "VerticalAnchor",
    "OutputFormat",
    "FontStyle",
]

_ColorType: TypeAlias = str | tuple[int, int, int] | tuple[int, int, int, int]

@final
class HorizontalAnchor:
    """Horizontal anchor position for icon placement."""

    Left: ClassVar[HorizontalAnchor]
    Center: ClassVar[HorizontalAnchor]
    Right: ClassVar[HorizontalAnchor]

    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def __int__(self) -> int: ...

@final
class VerticalAnchor:
    """Vertical anchor position for icon placement."""

    Top: ClassVar[VerticalAnchor]
    Center: ClassVar[VerticalAnchor]
    Bottom: ClassVar[VerticalAnchor]

    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def __int__(self) -> int: ...

@final
class OutputFormat:
    """Output image format."""

    Png: ClassVar[OutputFormat]
    WebP: ClassVar[OutputFormat]

    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def __int__(self) -> int: ...

@final
class FontStyle:
    """Font style of an icon."""

    Solid: ClassVar[FontStyle]
    Regular: ClassVar[FontStyle]
    Brands: ClassVar[FontStyle]

    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def __int__(self) -> int: ...

@final
class IconRenderer:
    """
    Icon renderer that loads Font Awesome fonts and renders icons to images.

    Uses embedded Font Awesome assets (no external files needed).

    Example:
        >>> from icon_to_image import IconRenderer
        >>> renderer = IconRenderer()
        >>> img = renderer.render_icon("heart", icon_color="#FF0000")
        >>> img.save("heart.png")
    """

    def __new__(cls) -> IconRenderer: ...
    def has_icon(self, name: str) -> bool:
        """
        Check if an icon exists by name.

        Args:
            name: Icon name (e.g., "heart", "github", "fa-star")

        Returns:
            True if the icon exists, False otherwise
        """

    def icon_count(self) -> int:
        """
        Get the number of available icons.

        Returns:
            Number of icons loaded from CSS
        """

    def list_icons(self) -> list[str]:
        """
        List all available icon names.

        Returns:
            List of icon names (without "fa-" prefix)
        """

    def render_icon(
        self,
        name: str,
        canvas_width: int = 512,
        canvas_height: int = 512,
        icon_size: int | None = None,
        supersample: int = 2,
        icon_color: _ColorType = "#000000",
        background_color: _ColorType | None = "#FFFFFF",
        horizontal_anchor: HorizontalAnchor | str = "center",
        vertical_anchor: VerticalAnchor | str = "center",
        offset_x: int = 0,
        offset_y: int = 0,
        rotate: float = 0.0,
        style: FontStyle | str | None = None,
    ) -> Image:
        """
        Render an icon to a PIL.Image. Requires Pillow.

        Args:
            name: Icon name (e.g., "heart", "github")
            canvas_width: Output image width in pixels
            canvas_height: Output image height in pixels
            icon_size: Icon size in pixels, or None for 95% of the smaller canvas dimension
            supersample: Supersampling factor for antialiasing
            icon_color: Hex string (e.g., "#FF0000") or RGB/RGBA tuple
            background_color: Hex string or RGB/RGBA tuple, or None for transparent
            horizontal_anchor: HorizontalAnchor enum or "left", "center", "right"
            vertical_anchor: VerticalAnchor enum or "top", "center", "bottom"
            offset_x: Horizontal pixel offset from anchor
            offset_y: Vertical pixel offset from anchor
            rotate: Rotation angle in degrees (positive values rotate clockwise)
            style: FontStyle enum or "solid", "regular", "brands", or None for the icon's
                default style

        Returns:
            PIL.Image.Image object in RGBA mode

        Raises:
            ImportError: If Pillow is not installed
            ValueError: If icon not found or invalid parameters
        """

    def render_icon_bytes(
        self,
        name: str,
        canvas_width: int = 512,
        canvas_height: int = 512,
        icon_size: int | None = None,
        supersample: int = 2,
        icon_color: _ColorType = "#000000",
        background_color: _ColorType | None = "#FFFFFF",
        horizontal_anchor: HorizontalAnchor | str = "center",
        vertical_anchor: VerticalAnchor | str = "center",
        offset_x: int = 0,
        offset_y: int = 0,
        rotate: float = 0.0,
        output_format: OutputFormat | str = "png",
        style: FontStyle | str | None = None,
    ) -> bytes:
        """
        Render an icon to encoded image bytes. Does not require Pillow.

        Args:
            name: Icon name (e.g., "heart", "github")
            canvas_width: Output image width in pixels
            canvas_height: Output image height in pixels
            icon_size: Icon size in pixels, or None for 95% of the smaller canvas dimension
            supersample: Supersampling factor for antialiasing
            icon_color: Hex string (e.g., "#FF0000") or RGB/RGBA tuple
            background_color: Hex string or RGB/RGBA tuple, or None for transparent
            horizontal_anchor: HorizontalAnchor enum or "left", "center", "right"
            vertical_anchor: VerticalAnchor enum or "top", "center", "bottom"
            offset_x: Horizontal pixel offset from anchor
            offset_y: Vertical pixel offset from anchor
            rotate: Rotation angle in degrees (positive values rotate clockwise)
            output_format: OutputFormat enum or "png", "webp"
            style: FontStyle enum or "solid", "regular", "brands", or None for the icon's
                default style

        Returns:
            Encoded image data as bytes

        Raises:
            ValueError: If icon not found or invalid parameters
        """

    def save_icon(
        self,
        name: str,
        path: str,
        canvas_width: int = 512,
        canvas_height: int = 512,
        icon_size: int | None = None,
        supersample: int = 2,
        icon_color: _ColorType = "#000000",
        background_color: _ColorType | None = "#FFFFFF",
        rotate: float = 0.0,
        style: FontStyle | str | None = None,
    ) -> None:
        """
        Save an icon directly to a file.

        Args:
            name: Icon name (e.g., "heart", "github")
            path: Output file path (extension determines format: .png or .webp)
            canvas_width: Output image width in pixels
            canvas_height: Output image height in pixels
            icon_size: Icon size in pixels, or None for 95% of the smaller canvas dimension
            supersample: Supersampling factor for antialiasing
            icon_color: Hex string (e.g., "#FF0000") or RGB/RGBA tuple
            background_color: Hex string or RGB/RGBA tuple, or None for transparent
            rotate: Rotation angle in degrees (positive values rotate clockwise)
            style: FontStyle enum or "solid", "regular", "brands", or None for the icon's
                default style

        Raises:
            ValueError: If icon not found or invalid parameters
        """
