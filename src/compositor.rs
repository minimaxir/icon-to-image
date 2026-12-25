//! Single-pass compositing of coverage masks onto a solid background.

use crate::color::Color;
use crate::mask::{DENSE_BLOCK, GlyphMask, Row};
use rayon::prelude::*;
use smallvec::SmallVec;
use std::collections::TryReserveError;
use std::mem::MaybeUninit;
use wide::{u8x16, u16x8};

/// Minimum number of output pixels handled by one parallel task. Smaller images are composited
/// on the calling thread because thread dispatch would cost more than it saves.
const PIXELS_PER_TASK: usize = 1024 * 1024;

/// Length up to which runs are written as one fixed-size block.
const SHORT_RUN: usize = 4;
/// Length from which aligning the start of a filled span is worthwhile.
const MIN_ALIGNED_SPAN: usize = 256;

type Pixel = [u8; 4];

/// Blends a constant color over a constant background for varying coverage.
///
/// For an alpha of `a`, each channel is `round((icon * a + background * (255 - a)) / 255)`. The
/// dividend is rearranged to `offset + slope * a`, where `offset` includes the bias for rounding.
/// While `slope` may be negative, the dividend itself always fits 16 bits, so wrapping arithmetic
/// yields the exact result.
#[derive(Debug, Clone, Copy)]
struct Blender {
    offset: [u16x8; 4],
    slope: [u16x8; 4],
    /// `offset` and `slope` of all channels in the 16-bit lanes of a `u64`.
    packed_offset: u64,
    packed_slope: u64,
    icon_alpha: u16,
}

impl Blender {
    fn new(icon: Color, background: Color) -> Self {
        let icon_alpha = icon.a as u16;
        let icon = Color { a: 255, ..icon }.to_rgba().map(u16::from);
        let background = background.to_rgba().map(u16::from);
        let offset = background.map(|channel| channel * 255 + 128);
        let pack = |channels: [u16; 4]| {
            let [r, g, b, a] = channels.map(u64::from);
            r | g << 16 | b << 32 | a << 48
        };
        Self {
            offset: offset.map(|channel| u16x8::from_array([channel; 8])),
            slope: [0, 1, 2, 3]
                .map(|i| u16x8::from_array([icon[i].wrapping_sub(background[i]); 8])),
            packed_offset: pack(offset),
            packed_slope: pack(icon).wrapping_sub(pack(background)),
            icon_alpha,
        }
    }

    /// Blend a single coverage value, computing all channels at once.
    #[inline]
    fn blend(&self, coverage: u8) -> Pixel {
        const LOW_BYTES: u64 = 0x00FF_00FF_00FF_00FF;
        let alpha = (coverage as u32 * self.icon_alpha as u32 + 127) / 255;
        let sum = self
            .packed_offset
            .wrapping_add(self.packed_slope.wrapping_mul(alpha as u64));
        let lanes = ((sum + (sum >> 8 & LOW_BYTES)) >> 8) & LOW_BYTES;
        let pairs = (lanes | lanes >> 8) & 0x0000_FFFF_0000_FFFF;
        ((pairs | pairs >> 16) as u32).to_le_bytes()
    }

    /// Blend a block of coverage values.
    #[inline]
    fn blend_block(&self, coverage: [u8; DENSE_BLOCK]) -> [Pixel; DENSE_BLOCK] {
        let coverage = u8x16::from(coverage);
        bytemuck::cast([
            self.blend_lanes(u16x8::from_u8x16_low(coverage)),
            self.blend_lanes(u16x8::from_u8x16_high(coverage)),
        ])
    }

    #[inline]
    fn blend_lanes(&self, coverage: u16x8) -> [[u16; 8]; 2] {
        const ROUNDING_BIAS: u16x8 = u16x8::from_array([128; 8]);
        const HIGH_BYTE: u16x8 = u16x8::from_array([0xFF00; 8]);
        let alpha = if self.icon_alpha == 255 {
            coverage
        } else {
            div255_biased(coverage * self.icon_alpha + ROUNDING_BIAS) >> 8
        };
        let blend_channel = |i: usize| div255_biased(self.offset[i] + self.slope[i] * alpha);
        let red_green: u16x8 = blend_channel(0) >> 8 | blend_channel(1) & HIGH_BYTE;
        let blue_alpha: u16x8 = blend_channel(2) >> 8 | blend_channel(3) & HIGH_BYTE;
        [
            red_green.interleave_low(blue_alpha),
            red_green.interleave_high(blue_alpha),
        ]
        .map(|pixels| pixels.to_array().map(u16::to_le))
    }
}

/// Finish a rounding division by 255 of `x - 128`, leaving the quotient in the high byte. This is
/// exact for all products of two `u8` values.
#[inline]
fn div255_biased(x: u16x8) -> u16x8 {
    x + (x >> 8)
}

/// Position within the runs of one supersampled row, in canvas coordinates.
#[derive(Debug)]
struct RunCursor<I> {
    runs: I,
    offset: i64,
    end: usize,
    coverage: u8,
}

impl<I: Iterator<Item = (usize, u8)>> RunCursor<I> {
    #[inline]
    fn new(runs: I, offset: i64) -> Self {
        Self {
            runs,
            offset,
            end: offset.max(0) as usize,
            coverage: 0,
        }
    }

    /// Move to the run containing column `x`.
    #[inline]
    fn seek(&mut self, x: usize) {
        while self.end <= x {
            (self.end, self.coverage) = match self.runs.next() {
                Some((end, coverage)) => ((end as i64 + self.offset).max(0) as usize, coverage),
                None => (usize::MAX, 0),
            };
        }
    }
}

/// Writes consecutive runs of pixels.
#[derive(Debug)]
struct RunWriter<'a> {
    rows: &'a mut [MaybeUninit<Pixel>],
    /// All pixels before this position are initialized.
    position: usize,
}

impl RunWriter<'_> {
    /// Fill everything from the current position up to `end`, which must not decrease.
    #[inline(always)]
    fn fill_to(&mut self, end: usize, pixel: Pixel) {
        let pixel = MaybeUninit::new(pixel);
        let mut start = self.position;
        // Most runs are only a few pixels long. Writing a fixed-size block that later runs
        // overwrite avoids an unpredictable branch on the length.
        if let Some(block) = self.rows[start..].first_chunk_mut::<SHORT_RUN>() {
            *block = [pixel; SHORT_RUN];
            start += SHORT_RUN;
        }
        if start < end {
            fill_span(&mut self.rows[start..end], pixel);
        }
        self.position = end;
    }

    /// Blend one pixel per coverage value up to `end`, or fewer if `coverage` is shorter.
    #[inline]
    fn blend_to(&mut self, end: usize, coverage: &[u8], blender: &Blender) {
        let count = coverage.len().min(end - self.position);
        let pixels = &mut self.rows[self.position..];
        let (pixel_blocks, _) = pixels.as_chunks_mut();
        let (coverage_blocks, _) = coverage.as_chunks();
        // Later rows overwrite whatever full blocks write past `end`.
        let block_count = count
            .div_ceil(DENSE_BLOCK)
            .min(pixel_blocks.len())
            .min(coverage_blocks.len());
        for (pixels, coverage) in pixel_blocks
            .iter_mut()
            .zip(coverage_blocks)
            .take(block_count)
        {
            *pixels = blender.blend_block(*coverage).map(MaybeUninit::new);
        }
        let blended = (block_count * DENSE_BLOCK).min(count);
        for (pixel, &coverage) in pixels[blended..count].iter_mut().zip(&coverage[blended..]) {
            pixel.write(blender.blend(coverage));
        }
        self.position += count;
    }
}

/// Fill a span with one pixel value.
#[inline(never)]
fn fill_span(span: &mut [MaybeUninit<Pixel>], pixel: MaybeUninit<Pixel>) {
    // Stores that cross cache lines slow down long spans, so those are filled in aligned blocks.
    let unaligned = if span.len() < MIN_ALIGNED_SPAN {
        0
    } else {
        span.as_ptr()
            .align_offset(size_of::<[Pixel; DENSE_BLOCK]>())
    };
    let (head, body) = span.split_at_mut(unaligned.min(span.len()));
    head.fill(pixel);
    let (blocks, tail) = body.as_chunks_mut::<DENSE_BLOCK>();
    blocks.fill([pixel; DENSE_BLOCK]);
    tail.fill(pixel);
}

/// Composites a glyph mask onto a solid background.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Compositor {
    /// Output width in pixels.
    pub(crate) width: u32,
    /// Output height in pixels.
    pub(crate) height: u32,
    /// Coverage samples per output pixel along each axis.
    pub(crate) supersample: u32,
    /// Top-left corner of the mask in supersampled canvas coordinates.
    pub(crate) origin: (i32, i32),
    /// Color of covered pixels.
    pub(crate) icon_color: Color,
    /// Color of uncovered pixels.
    pub(crate) background_color: Color,
}

impl Compositor {
    /// Composite `mask` and return tightly packed RGBA bytes.
    ///
    /// # Errors
    ///
    /// Returns an error if the output is too large to allocate.
    pub(crate) fn compose(&self, mask: &GlyphMask) -> Result<Vec<u8>, TryReserveError> {
        let width = self.width as usize;
        let pixel_count = width * self.height as usize;
        if pixel_count == 0 {
            return Ok(Vec::new());
        }

        let blender = Blender::new(self.icon_color, self.background_color);
        let compose_rows = |first_row: usize, rows: &mut [MaybeUninit<Pixel>]| {
            if self.supersample == 1 {
                self.fill_direct(mask, &blender, first_row, rows);
                return;
            }
            for (y, row) in (first_row..).zip(rows.chunks_exact_mut(width)) {
                let first_sample = y as i64 * self.supersample as i64 - self.origin.1 as i64;
                let samples = first_sample..first_sample + self.supersample as i64;
                let mut cursors: SmallVec<[_; 4]> = samples
                    .map(|y| {
                        let runs = mask.row(y).unwrap_or(Row::Runs(&[])).runs();
                        RunCursor::new(runs, self.origin.0 as i64)
                    })
                    .collect();
                self.fill_downsampled(&mut cursors, &blender, row);
            }
        };

        let mut pixels: Vec<Pixel> = Vec::new();
        pixels.try_reserve_exact(pixel_count)?;
        let output = &mut pixels.spare_capacity_mut()[..pixel_count];
        if pixel_count < 2 * PIXELS_PER_TASK {
            compose_rows(0, output);
        } else {
            let rows_per_task = PIXELS_PER_TASK.div_ceil(width);
            output
                .par_chunks_mut(rows_per_task * width)
                .enumerate()
                .for_each(|(task, rows)| compose_rows(task * rows_per_task, rows));
        }

        // SAFETY: the chunks above cover all `pixel_count` pixels of the reserved capacity, and
        // `fill_direct` and `fill_downsampled` only return once their whole row is initialized.
        unsafe { pixels.set_len(pixel_count) };
        Ok(pixels.into_flattened())
    }

    /// Blend runs directly into consecutive output rows without supersampling.
    #[inline]
    fn fill_direct(
        &self,
        mask: &GlyphMask,
        blender: &Blender,
        first_row: usize,
        rows: &mut [MaybeUninit<Pixel>],
    ) {
        let width = self.width as i64;
        let (offset_x, offset_y) = (self.origin.0 as i64, self.origin.1 as i64);
        let to_column = |x: i64| (x + offset_x).clamp(0, width) as usize;
        let first_column = to_column(0);
        let clipped_columns = (-offset_x).max(0) as usize;
        let to_row = |y: i64| (y + offset_y - first_row as i64).max(0) as usize;
        let visible_rows =
            to_row(0)..to_row(mask.height() as i64).min(rows.len() / self.width as usize);
        let first_mask_row = (first_row as i64 - offset_y).max(0) as usize;
        let background = blender.blend(0);

        // Background to the right of the mask is filled together with the start of the next row.
        let mut writer = RunWriter { rows, position: 0 };
        for (row_index, row) in visible_rows.zip(mask.rows_from(first_mask_row)) {
            let row_start = row_index * self.width as usize;
            writer.fill_to(row_start + first_column, background);
            match row {
                Row::Runs(runs) => {
                    for run in runs {
                        let pixel = blender.blend(run.coverage());
                        writer.fill_to(row_start + to_column(run.end() as i64), pixel);
                    }
                }
                Row::Dense(coverage) => {
                    let coverage = coverage.get(clipped_columns..).unwrap_or_default();
                    writer.blend_to(row_start + self.width as usize, coverage, blender);
                }
            }
        }
        writer.fill_to(writer.rows.len(), background);
    }

    /// Box filter supersampled rows into one output row.
    fn fill_downsampled(
        &self,
        cursors: &mut [RunCursor<impl Iterator<Item = (usize, u8)>>],
        blender: &Blender,
        row: &mut [MaybeUninit<Pixel>],
    ) {
        let factor = self.supersample as usize;
        let mut x = 0;
        while x < row.len() {
            let (start, end) = (x * factor, (x + 1) * factor);
            let mut flat_end = usize::MAX;
            for cursor in cursors.iter_mut() {
                cursor.seek(start);
                flat_end = flat_end.min(cursor.end);
            }

            // Pixels before the next run boundary all average the same samples.
            let count = (flat_end / factor).min(row.len()).saturating_sub(x).max(1);
            let mut sums = [0u32; 4];
            for cursor in cursors.iter_mut() {
                let mut sample_x = start;
                while sample_x < end {
                    cursor.seek(sample_x);
                    let next = cursor.end.min(end);
                    for (sum, channel) in sums.iter_mut().zip(blender.blend(cursor.coverage)) {
                        *sum += channel as u32 * (next - sample_x) as u32;
                    }
                    sample_x = next;
                }
            }
            let pixel = sums.map(|sum| (sum / self.supersample.pow(2)) as u8);
            fill_span(&mut row[x..x + count], MaybeUninit::new(pixel));
            x += count;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const COLORS: [(Color, Color); 4] = [
        (Color::black(), Color::white()),
        (Color::rgb(10, 200, 90), Color::rgba(250, 3, 77, 128)),
        (Color::rgba(255, 0, 130, 200), Color::rgb(0, 255, 131)),
        (Color::rgba(1, 2, 3, 1), Color::transparent()),
    ];

    fn blend_reference(coverage: u8, icon: Color, background: Color) -> Pixel {
        let alpha = (coverage as u32 * icon.a as u32 + 127) / 255;
        let icon = Color { a: 255, ..icon }.to_rgba();
        let background = background.to_rgba();
        [0, 1, 2, 3].map(|i| {
            let blended = icon[i] as u32 * alpha + background[i] as u32 * (255 - alpha);
            ((blended + 127) / 255) as u8
        })
    }

    /// Composite by averaging individually blended samples.
    fn compose_reference(compositor: &Compositor, mask_width: u32, coverage: &[u8]) -> Vec<u8> {
        let factor = compositor.supersample as i64;
        let mask_height = coverage.len() as i64 / mask_width as i64;
        let sample = |x: i64, y: i64| {
            let (x, y) = (
                x - compositor.origin.0 as i64,
                y - compositor.origin.1 as i64,
            );
            let is_inside = (0..mask_width as i64).contains(&x) && (0..mask_height).contains(&y);
            let coverage = if is_inside {
                coverage[(y * mask_width as i64 + x) as usize]
            } else {
                0
            };
            blend_reference(coverage, compositor.icon_color, compositor.background_color)
        };
        let mut output = Vec::new();
        for y in 0..compositor.height as i64 {
            for x in 0..compositor.width as i64 {
                let mut sums = [0u32; 4];
                for i in 0..factor * factor {
                    let pixel = sample(x * factor + i % factor, y * factor + i / factor);
                    for (sum, channel) in sums.iter_mut().zip(pixel) {
                        *sum += channel as u32;
                    }
                }
                output.extend(sums.map(|sum| (sum / compositor.supersample.pow(2)) as u8));
            }
        }
        output
    }

    /// Coverage with flat areas, short runs and individual pixels.
    fn test_coverage(width: u32, height: u32) -> Vec<u8> {
        (0..width * height)
            .map(|i| match (i % width / 7 + i / width / 5) % 4 {
                0 => 0,
                1 => 255,
                2 => 254,
                _ => (i.wrapping_mul(2_654_435_761) >> 24) as u8,
            })
            .collect()
    }

    fn assert_matches_reference(compositor: Compositor, mask_size: (u32, u32)) {
        let coverage = test_coverage(mask_size.0, mask_size.1);
        let expected = compose_reference(&compositor, mask_size.0, &coverage);
        for mask in GlyphMask::both_storages(mask_size.0, &coverage) {
            assert!(
                compositor.compose(&mask).as_ref() == Ok(&expected),
                "{compositor:?} differs from the reference"
            );
        }
    }

    #[test]
    fn test_blender_is_exact_for_all_coverage_values() {
        for (icon, background) in COLORS {
            let blender = Blender::new(icon, background);
            for start in (0..=255u8).step_by(DENSE_BLOCK) {
                let coverage: [u8; DENSE_BLOCK] = std::array::from_fn(|i| start + i as u8);
                let expected = coverage.map(|value| blend_reference(value, icon, background));
                assert_eq!(coverage.map(|value| blender.blend(value)), expected);
                assert_eq!(blender.blend_block(coverage), expected);
            }
        }
    }

    #[test]
    fn test_blender_is_exact_for_all_channel_values() {
        for value in 0..=255u8 {
            for other in 0..=255u8 {
                let icon = Color::rgba(value, other, 255 - value, 255);
                let background = Color::rgba(other, value, 255 - other, value);
                let blender = Blender::new(icon, background);
                let coverage = value.wrapping_mul(31).wrapping_add(other);
                let expected = blend_reference(coverage, icon, background);
                assert_eq!(blender.blend(coverage), expected);
                assert_eq!(blender.blend_block([coverage; DENSE_BLOCK])[0], expected);
            }
        }
    }

    #[test]
    fn test_compose_matches_reference_for_all_origins() {
        let origins = [
            (0, 0),
            (5, 3),
            (-9, -4),
            (30, 25),
            (-20, 2),
            (-33, 0),
            (3, -17),
            (500, 500),
            (-500, 1),
        ];
        for supersample in 1..=5 {
            for (origin, (icon_color, background_color)) in
                origins.into_iter().zip(COLORS.into_iter().cycle())
            {
                let compositor = Compositor {
                    width: 37,
                    height: 29,
                    supersample,
                    origin,
                    icon_color,
                    background_color,
                };
                assert_matches_reference(compositor, (33, 17));
            }
        }
    }

    #[test]
    fn test_compose_matches_reference_with_parallel_tasks() {
        for supersample in [1, 2] {
            let compositor = Compositor {
                width: 1001,
                height: 1 + 2 * PIXELS_PER_TASK as u32 / 1001,
                supersample,
                origin: (-15, 211),
                icon_color: Color::rgb(200, 10, 60),
                background_color: Color::white(),
            };
            assert_matches_reference(compositor, (700, 400));
        }
    }

    #[test]
    fn test_compose_empty_canvas() {
        let [mask, _] = GlyphMask::both_storages(4, &[255; 16]);
        let compositor = Compositor {
            width: 0,
            height: 8,
            supersample: 1,
            origin: (0, 0),
            icon_color: Color::black(),
            background_color: Color::white(),
        };
        assert_eq!(compositor.compose(&mask), Ok(Vec::new()));
    }
}
