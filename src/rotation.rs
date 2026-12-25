//! Rotation of glyph masks with bilinear interpolation.
//!
//! Rotated pixels are computed in square blocks. Most blocks lie entirely inside or outside the
//! outline, so all source pixels they cover are equal. Only the remaining blocks are sampled, using
//! SIMD across their rows.

use crate::mask::{GlyphMask, RowEncoder, Run};
use rayon::prelude::*;
use std::ops::Range;
use wide::{f32x8, i32x8};

/// Side length of the blocks in which rotated pixels are computed.
const BLOCK_SIZE: usize = 8;
/// Uncovered border around the source pixels. This is larger than the footprint of a block, so
/// blocks that overlap the source never read past it.
const BORDER: usize = 16;
/// Number of rotated pixels below which waking other threads costs more than it saves.
const MIN_PARALLEL_PIXELS: usize = 1024 * 1024;
/// Minimum number of rotated pixels handled by one parallel task.
const PIXELS_PER_TASK: usize = 64 * 1024;

/// Coverage of the next columns in a band of [`BLOCK_SIZE`] rotated rows.
#[derive(Debug, Clone, Copy)]
enum Segment {
    /// Consecutive columns in which all pixels are equal.
    Flat { coverage: u8, columns: usize },
    /// A block of individual pixels, indexed by row and column.
    Sampled([[u8; BLOCK_SIZE]; BLOCK_SIZE]),
}

/// Source x and y coordinates of one block column for all rows of the block.
type ColumnPosition = [f32x8; 2];

/// A glyph mask rotated around its center, sized to the bounding box of the result.
#[derive(Debug)]
pub(crate) struct RotatedMask {
    width: u32,
    height: u32,
    source_width: f32,
    source_height: f32,
    cos: f32,
    sin: f32,
    /// End column (0 for the first, 1 for the last) and row of a block at which the source x and y
    /// coordinates are the smallest.
    /// Coordinates are monotonic along rows and columns, even after rounding.
    min_corners: [(usize, usize); 2],
    /// Side length of the source area that can influence a block.
    footprint: usize,
    /// Dense source coverage, surrounded by [`BORDER`].
    texels: Vec<u8>,
    texel_stride: usize,
}

impl RotatedMask {
    /// Rotate `mask` clockwise.
    pub(crate) fn new(mask: &GlyphMask, degrees: f64) -> Self {
        let (sin, cos) = {
            let radians = (degrees as f32).to_radians();
            (radians.sin(), radians.cos())
        };
        let (w, h) = (mask.width() as f32, mask.height() as f32);
        let rotated_width = (w * cos.abs() + h * sin.abs()).ceil() as u32;
        let rotated_height = (w * sin.abs() + h * cos.abs()).ceil() as u32;

        let source_width = mask.width() as usize;
        let texel_stride = source_width + 2 * BORDER;
        let mut texels = vec![0; texel_stride * (mask.height() as usize + 2 * BORDER)];
        let lines = texels.chunks_exact_mut(texel_stride).skip(BORDER);
        for (row, line) in mask.rows_from(0).zip(lines) {
            row.expand(&mut line[BORDER..][..source_width]);
        }

        let min_end = |step: f32| usize::from(step < 0.0);
        let min_row = |step: f32| min_end(step) * (BLOCK_SIZE - 1);
        // Both ends of a block can partially cover a pixel, and interpolation reads one more.
        let block_extent = (BLOCK_SIZE - 1) as f32 * (cos.abs() + sin.abs());
        let footprint = block_extent.ceil() as usize + 2;

        Self {
            width: rotated_width.max(1),
            height: rotated_height.max(1),
            source_width: w,
            source_height: h,
            cos,
            sin,
            min_corners: [(min_end(cos), min_row(sin)), (min_end(-sin), min_row(cos))],
            footprint,
            texels,
            texel_stride,
        }
    }

    /// Width in pixels.
    pub(crate) fn width(&self) -> u32 {
        self.width
    }

    /// Height in pixels.
    pub(crate) fn height(&self) -> u32 {
        self.height
    }

    /// Render the given window of the rotated mask.
    pub(crate) fn render(&self, columns: Range<u32>, rows: Range<u32>) -> GlyphMask {
        let rows_per_task = PIXELS_PER_TASK
            .div_ceil(columns.len().max(1))
            .next_multiple_of(BLOCK_SIZE);
        let render_task = |start: usize| {
            let start = rows.start + start as u32;
            let end = rows.end.min(start.saturating_add(rows_per_task as u32));
            self.render_rows(columns.clone(), start..end)
        };
        let starts = (0..rows.len()).step_by(rows_per_task);
        let bands: Vec<_> = if columns.len() * rows.len() < MIN_PARALLEL_PIXELS {
            starts.map(render_task).collect()
        } else {
            let starts: Vec<_> = starts.collect();
            starts.into_par_iter().map(render_task).collect()
        };

        let mut runs = Vec::with_capacity(bands.iter().map(|(runs, _)| runs.len()).sum());
        let mut row_starts = Vec::with_capacity(rows.len() + 1);
        row_starts.push(0);
        for (band_runs, row_ends) in bands {
            let first_run = runs.len() as u32;
            row_starts.extend(row_ends.iter().map(|end| first_run + end));
            runs.extend(band_runs);
        }
        GlyphMask::from_runs(columns.len() as u32, rows.len() as u32, runs, row_starts)
    }

    /// Encode consecutive rows, returning their runs and the end of each row in the run list.
    fn render_rows(&self, columns: Range<u32>, rows: Range<u32>) -> (Vec<Run>, Vec<u32>) {
        let mut runs = Vec::new();
        let mut row_ends = Vec::with_capacity(rows.len());
        let mut segments = Vec::new();
        for first_row in rows.clone().step_by(BLOCK_SIZE) {
            segments.clear();
            self.sample_band(columns.clone(), first_row, &mut segments);
            for row in 0..BLOCK_SIZE.min((rows.end - first_row) as usize) {
                let mut encoder = RowEncoder::new(&mut runs);
                for segment in &segments {
                    match segment {
                        Segment::Flat { coverage, columns } => encoder.push(*coverage, *columns),
                        Segment::Sampled(coverage) => encoder.push_block(coverage[row]),
                    }
                }
                encoder.finish(columns.len());
                row_ends.push(runs.len() as u32);
            }
        }
        (runs, row_ends)
    }

    /// Compute [`BLOCK_SIZE`] rows starting at `first_row`, rounding up to whole blocks.
    fn sample_band(&self, columns: Range<u32>, first_row: u32, segments: &mut Vec<Segment>) {
        let half_width = self.width as f32 / 2.0;
        let half_height = self.height as f32 / 2.0;
        let dy: [f32; BLOCK_SIZE] =
            std::array::from_fn(|row| (first_row as usize + row) as f32 - half_height);
        let mut position = [
            f32x8::from(
                dy.map(|dy| -half_width * self.cos + dy * self.sin + self.source_width / 2.0),
            ),
            f32x8::from(
                dy.map(|dy| half_width * self.sin + dy * self.cos + self.source_height / 2.0),
            ),
        ];
        let step = [splat(self.cos), splat(-self.sin)];
        // Stepping accumulates rounding errors, so results only stay independent of the window if
        // every row is stepped from its start.
        for _ in 0..columns.start {
            position = advance(position, step);
        }
        for _ in columns.step_by(BLOCK_SIZE) {
            let first = position;
            let last = (1..BLOCK_SIZE).fold(first, |position, _| advance(position, step));
            position = advance(last, step);
            match (self.flat_coverage([first, last]), segments.last_mut()) {
                (Some(flat), Some(Segment::Flat { coverage, columns })) if flat == *coverage => {
                    *columns += BLOCK_SIZE;
                }
                (Some(coverage), _) => segments.push(Segment::Flat {
                    coverage,
                    columns: BLOCK_SIZE,
                }),
                (None, _) => segments.push(Segment::Sampled(self.sample_block(first, step))),
            }
        }
    }

    /// Coverage of a block between its first and last column if all source pixels in its footprint
    /// are equal.
    #[inline]
    fn flat_coverage(&self, ends: [ColumnPosition; 2]) -> Option<u8> {
        let footprint = self.footprint as i32;
        let [(min_x, max_x), (min_y, max_y)] = [0, 1].map(|axis| {
            let (end, row) = self.min_corners[axis];
            let corner = |end: usize, row: usize| floor(ends[end][axis].as_array()[row]);
            (corner(end, row), corner(1 - end, BLOCK_SIZE - 1 - row))
        });
        if max_x < 0
            || max_y < 0
            || min_x >= self.source_width as i32
            || min_y >= self.source_height as i32
        {
            return Some(0);
        }
        // Interpolation also reads the pixel after `max`. Accumulated rounding errors can stretch
        // blocks of extremely large masks past the regular footprint.
        if max_x + 1 >= min_x + footprint || max_y + 1 >= min_y + footprint {
            return None;
        }

        // Pixels that are outside of the source or would interpolate with the border are not
        // covered. Including the border in the comparison means they can only be part of a flat
        // block if everything else in the block is not covered either.
        let [start_x, start_y] = [min_x, min_y].map(|min| (min + BORDER as i32) as usize);
        let texels = &self.texels[start_y * self.texel_stride + start_x..];
        let coverage = texels[0];
        let expected = coverage as u128 * (u128::MAX / 255);
        let mut difference = 0;
        for line in texels.chunks(self.texel_stride).take(self.footprint) {
            difference |= u128::from_le_bytes(*line.first_chunk()?) ^ expected;
        }
        (difference << ((16 - self.footprint) * 8) == 0).then_some(coverage)
    }

    /// Bilinearly sample all pixels of a block using 8-bit fixed-point weights, starting from the
    /// position of its first column.
    #[inline]
    fn sample_block(
        &self,
        mut position: ColumnPosition,
        step: ColumnPosition,
    ) -> [[u8; BLOCK_SIZE]; BLOCK_SIZE] {
        const WEIGHT_SCALE: f32x8 = f32x8::from_array([256.0; 8]);
        const LOW_BYTE: i32x8 = i32x8::from_array([0xFF; 8]);
        const ROUNDING_BIAS: i32x8 = i32x8::from_array([1 << 15; 8]);
        let (max_x, max_y) = (
            splat(self.source_width - 1.0),
            splat(self.source_height - 1.0),
        );
        let stride = i32x8::from([self.texel_stride as i32; 8]);
        let origin = i32x8::from([(BORDER * self.texel_stride + BORDER) as i32; 8]);

        // Each lane holds four pixels of one row.
        let mut halves = [i32x8::ZERO; 2];
        for column in 0..BLOCK_SIZE {
            let [x, y] = position;
            position = advance(position, step);
            let is_inside: f32x8 = x.simd_ge(f32x8::ZERO)
                & x.simd_lt(max_x)
                & y.simd_ge(f32x8::ZERO)
                & y.simd_lt(max_y);
            let is_inside: i32x8 = bytemuck::cast(is_inside);
            let (x0, y0) = (x.fast_trunc_int(), y.fast_trunc_int());
            let weight = |position: f32x8, start: i32x8| {
                ((position - start.round_float()) * WEIGHT_SCALE).fast_trunc_int()
            };
            let (weight_x, weight_y) = (weight(x, x0), weight(y, y0));

            let indices = ((y0 * stride + x0 + origin) & is_inside).to_array();
            // Horizontally adjacent source pixels, for the upper and lower side of each square.
            let mut pairs = [[0; BLOCK_SIZE]; 2];
            for row in 0..BLOCK_SIZE {
                let start = indices[row] as usize;
                for (side, pairs) in pairs.iter_mut().enumerate() {
                    let texels = &self.texels[start + side * self.texel_stride..][..2];
                    pairs[row] = i32::from(u16::from_le_bytes([texels[0], texels[1]]));
                }
            }
            let [top, bottom] = pairs.map(|pairs| {
                let pairs = i32x8::from(pairs);
                let (left, right) = (pairs & LOW_BYTE, pairs >> 8);
                (left << 8) + weight_x * (right - left)
            });
            let value = (top << 8) + weight_y * (bottom - top) + ROUNDING_BIAS;
            let coverage = (value >> 16) & is_inside;
            halves[column / 4] |= coverage << (column % 4 * 8) as i32;
        }

        let [left, right] = halves.map(|half| half.to_array());
        std::array::from_fn(|row| {
            bytemuck::cast([left[row].to_le_bytes(), right[row].to_le_bytes()])
        })
    }
}

/// Move to the next column.
#[inline]
fn advance([x, y]: ColumnPosition, [step_x, step_y]: ColumnPosition) -> ColumnPosition {
    [x + step_x, y + step_y]
}

/// Equivalent to `f32x8::splat`, which does not compile to a register broadcast.
#[inline]
fn splat(value: f32) -> f32x8 {
    f32x8::from([value; 8])
}

/// Largest integer that is not greater than `value`, without calling into libm.
#[inline]
fn floor(value: f32) -> i32 {
    let truncated = value as i32;
    truncated - i32::from(value < truncated as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two overlapping ellipses with a soft edge on their outside.
    fn test_coverage(width: u32, height: u32) -> Vec<u8> {
        let ellipse = |x: f32, y: f32, center_x: f32| {
            let (dx, dy) = (x / width as f32 - center_x, y / height as f32 - 0.5);
            ((1.0 - (dx * dx * 12.0 + dy * dy * 5.0)) * 2000.0).clamp(0.0, 255.0)
        };
        (0..width * height)
            .map(|i| {
                let (x, y) = ((i % width) as f32, (i / width) as f32);
                ellipse(x, y, 0.3).max(ellipse(x, y, 0.7)) as u8
            })
            .collect()
    }

    /// Rotate by sampling each pixel on its own.
    fn rotate_reference(rotated: &RotatedMask, width: u32, source: &[u8]) -> Vec<u8> {
        let (w, h) = (rotated.source_width, rotated.source_height);
        let (cos, sin) = (rotated.cos, rotated.sin);
        let half_width = rotated.width as f32 / 2.0;
        let mut output = Vec::new();
        for row in 0..rotated.height {
            let dy = row as f32 - rotated.height as f32 / 2.0;
            let mut x = -half_width * cos + dy * sin + w / 2.0;
            let mut y = half_width * sin + dy * cos + h / 2.0;
            for _ in 0..rotated.width {
                let is_inside = x >= 0.0 && x < w - 1.0 && y >= 0.0 && y < h - 1.0;
                output.push(if is_inside {
                    let texel = |dx: usize, dy: usize| {
                        source[(y as usize + dy) * width as usize + x as usize + dx] as i32
                    };
                    let (fx, fy) = ((x.fract() * 256.0) as i32, (y.fract() * 256.0) as i32);
                    let lerp = |a: i32, b: i32, weight: i32| a * 256 + weight * (b - a);
                    let top = lerp(texel(0, 0), texel(1, 0), fx);
                    let bottom = lerp(texel(0, 1), texel(1, 1), fx);
                    ((lerp(top, bottom, fy) + (1 << 15)) >> 16) as u8
                } else {
                    0
                });
                x += cos;
                y -= sin;
            }
        }
        output
    }

    fn expand(mask: &GlyphMask) -> Vec<u8> {
        let mut output = vec![0; mask.width() as usize * mask.height() as usize];
        let lines = output.chunks_exact_mut(mask.width() as usize);
        mask.rows_from(0)
            .zip(lines)
            .for_each(|(row, line)| row.expand(line));
        output
    }

    #[test]
    fn test_render_matches_reference() {
        for (width, height) in [(1, 1), (3, 40), (97, 61), (130, 200)] {
            let coverage = test_coverage(width, height);
            for degrees in [
                0.0, 0.5, 30.0, 45.0, 90.0, 135.0, 180.0, 270.0, -17.3, 400.0,
            ] {
                for mask in GlyphMask::both_storages(width, &coverage) {
                    let rotated = RotatedMask::new(&mask, degrees);
                    let rendered = rotated.render(0..rotated.width(), 0..rotated.height());
                    assert!(
                        expand(&rendered) == rotate_reference(&rotated, width, &coverage),
                        "{width}x{height} rotated by {degrees} differs from the reference"
                    );
                }
            }
        }
    }

    #[test]
    fn test_render_uses_parallel_tasks_without_seams() {
        let (width, height) = (900, 800);
        let coverage = test_coverage(width, height);
        let [mask, _] = GlyphMask::both_storages(width, &coverage);
        let rotated = RotatedMask::new(&mask, 45.0);
        assert!((rotated.width() * rotated.height()) as usize >= MIN_PARALLEL_PIXELS);
        let rendered = rotated.render(0..rotated.width(), 0..rotated.height());
        assert!(expand(&rendered) == rotate_reference(&rotated, width, &coverage));
    }

    #[test]
    fn test_render_window_equals_part_of_full_render() {
        let [mask, _] = GlyphMask::both_storages(120, &test_coverage(120, 90));
        for degrees in [33.0, 90.0, 225.0] {
            let rotated = RotatedMask::new(&mask, degrees);
            let full = expand(&rotated.render(0..rotated.width(), 0..rotated.height()));
            for (columns, rows) in [(13..70, 5..66), (0..1, 80..81), (41..88, 0..90)] {
                let expected: Vec<u8> = full
                    .chunks(rotated.width() as usize)
                    .take(rows.end as usize)
                    .skip(rows.start as usize)
                    .flat_map(|row| &row[columns.start as usize..columns.end as usize])
                    .copied()
                    .collect();
                let window = rotated.render(columns.clone(), rows.clone());
                assert!(
                    expand(&window) == expected,
                    "{degrees}: {columns:?} {rows:?}"
                );
            }
        }
    }

    #[test]
    fn test_render_empty_window() {
        let [mask, _] = GlyphMask::both_storages(8, &[255; 64]);
        let rotated = RotatedMask::new(&mask, 45.0);
        let window = rotated.render(3..3, 0..4);
        assert_eq!((window.width(), window.height()), (0, 4));
        assert_eq!(rotated.render(0..4, 2..2).height(), 0);
    }

    #[test]
    fn test_floor() {
        for value in [-2.0, -1.5, -0.25, -0.0, 0.0, 0.75, 1.0, 1e6 + 0.5] {
            assert_eq!(floor(value), value.floor() as i32);
        }
    }
}
