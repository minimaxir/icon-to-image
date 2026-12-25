//! Run-length encoded glyph coverage masks.
//!
//! Glyph coverage is almost entirely flat (outside or inside the outline), so rows are stored as
//! runs of constant coverage. This is far smaller than a dense mask and lets the compositor fill
//! whole spans instead of blending individual pixels. Only small glyphs, which have few pixels
//! between their edges, are stored densely.

use ab_glyph::OutlinedGlyph;

/// Number of pixels that densely stored rows are padded to and blended in.
pub(crate) const DENSE_BLOCK: usize = 16;
/// Largest number of pixels for which glyphs are stored densely.
const MAX_DENSE_PIXELS: usize = 64 * 64;

/// A horizontal run of constant coverage, packed as `end_x << 8 | coverage`.
///
/// A run starts where the previous run in its row ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Run(u32);

impl Run {
    #[inline]
    fn new(end: usize, coverage: u8) -> Self {
        debug_assert!(end < 1 << 24, "glyph rows are limited to 2^24 pixels");
        Self((end as u32) << 8 | coverage as u32)
    }

    /// Exclusive end column of the run.
    #[inline]
    pub(crate) fn end(self) -> usize {
        (self.0 >> 8) as usize
    }

    #[inline]
    pub(crate) fn coverage(self) -> u8 {
        self.0 as u8
    }
}

/// Appends one row of coverage to a run list, merging adjacent equal values.
#[derive(Debug)]
pub(crate) struct RowEncoder<'a> {
    runs: &'a mut Vec<Run>,
    first_run: usize,
    coverage: u8,
    x: usize,
}

impl<'a> RowEncoder<'a> {
    #[inline]
    pub(crate) fn new(runs: &'a mut Vec<Run>) -> Self {
        Self {
            first_run: runs.len(),
            runs,
            coverage: 0,
            x: 0,
        }
    }

    /// Append `count` pixels with the same coverage.
    #[inline]
    pub(crate) fn push(&mut self, coverage: u8, count: usize) {
        if coverage != self.coverage {
            if self.x > 0 {
                self.runs.push(Run::new(self.x, self.coverage));
            }
            self.coverage = coverage;
        }
        self.x += count;
    }

    /// Append eight pixels.
    #[inline]
    pub(crate) fn push_block(&mut self, block: [u8; 8]) {
        if block == [self.coverage; 8] {
            self.x += block.len();
        } else {
            block
                .into_iter()
                .for_each(|coverage| self.push(coverage, 1));
        }
    }

    /// Complete the row, dropping all pixels past `width`.
    #[inline]
    pub(crate) fn finish(mut self, width: usize) {
        while let Some(run) = self.runs[self.first_run..].last() {
            if run.end() < width {
                break;
            }
            self.coverage = run.coverage();
            self.runs.pop();
        }
        self.runs.push(Run::new(width, self.coverage));
    }
}

/// Coverage mask of a glyph.
#[derive(Debug, Clone)]
pub(crate) struct GlyphMask {
    width: u32,
    height: u32,
    rows: Rows,
}

/// Storage for the rows of a mask.
#[derive(Debug, Clone)]
enum Rows {
    Runs {
        runs: Vec<Run>,
        /// Start of each row in `runs`, followed by the total run count.
        starts: Vec<u32>,
    },
    /// One coverage value per pixel, with rows padded to a multiple of [`DENSE_BLOCK`].
    Dense(Vec<u8>),
}

/// A single row of a mask.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Row<'a> {
    Runs(&'a [Run]),
    /// Coverage values, including zero padding past the end of the row.
    Dense(&'a [u8]),
}

impl<'a> Row<'a> {
    /// Iterate over the exclusive end column and coverage of each run.
    #[inline]
    pub(crate) fn runs(self) -> impl Iterator<Item = (usize, u8)> + 'a {
        let (runs, dense) = match self {
            Self::Runs(runs) => (runs, &[][..]),
            Self::Dense(dense) => (&[][..], dense),
        };
        runs.iter()
            .map(|run| (run.end(), run.coverage()))
            .chain((1..).zip(dense.iter().copied()))
    }

    /// Write the coverage to `line`, dropping padding that does not fit and clearing the rest.
    pub(crate) fn expand(self, line: &mut [u8]) {
        let line_len = line.len();
        let mut x = 0;
        for (end, coverage) in self.runs().take_while(|&(end, _)| end <= line_len) {
            line[x..end].fill(coverage);
            x = end;
        }
        line[x..].fill(0);
    }
}

impl GlyphMask {
    /// Rasterize an outlined glyph, or return `None` if it covers no pixels.
    pub(crate) fn rasterize(outlined: &OutlinedGlyph) -> Option<Self> {
        let bounds = outlined.px_bounds();
        let (width, height) = (bounds.width() as u32, bounds.height() as u32);
        if width == 0 || height == 0 {
            return None;
        }

        let to_u8 = |coverage: f32| (coverage * 255.0) as u8;

        let stride = (width as usize).next_multiple_of(DENSE_BLOCK);
        let rows = if stride * height as usize <= MAX_DENSE_PIXELS {
            let mut dense = vec![0; stride * height as usize];
            outlined.draw(|x, y, coverage| {
                dense[y as usize * stride + x as usize] = to_u8(coverage);
            });
            Rows::Dense(dense)
        } else {
            let mut runs = Vec::new();
            let mut starts = Vec::with_capacity(height as usize + 1);
            starts.push(0);
            let mut current = 0;
            outlined.draw(|x, _, coverage| {
                let coverage = to_u8(coverage);
                if x > 0 && coverage != current {
                    runs.push(Run::new(x as usize, current));
                }
                current = coverage;
                if x + 1 == width {
                    runs.push(Run::new(width as usize, current));
                    starts.push(runs.len() as u32);
                }
            });
            runs.shrink_to_fit();
            Rows::Runs { runs, starts }
        };
        Some(Self {
            width,
            height,
            rows,
        })
    }

    /// Assemble a mask from encoded rows, where row `y` spans `runs[starts[y]..starts[y + 1]]`.
    pub(crate) fn from_runs(width: u32, height: u32, runs: Vec<Run>, starts: Vec<u32>) -> Self {
        debug_assert_eq!(starts.len(), height as usize + 1);
        Self {
            width,
            height,
            rows: Rows::Runs { runs, starts },
        }
    }

    /// A mask without any pixels.
    pub(crate) fn empty() -> Self {
        Self::from_runs(0, 0, Vec::new(), vec![0])
    }

    /// Width in pixels.
    #[inline]
    pub(crate) fn width(&self) -> u32 {
        self.width
    }

    /// Height in pixels.
    #[inline]
    pub(crate) fn height(&self) -> u32 {
        self.height
    }

    /// Iterate over the coverage of all rows from `first_row` to the bottom.
    #[inline]
    pub(crate) fn rows_from(&self, first_row: usize) -> impl Iterator<Item = Row<'_>> {
        (first_row..self.height as usize).map(|y| self.stored_row(y))
    }

    /// Coverage of row `y`, or `None` if the row is outside the mask.
    #[inline]
    pub(crate) fn row(&self, y: i64) -> Option<Row<'_>> {
        let y = usize::try_from(y).ok()?;
        (y < self.height as usize).then(|| self.stored_row(y))
    }

    #[inline(always)]
    fn stored_row(&self, y: usize) -> Row<'_> {
        match &self.rows {
            Rows::Runs { runs, starts } => {
                Row::Runs(&runs[starts[y] as usize..starts[y + 1] as usize])
            }
            Rows::Dense(dense) => {
                let stride = (self.width as usize).next_multiple_of(DENSE_BLOCK);
                Row::Dense(&dense[y * stride..][..stride])
            }
        }
    }
}

#[cfg(test)]
impl GlyphMask {
    /// Store the same coverage as runs and densely.
    pub(crate) fn both_storages(width: u32, coverage: &[u8]) -> [Self; 2] {
        let height = coverage.len() as u32 / width;
        let stride = (width as usize).next_multiple_of(DENSE_BLOCK);
        let (mut runs, mut starts, mut dense) = (Vec::new(), vec![0], Vec::new());
        for row in coverage.chunks_exact(width as usize) {
            let mut encoder = RowEncoder::new(&mut runs);
            row.iter().for_each(|&coverage| encoder.push(coverage, 1));
            encoder.finish(row.len());
            starts.push(runs.len() as u32);
            dense.extend_from_slice(row);
            dense.resize(dense.len().next_multiple_of(stride), 0);
        }
        let dense = Self {
            width,
            height,
            rows: Rows::Dense(dense),
        };
        [Self::from_runs(width, height, runs, starts), dense]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ab_glyph::{Font, FontRef};

    fn encode(width: usize, encode_row: impl FnOnce(&mut RowEncoder)) -> Vec<(usize, u8)> {
        let mut runs = Vec::new();
        let mut encoder = RowEncoder::new(&mut runs);
        encode_row(&mut encoder);
        encoder.finish(width);
        runs.iter().map(|run| (run.end(), run.coverage())).collect()
    }

    #[test]
    fn test_row_encoder_merges_equal_coverage() {
        let runs = encode(20, |encoder| {
            encoder.push(0, 3);
            encoder.push(255, 2);
            encoder.push_block([255; 8]);
            encoder.push_block([255, 255, 7, 7, 0, 0, 0, 0]);
        });
        assert_eq!(runs, [(3, 0), (15, 255), (17, 7), (20, 0)]);
    }

    #[test]
    fn test_row_encoder_drops_pixels_past_width() {
        let push_all = |encoder: &mut RowEncoder| {
            encoder.push(9, 4);
            encoder.push(0, 4);
            encoder.push(200, 8);
        };
        assert_eq!(encode(10, push_all), [(4, 9), (8, 0), (10, 200)]);
        assert_eq!(encode(8, push_all), [(4, 9), (8, 0)]);
        assert_eq!(encode(3, push_all), [(3, 9)]);
    }

    #[test]
    fn test_row_encoder_does_not_touch_previous_rows() {
        let mut runs = vec![Run::new(100, 1)];
        let mut encoder = RowEncoder::new(&mut runs);
        encoder.push(5, 8);
        encoder.finish(4);
        assert_eq!(runs, [Run::new(100, 1), Run::new(4, 5)]);
    }

    #[test]
    fn test_storages_expand_to_the_same_coverage() {
        let width = 19;
        let coverage: Vec<u8> = (0..width * 5).map(|i| (i / 3 % 4 * 85) as u8).collect();
        for mask in GlyphMask::both_storages(width, &coverage) {
            let mut line = [1; 24];
            for (row, expected) in mask.rows_from(0).zip(coverage.chunks(width as usize)) {
                row.expand(&mut line);
                assert_eq!(&line[..width as usize], expected);
                assert_eq!(line[width as usize..], [0; 5]);
            }
            assert_eq!(mask.rows_from(2).count(), 3);
            assert!(mask.row(-1).is_none() && mask.row(5).is_none());
        }
    }

    #[test]
    fn test_rasterize_matches_outline_coverage() {
        let font = FontRef::try_from_slice(include_bytes!("../assets/fa-solid.otf"))
            .expect("embedded font is valid");
        // The sizes are stored densely and as runs.
        for (size, is_dense) in [(20.0, true), (150.0, false)] {
            let glyph = font.glyph_id('\u{f004}').with_scale(size);
            let outlined = font.outline_glyph(glyph).expect("heart has an outline");
            let mask = GlyphMask::rasterize(&outlined).expect("heart covers pixels");
            assert_eq!(matches!(mask.rows, Rows::Dense(_)), is_dense);

            let width = mask.width() as usize;
            let mut expected = vec![0; width * mask.height() as usize];
            outlined.draw(|x, y, coverage| {
                expected[y as usize * width + x as usize] = (coverage * 255.0) as u8;
            });
            let mut line = vec![0; width];
            for (row, expected) in mask.rows_from(0).zip(expected.chunks(width)) {
                row.expand(&mut line);
                assert_eq!(line, expected);
            }
        }
    }
}
