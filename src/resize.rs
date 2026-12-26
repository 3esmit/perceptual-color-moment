//! Cubic RGB resampling for OpenCV ColorMomentHash.
use crate::Rgb;
use std::ops::Range;

const N: usize = 512;
const STRIDE: usize = 3 * N;

type Tap = ([usize; 4], [f32; 4]);

// INTER_CUBIC samples pixel centers with a = -0.75 and replicated edges.
// The small-image fallback uses 11-bit fixed-point coefficients.
fn taps(len: usize, fixed: bool) -> impl Iterator<Item = Tap> {
    (0..N).map(move |i| {
        let center = (i as f32 + 0.5) * len as f32 / N as f32 - 0.5;
        let base = center.floor();
        let indices = std::array::from_fn(|j| {
            (base as isize + j as isize - 1).clamp(0, len as isize - 1) as usize
        });
        let x = center - base;
        let weights = if fixed {
            // Preserve the original polynomial evaluation order near a rounding boundary.
            let t = 1.0 + x;
            let inner = |t: f32| (1.25 * t - 2.25) * t * t + 1.0;
            let a = ((-0.75 * t + 3.75) * t - 6.0) * t + 3.0;
            let b = inner(x);
            let c = inner(1.0 - x);
            [a, b, c, 1.0 - a - b - c].map(|v| (v * 2048.0).round_ties_even() / 2048.0)
        } else {
            let x = f64::from(x);
            let inner = |t: f64| (1.25 * t - 2.25) * t * t + 1.0;
            let outer = |t: f64| -0.75 * t * (1.0 - t) * (1.0 - t);
            [outer(x), inner(x), inner(1.0 - x), outer(1.0 - x)].map(|v| v as f32)
        };
        (indices, weights)
    })
}

// Expand each tap weight to the three RGB lanes once per image strip.
// Streaming each of the four products separately allows SIMD across
// channels and pixels without changing the order of fused operations.
type Coefficients = [[f32; STRIDE]; 4];

fn coefficients(xs: &[Tap], coeffs: &mut Coefficients) {
    for (j, weights) in coeffs.iter_mut().enumerate() {
        for (pixel, tap) in weights.chunks_exact_mut(3).zip(xs) {
            pixel.fill(tap.1[j]);
        }
    }
}

// Interior neighborhoods always contain four consecutive source pixels.
// Clamp only the starting offset for the provisional border values. The
// scalar border pass overwrites them with replicated taps. Widths below
// four use the fixed-point path and never enter packed_row.
fn offsets(xs: &[Tap], width: usize) -> [u16; N] {
    let last = width.saturating_sub(4);
    std::array::from_fn(|i| xs[i].0[0].min(last) as u16)
}

#[inline(always)]
fn packed_row(src: &[[u8; 3]], offsets: &[u16; N], coeffs: &Coefficients, row: &mut [f32; STRIDE]) {
    let mut buf = [[[0u8; 3]; N]; 4];
    let [a, b, c, d] = &mut buf;
    // When four output pixels use consecutive source neighborhoods,
    // copy four RGB triplets per tap instead of handling them separately.
    for (block, indices) in offsets.as_chunks::<4>().0.iter().enumerate() {
        let first = block * 4;
        let x = indices[0];
        if *indices == [x, x + 1, x + 2, x + 3] {
            let patch = src[x as usize..].first_chunk::<7>().unwrap();
            a[first..first + 4].copy_from_slice(&patch[..4]);
            b[first..first + 4].copy_from_slice(&patch[1..5]);
            c[first..first + 4].copy_from_slice(&patch[2..6]);
            d[first..first + 4].copy_from_slice(&patch[3..]);
        } else {
            for (k, &x) in indices.iter().enumerate() {
                let i = first + k;
                [a[i], b[i], c[i], d[i]] = *src[x as usize..].first_chunk::<4>().unwrap();
            }
        }
    }
    let [a, b, c, d] = buf.each_ref().map(|v| v.as_flattened());
    let [wa, wb, wc, wd] = coeffs;
    for i in 0..STRIDE {
        row[i] = wb[i].mul_add(b[i] as f32, wc[i] * c[i] as f32)
            + wa[i].mul_add(a[i] as f32, wd[i] * d[i] as f32);
    }
}

// Every center is exactly halfway between samples at 2:1. The four
// coefficients are [-3, 19, 19, -3] / 32. All products and sums are exact
// in f32 and their numerators fit in i16, even at full contrast.
#[inline(always)]
fn half(src: &[u8], row: &mut [f32; STRIDE]) {
    let src = src.first_chunk::<{ STRIDE * 2 }>().unwrap();
    let mut values = [0i16; STRIDE * 2];
    for j in 3..STRIDE * 2 - 6 {
        let center = src[j] as i16 + src[j + 3] as i16;
        let outer = src[j - 3] as i16 + src[j + 6] as i16;
        values[j] = center * 19 - outer * 3;
    }
    // Keep alternate RGB triplets, restoring the scale in eight lanes.
    for (dst, src) in row.chunks_exact_mut(24).zip(values.chunks_exact(48)) {
        let t = |i: usize| src[6 * (i / 3) + i % 3] as f32 * (1.0 / 32.0);
        for i in 0..8 {
            dst[i] = t(i);
            dst[i + 8] = t(i + 8);
            dst[i + 16] = t(i + 16);
        }
    }
}

fn edge([a, b, c, d]: [usize; 4]) -> bool {
    a == b || c == d
}

#[cfg(test)]
pub(super) fn resize(image: &Rgb<'_>) -> Vec<u8> {
    resize_rows(image, 0..N)
}

#[multiversion::multiversion(targets("x86_64+avx2+fma"))]
pub(super) fn resize_rows<'a>(image: &Rgb<'a>, range: Range<usize>) -> Vec<u8> {
    if image.width == N && image.height == N {
        return image.pixels[range.start * STRIDE..range.end * STRIDE].to_vec();
    }
    let fixed = image.width < 4 || image.height < 4;
    let xs: Vec<_> = taps(image.width, fixed).collect();
    let offsets = offsets(&xs, image.width);
    // The replicated taps form contiguous runs on either side.
    let mut left = 0;
    while left < N && edge(xs[left].0) {
        left += 1;
    }
    let mut right = N;
    while right > left && edge(xs[right - 1].0) {
        right -= 1;
    }
    let rgb = image.pixels.as_chunks::<3>().0;
    // One scratch buffer holds two rings of four horizontally filtered
    // rows and four streams of RGB weights. Generate vertical taps as
    // needed so the weights take the place of the old vertical tap table.
    let mut scratch = vec![0.0f32; 12 * STRIDE];
    let (rows, rest) = scratch.as_chunks_mut::<STRIDE>().0.split_at_mut(4);
    let (outer_rows, weights) = rest.split_at_mut(4);
    let coeffs = weights.first_chunk_mut::<4>().unwrap();
    coefficients(&xs, coeffs);
    let mut cached = [(usize::MAX, false); 4];
    let mut pixels = vec![0; range.len() * STRIDE];
    for (dst, (ys, weights)) in pixels
        .chunks_exact_mut(STRIDE)
        .zip(taps(image.height, fixed).skip(range.start))
    {
        let y_edge = edge(ys);
        for y in ys {
            let slot = y % 4;
            if cached[slot] == (y, y_edge) {
                continue;
            }
            let start = y * image.width;
            let src = &rgb[start..start + image.width];
            let interior = !y_edge && !fixed;
            if interior {
                let p = src.as_flattened();
                match image.width {
                    512 => {
                        for (v, &byte) in rows[slot].iter_mut().zip(p) {
                            *v = byte as f32;
                        }
                    }
                    1024 => half(p, &mut rows[slot]),
                    _ => packed_row(src, &offsets, coeffs, &mut rows[slot]),
                }
            }
            let mut scalar = |r: Range<usize>| {
                for ((p, outer), &(indices, [wa, wb, wc, wd])) in rows[slot][r.start * 3..r.end * 3]
                    .chunks_exact_mut(3)
                    .zip(outer_rows[slot][r.start * 3..r.end * 3].chunks_exact_mut(3))
                    .zip(&xs[r])
                {
                    let [a, b, c, d] = indices.map(|x| src[x]);
                    for i in 0..3 {
                        p[i] = if y_edge || edge(indices) {
                            // The edge kernel changes the order of the first
                            // two products on the outer rows of the 4x4 patch.
                            let combine =
                                |pair| wd.mul_add(d[i] as f32, wc.mul_add(c[i] as f32, pair));
                            outer[i] = combine(wb.mul_add(b[i] as f32, wa * a[i] as f32));
                            combine(wa.mul_add(a[i] as f32, wb * b[i] as f32))
                        } else {
                            wb.mul_add(b[i] as f32, wc * c[i] as f32)
                                + wa.mul_add(a[i] as f32, wd * d[i] as f32)
                        };
                    }
                }
            };
            if interior {
                scalar(0..left);
                scalar(right..N);
            } else {
                scalar(0..N);
            }
            cached[slot] = (y, y_edge);
        }
        let [a, b, c, d] = ys.map(|y| &rows[y % 4]);
        let [first, last] = [ys[0], ys[3]].map(|y| &outer_rows[y % 4]);
        let [wa, wb, wc, wd] = weights;
        if fixed {
            for i in 0..STRIDE {
                dst[i] = round_byte(a[i] * wa + (b[i] * wb + (c[i] * wc + d[i] * wd)));
            }
        } else {
            // Compute a full row for contiguous SIMD loads, then overwrite
            // the two short edges using their distinct rounding order.
            if !y_edge {
                for i in 0..STRIDE {
                    dst[i] = round_byte(wa.mul_add(a[i], b[i] * wb) + wc.mul_add(c[i], d[i] * wd));
                }
            }
            let mut border = |i: usize| {
                dst[i] = round_byte((first[i] * wa + c[i] * wc) + (b[i] * wb + last[i] * wd));
            };
            if y_edge {
                (0..STRIDE).for_each(border);
            } else {
                (0..left * 3).for_each(&mut border);
                (right * 3..STRIDE).for_each(border);
            }
        }
    }
    pixels
}

// Near 1.5 * 2^23, consecutive f32 values differ by one. Adding this
// offset rounds the bounded cubic samples to nearest even in one operation.
// Its low byte is zero. Clamp the positive bit patterns before taking the
// low byte so negative or overshooting samples saturate instead of wrapping.
pub(super) fn round_byte(value: f32) -> u8 {
    const OFFSET: f32 = 12582912.0;
    (value + OFFSET)
        .to_bits()
        .clamp(OFFSET.to_bits(), OFFSET.to_bits() + 255) as u8
}

#[test]
fn packed_columns_match_scalar_interpolation_for_every_width() {
    // Check both the grouped copies and the individually sampled columns.
    let pixels: Vec<[u8; 3]> = (0..=1023)
        .map(|i| [i as u8, (i * 17 + 1) as u8, (i * i + 13) as u8])
        .collect();
    for width in 4..=1024 {
        let xs: Vec<_> = taps(width, false).collect();
        let mut weights = [[0.0; STRIDE]; 4];
        coefficients(&xs, &mut weights);
        let mut row = [0.0; STRIDE];
        packed_row(&pixels[..width], &offsets(&xs, width), &weights, &mut row);
        for (x, &(indices, [wa, wb, wc, wd])) in xs.iter().enumerate() {
            if edge(indices) {
                continue;
            }
            let [a, b, c, d] = indices.map(|col| pixels[col]);
            for i in 0..3 {
                let expected = wb.mul_add(b[i] as f32, wc * c[i] as f32)
                    + wa.mul_add(a[i] as f32, wd * d[i] as f32);
                assert_eq!(
                    row[x * 3 + i].to_bits(),
                    expected.to_bits(),
                    "width {width}, column {x}"
                );
            }
        }
    }
}

#[test]
fn repeated_phases_match_scalar_cubic_rows() {
    // Weighted sums from the original four-tap implementation. The short
    // height exercises both vertical border transitions and repeated rows.
    for (width, expected) in [
        (320, 39_423_191_476_838),
        (512, 39_431_713_781_682),
        (640, 39_427_520_451_734),
        (1024, 39_430_098_349_137),
    ] {
        let height = 23;
        let pixels: Vec<u8> = (0..width * height * 3)
            .map(|i| (i * 37 + (i >> 4) * 17 + 13) as u8)
            .collect();
        let output = resize(&Rgb {
            width,
            height,
            pixels: &pixels,
        });
        let sum = output
            .into_iter()
            .zip(1u64..)
            .map(|(p, i)| u64::from(p) * i)
            .sum::<u64>();
        assert_eq!(sum, expected, "{width}x{height}");
    }
}
