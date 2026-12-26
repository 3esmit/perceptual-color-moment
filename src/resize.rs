//! Cubic RGB resampling for OpenCV ColorMomentHash.
use crate::Rgb;
use std::ops::Range;

const N: usize = 512;
const STRIDE: usize = 3 * N;

type Tap = ([usize; 4], [f32; 4]);

// INTER_CUBIC samples pixel centers with a = -0.75 and replicated edges.
// The small-image fallback uses 11-bit fixed-point coefficients.
fn taps(len: usize, fixed: bool) -> Vec<Tap> {
    (0..N)
        .map(|i| {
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
        .collect()
}

// A run of consecutive sample centers lets the compiler load each tap as
// one contiguous vector. Keep the two independent fused products in the
// same order as the general four-tap kernel.
#[inline(always)]
fn consecutive<const WIDTH: usize>(src: &[u8], taps: &[[f32; 4]], dst: &mut [f32]) {
    let src = &src[..WIDTH + 9];
    let dst = &mut dst[..WIDTH];
    let taps = &taps[..WIDTH];
    for i in 0..WIDTH {
        let [wa, wb, wc, wd] = taps[i];
        dst[i] = wb.mul_add(src[i + 3] as f32, wc * src[i + 6] as f32)
            + wa.mul_add(src[i] as f32, wd * src[i + 9] as f32);
    }
}

// At a 5:8 or 10:8 ratio, weights and offsets repeat every eight output
// pixels. Leave the first and last block to the replicated-edge kernel.
#[inline(never)]
fn repeated<const STEP: usize>(src: &[u8], xs: &[Tap], row: &mut [f32; STRIDE]) {
    let taps: [_; 24] = std::array::from_fn(|i| xs[i / 3 + 8].1);
    for block in 1..N / 8 - 1 {
        let start = (STEP * block - 2) * 3;
        let src = &src[start..start + (STEP + 4) * 3];
        let dst = &mut row[block * 24..][..24];
        if STEP == 10 {
            // Input centers 0, 1, 2, 3, 5, 6, 7, 8 relative to the block.
            consecutive::<12>(&src[3..], &taps, dst);
            consecutive::<12>(&src[18..], &taps[12..], &mut dst[12..]);
        } else {
            // Input centers -1, 0, 1, 1, 2, 2, 3, 4.
            consecutive::<9>(src, &taps, dst);
            consecutive::<6>(&src[6..], &taps[9..], &mut dst[9..]);
            consecutive::<9>(&src[9..], &taps[15..], &mut dst[15..]);
        }
    }
}

// Every center is exactly halfway between samples at 2:1. The four
// coefficients are [-3, 19, 19, -3] / 32. All products and sums are exact
// in f32 and their numerators fit in i16, even at full contrast.
#[inline(never)]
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

pub(super) fn resize_rows(image: &Rgb<'_>, range: Range<usize>) -> Vec<u8> {
    if image.width == N && image.height == N {
        return image.pixels[range.start * STRIDE..range.end * STRIDE].to_vec();
    }
    let fixed = image.width < 4 || image.height < 4;
    let xs = taps(image.width, fixed);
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
    // Each output row uses at most four consecutive input rows. Keep them
    // in a ring so overlapping neighborhoods reuse the horizontal sums.
    let mut rows = vec![[0.0f32; STRIDE]; 4];
    let mut outer_rows = vec![[0.0f32; STRIDE]; 4];
    let mut cached = [(usize::MAX, false); 4];
    let mut pixels = vec![0; range.len() * STRIDE];
    for (dst, (ys, weights)) in pixels
        .chunks_exact_mut(STRIDE)
        .zip(taps(image.height, fixed).into_iter().skip(range.start))
    {
        let y_edge = edge(ys);
        for y in ys {
            let slot = y % 4;
            if cached[slot] == (y, y_edge) {
                continue;
            }
            let start = y * image.width;
            let src = &rgb[start..start + image.width];
            let fast = !y_edge && !fixed && matches!(image.width, 320 | 512 | 640 | 1024);
            if fast {
                let p = src.as_flattened();
                match image.width {
                    512 => {
                        for (v, &byte) in rows[slot].iter_mut().zip(p) {
                            *v = byte as f32;
                        }
                    }
                    320 => repeated::<5>(p, &xs, &mut rows[slot]),
                    640 => repeated::<10>(p, &xs, &mut rows[slot]),
                    _ => half(p, &mut rows[slot]),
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
            if fast {
                scalar(0..8);
                scalar(N - 8..N);
            } else if y_edge || fixed {
                scalar(0..N);
            } else {
                scalar(0..left);
                scalar(right..N);
                for (dst, &([x, ..], [wa, wb, wc, wd])) in rows[slot][left * 3..right * 3]
                    .chunks_exact_mut(3)
                    .zip(&xs[left..right])
                {
                    let src = &src.as_flattened()[x * 3..][..12];
                    for i in 0..3 {
                        dst[i] = wb.mul_add(src[i + 3] as f32, wc * src[i + 6] as f32)
                            + wa.mul_add(src[i] as f32, wd * src[i + 9] as f32);
                    }
                }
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
