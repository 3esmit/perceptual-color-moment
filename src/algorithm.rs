//! OpenCV ColorMomentHash, following opencv_contrib/modules/img_hash/src/color_moment_hash.cpp.
//! Measure the spatial distribution of each HSV and YCrCb channel using Hu's seven invariants.
use crate::Rgb;
use perceptual_core::pixels::hex;

const N: usize = 512;
const STRIDE: usize = 3 * N;

// INTER_CUBIC samples pixel centers with a = -0.75 and replicated edges.
// The small-image fallback uses 11-bit fixed-point coefficients.
fn taps(len: usize, fixed: bool) -> Vec<([usize; 4], [f32; 4])> {
    (0..N)
        .map(|i| {
            let center = (i as f32 + 0.5) * len as f32 / N as f32 - 0.5;
            let base = center.floor();
            let indices = std::array::from_fn(|j| {
                (base as isize + j as isize - 1).clamp(0, len as isize - 1) as usize
            });
            let x = center - base;
            let inner = |t: f32| (1.25 * t - 2.25) * t * t + 1.0;
            let outer = |t: f32| -0.75 * t * (1.0 - t) * (1.0 - t);
            let mut weights = [outer(x), inner(x), inner(1.0 - x), outer(1.0 - x)];
            if fixed {
                // Preserve the original polynomial evaluation order near a rounding boundary.
                let t = 1.0 + x;
                weights[0] = ((-0.75 * t + 3.75) * t - 6.0) * t + 3.0;
                weights[3] = 1.0 - weights[0] - weights[1] - weights[2];
                weights = weights.map(|v| (v * 2048.0).round_ties_even() / 2048.0);
            }
            (indices, weights)
        })
        .collect()
}

fn resize(image: &Rgb<'_>) -> Vec<u8> {
    if image.width == N && image.height == N {
        return image.pixels.to_vec();
    }
    let fixed = image.width < 4 || image.height < 4;
    let xs = taps(image.width, fixed);
    let rgb = image.pixels.as_chunks::<3>().0;
    // Each output row uses at most four consecutive input rows. Keep them
    // in a ring so overlapping neighborhoods reuse the horizontal sums.
    let mut rows = vec![[0.0f32; STRIDE]; 4];
    let mut cached = [usize::MAX; 4];
    let mut pixels = vec![0; N * STRIDE];
    for (dst, (ys, weights)) in pixels
        .chunks_exact_mut(STRIDE)
        .zip(taps(image.height, fixed))
    {
        for y in ys {
            let slot = y % 4;
            if cached[slot] == y {
                continue;
            }
            let start = y * image.width;
            let src = &rgb[start..start + image.width];
            for (p, &(indices, [wa, wb, wc, wd])) in rows[slot].chunks_exact_mut(3).zip(&xs) {
                let [a, b, c, d] = indices.map(|x| src[x]);
                for i in 0..3 {
                    p[i] =
                        a[i] as f32 * wa + b[i] as f32 * wb + c[i] as f32 * wc + d[i] as f32 * wd;
                }
            }
            cached[slot] = y;
        }
        let [a, b, c, d] = ys.map(|y| &rows[y % 4]);
        let [wa, wb, wc, wd] = weights;
        for i in 0..STRIDE {
            let value = a[i] * wa + b[i] * wb + c[i] * wc + d[i] * wd;
            dst[i] = round_byte(value);
        }
    }
    pixels
}

// Near 1.5 * 2^23, consecutive f32 values differ by one. Adding this
// offset rounds the bounded cubic samples to nearest even in one operation.
fn round_byte(value: f32) -> u8 {
    const OFFSET: f32 = 12582912.0;
    ((value + OFFSET) - OFFSET) as u8
}

// Gaussian kernel [1, 2, 1] in both directions, with BORDER_REFLECT_101.
fn blur_row(pixels: &[u8], y: usize, dst: &mut [u8; STRIDE]) {
    let rows = pixels.as_chunks::<STRIDE>().0;
    let top = &rows[y.abs_diff(1)];
    let middle = &rows[y];
    let bottom = &rows[if y + 1 == N { N - 2 } else { y + 1 }];
    let mut sums = [0u16; STRIDE + 6];
    for i in 0..STRIDE {
        sums[i + 3] = top[i] as u16 + 2 * middle[i] as u16 + bottom[i] as u16;
    }
    sums.copy_within(6..9, 0);
    sums.copy_within(STRIDE - 3..STRIDE, STRIDE + 3);
    for i in 0..STRIDE {
        dst[i] = ((sums[i] + 2 * sums[i + 3] + sums[i + 6] + 8) >> 4) as u8;
    }
}

// OpenCV uses a 12-bit reciprocal table for HSV and 14 fractional bits
// for BT.601 YCrCb. Chroma is calculated from the rounded luminance.
fn channels(rgb: &[u8], reciprocal: &[[i32; 2]; 256]) -> [u64; 6] {
    let [r, g, b] = [rgb[0], rgb[1], rgb[2]].map(i32::from);
    let v = r.max(g).max(b);
    let delta = v - r.min(g).min(b);
    let s = (delta * reciprocal[v as usize][0] + 2048) >> 12;
    let sector = if v == r {
        g - b
    } else if v == g {
        b - r + 2 * delta
    } else {
        r - g + 4 * delta
    };
    let h = (sector * reciprocal[delta as usize][1] + 2048) >> 12;
    let hue = if h < 0 { h + 180 } else { h };
    let y = (4899 * r + 9617 * g + 1868 * b + 8192) >> 14;
    let cr = 128 + (((r - y) * 11682 + 8192) >> 14);
    let cb = 128 + (((b - y) * 9241 + 8192) >> 14);
    [hue, s, v, y, cr, cb].map(|n| n.clamp(0, 255) as u64)
}

// Raw moments through degree three fit in u64 and are exactly representable
// as doubles at 512 x 512.
fn moments(pixels: &[u8]) -> [[u64; 10]; 6] {
    let reciprocal = std::array::from_fn(|i| {
        if i == 0 {
            [0, 0]
        } else {
            [255.0, 30.0].map(|v| (v * 4096.0 / i as f64).round_ties_even() as i32)
        }
    });
    let mut totals = [[0; 10]; 6];
    let mut line = [0; STRIDE];
    for y in 0..N {
        blur_row(pixels, y, &mut line);
        // Repeated sums from right to left weight each sample by the
        // binomial coefficients C(x, k). Convert to powers once per row.
        let mut row = [[0; 4]; 6];
        for p in line.chunks_exact(3).rev() {
            for ([a, b, c, d], value) in row.iter_mut().zip(channels(p, &reciprocal)) {
                *d += *c;
                *c += *b;
                *b += *a;
                *a += value;
            }
        }
        let y = y as u64;
        for (total, [a, b, c, d]) in totals.iter_mut().zip(row) {
            let d = 6 * d + 6 * c + b;
            let c = 2 * c + b;
            for (m, t) in total.iter_mut().zip([
                a,
                b,
                y * a,
                c,
                y * b,
                y * y * a,
                d,
                y * c,
                y * y * b,
                y * y * y * a,
            ]) {
                *m += t;
            }
        }
    }
    totals
}

fn hu(raw: [u64; 10]) -> [f64; 7] {
    let [m00, m10, m01, m20, m11, m02, m30, m21, m12, m03] = raw.map(|n| n as f64);
    if m00 == 0.0 {
        return [0.0; 7];
    }
    let inv = 1.0 / m00;
    let (x, y) = (m10 * inv, m01 * inv);
    let (u, v, w) = (m20 - m10 * x, m11 - m10 * y, m02 - m01 * y);
    let second = inv * inv;
    let third = second * inv.sqrt();
    let [n20, n11, n02] = [u, v, w].map(|n| n * second);
    let [n30, n21, n12, n03] = [
        m30 - x * (3.0 * u + x * m10),
        m21 - x * (2.0 * v + x * m01) - y * u,
        m12 - y * (2.0 * v + y * m10) - x * w,
        m03 - y * (3.0 * w + y * m01),
    ]
    .map(|n| n * third);
    let (a, b) = (n30 + n12, n21 + n03);
    let (c, d) = (n30 - 3.0 * n12, 3.0 * n21 - n03);
    let (p, q) = (a * (a * a - 3.0 * b * b), b * (3.0 * a * a - b * b));
    let diff = n20 - n02;
    [
        n20 + n02,
        diff * diff + 4.0 * n11 * n11,
        c * c + d * d,
        a * a + b * b,
        c * p + d * q,
        diff * (a * a - b * b) + 4.0 * n11 * a * b,
        d * p - c * q,
    ]
}

/// Encode 42 little-endian doubles in HSV, YCrCb order for the worker.
/// Compare by scaled L2 distance. OpenCV's optimized resize and moment
/// implementations can round differently across platforms.
pub fn hash(image: &Rgb<'_>) -> Vec<String> {
    let bytes: Vec<u8> = moments(&resize(image))
        .into_iter()
        .flat_map(hu)
        .flat_map(f64::to_le_bytes)
        .collect();
    vec![hex(&bytes)]
}

#[test]
fn cubic_rounding_matches_ties_even_at_byte_boundaries() {
    for i in -1..=255 {
        let half = i as f32 + 0.5;
        for v in [half.next_down(), half, half.next_up()] {
            assert_eq!(round_byte(v), v.round_ties_even() as u8);
        }
    }
}

#[test]
fn cubic_rows_match_direct_sampling() {
    for (width, height) in [(2, 7), (9, 513)] {
        let pixels: Vec<u8> = (0..width * height * 3)
            .map(|i| (37 * i + 13) as u8)
            .collect();
        let resized = resize(&Rgb {
            width,
            height,
            pixels: &pixels,
        });
        let xs = taps(width, width < 4);
        for (y, (rows, wy)) in taps(height, width < 4).into_iter().enumerate() {
            for x in [0, 1, 129, 256, N - 1] {
                let (cols, wx) = xs[x];
                for c in 0..3 {
                    let mut value = 0.0;
                    for j in 0..4 {
                        let mut row = 0.0;
                        for i in 0..4 {
                            let k = 3 * (rows[j] * width + cols[i]) + c;
                            row += pixels[k] as f32 * wx[i];
                        }
                        value += row * wy[j];
                    }
                    assert_eq!(
                        resized[y * STRIDE + x * 3 + c],
                        value.round_ties_even() as u8
                    );
                }
            }
        }
    }
}

#[test]
fn corner_impulse_matches_direct_moments() {
    let mut pixels = vec![0; N * STRIDE];
    pixels[N * STRIDE - 1] = 255;
    // The reflected blur spreads the HSV value into the bottom-right 2x2 corner.
    let mut expected = [0u64; 10];
    for (x, y, v) in [
        (510u64, 510u64, 16),
        (511, 510, 32),
        (510, 511, 32),
        (511, 511, 64),
    ] {
        let terms = [
            1,
            x,
            y,
            x * x,
            x * y,
            y * y,
            x * x * x,
            x * x * y,
            x * y * y,
            y * y * y,
        ];
        for (sum, term) in expected.iter_mut().zip(terms) {
            *sum += term * v;
        }
    }
    assert_eq!(moments(&pixels)[2], expected);
}

#[test]
fn matches_opencv_color_moments() {
    let pixels: Vec<u8> = (0..24 * 32 * 3).map(|i| (37 * i + 13) as u8).collect();
    let result = hash(&Rgb {
        width: 24,
        height: 32,
        pixels: &pixels,
    });
    assert_eq!(result.len(), 1);
    assert_eq!(result[0].len(), 42 * 16);
    // OpenCV 5.1 ColorMomentHash, all seven hue invariants and the
    // first invariant of each remaining channel.
    for (i, expected) in [
        (0, 0.0016170304268853506),
        (1, 1.4432705089565534e-12),
        (2, 3.7652613916077673e-13),
        (3, 3.507000076068174e-14),
        (4, 1.9321401203809004e-27),
        (5, 4.032826032385617e-20),
        (6, 3.536587200914799e-27),
        (7, 0.0011771505472552247),
        (14, 0.0009400147800729928),
        (21, 0.0013069057178254277),
        (28, 0.0013028944130170825),
        (35, 0.0013022859628352033),
    ] {
        let start = i * 16;
        let bits = u64::from_str_radix(&result[0][start..start + 16], 16).unwrap();
        let actual = f64::from_bits(bits.swap_bytes());
        assert!(
            (actual / expected - 1.0).abs() < 1e-9,
            "invariant {i}: {actual}"
        );
    }
    assert_eq!(hu([0; 10]), [0.0; 7]);
}
