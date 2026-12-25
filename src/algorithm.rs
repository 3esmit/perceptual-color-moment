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

fn resize(image: &Rgb<'_>) -> Vec<u8> {
    if image.width == N && image.height == N {
        return image.pixels.to_vec();
    }
    let fixed = image.width < 4 || image.height < 4;
    let xs = taps(image.width, fixed);
    let edge = |[a, b, c, d]: [usize; 4]| a == b || c == d;
    let rgb = image.pixels.as_chunks::<3>().0;
    // Each output row uses at most four consecutive input rows. Keep them
    // in a ring so overlapping neighborhoods reuse the horizontal sums.
    let mut rows = vec![[0.0f32; STRIDE]; 4];
    let mut outer_rows = vec![[0.0f32; STRIDE]; 4];
    let mut cached = [(usize::MAX, false); 4];
    let mut pixels = vec![0; N * STRIDE];
    for (dst, (ys, weights)) in pixels
        .chunks_exact_mut(STRIDE)
        .zip(taps(image.height, fixed))
    {
        let y_edge = edge(ys);
        for y in ys {
            let slot = y % 4;
            if cached[slot] == (y, y_edge) {
                continue;
            }
            let start = y * image.width;
            let src = &rgb[start..start + image.width];
            for ((p, outer), &(indices, [wa, wb, wc, wd])) in rows[slot]
                .chunks_exact_mut(3)
                .zip(outer_rows[slot].chunks_exact_mut(3))
                .zip(&xs)
            {
                let [a, b, c, d] = indices.map(|x| src[x]);
                for i in 0..3 {
                    p[i] = if y_edge || edge(indices) {
                        // The edge kernel changes the order of the first
                        // two products on the outer rows of the 4x4 patch.
                        let combine = |pair| wd.mul_add(d[i] as f32, wc.mul_add(c[i] as f32, pair));
                        outer[i] = combine(wb.mul_add(b[i] as f32, wa * a[i] as f32));
                        combine(wa.mul_add(a[i] as f32, wb * b[i] as f32))
                    } else {
                        wb.mul_add(b[i] as f32, wc * c[i] as f32)
                            + wa.mul_add(a[i] as f32, wd * d[i] as f32)
                    };
                }
            }
            cached[slot] = (y, y_edge);
        }
        let [a, b, c, d] = ys.map(|y| &rows[y % 4]);
        let [first, last] = [ys[0], ys[3]].map(|y| &outer_rows[y % 4]);
        let [wa, wb, wc, wd] = weights;
        for i in 0..STRIDE {
            let value = if fixed {
                a[i] * wa + (b[i] * wb + (c[i] * wc + d[i] * wd))
            } else if y_edge || edge(xs[i / 3].0) {
                (first[i] * wa + c[i] * wc) + (b[i] * wb + last[i] * wd)
            } else {
                wa.mul_add(a[i], b[i] * wb) + wc.mul_add(c[i], d[i] * wd)
            };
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

fn reciprocals() -> [[i32; 2]; 256] {
    std::array::from_fn(|i| {
        if i == 0 {
            [0, 0]
        } else {
            [255.0, 30.0].map(|v| (v * 4096.0 / i as f64).round_ties_even() as i32)
        }
    })
}

// Only materialize a channel when its normalization needs a reference.
fn plane(pixels: &[u8], index: usize) -> Vec<u8> {
    let reciprocal = reciprocals();
    let mut data = Vec::with_capacity(N * N);
    let mut line = [0; STRIDE];
    for y in 0..N {
        blur_row(pixels, y, &mut line);
        data.extend(
            line.chunks_exact(3)
                .map(|p| channels(p, &reciprocal)[index] as u8),
        );
    }
    data
}

// Raw moments through degree three fit in u64 and are exactly representable
// as doubles at 512 x 512.
fn moments(pixels: &[u8]) -> [[u64; 10]; 6] {
    let reciprocal = reciprocals();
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

// The accelerated OpenCV power function and libm can round to opposite
// sides of a midpoint. Estimate the error in units of the last place by
// substituting the two rounded factors back into s*m^2=1 and t^2*m^5=1.
// Keep 0.006 ULP on either side of the midpoint for the reference.
fn ambiguous(mass: f64, second: f64, third: f64) -> bool {
    const LIMIT: f64 = 0.494;
    let square = mass * mass; // exact for this image size
    let second_residual = (-second).mul_add(square, 1.0);
    if second_residual.abs() >= LIMIT * (second.next_up() - second) * square {
        return true;
    }
    // Account for rounding in both products before subtracting from one.
    let t = third * square;
    let tail = third.mul_add(square, -t);
    let t2 = t * t;
    let tail2 = t.mul_add(t, -t2) + 2.0 * t * tail;
    let third_residual = (-t2).mul_add(mass, 1.0) - mass * tail2;
    third_residual.abs() >= 2.0 * LIMIT * (third.next_up() - third) / third
}

fn hu(raw: [u64; 10], second: f64, third: f64) -> [f64; 7] {
    let [m00, m10, m01, m20, m11, m02, m30, m21, m12, m03] = raw.map(|n| n as f64);
    let inv = 1.0 / m00;
    let (x, y) = (m10 * inv, m01 * inv);
    // OpenCV's accelerated moments use fused products. Keep the two
    // equivalent forms of the mixed term separate: the rounded centers
    // make them differ, especially on nearly symmetric images.
    let xy = (-x).mul_add(m01, m11);
    let yx = (-y).mul_add(m10, m11);
    let [n20, n11, n02] = [(-x).mul_add(m10, m20), xy, (-y).mul_add(m01, m02)].map(|n| n * second);
    let [n30, n21, n12, n03] = [
        (-x).mul_add((-2.0 * x).mul_add(m10, 3.0 * m20), m30),
        (-2.0 * x).mul_add(xy, -y.mul_add(m20, -m21)),
        (-2.0 * y).mul_add(yx, -x.mul_add(m02, -m12)),
        (-y).mul_add((-2.0 * y).mul_add(m01, 3.0 * m02), m03),
    ]
    .map(|n| n * third);
    let (a, b) = (n30 + n12, n21 + n03);
    let (c, d) = (n30 - 3.0 * n12, 3.0 * n21 - n03);
    let (aa, bb) = (a * a, b * b);
    let (p, q) = (a * (aa - 3.0 * bb), b * (3.0 * aa - bb));
    let diff = n20 - n02;
    [
        n20 + n02,
        diff * diff + 4.0 * n11 * n11,
        c * c + d * d,
        aa + bb,
        c * p + d * q,
        diff * (aa - bb) + 4.0 * n11 * a * b,
        d * p - c * q,
    ]
}

type Reference<'a> = dyn FnMut(&[u8]) -> Result<[f64; 7], &'static str> + 'a;

/// Encode 42 little-endian doubles in HSV, YCrCb order.
pub fn hash(
    image: &Rgb<'_>,
    mut reference: Option<&mut Reference<'_>>,
) -> Result<Vec<String>, &'static str> {
    let pixels = resize(image);
    let mut bytes = Vec::with_capacity(42 * 8);
    for (index, raw) in moments(&pixels).into_iter().enumerate() {
        let mass = raw[0] as f64;
        let values = if mass == 0.0 {
            [0.0; 7]
        } else {
            let second = 1.0 / (mass * mass);
            let third = mass.powf(-2.5);
            match reference.as_mut() {
                Some(callback) if ambiguous(mass, second, third) => {
                    callback(&plane(&pixels, index))?
                }
                _ => hu(raw, second, third),
            }
        };
        bytes.extend(values.into_iter().flat_map(f64::to_le_bytes));
    }
    Ok(vec![hex(&bytes)])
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
fn cubic_rows_match_opencv() {
    // Weighted sums of all RGB bytes from OpenCV 5.1 INTER_CUBIC, covering
    // the narrow-image fallback, replicated borders and interior pixels.
    for (width, height, expected) in [
        (2, 7, 43_568_191_591_835),
        (9, 513, 39_466_798_389_827),
        (5, 8, 39_071_022_007_987),
        (300, 541, 39_426_786_908_241),
    ] {
        let pixels: Vec<u8> = (0..width * height * 3)
            .map(|i| (37 * i + 13) as u8)
            .collect();
        let resized = resize(&Rgb {
            width,
            height,
            pixels: &pixels,
        });
        let sum = resized
            .into_iter()
            .zip(1u64..)
            .map(|(p, i)| u64::from(p) * i)
            .sum::<u64>();
        assert_eq!(sum, expected, "{width}×{height}");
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
    let frame = Rgb {
        width: 24,
        height: 32,
        pixels: &pixels,
    };
    // OpenCV 5.1 ColorMomentHash, seven little-endian doubles per channel.
    let expected = concat!(
        "7afe3433517e5a3fca5e539be963793d88d1df54e47e5a3d56fc4aa8",
        "1ebe233dd54379a28e22633aa4645b013ccee73b5ad9cf292883713a",
        "6c6696c65349533f924eac06c8a9d73df5d6c075f007173dde4d185d",
        "7478f13c00b3bdee4a1afdb9f96652f4356fdabb34a5a8c2c15e003a",
        "ea5b7c5e6acd4e3f48bba6725b5a6d3d4691e5e766ea2b3df53278ae",
        "0f3cf33ca096959574d0103a94acdf71419aafbb8ee81e96588504ba",
        "defb49548f69553ff26dccf3f7c4a93d7ae73ddb7186573dbbc37af4",
        "9757223dbef7bdd7bb28703a20a02f82eb4b00bc3087989af2f052ba",
        "561b3839bc58553ff87a367acf32d33deee85b3b81cd163d98b575d3",
        "7b5ee73cbb5f486454dbe4b98b20a45eec2cce3b212830fd6570f539",
        "cce9b4e72e56553f18085d3ece14dd3db4159fdf7085533d16fd4ae5",
        "4cf11c3d21fea9d8e368403af8f1ac9a26aa0ebc13f29dcf801a653a",
    );
    assert_eq!(crate::hash(&frame).unwrap(), [expected]);
    assert_eq!(
        crate::hash_with_moments(&frame, |_| Err("unexpected reference call")).unwrap(),
        [expected]
    );
}

#[test]
fn ambiguous_normalization_delegates_only_affected_channels() {
    let white = Rgb {
        width: 1,
        height: 1,
        pixels: &[255; 3],
    };
    let mut calls = 0;
    let result = crate::hash_with_moments(&white, |plane| {
        // Only the value and luminance planes have this mass.
        assert_eq!(plane.len(), N * N);
        assert!(plane.iter().all(|&p| p == 255));
        calls += 1;
        Ok([
            f64::from_bits(0x3f456abababababa),
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            -0.0,
        ])
    })
    .unwrap();
    assert_eq!(calls, 2);
    for channel in [2, 3] {
        let start = channel * 7 * 16;
        assert_eq!(&result[0][start..start + 16], "bababababa6a453f");
        assert_eq!(
            &result[0][start + 6 * 16..start + 7 * 16],
            "0000000000000080"
        );
    }
    assert_eq!(
        crate::hash_with_moments(&white, |_| Err("reference failed")),
        Err("reference failed")
    );
}
