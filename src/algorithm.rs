//! OpenCV ColorMomentHash, following opencv_contrib/modules/img_hash/src/color_moment_hash.cpp.
//! Measure the spatial distribution of each HSV and YCrCb channel using Hu's seven invariants.
#[cfg(test)]
use crate::resize::{resize, round_byte};
use crate::{normalization::scales, resize::resize_rows, Rgb};
use perceptual_core::pixels::hex;

const N: usize = 512;
const STRIDE: usize = 3 * N;

// Gaussian kernel [1, 2, 1] in both directions, with BORDER_REFLECT_101.
#[inline(always)]
fn blur_row(pixels: &[u8], y: usize, dst: &mut [u8; STRIDE]) {
    let rows = pixels.as_chunks::<STRIDE>().0;
    let top = &rows[y.abs_diff(1)];
    let middle = &rows[y];
    let bottom = &rows[if y + 1 == rows.len() {
        rows.len() - 2
    } else {
        y + 1
    }];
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

// OpenCV's 12-bit HSV reciprocals. Neither numerator divided by an
// integer in 1..=255 can land on a half integer: both are multiples
// of 4096. Integer rounding therefore agrees with round-to-nearest-even.
const RECIPROCALS: [[i32; 2]; 256] = {
    let mut table = [[0; 2]; 256];
    let mut i = 1;
    while i < 256 {
        let n = i as i32;
        table[i] = [(255 * 4096 + n / 2) / n, (30 * 4096 + n / 2) / n];
        i += 1;
    }
    table
};

// Separate channel arithmetic from table lookups. LLVM can vectorize the
// first loop over the complete row, including the BT.601 coefficients.
#[inline(always)]
fn make_planes(line: &[u8; STRIDE], out: &mut [[u8; N]; 6]) {
    let [hue, sat, val, lum, cr, cb] = out;
    let mut delta = [0; N];
    let mut sect = [0; N];
    for i in 0..N {
        let [r, g, b] = [line[3 * i], line[3 * i + 1], line[3 * i + 2]].map(i32::from);
        let v = r.max(g).max(b);
        let d = v - r.min(g).min(b);
        val[i] = v as u8;
        delta[i] = d as u8;
        sect[i] = if v == r {
            g - b
        } else if v == g {
            b - r + 2 * d
        } else {
            r - g + 4 * d
        };
        let y = (4899 * r + 9617 * g + 1868 * b + 8192) >> 14;
        lum[i] = y as u8;
        // With this rounded BT.601 luminance, |R-Y| <= 179 and
        // |B-Y| <= 226. Cr spans 0..=256 and Cb spans 1..=255.
        cr[i] = (128 + (((r - y) * 11682 + 8192) >> 14)).min(255) as u8;
        cb[i] = (128 + (((b - y) * 9241 + 8192) >> 14)) as u8;
    }
    for i in 0..N {
        let s = ((delta[i] as i32) * RECIPROCALS[val[i] as usize][0] + 2048) >> 12;
        let h = (sect[i] * RECIPROCALS[delta[i] as usize][1] + 2048) >> 12;
        hue[i] = (h + ((h >> 31) & 180)) as u8;
        sat[i] = s as u8;
    }
}

// Each lane sees 64 pixels spaced eight columns apart. Accumulate
// binomial moments per lane in 32 bits, then translate to image coordinates.
#[inline(always)]
fn line_moments(line: &[u8; N]) -> [u64; 4] {
    let mut acc = [[0u32; 8]; 4];
    for p in line.as_chunks::<8>().0.iter().rev() {
        for (i, &pixel) in p.iter().enumerate() {
            acc[3][i] += acc[2][i];
            acc[2][i] += acc[1][i];
            acc[1][i] += acc[0][i];
            acc[0][i] += u32::from(pixel);
        }
    }
    let mut out = [0; 4];
    for i in 0..8 {
        let [a, b, c, d] = acc.map(|lane| lane[i] as u64);
        let x = i as u64;
        let d = 512 * (6 * d + 6 * c + b);
        let c = 64 * (2 * c + b);
        let b = 8 * b;
        out[0] += a;
        out[1] += b + x * a;
        out[2] += c + x * (2 * b + x * a);
        out[3] += d + x * (3 * c + x * (3 * b + x * a));
    }
    out
}

// Sum raw integer moments before normalizing so the split cannot change
// floating-point rounding. The caller handles the lower half of the image.
fn moments(image: &Rgb<'_>) -> [[u64; 10]; 6] {
    static PARALLEL: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        std::thread::available_parallelism().is_ok_and(|n| n.get() >= 2)
    });
    if !*PARALLEL {
        return partial(image, 0..N);
    }
    std::thread::scope(|scope| {
        let Ok(worker) =
            std::thread::Builder::new().spawn_scoped(scope, || partial(image, 0..N / 2))
        else {
            // A host may disable thread creation or limit the number of workers.
            return partial(image, 0..N);
        };
        let mut bottom = partial(image, N / 2..N);
        let top = worker.join().expect("moment worker panicked");
        for (a, b) in bottom.as_flattened_mut().iter_mut().zip(top.as_flattened()) {
            *a += b;
        }
        bottom
    })
}

#[multiversion::multiversion(targets("x86_64+avx2+fma"))]
fn partial<'a>(image: &Rgb<'a>, rows: std::ops::Range<usize>) -> [[u64; 10]; 6] {
    // Include one adjacent row on each side of the split for Gaussian blur.
    let start = rows.start.saturating_sub(1);
    let pixels = resize_rows(image, start..(rows.end + 1).min(N));
    let mut totals = [[0; 10]; 6];
    let mut line = [0; STRIDE];
    let mut six = [[0u8; N]; 6];
    for y in rows {
        blur_row(&pixels, y - start, &mut line);
        make_planes(&line, &mut six);
        let y = y as u64;
        for (total, plane) in totals.iter_mut().zip(&six) {
            let [a, b, c, d] = line_moments(plane);
            let yy = y * y;
            for (m, t) in
                total
                    .iter_mut()
                    .zip([a, b, y * a, c, y * b, yy * a, d, y * c, yy * b, yy * y * a])
            {
                *m += t;
            }
        }
    }
    totals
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

/// Encode 42 little-endian doubles in HSV, YCrCb order.
pub fn hash(image: &Rgb<'_>) -> Vec<String> {
    let mut bytes = Vec::with_capacity(42 * 8);
    for raw in moments(image) {
        let (second, third) = scales(raw[0] as f64);
        let values = if raw[0] == 0 {
            [0.0; 7]
        } else {
            hu(raw, second, third)
        };
        bytes.extend(values.into_iter().flat_map(f64::to_le_bytes));
    }
    vec![hex(&bytes)]
}

#[test]
fn hsv_reciprocals_match_nearest_even_and_chroma_stays_in_range() {
    assert_eq!(RECIPROCALS[0], [0, 0]);
    for (n, &pair) in RECIPROCALS.iter().enumerate().skip(1) {
        let expected = [255.0, 30.0].map(|v| (v * 4096.0 / n as f64).round_ties_even() as i32);
        assert_eq!(pair, expected);
    }

    let mut line = [0; STRIDE];
    // Red, cyan, blue, yellow attain the extrema of the chroma channels.
    line[..12].copy_from_slice(&[255, 0, 0, 0, 255, 255, 0, 0, 255, 255, 255, 0]);
    let mut channels = [[0; N]; 6];
    make_planes(&line, &mut channels);
    assert_eq!(&channels[4][..2], &[255, 0]);
    assert_eq!(&channels[5][2..4], &[255, 1]);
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
fn split_preserves_blur_and_global_coordinates() {
    // A sharp transition at the split requires a neighbor from the other half.
    let mut pixels = vec![0; N * STRIDE];
    pixels[N / 2 * STRIDE..].fill(255);
    pixels[N / 2 * STRIDE + 1] = 0;
    let frame = Rgb {
        width: N,
        height: N,
        pixels: &pixels,
    };
    assert_eq!(moments(&frame), partial(&frame, 0..N));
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
    assert_eq!(
        moments(&Rgb {
            width: N,
            height: N,
            pixels: &pixels
        })[2],
        expected
    );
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
}

#[test]
fn white_plane_preserves_rounding_and_signed_zero() {
    let white = Rgb {
        width: 1,
        height: 1,
        pixels: &[255; 3],
    };
    let result = crate::hash(&white).unwrap();
    for channel in [2, 3] {
        let start = channel * 7 * 16;
        assert_eq!(&result[0][start..start + 16], "bababababa6a453f");
        assert_eq!(
            &result[0][start + 6 * 16..start + 7 * 16],
            "0000000000000080"
        );
    }
}
