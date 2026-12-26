# perceptual-color-moment

OpenCV-style color moment hashing in Rust using 42 Hu invariants.

## Usage

Add the library to a Rust project with Cargo.

```sh
cargo add --git https://github.com/3esmit/perceptual-color-moment.git perceptual-color-moment
```

```rust
use perceptual_color_moment::Rgb;

let rgb = vec![127; 64 * 64 * 3];
let image = Rgb { width: 64, height: 64, pixels: &rgb };
let signature = perceptual_color_moment::hash(&image).unwrap();
assert_eq!(signature.len(), 1);
assert_eq!(signature[0].len(), 672);
```

Pass one decoded `Rgb` image with each dimension between 1 and 1024 pixels. Supply exactly `width * height * 3` bytes of packed RGB8 in row-major order, with orientation already applied.

The `Vec<String>` contains one 672-digit hexadecimal string. Decode each signature to 336 bytes before calling `perceptual_color_moment::distance(&a, &b)`. This function reads 42 little-endian `f64` values per signature and returns 10,000 times their Euclidean distance. Smaller distances indicate closer matches.

The library resizes the image to 512 × 512 with cubic interpolation, applies a Gaussian blur and computes seven Hu invariants per channel. The channel order is H, S, V, Y, Cr, Cb. A channel whose pixels sum to zero contributes seven zeros.

## Matching an existing OpenCV index

The reference is OpenCV 5.1.0 with Intel IPP 2026.1.0 on AVX2. Other builds can round differently. If your index uses exact byte comparisons, compare a sample of its signatures before mixing results from different builds.

For a positive channel sum `m`, Rust computes the normalization factors `m^-2` and `m^-2.5`. The embedded table in `src/normalization.bin` records when IPP rounds to the next higher or lower floating-point value. The table depends only on the channel sum. Building and running the library requires neither Python nor OpenCV.

On hosts with at least two available CPUs, the upper and lower halves run in parallel. A one-row overlap preserves the blur across the boundary. The two halves exchange only integer sums, then perform the same floating-point normalization as the serial path.

## Development

Use Rust 1.90 or later. This library can be built and used independently of PhotoPrism.

```sh
cargo fmt --check
cargo test --locked --all-features
cargo clippy --locked --all-targets --all-features -- -D warnings
```

### Optional table verification

To reproduce the reference environment, use Python 3.14 on Linux x86-64 with AVX2. Run these commands from the repository root in a virtual environment.

```sh
python -m pip install opencv-contrib-python-headless==5.1.0.95 numpy==2.5.5
python tools/generate_normalization.py
```

The script checks the OpenCV and IPP versions and compares the table byte for byte. It evaluates all 66,846,720 possible nonzero channel sums, which can take several minutes. To regenerate the file, run `python tools/generate_normalization.py --write` and rerun the Rust tests.

## References

- <https://github.com/opencv/opencv_contrib/tree/4.x/modules/img_hash/src>

## Origin and license

Extracted from the Rust similarity implementation in `3esmit/photoprism` at `cf2593cf24a7f5633393ce2afda87690086749eb`. See [AGPL-3.0-or-later](https://github.com/3esmit/perceptual-color-moment/blob/main/LICENSE).
