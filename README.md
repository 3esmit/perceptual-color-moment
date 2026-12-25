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
```

Pass one decoded `Rgb` image with each dimension between 1 and 1024 pixels. Supply exactly `width * height * 3` bytes of packed RGB8 in row-major order, with orientation already applied.

The `Vec<String>` contains one 672-digit hexadecimal string. Decode the bytes as 42 little-endian `f64` values and compare them using scaled Euclidean distance. Smaller distances indicate closer matches.

Seven Hu invariants describe each channel in HSV order followed by YCrCb order. The resampling and moment arithmetic follow OpenCV 5.1 with Intel IPP on AVX2. Other builds can round differently.

## Matching an existing OpenCV index

`hash` uses Rust floating-point operations throughout. When a normalization factor is extremely close to the midpoint between two representable numbers, the platform math library and IPP can round in opposite directions.

For a byte-sensitive index, `hash_with_moments(image, callback)` lets the caller resolve these cases with the same OpenCV build that created the index. The callback gets one 512 × 512 contiguous, row-major byte plane after preprocessing and returns the seven values of `HuMoments(moments(plane))` as `Result<[f64; 7], &'static str>`. Only ambiguous channels need a callback. Errors propagate to the caller.

## Development

Run `cargo test --all-features` with Rust 1.90 or later. This library can be built and used independently of PhotoPrism.

## References

- <https://github.com/opencv/opencv_contrib/tree/4.x/modules/img_hash/src>

## Origin and license

Extracted from the Rust similarity implementation in `3esmit/photoprism` at `cf2593cf24a7f5633393ce2afda87690086749eb`. See [AGPL-3.0-or-later](LICENSE).
