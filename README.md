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

On x86-64, `multiversion` selects the AVX2 and FMA implementation when the CPU supports both features. Other CPUs use the portable implementation. Both paths preserve the order of the cubic filter's fused operations. They use the same integer color conversion and moment sums.

## Matching an existing OpenCV index

The reference is OpenCV 5.1.0 with Intel IPP 2026.1.0 on AVX2. Other builds can round differently. If your index uses exact byte comparisons, compare a sample of its signatures before mixing results from different builds.

For a positive channel sum `m`, Rust computes the normalization factors `m^-2` and `m^-2.5`. The embedded table in `src/normalization.bin` records when IPP rounds to the next higher or lower floating-point value. The table depends only on the channel sum. Building and running the library requires neither Python nor OpenCV.

On hosts with at least two available CPUs, the upper and lower halves run in parallel. A one-row overlap preserves the blur across the boundary. The two halves exchange only integer sums, then perform the same floating-point normalization as the serial path.

## Implementation notes

The inner loop groups pixels eight columns apart and accumulates integer moments in parallel lanes. It converts those sums to image coordinates before normalization. Keeping the two rounded forms of the mixed moment separate matters for nearly symmetric images.

### Lossless index storage

An index can store each 672-digit hexadecimal value as 336 bytes, halving the payload. Keep the original byte order and restore leading zeros when formatting the string. Round-trip checks recovered every tested value. This is an optional storage format. The public API and hashing cost are unchanged.

## Performance and resource use

The v7 run checked all 5 cases below against freshly executed references and the v6 outputs. The v6 column gives the earlier Rust median for the same input. The two runs were independent, so changes between releases also reflect machine load.

Tests used Rust 1.90.0 in release mode on Linux x86-64 with an Intel Xeon Platinum 8370C. Each process ran on one logical CPU. Different cases could run concurrently. Times are per call. Noise uses NumPy 2.3.5 with a fresh default_rng(51979) for each RGB size. The pattern combines gradients, XOR and products of pixel coordinates. RGB to BGR conversion occurs before the OpenCV timer. Rust returns hexadecimal strings. The reference timing excludes conversion to hexadecimal.

CPU is mean process time per call. Peak RSS includes the input, libraries and runtime. PSS counts a proportional share of resident pages. VM includes virtual reservations. Rust used one thread.

### `hash` and OpenCV 5.1.0 IPP AVX2

All 5 outputs matched. Rust had a lower median in 5 of 5 cases. Each row uses 51 warm Rust calls and 21 reference calls. A ratio above 1 favors Rust.

| Input | v6 µs | v7 µs | v7 p95 µs | Ref µs | Ref p95 µs | Ref / Rust | Calls/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64×64 noise | 1478.3 | 1757.5 | 2296.8 | 6138.7 | 7970.0 | 3.493× | 569.0 |
| 512×512 noise | 925.8 | 1108.5 | 1624.5 | 4459.5 | 6238.1 | 4.023× | 902.1 |
| 512×512 pattern | 930.5 | 1134.2 | 1922.5 | 4703.3 | 5540.4 | 4.147× | 881.7 |
| 640×480 noise | 1977.3 | 2122.8 | 4034.3 | 6070.5 | 9156.7 | 2.860× | 471.1 |
| 1024×1024 noise | 1975.0 | 2486.3 | 4119.8 | 5874.5 | 7161.9 | 2.363× | 402.2 |

| Input | CPU µs | Ref CPU µs | Peak RSS MiB | Ref RSS MiB | End PSS MiB | Peak VM MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64×64 noise | 1829.1 | 6214.3 | 3.06 | 45.03 | 2.35 | 8.07 |
| 512×512 noise | 1137.7 | 4667.0 | 3.64 | 45.78 | 2.94 | 8.97 |
| 512×512 pattern | 1528.2 | 4712.2 | 3.64 | 45.84 | 2.94 | 8.97 |
| 640×480 noise | 2109.9 | 6019.5 | 3.93 | 46.99 | 3.23 | 9.06 |
| 1024×1024 noise | 2149.4 | 6120.6 | 6.05 | 51.16 | 5.35 | 12.06 |

<details>
<summary>Rust allocations, throughput and operating system counters</summary>

Each heap column is in bytes. The allocation counts separate new allocations and reallocations. Growth sums requests plus positive resize increments. Output is live heap held by the returned value.

| Input | Input B | First peak | Warm peak | Alloc / realloc | Growth | Output |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64×64 noise | 12,288 | 885,072 | 885,072 | 6 / 0 | 885,768 | 696 |
| 512×512 noise | 786,432 | 786,768 | 786,768 | 4 / 0 | 787,464 | 696 |
| 512×512 pattern | 786,432 | 786,768 | 786,768 | 4 / 0 | 787,464 | 696 |
| 640×480 noise | 921,600 | 885,072 | 885,072 | 6 / 0 | 885,768 | 696 |
| 1024×1024 noise | 3,145,728 | 885,072 | 885,072 | 6 / 0 | 885,768 | 696 |

The first call includes lazy initialization. The last two columns count minor page faults and involuntary context switches across the CPU batch. The rate uses the supplied input bytes.

| Input | First µs | MiB/s | User µs | System µs | CPU use | Batch calls | Faults | Switches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64×64 noise | 2405.8 | 6.67 | 1829.1 | 0 | 99.99% | 28 | 0 | 1 |
| 512×512 noise | 1736.1 | 676.6 | 1137.7 | 0 | 100.01% | 45 | 0 | 0 |
| 512×512 pattern | 1785.6 | 661.3 | 1421.7 | 106.5 | 90.53% | 44 | 0 | 45 |
| 640×480 noise | 2141.8 | 414.0 | 2109.9 | 0 | 99.28% | 23 | 0 | 2 |
| 1024×1024 noise | 4027.7 | 1206.6 | 2149.4 | 0 | 100.01% | 20 | 0 | 0 |

Initial RSS includes the input. Private memory and the mapped stack are end-of-batch values. Retained bytes count live heap after dropping the first result, including any lazy tables.

| Input | Initial RSS MiB | End RSS MiB | Private MiB | Mapped stack KiB | Retained B |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64×64 noise | 1.81 | 3.06 | 2.29 | 132 | 0 |
| 512×512 noise | 2.61 | 3.64 | 2.87 | 132 | 0 |
| 512×512 pattern | 2.61 | 3.64 | 2.87 | 132 | 0 |
| 640×480 noise | 2.81 | 3.93 | 3.16 | 132 | 0 |
| 1024×1024 noise | 4.87 | 6.05 | 5.28 | 132 | 0 |

Disk traffic, block I/O operations and scheduling counters below cover the full CPU batch. Swap is measured at the end.

| Input | Read B | Write B | Blocks in / out | Major faults | Voluntary switches | Swap KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64×64 noise | 0 | 0 | 0 / 0 | 0 | 0 | 0 |
| 512×512 noise | 0 | 0 | 0 / 0 | 0 | 0 | 0 |
| 512×512 pattern | 0 | 0 | 0 / 0 | 0 | 0 | 0 |
| 640×480 noise | 0 | 0 | 0 / 0 | 0 | 0 | 0 |
| 1024×1024 noise | 0 | 0 | 0 / 0 | 0 | 0 | 0 |

</details>

OpenCV 4.14.0 IPP AVX2 differed from OpenCV 5.1.0 IPP AVX2 on 5 of 5 inputs. The comparison uses the complete binary output.

<details>
<summary>Additional comparison with OpenCV 4.14.0 IPP AVX2 on the same inputs</summary>

Each row uses 21 warm calls. Match compares the complete output against the selected reference.

| Input | Median µs | p95 µs | CPU µs | Peak RSS MiB | Match |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64×64 noise | 5182.4 | 12,792 | 6460.2 | 47.91 | no |
| 512×512 noise | 4327.0 | 5241.8 | 4417.7 | 48.52 | no |
| 512×512 pattern | 5069.2 | 6328.7 | 5210.2 | 48.59 | no |
| 640×480 noise | 5033.4 | 6422.6 | 5279.4 | 49.83 | no |
| 1024×1024 noise | 6192.7 | 8829.1 | 6773.1 | 54.08 | no |

</details>

<details>
<summary>Measurement method</summary>

The Rust timer covers the public call on in-memory input after five warm-ups. It excludes startup, input loading, result checks and destruction. First call reports one cold measurement. A separate CPU batch includes result destruction. Calls/s is the reciprocal of the median. The p95 column uses nearest rank.

A separate Rust executable records live heap bytes above the pre-call baseline. The input, stack space and allocator overhead are excluded. All 11 warm allocation checks agreed. Exact agreement applies to the cases and reference versions shown.

</details>

## Development

Use Rust 1.90 or later.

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

Original Rust implementation at revision `cf2593cf24a7f5633393ce2afda87690086749eb`. See [AGPL-3.0-or-later](https://github.com/3esmit/perceptual-color-moment/blob/main/LICENSE).
