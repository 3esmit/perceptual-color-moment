# color-moment

Version 0.1.0

OpenCV-style color moment hashing in Rust using 42 Hu invariants.

| Reference | Median time saved | Speedup range | Rust faster | Exact matches |
| --- | ---: | ---: | ---: | ---: |
| OpenCV 5.1.0 IPP AVX2 | **71.37%** | 2.36×–4.15× | 5/5 | 5/5 |

OpenCV 4.14.0 produced different values on all five inputs. Use the OpenCV 5.1.0 profile when comparing stored signatures.

Each case counts equally in the median. [See per-input timings and resource use](#performance).

## Usage

Add the library to a Rust project with Cargo.

```sh
cargo add --git https://github.com/3esmit/rust-color-moment.git --branch main color-moment
```

```rust
use color_moment::Rgb;

let rgb = vec![127; 64 * 64 * 3];
let image = Rgb { width: 64, height: 64, pixels: &rgb };
let signature = color_moment::hash(&image).unwrap();
assert_eq!(signature.len(), 1);
assert_eq!(signature[0].len(), 672);
```

Pass one decoded `Rgb` image with each dimension between 1 and 1024 pixels. Supply exactly `width * height * 3` bytes of packed RGB8 in row-major order, with orientation already applied.

The `Vec<String>` contains one 672-digit hexadecimal string. Decode each signature to 336 bytes before calling `color_moment::distance(&a, &b)`. This function reads 42 little-endian `f64` values per signature and returns 10,000 times their Euclidean distance. Smaller distances indicate closer matches.

The library resizes the image to 512 × 512 with cubic interpolation, applies a Gaussian blur and computes seven Hu invariants per channel. The channel order is H, S, V, Y, Cr, Cb. A channel whose pixels sum to zero contributes seven zeros.

On x86-64, `multiversion` selects the AVX2 and FMA implementation when the CPU supports both features. Other CPUs use the portable implementation. Both paths preserve the order of the cubic filter's fused operations. They use the same integer color conversion and moment sums.

## Matching an existing OpenCV index

The reference is OpenCV 5.1.0 with Intel IPP 2026.1.0 on AVX2. Other builds can round differently. If your index uses exact byte comparisons, compare a sample of its signatures before mixing results from different builds.

For a positive channel sum `m`, Rust computes the normalization factors `m^-2` and `m^-2.5`. The embedded table in `src/normalization.bin` records when IPP rounds to the next higher or lower floating-point value. The table depends only on the channel sum. Building and running the library requires neither Python nor OpenCV.

On hosts with at least two available CPUs, the upper and lower halves run in parallel. A one-row overlap preserves the blur across the boundary. The two halves exchange only integer sums, then perform the same floating-point normalization as the serial path.

## Release builds

The [release workflow](.github/workflows/release.yml) builds and tests this package with Rust 1.90.0 on Linux and macOS (x86-64 and ARM64) and Windows (x86-64 MSVC). Pull requests and manual runs produce one archive per target in GitHub Actions.

Every target uses the same generated `Cargo.lock` for a given run. Each archive contains the source tree and lockfile in `source/`, the library and its Rust dependencies in `lib/`, and the compiler details in `rustc.txt`. Prebuilt `.rlib` files require the matching target and Rust toolchain. To rebuild from source, run `cargo build --release --locked --all-features` in `source/`.

Pushing a new tag matching the package version (for example, `v1.2.3` for version `1.2.3`) creates a draft GitHub release with all five archives and `SHA256SUMS` after all builds pass. Review the draft before publishing.

## Performance

Times are medians per call. Time saved is the difference between the reference and Rust times divided by the reference time. Speedup is the reference time divided by the Rust time. Values above 1× favor Rust.

### `hash` vs. OpenCV 5.1.0 IPP AVX2

| Input | Time vs. reference | Speedup | Rust (µs) | Reference (µs) |
| --- | ---: | ---: | ---: | ---: |
| 64×64 noise | **71.37% less** | 3.49× | 1,757.464 | 6,138.666 |
| 512×512 noise | **75.14% less** | 4.02× | 1,108.543 | 4,459.54 |
| 512×512 pattern | **75.89% less** | 4.15× | 1,134.15 | 4,703.349 |
| 640×480 noise | **65.03% less** | 2.86× | 2,122.768 | 6,070.539 |
| 1024×1024 noise | **57.68% less** | 2.36× | 2,486.334 | 5,874.454 |

<details>
<summary>hash — latency, throughput, CPU, memory, allocations and I/O</summary>

Each row uses 51 warm Rust calls and 21 reference calls. CPU is mean process time per call. Peak RSS includes the input, libraries and runtime. PSS counts a proportional share of resident pages. VM includes virtual reservations.

| Input | Rust p95 µs | Ref p95 µs | Rust calls/s |
| --- | ---: | ---: | ---: |
| 64×64 noise | 2296.8 | 7970.0 | 569.0 |
| 512×512 noise | 1624.5 | 6238.1 | 902.1 |
| 512×512 pattern | 1922.5 | 5540.4 | 881.7 |
| 640×480 noise | 4034.3 | 9156.7 | 471.1 |
| 1024×1024 noise | 4119.8 | 7161.9 | 402.2 |

| Input | CPU µs | Ref CPU µs | Peak RSS MiB | Ref RSS MiB | End PSS MiB | Peak VM MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64×64 noise | 1829.1 | 6214.3 | 3.06 | 45.03 | 2.35 | 8.07 |
| 512×512 noise | 1137.7 | 4667.0 | 3.64 | 45.78 | 2.94 | 8.97 |
| 512×512 pattern | 1528.2 | 4712.2 | 3.64 | 45.84 | 2.94 | 8.97 |
| 640×480 noise | 2109.9 | 6019.5 | 3.93 | 46.99 | 3.23 | 9.06 |
| 1024×1024 noise | 2149.4 | 6120.6 | 6.05 | 51.16 | 5.35 | 12.06 |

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

Tests used Rust 1.90.0 in release mode on Linux x86-64 with an Intel Xeon Platinum 8370C. Each process used one logical CPU. Different inputs could run concurrently.

Noise uses NumPy 2.3.5 with a fresh default_rng(51979) for each RGB size. The pattern combines gradients, XOR and products of pixel coordinates. RGB to BGR conversion occurs before the OpenCV timer. Rust returns hexadecimal strings. The reference timing excludes conversion to hexadecimal.

The Rust timer covers the public call on in-memory input after five warm-ups. It excludes startup, input loading, result checks and destruction. The CPU batch includes result destruction. Calls/s is the reciprocal of the median. The p95 column uses nearest rank.

A separate Rust executable measures live heap bytes above the pre-call baseline. Input, stack space and allocator overhead are excluded. All 11 warm allocation checks agreed. Exact agreement applies to the inputs and reference profiles shown.

</details>

## Implementation notes

The inner loop groups pixels eight columns apart and accumulates integer moments in parallel lanes. It converts those sums to image coordinates before normalization. Keeping the two rounded forms of the mixed moment separate matters for nearly symmetric images.

### Lossless index storage

An index can store each 672-digit hexadecimal value as 336 bytes, halving the payload. Keep the original byte order and restore leading zeros when formatting the string.

## Development

Use Rust 1.90 or later.

```sh
cargo fmt --check
cargo test --all-features
cargo clippy --all-targets --all-features -- -D warnings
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

This Rust implementation is licensed under [AGPL-3.0-or-later](https://github.com/3esmit/rust-color-moment/blob/main/LICENSE).
