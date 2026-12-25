#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

pub use perceptual_core::Rgb;

mod algorithm;

/// Fingerprint a packed RGB8 image with 1 to 1024 pixels on each axis.
pub fn hash(image: &Rgb<'_>) -> Result<Vec<String>, &'static str> {
    image.validate()?;
    algorithm::hash(image, None)
}

/// Use a reference implementation for channels whose moment normalization
/// is close to a floating-point rounding boundary.
///
/// The callback receives one contiguous 512 × 512 grayscale plane in
/// row-major order and returns its seven Hu invariants in OpenCV order.
/// It may be called zero to six times. A callback error aborts the hash.
pub fn hash_with_moments(
    image: &Rgb<'_>,
    mut callback: impl FnMut(&[u8]) -> Result<[f64; 7], &'static str>,
) -> Result<Vec<String>, &'static str> {
    image.validate()?;
    algorithm::hash(image, Some(&mut callback))
}

#[test]
fn rejects_incomplete_rgb_data() {
    let frame = Rgb {
        width: 1,
        height: 1,
        pixels: &[0, 1],
    };
    assert!(hash(&frame).is_err());
}
