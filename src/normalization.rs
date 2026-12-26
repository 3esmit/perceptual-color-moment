//! OpenCV 5.1 / Intel IPP 2026.1 AVX2 moment normalization for a 512×512
//! byte channel. The table records one-ULP rounding choices for the two
//! powers of the channel sum, independently of pixel positions or hashes.
//! Run tools/generate_normalization.py to verify or reproduce it.

const MAX_MASS: usize = 255 * 512 * 512;
const BLOCKS: usize = MAX_MASS >> 15;
const TABLE: &[u8] = include_bytes!("normalization.bin");

// The index gives two ranges of buckets, one per power. Each bucket
// contains sorted 15-bit keys and a low bit selecting the adjacent float.
fn corrected(value: f64, key: usize, base: usize) -> f64 {
    let words = TABLE.as_chunks::<2>().0;
    let block = base + (key >> 15);
    let offset = |i: usize| 2 * BLOCKS + 1 + usize::from(u16::from_le_bytes(words[i]));
    let entries = &words[offset(block)..offset(block + 1)];
    let low = (key & 0x7fff) as u16;
    match entries.binary_search_by_key(&low, |word| u16::from_le_bytes(*word) >> 1) {
        Ok(i) if entries[i][0] & 1 == 1 => value.next_up(),
        Ok(_) => value.next_down(),
        Err(_) => value,
    }
}

pub(super) fn scales(mass: f64) -> (f64, f64) {
    if mass == 0.0 {
        return (0.0, 0.0);
    }
    let n = mass as usize;
    debug_assert!(n <= MAX_MASS && n as f64 == mass);
    // The square is exact: the channel sum has at most 26 bits.
    let square = mass * mass;
    let second = 1.0 / square;

    // Refine the reciprocal square root using t² * mass = 1, where
    // t = third * mass². Carry both product errors across the subtraction
    // to round the final result independently of platform pow functions.
    let estimate = 1.0 / (square * mass.sqrt());
    let t = estimate * square;
    let tail = estimate.mul_add(square, -t);
    let t2 = t * t;
    let tail2 = t.mul_add(t, -t2) + 2.0 * t * tail;
    let residual = (-t2).mul_add(mass, 1.0) - mass * tail2;
    let third = estimate.mul_add(0.5 * residual, estimate);

    // Doubling the mass scales m^-2 by 1/4. Quadrupling it scales m^-2.5
    // by 1/32. Only the exponents change, so their rounding keys repeat.
    let zeros = n.trailing_zeros();
    (
        corrected(second, n >> zeros, 0),
        corrected(third, n >> (zeros & !1), BLOCKS),
    )
}

#[test]
fn matches_reference_at_both_rounding_directions_and_domain_limits() {
    for (mass, second, third) in [
        (1, 0x3ff0000000000000, 0x3ff0000000000000),
        (255, 0x3ef0203040506070, 0x3eb0284669911c9c),
        (719, 0x3ec03a0db1be469d, 0x3e735d711508f1bb),
        (2801, 0x3e811b7dad27ab44, 0x3e24affd1bbf88fd),
        (6045, 0x3e5d623d9d21b795, 0x3df82ff90f50272d),
        (MAX_MASS, 0x3cb0203040506070, 0x3be0284669911c9c),
    ] {
        let (s, t) = scales(mass as f64);
        assert_eq!((s.to_bits(), t.to_bits()), (second, third), "mass {mass}");
    }
}
