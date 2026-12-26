/// Compare two decoded Color Moment signatures (42 little-endian doubles).
///
/// Returns the Euclidean distance scaled by 10,000. Equal signatures have
/// distance zero. Invalid lengths and non-finite distances are errors.
pub fn distance(a: &[u8], b: &[u8]) -> Result<f64, &'static str> {
    const LEN: usize = 42;
    if a.len() != LEN * 8 || b.len() != LEN * 8 {
        return Err("expected two 336-byte Color Moment signatures");
    }
    let (a, b) = (a.as_chunks::<8>().0, b.as_chunks::<8>().0);
    let delta = |i: usize| f64::from_le_bytes(a[i]) - f64::from_le_bytes(b[i]);

    // OpenCV's AVX2 L2 norm combines two blocks of 16 doubles using
    // fused products, then reduces four vectors in lane order. Changing
    // this order can move the final distance by one or more ULPs.
    let mut lanes = [0.0; 4];
    for start in (0..16).step_by(4) {
        for (i, sum) in lanes.iter_mut().enumerate() {
            let x = delta(start + i);
            let y = delta(start + i + 16);
            *sum += y.mul_add(y, x * x);
        }
    }
    let mut sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    for i in 32..LEN {
        let x = delta(i);
        sum += x * x;
    }
    let result = sum.sqrt() * 10_000.0;
    if !result.is_finite() {
        return Err("non-finite Color Moment distance");
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::distance;

    #[test]
    fn matches_opencv_avx2_reduction() {
        let bytes =
            |f: fn(i32) -> f64| (0..42).flat_map(|i| f(i).to_le_bytes()).collect::<Vec<_>>();
        let a = bytes(|i| f64::from((117 * i + 49) % 67 - 35) / f64::from(i % 5 + 1));
        let b = bytes(|i| f64::from((19 * i + 49) % 43 - 15) / f64::from(i % 7 + 1));
        // ColorMomentHash.compare, including the last ten scalar terms.
        let expected = f64::from_bits(0x4125_4ad0_4d0f_0fce);
        assert_eq!(distance(&a, &b), Ok(expected));
        assert_eq!(distance(&b, &a), Ok(expected));
        assert_eq!(distance(&a, &a), Ok(0.0));
    }

    #[test]
    fn rejects_invalid_signatures() {
        let zero = [0; 336];
        assert!(distance(&zero[..335], &zero).is_err());
        assert!(distance(&zero, &[0; 337]).is_err());
        for invalid in [f64::INFINITY, f64::NAN] {
            let mut other = zero;
            other[328..].copy_from_slice(&invalid.to_le_bytes());
            assert!(distance(&zero, &other).is_err());
        }
    }
}
