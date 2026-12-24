//! Unit tests for MLIR/StableHLO AST types, Shardy mesh axes, and attribute displays.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Verifies [`AlignedTensorSlab`] `AsRef<[u8]>`, `PartialEq` across unequal, small, and `>= 4 KiB` slabs,
///
/// and [`MlirAttribute::to_mlir_string`] on [`MlirAttribute::BorrowedDenseSlab`].
#[test]
fn test_aligned_tensor_slab_traits_and_borrowed_attr_formatting() {
    let small_a = AlignedTensorSlab::from_slice(&[1, 2, 3, 4]);
    let small_b = AlignedTensorSlab::from_slice(&[1, 2, 3, 4]);
    let small_c = AlignedTensorSlab::from_slice(&[1, 2, 3, 5]);
    let diff_len = AlignedTensorSlab::from_slice(&[1, 2, 3]);
    assert!(small_a.ensure_immutable_hbm_token().is_none());
    assert_eq!(
        <AlignedTensorSlab as AsRef<[u8]>>::as_ref(&small_a),
        &[1, 2, 3, 4]
    );
    assert_eq!(small_a.clone(), small_a);
    assert_eq!(small_a, small_b);
    assert_ne!(small_a, small_c);
    assert_ne!(small_a, diff_len);

    let large_a = AlignedTensorSlab::from_vec(vec![7_u8; ZERO_COPY_DENSE_SLAB_MIN_BYTES]);
    let large_b = AlignedTensorSlab::from_vec(vec![7_u8; ZERO_COPY_DENSE_SLAB_MIN_BYTES]);
    assert!(large_a.ensure_immutable_hbm_token().is_some());
    assert_eq!(large_a, large_b);

    let sub_mid = small_a.subslice(1, 2);
    assert_eq!(
        sub_mid.as_ref().map(AlignedTensorSlab::as_slice),
        Some(&[2_u8, 3][..])
    );
    assert!(small_a.subslice(3, 2).is_none());
    assert!(small_a.subslice(usize::MAX, 2).is_none());
    assert_ne!(sub_mid.unwrap_or_default(), small_a);

    let attr = MlirAttribute::BorrowedDenseSlab {
        slab: small_a,
        tensor_type: None,
    };
    assert_eq!(attr.to_mlir_string(), "dense_resource<__libtpu_slab_len_4>");
}
