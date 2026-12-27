//! Scoped parallel chunk dispatcher and deterministic `Blake3` `256 KiB` subtree hashing.

/// Minimum byte length (`1 MiB`) above which MLIR payloads use parallel `256 KiB` `Blake3` subtree hashing.
pub const PARALLEL_MLIR_HASH_THRESHOLD_BYTES: usize = 1_048_576;

/// Default `256 KiB` chunk size (`262,144` B) for parallel `Blake3` subtree hashing.
pub const DEFAULT_PARALLEL_MLIR_HASH_CHUNK_BYTES: usize = 262_144;

/// Executes `body(start_item, item_count)` across `0..total_items` using `std::thread::scope`
/// when `total_items > min_items_per_shard`.
///
/// # Arguments
///
/// * `total_items` - Total work items in `0..total_items`.
/// * `min_items_per_shard` - Minimum items per spawned worker thread.
/// * `body` - Synchronous range callback `(start_item, count)`.
pub fn execute_scoped_parallel_items<F>(total_items: usize, min_items_per_shard: usize, body: F)
where
    F: Fn(usize, usize) + Sync,
{
    execute_scoped_parallel_items_dyn(total_items, min_items_per_shard, &body);
}

/// Non-generic dynamic-dispatch implementation of [`execute_scoped_parallel_items`].
///
/// # Arguments
///
/// * `total_items` - Total work items in `0..total_items`.
/// * `min_items_per_shard` - Minimum items per spawned worker thread.
/// * `body` - Synchronous range callback `(start_item, count)`.
fn execute_scoped_parallel_items_dyn(
    total_items: usize,
    min_items_per_shard: usize,
    body: &(dyn Fn(usize, usize) + Sync),
) {
    #[cfg(all(target_family = "wasm", not(target_feature = "atomics")))]
    {
        let _ = min_items_per_shard;
        if total_items > 0 {
            body(0, total_items);
        }
    }
    #[cfg(not(all(target_family = "wasm", not(target_feature = "atomics"))))]
    {
        let min_step = min_items_per_shard.max(1);
        let max_shards = std::thread::available_parallelism()
            .map_or(1, std::num::NonZeroUsize::get)
            .clamp(1, 16);
        let desired_shards = total_items.div_ceil(min_step).min(max_shards);
        if desired_shards <= 1 {
            if total_items > 0 {
                body(0, total_items);
            }
            return;
        }
        let items_per_shard = total_items.div_ceil(desired_shards);
        std::thread::scope(|scope| {
            let mut cursor = items_per_shard;
            while cursor < total_items {
                let start = cursor;
                let count = items_per_shard.min(total_items - start);
                let body_ref = body;
                scope.spawn(move || {
                    body_ref(start, count);
                });
                cursor += count;
            }
            body(0, items_per_shard.min(total_items));
        });
    }
}

/// Computes a deterministic 32-byte `Blake3` subtree digest over `payload`.
///
/// # Arguments
///
/// * `payload` - Raw MLIR / constant byte slice to hash.
/// * `chunk_size` - Validated [`crate::types::ParallelHashChunkBytes`] leaf chunk width.
#[must_use]
pub fn compute_parallel_blake3_subtree_digest(
    payload: &[u8],
    chunk_size: crate::types::ParallelHashChunkBytes,
) -> [u8; 32] {
    if payload.len() < PARALLEL_MLIR_HASH_THRESHOLD_BYTES {
        return *blake3::hash(payload).as_bytes();
    }
    let step = chunk_size.0.max(65_536);
    let num_chunks = payload.len().div_ceil(step);
    let mut leaf_digests = vec![[0_u8; 32]; num_chunks];
    let payload_addr = payload.as_ptr() as usize;
    let payload_len = payload.len();
    let leaves_addr = leaf_digests.as_mut_ptr() as usize;
    execute_scoped_parallel_items(num_chunks, 2, |start, count| {
        for local_i in 0..count {
            let c_idx = start + local_i;
            let byte_start = c_idx * step;
            let byte_len = (payload_len - byte_start).min(step);
            // SAFETY: `payload` is immutable for the synchronous `execute_scoped_parallel_items`
            // scope and each worker writes solely to its disjoint `leaf_digests[c_idx]` slot.
            unsafe {
                let chunk_slice = std::slice::from_raw_parts(
                    (payload_addr as *const u8).add(byte_start),
                    byte_len,
                );
                let dst_slot = &mut *(leaves_addr as *mut [u8; 32]).add(c_idx);
                *dst_slot = *blake3::hash(chunk_slice).as_bytes();
            }
        }
    });
    let mut root = blake3::Hasher::new();
    root.update(b"libtpu_parallel_blake3_v1:");
    root.update(&(payload_len as u64).to_le_bytes());
    root.update(&(step as u64).to_le_bytes());
    for leaf in &leaf_digests {
        root.update(leaf);
    }
    *root.finalize().as_bytes()
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    #[allow(clippy::wildcard_imports)]
    use super::*;

    #[test]
    fn test_scoped_parallel_items_and_blake3_subtree_digest() {
        let counter = std::sync::atomic::AtomicUsize::new(0);
        execute_scoped_parallel_items(0, 1, |_, c| {
            counter.fetch_add(c, std::sync::atomic::Ordering::Relaxed);
        });
        assert_eq!(counter.load(std::sync::atomic::Ordering::Relaxed), 0);
        execute_scoped_parallel_items(1, 4, |_, c| {
            counter.fetch_add(c, std::sync::atomic::Ordering::Relaxed);
        });
        assert_eq!(counter.load(std::sync::atomic::Ordering::Relaxed), 1);
        execute_scoped_parallel_items(32, 1, |_, c| {
            counter.fetch_add(c, std::sync::atomic::Ordering::Relaxed);
        });
        assert_eq!(counter.load(std::sync::atomic::Ordering::Relaxed), 33);

        let small = compute_parallel_blake3_subtree_digest(
            b"abc",
            crate::types::ParallelHashChunkBytes::DEFAULT_256KIB,
        );
        assert_eq!(small, *blake3::hash(b"abc").as_bytes());
        let big_buf = vec![0x5A_u8; PARALLEL_MLIR_HASH_THRESHOLD_BYTES + 65_536];
        let d1 = compute_parallel_blake3_subtree_digest(
            &big_buf,
            crate::types::ParallelHashChunkBytes::DEFAULT_256KIB,
        );
        let d2 = compute_parallel_blake3_subtree_digest(
            &big_buf,
            crate::types::ParallelHashChunkBytes::DEFAULT_256KIB,
        );
        assert_eq!(d1, d2);
    }
}
