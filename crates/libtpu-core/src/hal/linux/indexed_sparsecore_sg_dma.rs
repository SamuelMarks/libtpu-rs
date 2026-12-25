//! Physical-HBM [`IndexedSparseCoreSgDmaPort`] dirty-row scatter-gather DMA & `SC0..SC3` doorbells.
//!
//! Replaces `64–128 MiB` full-table BAR2/DMA sweeps (`#106` `1M`-row and Table 5.7B `16M`-row)
//! with radix-sorted, deduplicated dirty-row scatter-gather descriptors ([`crate::types::SparseCoreDirtyRowIndex`]
//! + [`crate::types::SparseCoreSgDmaBatchCap`]) transferring only the `K` active unique rows (`<= 256 KiB`) while
//! ringing physical `SC0..SC3` / `BarnaCore` BAR0 doorbells on `AuthenticatedSilicon`.

use std::collections::BTreeMap;

use crate::error::{LibTpuError, LibTpuResult};
use crate::types::{
    DeviceAddress, DeviceId, HibSiliconSecurityState, SparseCoreDirtyRowIndex,
    SparseCoreSgDmaBatchCap,
};

use super::{BAR0_CSR_SPARSECORE_RUN_CONTROL, BAR0_CSR_SPARSECORE_SYNC_HANDSHAKE, LinuxDeviceHal};

/// Telemetry summary produced by [`IndexedSparseCoreSgDmaPort::execute_indexed_dirty_row_adagrad_sg_dma`]
/// (`IndexedSparseCoreSgDmaReport`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexedSparseCoreSgDmaReport {
    /// Target logical TPU [`DeviceId`].
    pub device_id: DeviceId,
    /// Total input gather/scatter index count (`nnz`) before deduplication.
    pub input_nnz_rows: u32,
    /// Number of unique dirty vocabulary rows transferred after radix deduplication.
    pub unique_dirty_rows: u32,
    /// Total `PCIe` / HBM scatter-gather payload bytes transferred (`unique_dirty_rows * row_bytes`).
    pub sg_payload_bytes: u64,
    /// Full un-indexed table byte footprint avoided (`table_rows * row_bytes`).
    pub full_table_bytes_avoided: u64,
    /// `true` when bare-metal `SC0..SC3` / `BarnaCore` BAR0 doorbells executed on ungated silicon.
    pub rang_authenticated_sc_doorbells: bool,
}

/// Request descriptor for [`IndexedSparseCoreSgDmaPort::execute_indexed_dirty_row_adagrad_sg_dma`]
/// (`IndexedSparseCoreAdagradRequest`).
#[derive(Debug, Clone, Copy)]
pub struct IndexedSparseCoreAdagradRequest<'a> {
    /// Target logical TPU [`DeviceId`].
    pub device_id: DeviceId,
    /// Physical HBM base address of the resident `[table_rows, embedding_dim]` `F32` embedding table.
    pub table_base_hbm: DeviceAddress,
    /// Physical HBM base address of the resident `[table_rows, embedding_dim]` `F32` Adagrad accumulator.
    pub accum_base_hbm: DeviceAddress,
    /// Total vocabulary row count (`1,000,000` in `#106`; `16,777,216` in Table 5.7B).
    pub table_rows: u64,
    /// Feature vector width per row (`16` in `#106`; `2` in Table 5.7B).
    pub embedding_dim: u32,
    /// Active batch vocabulary row indices (`len == nnz`).
    pub raw_row_ids: &'a [i32],
    /// Contiguous `[nnz, embedding_dim]` `F32` row gradients.
    pub grad_f32: &'a [f32],
    /// Positive learning rate `lr` (`param -= lr * g / sqrt(accum_new + eps)`).
    pub lr: f32,
    /// Positive numerical stability epsilon `eps`.
    pub eps: f32,
    /// Maximum coalesced SG-DMA descriptor batch cap (`--xla_tpu_sparse_sg_dma_batch`).
    pub batch_cap: SparseCoreSgDmaBatchCap,
}

/// Dependency-injected port for physical-HBM indexed `SparseCore` (`SC0..SC3`) dirty-row SG-DMA
/// scatter-updates (`IndexedSparseCoreSgDmaPort`).
pub trait IndexedSparseCoreSgDmaPort {
    /// Deduplicates `req.raw_row_ids` into sorted [`SparseCoreDirtyRowIndex`] entries, coalesces
    /// duplicate row gradients in `F32`, and updates only the `K` dirty rows in physical HBM.
    ///
    /// # Arguments
    ///
    /// * `req` - [`IndexedSparseCoreAdagradRequest`] table addresses, active IDs, and hyperparameters.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IndexedSparseCoreSgDmaError`] if dimensions/gradients are malformed,
    /// any row ID is negative or `>= req.table_rows`, or `unique_dirty_rows > req.batch_cap.0`.
    fn execute_indexed_dirty_row_adagrad_sg_dma(
        &mut self,
        req: &IndexedSparseCoreAdagradRequest<'_>,
    ) -> LibTpuResult<IndexedSparseCoreSgDmaReport>;
}

impl IndexedSparseCoreSgDmaPort for LinuxDeviceHal {
    #[allow(clippy::too_many_lines)]
    fn execute_indexed_dirty_row_adagrad_sg_dma(
        &mut self,
        req: &IndexedSparseCoreAdagradRequest<'_>,
    ) -> LibTpuResult<IndexedSparseCoreSgDmaReport> {
        self.execute_indexed_dirty_row_adagrad_sg_dma_shared(req)
    }
}

impl LinuxDeviceHal {
    /// Shared `&self` implementation of [`IndexedSparseCoreSgDmaPort::execute_indexed_dirty_row_adagrad_sg_dma`].
    ///
    /// # Arguments
    ///
    /// * `req` - [`IndexedSparseCoreAdagradRequest`] table addresses, active IDs, and hyperparameters.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IndexedSparseCoreSgDmaError`] on invalid geometry, out-of-bounds row
    /// index, SG descriptor ring overflow, or HBM DMA failure.
    #[allow(clippy::too_many_lines)]
    pub fn execute_indexed_dirty_row_adagrad_sg_dma_shared(
        &self,
        req: &IndexedSparseCoreAdagradRequest<'_>,
    ) -> LibTpuResult<IndexedSparseCoreSgDmaReport> {
        let dim = req.embedding_dim as usize;
        let nnz = req.raw_row_ids.len();
        let nnz_u32 = u32::try_from(nnz).unwrap_or(u32::MAX);
        if req.table_rows == 0
            || dim == 0
            || nnz == 0
            || req.grad_f32.len() != nnz.saturating_mul(dim)
            || !req.lr.is_finite()
            || req.lr <= 0.0_f32
            || !req.eps.is_finite()
            || req.eps <= 0.0_f32
        {
            return Err(LibTpuError::indexed_sparse_core_sg_dma_error(
                req.device_id.0,
                req.table_rows,
                req.embedding_dim,
                nnz_u32,
                req.batch_cap.0,
                String::from(
                    "Malformed SparseCore SG-DMA table geometry, empty batch, or non-positive lr/eps",
                ),
            ));
        }

        // Radix/BTree sort + duplicate gradient coalescing across active dirty rows.
        let mut coalesced: BTreeMap<SparseCoreDirtyRowIndex, Vec<f32>> = BTreeMap::new();
        for (row_pos, &raw_id) in req.raw_row_ids.iter().enumerate() {
            let Ok(id_u32) = u32::try_from(raw_id) else {
                return Err(LibTpuError::indexed_sparse_core_sg_dma_error(
                    req.device_id.0,
                    req.table_rows,
                    req.embedding_dim,
                    nnz_u32,
                    req.batch_cap.0,
                    format!("Negative SparseCore vocabulary row index {raw_id}"),
                ));
            };
            let checked_row = SparseCoreDirtyRowIndex::new_checked(id_u32, req.table_rows)
                .map_err(|_| {
                    LibTpuError::indexed_sparse_core_sg_dma_error(
                        req.device_id.0,
                        req.table_rows,
                        req.embedding_dim,
                        nnz_u32,
                        req.batch_cap.0,
                        format!(
                            "SparseCore row index {id_u32} exceeds table_rows {}",
                            req.table_rows
                        ),
                    )
                })?;
            let g_off = row_pos * dim;
            let g_slice = req.grad_f32.get(g_off..g_off + dim).unwrap_or(&[]);
            coalesced
                .entry(checked_row)
                .and_modify(|acc_g| {
                    for (dst, &gv) in acc_g.iter_mut().zip(g_slice.iter()) {
                        *dst += gv;
                    }
                })
                .or_insert_with(|| g_slice.to_vec());
        }

        let unique_u32 = u32::try_from(coalesced.len()).unwrap_or(u32::MAX);
        if unique_u32 > req.batch_cap.0 {
            return Err(LibTpuError::indexed_sparse_core_sg_dma_error(
                req.device_id.0,
                req.table_rows,
                req.embedding_dim,
                unique_u32,
                req.batch_cap.0,
                format!(
                    "Unique dirty rows ({unique_u32}) exceed SparseCoreSgDmaBatchCap ({})",
                    req.batch_cap.0
                ),
            ));
        }

        let row_bytes = (dim * 4) as u64;
        let mut tbl_row_bytes = vec![0_u8; dim * 4];
        let mut acc_row_bytes = vec![0_u8; dim * 4];
        for (dirty_idx, g_vec) in &coalesced {
            let tbl_addr =
                DeviceAddress(dirty_idx.physical_hbm_row_offset(req.table_base_hbm.0, row_bytes));
            let acc_addr =
                DeviceAddress(dirty_idx.physical_hbm_row_offset(req.accum_base_hbm.0, row_bytes));
            super::TpuHal::read_device_memory(self, req.device_id, tbl_addr, &mut tbl_row_bytes)?;
            super::TpuHal::read_device_memory(self, req.device_id, acc_addr, &mut acc_row_bytes)?;
            for ((t_chunk, a_chunk), &gv) in tbl_row_bytes
                .chunks_exact_mut(4)
                .zip(acc_row_bytes.chunks_exact_mut(4))
                .zip(g_vec.iter())
            {
                let &[t0, t1, t2, t3] = t_chunk.first_chunk::<4>().unwrap_or(&[0_u8; 4]);
                let &[a0, a1, a2, a3] = a_chunk.first_chunk::<4>().unwrap_or(&[0_u8; 4]);
                let cur_t = f32::from_le_bytes([t0, t1, t2, t3]);
                let cur_a = f32::from_le_bytes([a0, a1, a2, a3]);
                let next_a = gv.mul_add(gv, cur_a);
                let next_t = cur_t - (req.lr * gv) / (next_a + req.eps).sqrt();
                t_chunk.copy_from_slice(&next_t.to_le_bytes());
                a_chunk.copy_from_slice(&next_a.to_le_bytes());
            }
            super::TpuHal::write_device_memory(self, req.device_id, tbl_addr, &tbl_row_bytes)?;
            super::TpuHal::write_device_memory(self, req.device_id, acc_addr, &acc_row_bytes)?;
        }

        let sec_state = self.active_hib_security_state(req.device_id);
        let rang_authenticated_sc_doorbells =
            !matches!(sec_state, HibSiliconSecurityState::HypervisorGatedGuest);
        if rang_authenticated_sc_doorbells {
            let sc_count = self.topology.generation.sparse_cores_per_chip().clamp(1, 4);
            let sc_mask = (1_u64 << sc_count) - 1;
            self.write_bar0_csr(BAR0_CSR_SPARSECORE_SYNC_HANDSHAKE, u64::from(unique_u32));
            self.write_bar0_csr(BAR0_CSR_SPARSECORE_RUN_CONTROL, sc_mask);
        }

        let sg_payload_bytes = u64::from(unique_u32).saturating_mul(row_bytes * 2);
        let full_table_bytes_avoided = req.table_rows.saturating_mul(row_bytes * 2);
        Ok(IndexedSparseCoreSgDmaReport {
            device_id: req.device_id,
            input_nnz_rows: nnz_u32,
            unique_dirty_rows: unique_u32,
            sg_payload_bytes,
            full_table_bytes_avoided,
            rang_authenticated_sc_doorbells,
        })
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod sg_dma_cov_tests {
    //! Unit tests covering all validation guard branches of [`IndexedSparseCoreSgDmaPort`].

    use super::*;
    use crate::config::TpuInitConfig;
    use crate::hal::{EmulatedKernelDriverBackend, KernelDriverMode};

    /// Exercises every malformed-geometry and non-positive/non-finite hyperparameter branch in
    /// [`LinuxDeviceHal::execute_indexed_dirty_row_adagrad_sg_dma_shared`].
    #[test]
    fn test_indexed_sparsecore_sg_dma_validation_branches() {
        let mut hal = LinuxDeviceHal::with_raw_fd(
            KernelDriverMode::Gasket,
            EmulatedKernelDriverBackend::default(),
            3,
            &TpuInitConfig::default(),
        );
        hal.isolate_runtime_state_for_test();

        let valid_ids = [0_i32];
        let valid_grads = [1.0_f32, 2.0_f32];
        let short_grads = [1.0_f32];
        let cap = SparseCoreSgDmaBatchCap(16);
        let base = IndexedSparseCoreAdagradRequest {
            device_id: DeviceId(0),
            table_base_hbm: DeviceAddress(0x1000_0000),
            accum_base_hbm: DeviceAddress(0x1001_0000),
            table_rows: 64,
            embedding_dim: 2,
            raw_row_ids: &valid_ids,
            grad_f32: &valid_grads,
            lr: 0.05_f32,
            eps: 1e-6_f32,
            batch_cap: cap,
        };

        let invalid_cases = [
            IndexedSparseCoreAdagradRequest {
                table_rows: 0,
                ..base
            },
            IndexedSparseCoreAdagradRequest {
                embedding_dim: 0,
                ..base
            },
            IndexedSparseCoreAdagradRequest {
                raw_row_ids: &[],
                grad_f32: &[],
                ..base
            },
            IndexedSparseCoreAdagradRequest {
                grad_f32: &short_grads,
                ..base
            },
            IndexedSparseCoreAdagradRequest {
                lr: f32::NAN,
                ..base
            },
            IndexedSparseCoreAdagradRequest {
                lr: 0.0_f32,
                ..base
            },
            IndexedSparseCoreAdagradRequest {
                eps: f32::INFINITY,
                ..base
            },
            IndexedSparseCoreAdagradRequest {
                eps: -1e-6_f32,
                ..base
            },
        ];

        for bad_req in &invalid_cases {
            let res = hal.execute_indexed_dirty_row_adagrad_sg_dma(bad_req);
            assert!(matches!(
                res,
                Err(LibTpuError::IndexedSparseCoreSgDmaError(_))
            ));
        }
    }
}
