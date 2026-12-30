//! Physical HBM `IMEM` (`CODE`) and `CMEM` (`DATA`) program cache (`TpuProgramCache`,
//! `TpuCoreCommonImpl::LoadProgramMaybeFromCache` @ `0x11a11740`, `REAL_1_TODO_PLAN.md` §8.1).

use std::collections::BTreeMap;

use crate::error::{LibTpuError, LibTpuResult};
use crate::hal::physical_chip_dma::PhysicalChipDmaSession;
use crate::types::PhysicalHbmAddr;

/// Alignment granule (`4,096` B) enforced for cached `IMEM` and `CMEM` physical HBM segments.
pub const PROGRAM_CACHE_HBM_ALIGN_BYTES: u64 = 4096;

/// Resident physical HBM coordinates of one cached `TpuCoreProgram` executable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CachedPhysicalProgramEntry {
    /// `64`-bit Riegeli `HighwayHash64` program fingerprint.
    pub fingerprint: u64,
    /// Physical HBM base address of the uploaded `IMEM` (`CODE`) segment.
    pub imem_hbm_addr: PhysicalHbmAddr,
    /// Exact byte length of the `IMEM` (`CODE`) segment.
    pub imem_byte_len: usize,
    /// Physical HBM base address of the uploaded `CMEM` (`DATA`) segment.
    pub cmem_hbm_addr: PhysicalHbmAddr,
    /// Exact byte length of the `CMEM` (`DATA`) segment (`64` zero-padded minimum when input is empty).
    pub cmem_byte_len: usize,
}

/// Bump-allocated, `HighwayHash64`-deduplicated physical HBM cache for compiled `IMEM` & `CMEM` segments.
#[derive(Debug, Clone)]
pub struct TpuProgramCache {
    /// Lower bound of the `IMEM` (`CODE`) HBM partition.
    imem_base: u64,
    /// Upper bound (exclusive) of the `IMEM` (`CODE`) HBM partition.
    imem_limit: u64,
    /// Next `4,096`-B aligned `IMEM` HBM cursor.
    imem_cursor: u64,
    /// Lower bound of the `CMEM` (`DATA`) HBM partition.
    cmem_base: u64,
    /// Upper bound (exclusive) of the `CMEM` (`DATA`) HBM partition.
    cmem_limit: u64,
    /// Next `4,096`-B aligned `CMEM` HBM cursor.
    cmem_cursor: u64,
    /// Cached program entries keyed by `64`-bit `fingerprint`.
    entries: BTreeMap<u64, CachedPhysicalProgramEntry>,
}

impl TpuProgramCache {
    /// Creates a new [`TpuProgramCache`] managing `[imem_start..imem_end)` and `[cmem_start..cmem_end)`.
    ///
    /// # Arguments
    ///
    /// * `imem_start` - Start [`PhysicalHbmAddr`] of the `IMEM` HBM region.
    /// * `imem_end` - Exclusive end [`PhysicalHbmAddr`] of the `IMEM` HBM region.
    /// * `cmem_start` - Start [`PhysicalHbmAddr`] of the `CMEM` HBM region.
    /// * `cmem_end` - Exclusive end [`PhysicalHbmAddr`] of the `CMEM` HBM region.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if either region span is smaller than `4,096` bytes.
    pub fn new(
        imem_start: PhysicalHbmAddr,
        imem_end: PhysicalHbmAddr,
        cmem_start: PhysicalHbmAddr,
        cmem_end: PhysicalHbmAddr,
    ) -> LibTpuResult<Self> {
        let imem_aligned = imem_start.0.div_ceil(PROGRAM_CACHE_HBM_ALIGN_BYTES)
            * PROGRAM_CACHE_HBM_ALIGN_BYTES;
        let cmem_aligned = cmem_start.0.div_ceil(PROGRAM_CACHE_HBM_ALIGN_BYTES)
            * PROGRAM_CACHE_HBM_ALIGN_BYTES;
        if imem_end.0.saturating_sub(imem_aligned) < PROGRAM_CACHE_HBM_ALIGN_BYTES
            || cmem_end.0.saturating_sub(cmem_aligned) < PROGRAM_CACHE_HBM_ALIGN_BYTES
        {
            return Err(LibTpuError::InvalidArgument {
                parameter: "imem_end/cmem_end",
                reason: String::from(
                    "TpuProgramCache IMEM and CMEM HBM partitions must each span >= 4096 bytes",
                ),
            });
        }
        Ok(Self {
            imem_base: imem_aligned,
            imem_limit: imem_end.0,
            imem_cursor: imem_aligned,
            cmem_base: cmem_aligned,
            cmem_limit: cmem_end.0,
            cmem_cursor: cmem_aligned,
            entries: BTreeMap::new(),
        })
    }

    /// Returns the number of cached executables currently resident in physical HBM.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no programs have been uploaded yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Looks up `fingerprint` without touching HBM DMA.
    ///
    /// # Arguments
    ///
    /// * `fingerprint` - `64`-bit `HighwayHash64` program fingerprint.
    #[must_use]
    pub fn get(&self, fingerprint: u64) -> Option<CachedPhysicalProgramEntry> {
        self.entries.get(&fingerprint).copied()
    }

    /// Clears all cached descriptors and rewinds HBM cursors to the partition bases (on epoch eviction).
    pub fn clear_and_rewind(&mut self) {
        self.entries.clear();
        self.imem_cursor = self.imem_base;
        self.cmem_cursor = self.cmem_base;
    }

    /// Returns `(entry, false)` if `fingerprint` is already resident in physical HBM, or allocates
    /// `4,096`-B aligned `IMEM`/`CMEM` HBM regions, uploads `imem_bytes` and `cmem_bytes` via
    /// `dma_session`, and returns `(entry, true)`.
    ///
    /// # Arguments
    ///
    /// * `dma_session` - Active [`PhysicalChipDmaSession`].
    /// * `fingerprint` - `64`-bit program fingerprint.
    /// * `imem_bytes` - Non-empty `DeepSea` VLIW `IMEM` binary payload.
    /// * `cmem_bytes` - Constant `CMEM` `.rodata` payload (zero-padded to `64` B when empty).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `imem_bytes` is empty, the HBM cache partition overflows, or DMA fails.
    pub fn load_or_upload(
        &mut self,
        dma_session: &mut PhysicalChipDmaSession,
        fingerprint: u64,
        imem_bytes: &[u8],
        cmem_bytes: &[u8],
    ) -> LibTpuResult<(CachedPhysicalProgramEntry, bool)> {
        if let Some(&hit) = self.entries.get(&fingerprint) {
            return Ok((hit, false));
        }
        if imem_bytes.is_empty() {
            return Err(LibTpuError::InvalidArgument {
                parameter: "imem_bytes",
                reason: String::from("TpuProgramCache cannot upload empty IMEM binary"),
            });
        }
        let default_cmem = [0_u8; 64];
        let eff_cmem: &[u8] = if cmem_bytes.is_empty() {
            &default_cmem
        } else {
            cmem_bytes
        };

        let imem_span = (imem_bytes.len() as u64).div_ceil(PROGRAM_CACHE_HBM_ALIGN_BYTES)
            * PROGRAM_CACHE_HBM_ALIGN_BYTES;
        let cmem_span = (eff_cmem.len() as u64).div_ceil(PROGRAM_CACHE_HBM_ALIGN_BYTES)
            * PROGRAM_CACHE_HBM_ALIGN_BYTES;

        if self.imem_cursor.saturating_add(imem_span) > self.imem_limit {
            return Err(LibTpuError::OutOfMemory {
                requested_bytes: imem_bytes.len(),
                available_bytes: usize::try_from(self.imem_limit.saturating_sub(self.imem_cursor))
                    .unwrap_or(0),
            });
        }
        if self.cmem_cursor.saturating_add(cmem_span) > self.cmem_limit {
            return Err(LibTpuError::OutOfMemory {
                requested_bytes: eff_cmem.len(),
                available_bytes: usize::try_from(self.cmem_limit.saturating_sub(self.cmem_cursor))
                    .unwrap_or(0),
            });
        }

        let imem_addr = PhysicalHbmAddr(self.imem_cursor);
        let cmem_addr = PhysicalHbmAddr(self.cmem_cursor);
        dma_session.write_hbm(imem_addr.0, imem_bytes)?;
        dma_session.write_hbm(cmem_addr.0, eff_cmem)?;

        self.imem_cursor += imem_span;
        self.cmem_cursor += cmem_span;

        let entry = CachedPhysicalProgramEntry {
            fingerprint,
            imem_hbm_addr: imem_addr,
            imem_byte_len: imem_bytes.len(),
            cmem_hbm_addr: cmem_addr,
            cmem_byte_len: eff_cmem.len(),
        };
        self.entries.insert(fingerprint, entry);
        Ok((entry, true))
    }
}
