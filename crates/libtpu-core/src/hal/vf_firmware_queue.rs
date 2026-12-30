//! SR-IOV Virtual Function (`VF`) `FirmwareQueue` ring driver (`v5e` `vlc`, `v5p` `vfc`,
//! `v6e` `glc`, `v7x` `gfc`) and typed `asic_fw::deepsea::queue` command engine.
//!
//! Implements the exact user-space `asic_sw::driver::FirmwareQueue` 3-ring IOMMU protocol
//! (`IOVA 0x0000` `32,768`-B Command Ring, `IOVA 0x8000` `8,192`-B Response Ring, and `IOVA 0xA000`
//! `4,096`-B Head/Tail State Page) lifted from official `libtpu.so` (`v0.0.55`), paired with an
//! in-memory RISC-V firmware state-machine simulator ([`MockVfFirmwareQueueResponder`]) for
//! deterministic `100.00%` offline branch testing.

/// Typed `128`-byte `CommandQueueEntry` encoders and `32`-byte `ResponseQueueEntry` decoders.
///
pub mod commands;
/// Deterministic in-memory `asic_fw::deepsea::queue` firmware state machine for unit & replay tests.
///
pub mod mock_responder;
/// 3-ring IOMMU `VfFirmwareQueue` lifecycle (`open`, `submit_sync`, `discover`, `close`, `Drop`).
///
pub mod ring_transport;

pub use self::commands::*;
pub use self::mock_responder::*;
pub use self::ring_transport::*;

/// Unit and `100%` branch coverage test suite for `VfFirmwareQueue` and all command codecs.
///
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
