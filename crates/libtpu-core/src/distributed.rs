//! Pure-Rust distributed multi-slice coordinator, DCN transport, and ICI/MegaScale collective engine.
//!
//! Re-exports foundational coordination, HTTP/2 gRPC, DCN transport, and Torus/MegaScale collective
//! engines from [`libtpu_distributed`] alongside hardware-coupled `communicator`, `ici`,
//! `megascale`, and `physical_ici` modules.

/// Multi-rank [`CollectiveCommunicator`] and [`CrossHostTransferRegistry`] (`Phase 3.2`).
///
pub mod communicator;
/// Wire-compatible HTTP/2 + Protobuf gRPC `tensorflow.CoordinationService` re-exported from [`libtpu_distributed::coordination`].
pub mod coordination {
    pub use libtpu_distributed::coordination::*;
}
/// 2D Torus and 3D Twisted-Torus deadlock-free ICI router & collectives (`Phase 8.2`).
///
pub mod ici;
/// Multi-socket TCP/DCN `MegaScale` runtime, congestion control, and `RapidEye` (`Phase 8.3`).
///
pub mod megascale;
/// Physical on-die `ICR`/`GTC` router programming and on-chip ICI remote-DMA collectives (`Phase 8`).
///
pub mod physical_ici;

#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod phase8_tests;

pub use self::communicator::{
    CollectiveCommunicator, CrossHostDescriptorCallback, CrossHostTransferRegistry,
    global_cross_host_transfer_registry, numeric_element_byte_width, reduce_numeric_buffers,
};
pub use self::ici::{
    DeadlockFreeIciRouter, IciCollectiveAlgorithm, IciCollectiveEngine, IciCollectiveSchedule,
    IciHardwareCollectiveKind, IciHardwareRingSchedule, IciOpticalRdmaRingProgram,
    IciP2pRingChunkDescriptor, IciPortHealthTelemetry, IciRoutedHop, IciSchedulePhase,
    IciSwitchCsrWord, OpticalOcsPodTransportPort, OpticalRdmaTransportPort,
    PipelinedComputeCollectiveChunk, PipelinedComputeCollectiveSchedule,
    SimulatedOpticalOcsPodPort, SimulatedOpticalRdmaPort, SubsliceWindow, TwistedTorusMeshSpec,
};
pub use self::megascale::{
    HierarchicalDcnIciRuntime, HybridOpticalIciPodReport, HybridOpticalIciPodRuntime,
    IciPortHardwareStatus, MegaScaleFullActionGraphRunner, MegaScaleMultiSocketTransport,
    MegascaleCongestionController, MultiHostPodCollectiveOp, MultiHostTransportSelection,
    RapidEyeTelemetryBuilder, compute_megascale_payload_checksum,
};
pub use self::physical_ici::{
    AssembledPhysicalPodTopology, BAR0_CSR_GLOBAL_CHIP_ID, BAR0_CSR_GTC_CONFIG_CTRL,
    BAR0_CSR_ICI_CONNECTOR_INFO_BASE, BAR0_CSR_ICI_CONNECTOR_INFO_STRIDE,
    BAR0_CSR_ICR_QUEUE_CREDIT_CTRL, IciOnChipScheduleStrategy, PhysicalIciCollectiveLowerer,
    PhysicalIciCollectiveOp, PhysicalIciRouterConfigBundle, PhysicalIciRouterHardwareDriver,
    PhysicalIciSerdesHealthReport, PhysicalMegascalePodCollectiveResult,
    PhysicalMegascalePodCollectiveRunner, PhysicalOnChipIciCollectiveProgram,
    PhysicalPodHostAnnouncement, PhysicalPodTopologyAssembler, port_index_to_orientation_polarity,
};
#[cfg(not(target_family = "wasm"))]
pub use libtpu_distributed::serve_http2_unary_stream;
pub use libtpu_distributed::{
    CollectiveRuntimeEngine, CoordinationGrpcClient, CoordinationGrpcServer,
    CoordinationServiceState, CoordinationTcpServer, DcnLoopbackAndTcpTransport,
    DistributedCoordinator, GrpcProtoEnvelope, HTTP2_CLIENT_PREFACE, HpackCodec, Http2Frame,
    Http2FrameType, IciTorusRouter, MegaScaleActionGraphExecutor, MegascaleTransport,
    MegascaleWirePacketHeader, MultiHostTopologyHandshake, MultiSliceTopologyAssembler,
    TorusIciRouter, serve_http2_unary_bytes,
};
