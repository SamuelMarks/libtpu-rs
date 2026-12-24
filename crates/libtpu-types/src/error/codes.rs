//! Status-code enumerations (`PjrtErrorCode`, `AbseilStatusCode`, `LibtpuSdkErrorCode`)
//! and structured PJRT diagnostic [`ErrorPayload`] entries.

#[cfg(doc)]
use super::LibTpuError;

use derive_more::Display;
use num_enum::{FromPrimitive, IntoPrimitive};

/// Standard PJRT and Abseil status error codes matching `PJRT_Error_Code` and `TpuStatus`.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Display, FromPrimitive, IntoPrimitive)]
pub enum PjrtErrorCode {
    /// Operation completed successfully (`0`).
    #[display("OK")]
    Ok = 0,
    /// The operation was cancelled (`1`).
    #[display("CANCELLED")]
    Cancelled = 1,
    /// Unknown error (`2`).
    #[display("UNKNOWN")]
    #[num_enum(default)]
    Unknown = 2,
    /// Client specified an invalid argument (`3`).
    #[display("INVALID_ARGUMENT")]
    InvalidArgument = 3,
    /// Deadline expired before operation could complete (`4`).
    #[display("DEADLINE_EXCEEDED")]
    DeadlineExceeded = 4,
    /// Some requested entity (e.g., device or memory space) was not found (`5`).
    #[display("NOT_FOUND")]
    NotFound = 5,
    /// Some entity that we attempted to create already exists (`6`).
    #[display("ALREADY_EXISTS")]
    AlreadyExists = 6,
    /// The caller does not have permission to execute the specified operation (`7`).
    #[display("PERMISSION_DENIED")]
    PermissionDenied = 7,
    /// Some resource has been exhausted, such as HBM device memory (`8`).
    #[display("RESOURCE_EXHAUSTED")]
    ResourceExhausted = 8,
    /// Operation was rejected because the system is not in a required state (`9`).
    #[display("FAILED_PRECONDITION")]
    FailedPrecondition = 9,
    /// The operation was aborted (`10`).
    #[display("ABORTED")]
    Aborted = 10,
    /// Operation was attempted past the valid range (`11`).
    #[display("OUT_OF_RANGE")]
    OutOfRange = 11,
    /// Operation is not implemented or not supported (`12`).
    #[display("UNIMPLEMENTED")]
    Unimplemented = 12,
    /// Internal invariant violation (`13`).
    #[display("INTERNAL")]
    Internal = 13,
    /// The service or hardware device is currently unavailable (`14`).
    #[display("UNAVAILABLE")]
    Unavailable = 14,
    /// Unrecoverable data loss or corruption (`15`).
    #[display("DATA_LOSS")]
    DataLoss = 15,
    /// The request does not have valid authentication credentials (`16`).
    #[display("UNAUTHENTICATED")]
    Unauthenticated = 16,
}

impl PjrtErrorCode {
    /// Converts a raw integer code into a strongly-typed [`PjrtErrorCode`].
    ///
    /// # Arguments
    ///
    /// * `raw` - The raw 32-bit signed integer status code from C FFI.
    #[must_use]
    pub const fn from_raw(raw: i32) -> Self {
        match raw {
            0 => Self::Ok,
            1 => Self::Cancelled,
            3 => Self::InvalidArgument,
            4 => Self::DeadlineExceeded,
            5 => Self::NotFound,
            6 => Self::AlreadyExists,
            7 => Self::PermissionDenied,
            8 => Self::ResourceExhausted,
            9 => Self::FailedPrecondition,
            10 => Self::Aborted,
            11 => Self::OutOfRange,
            12 => Self::Unimplemented,
            13 => Self::Internal,
            14 => Self::Unavailable,
            15 => Self::DataLoss,
            16 => Self::Unauthenticated,
            _ => Self::Unknown,
        }
    }

    /// Returns the raw 32-bit signed integer representation of this [`PjrtErrorCode`].
    #[must_use]
    pub const fn as_raw(self) -> i32 {
        self as i32
    }
}

/// Abseil status code type alias (`absl::StatusCode`), matching `PjrtErrorCode` integer discriminants.
pub type AbseilStatusCode = PjrtErrorCode;

/// Strongly-typed `LibtpuSdk` status code returned by `LibtpuSdk_Error_GetCode`.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Display, FromPrimitive, IntoPrimitive)]
pub enum LibtpuSdkErrorCode {
    /// Operation succeeded (`0`).
    #[display("SDK_OK")]
    Ok = 0,
    /// Invalid argument passed to SDK function (`3`).
    #[display("SDK_INVALID_ARGUMENT")]
    InvalidArgument = 3,
    /// Requested telemetry metric or callback ID was not found (`5`).
    #[display("SDK_NOT_FOUND")]
    NotFound = 5,
    /// SDK operation failed precondition (`9`).
    #[display("SDK_FAILED_PRECONDITION")]
    FailedPrecondition = 9,
    /// Internal SDK or telemetry error (`13`).
    #[display("SDK_INTERNAL")]
    #[num_enum(default)]
    Internal = 13,
    /// Hardware telemetry service is unavailable (`14`).
    #[display("SDK_UNAVAILABLE")]
    Unavailable = 14,
}

impl LibtpuSdkErrorCode {
    /// Converts a [`PjrtErrorCode`] into the corresponding [`LibtpuSdkErrorCode`].
    ///
    /// # Arguments
    ///
    /// * `code` - The [`PjrtErrorCode`] to convert.
    #[must_use]
    pub const fn from_pjrt_code(code: PjrtErrorCode) -> Self {
        match code {
            PjrtErrorCode::Ok => Self::Ok,
            PjrtErrorCode::InvalidArgument | PjrtErrorCode::OutOfRange => Self::InvalidArgument,
            PjrtErrorCode::NotFound => Self::NotFound,
            PjrtErrorCode::FailedPrecondition | PjrtErrorCode::AlreadyExists => {
                Self::FailedPrecondition
            }
            PjrtErrorCode::Unavailable => Self::Unavailable,
            _ => Self::Internal,
        }
    }

    /// Returns the raw 32-bit integer discriminant for `LibtpuSdk_Error_GetCode`.
    #[must_use]
    pub const fn as_raw(self) -> i32 {
        self as i32
    }
}

/// Type alias for [`LibtpuSdkErrorCode`] (`SdkStatusCode`).
pub type SdkStatusCode = LibtpuSdkErrorCode;

/// Type alias for [`LibtpuSdkErrorCode`] (`SdkErrorCode`).
pub type SdkErrorCode = LibtpuSdkErrorCode;

/// Structured diagnostic payload attached to a [`LibTpuError`] for `PJRT_Error_ForEachPayload`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ErrorPayload {
    /// Diagnostic payload key (typically a type URL such as `"type.googleapis.com/xla.TpuErrorPayload"`).
    pub key: String,
    /// Raw serialized diagnostic payload bytes.
    pub value: Vec<u8>,
}

impl ErrorPayload {
    /// Creates a new [`ErrorPayload`] key-value entry.
    ///
    /// # Arguments
    ///
    /// * `key` - Diagnostic payload key string.
    /// * `value` - Serialized payload byte vector.
    #[must_use]
    pub const fn new(key: String, value: Vec<u8>) -> Self {
        Self { key, value }
    }
}
