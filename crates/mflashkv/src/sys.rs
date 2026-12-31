//! ABI mirror of `mflashkv/batch.hpp` (`include/mflashkv/batch.hpp` upstream).
//!
//! These are plain C-compatible types shared by both backends. The layout is
//! part of MFlashKV's contract, so it is asserted at compile time: a change that
//! breaks it would not compile rather than silently corrupt descriptors.

/// One NVMe block, in bytes (`mflashkv::kBlockBytes`).
pub const BLOCK_BYTES: usize = 4096;

/// A 4 KiB page, aligned to its own size as both O_DIRECT and device DMA require.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(C, align(4096))]
pub struct Page(pub [u8; BLOCK_BYTES]);

impl Default for Page {
    fn default() -> Self {
        Self([0u8; BLOCK_BYTES])
    }
}

impl std::fmt::Debug for Page {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Page({} bytes)", BLOCK_BYTES)
    }
}

impl AsRef<[u8]> for Page {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

impl AsMut<[u8]> for Page {
    fn as_mut(&mut self) -> &mut [u8] {
        &mut self.0
    }
}

/// `mflashkv::Operation`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Operation {
    Read = 0,
    Write = 1,
}

/// `mflashkv::IoCode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum IoCode {
    Pending = 0,
    Success = 1,
    NvmeError = 2,
    TransportError = 3,
    NotCompleted = 4,
}

/// `mflashkv::IoLinkDevice`: opaque, each backend owns the concrete layout.
#[derive(Debug)]
#[repr(C)]
pub struct IoLinkDevice {
    _private: [u8; 0],
}

/// `mflashkv::IoRequest`: one 4 KiB block transfer (24 bytes upstream).
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct IoRequest {
    /// Relative 4 KiB block within the link's range.
    pub block_id: u64,
    /// Absolute local device address of one 4 KiB page.
    pub address: u64,
    /// CUDA local registration key; unused by Ascend UDMA.
    pub lkey: u32,
}

/// `mflashkv::IoStatus`: one result per request, one per 64-byte AIV cache line.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C, align(64))]
pub struct IoStatus {
    pub code: u32,
    pub nvme_sct: u8,
    pub nvme_sc: u8,
    pub reserved: u16,
}

impl IoStatus {
    pub fn io_code(&self) -> Option<IoCode> {
        Some(match self.code {
            0 => IoCode::Pending,
            1 => IoCode::Success,
            2 => IoCode::NvmeError,
            3 => IoCode::TransportError,
            4 => IoCode::NotCompleted,
            _ => return None,
        })
    }

    pub fn is_success(&self) -> bool {
        self.io_code() == Some(IoCode::Success)
    }
}

/// `mflashkv::RequestView`: the device-side request array and count.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct RequestView {
    pub items: *const IoRequest,
    /// Device scalar, stable from submit through finish.
    pub count: *const u32,
    pub capacity: u32,
}

/// `mflashkv::IoBatch`: one link's work.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct IoBatch {
    pub link: *mut IoLinkDevice,
    pub requests: RequestView,
    /// Device array of `capacity` entries; `results[i]` describes `items[i]`.
    pub results: *mut IoStatus,
}

const _: () = assert!(size_of::<IoRequest>() == 24);
const _: () = assert!(size_of::<IoStatus>() == 64);
const _: () = assert!(align_of::<IoStatus>() == 64);
const _: () = assert!(size_of::<Operation>() == 4);
const _: () = assert!(size_of::<IoCode>() == 4);
