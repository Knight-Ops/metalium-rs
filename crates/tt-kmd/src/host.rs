//! Host memory the card reads and writes itself (`PIN_PAGES`): the card's
//! movers reach it through the PCIe tile, as DMA. Host-to-card copies through
//! a BAR are CPU stores, and run uncached under this machine's VM passthrough
//! (`docs/learnings/ttsim-divergence.md` row M); a copy the card makes is a
//! PCIe transaction of the card's, which no CPU mapping slows.
//!
//! Two kinds of memory are pinned:
//! - [`HostBuffer::pin`]: a reserved hugepage mapped as physically contiguous,
//!   pinned with `NOC_DMA` and reached through an outbound iATU window
//!   (`0x1000_...`). Small, bidirectional staging buffers.
//! - [`HostBuffer::pin_read_only`]: ordinary anonymous memory, populated and
//!   asked to be transparent huge pages where the kernel can, pinned with
//!   `READ_ONLY` through the host IOMMU (`0x0...`). Read-only card memory
//!   (expert weights) does not consume the reserved hugepage pool or the
//!   driver's limited outbound iATU windows.

use std::fs::File;
use std::ops::Range;
use std::os::fd::AsFd;

use tt_device::HostMemory;

use crate::ioctl;

/// An anonymous mapping, unmapped on drop unless something may still reach it.
struct Pages {
    ptr: *mut u8,
    len: usize,
    keep: bool,
}

impl Drop for Pages {
    fn drop(&mut self) {
        if !self.keep {
            // SAFETY: this value's own mapping, whole, which only it unmaps.
            unsafe { libc::munmap(self.ptr.cast(), self.len) };
        }
    }
}

/// Page-aligned host memory, pinned for the card's NoC. Unpinned and freed on
/// drop -- and by the driver if the process dies first. Memory the driver will
/// not unpin is reported and kept mapped rather than freed.
///
/// The fields drop in their order: the file closes before the pages go. The last
/// handle of the device's file to close makes the driver's cleanup write, which
/// holds a tile's cores (`Kmd::set_cleanup_write`), and this can be that handle.
pub struct HostBuffer {
    fd: File,
    /// The whole mapping; the pinned range begins at `pinned` inside it.
    pages: Pages,
    /// The first pinned byte (page aligned) and the number of pinned bytes.
    pinned: *mut u8,
    pinned_len: usize,
    iova: u64,
    noc_address: u64,
}

// SAFETY: the buffer is plain memory owned by this value; the raw pointer is only
// how it is held.
unsafe impl Send for HostBuffer {}
// SAFETY: `&HostBuffer` only reads immutable fields (`noc_address`, `len`, `iova`);
// all access to the mapped bytes takes `&mut self`, so sharing across threads is safe.
unsafe impl Sync for HostBuffer {}

impl HostBuffer {
    /// `len` bytes, zeroed, pinned for the card's NoC. A page or less is an
    /// ordinary page; anything larger is one hugepage, pinned as physically
    /// contiguous. The driver refuses to pin scattered pages for the card's
    /// DMA, so a hugepage is how a buffer of more than one page stays
    /// contiguous -- tt-metal's host memory is hugepages for the same reason.
    ///
    /// Which hugepage sizes exist is a kernel-and-boot property, not an
    /// architecture constant: x86 guests expose 1 GiB; an aarch64 host with
    /// 64 KiB pages exposes 2 MiB, 512 MiB and 16 GiB (the dirs under
    /// `/sys/kernel/mm/hugepages/`), and only sizes reserved there can be
    /// mapped. This takes the smallest reserved size that fits `len`, so a
    /// small buffer does not eat a 16 GiB page. `fd` is a clone of the device's:
    /// a pin belongs to the open file, which a clone shares.
    pub(crate) fn pin(fd: File, len: usize) -> std::io::Result<Self> {
        const PAGE: usize = 4096;
        if len <= PAGE {
            return Self::pin_mapped(fd, PAGE, 0, 0);
        }
        let all = Self::reserved_hugepages();
        let mut candidates: Vec<usize> = all.iter().copied().filter(|&size| size >= len).collect();
        candidates.sort_unstable();
        let mut last_err = None;
        for size in &candidates {
            // The mmap flags' size field is log2 of the hugepage size.
            let extra = libc::MAP_HUGETLB
                | ((size.trailing_zeros() as libc::c_int) << libc::MAP_HUGE_SHIFT);
            match fd
                .try_clone()
                .and_then(|fd| Self::pin_mapped(fd, *size, extra, crate::abi::pin::CONTIGUOUS))
            {
                Ok(buf) => return Ok(buf),
                Err(e) => last_err = Some(e),
            }
        }
        let reserved: Vec<String> = all
            .iter()
            .map(|s| format!("{} MiB", s / (1 << 20)))
            .collect();
        Err(std::io::Error::new(
            last_err
                .map(|e| e.kind())
                .unwrap_or(std::io::ErrorKind::InvalidInput),
            format!(
                "no reserved hugepage of at least {len} bytes for pinned host memory (reserved: \
                 {}); reserve some (/sys/kernel/mm/hugepages/hugepages-*/nr_hugepages -- on \
                 aarch64, sizes above 2 MiB need a boot-time hugepagesz=... hugepages=...)",
                if reserved.is_empty() {
                    "none".to_string()
                } else {
                    reserved.join(", ")
                }
            ),
        ))
    }

    /// `len` bytes of ordinary anonymous memory, filled by `fill` and then
    /// pinned read-only for the card's NoC (`PIN_PAGES` with `READ_ONLY`, no
    /// `NOC_DMA`): no reserved hugepage and no outbound iATU window. The card
    /// reads it through the host IOMMU at the DMA address the driver returns
    /// ([`HostMemory::noc_address`], in the `0x0...` PCIe host window). The
    /// mapping is asked to be transparent huge pages of the kernel's PMD size
    /// where the kernel can make them; where it cannot, the driver pins the
    /// host's base pages.
    ///
    /// `fill` runs while the memory is only the host's, before `PIN_PAGES`:
    /// the driver's DMA mapping is made after the writes, so it can do the
    /// cache maintenance a non-coherent host needs. The host can still write
    /// the mapping afterwards (the CPU mapping stays writable), but the card's
    /// IOMMU mapping is read-only and such later writes are not guaranteed to
    /// be visible to the card.
    pub(crate) fn pin_read_only(
        fd: File,
        len: usize,
        fill: &mut dyn FnMut(&mut [u8]),
    ) -> std::io::Result<Self> {
        if len == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "cannot pin zero bytes of host memory",
            ));
        }
        let page = page_size();
        let pin_len = len.next_multiple_of(page);
        let pmd = thp_pmd_size();
        let map_len = pin_len.checked_add(pmd).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "pinned host memory length overflows",
            )
        })?;
        // SAFETY: an anonymous private mapping; nothing else refers to it.
        let map = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                map_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if map == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }
        let map_ptr = map as *mut u8;
        // Start the pinned range on a PMD boundary, where a transparent huge
        // page can be made.
        let ptr = (map_ptr as usize).next_multiple_of(pmd) as *mut u8;
        // Permit transparent huge pages (best effort: base pages work too).
        // SAFETY: `ptr..ptr + pin_len` lies inside the mapping above.
        unsafe {
            let _ = libc::madvise(ptr.cast(), pin_len, libc::MADV_HUGEPAGE);
        }
        // Fault every page in for write before the read-only pin: a read-only
        // pin of an untouched COW mapping would pin the shared zero page.
        // SAFETY: as above; the mapping is writable.
        let populated =
            unsafe { libc::madvise(ptr.cast(), pin_len, libc::MADV_POPULATE_WRITE) } == 0;
        if !populated {
            // SAFETY: as above; the mapping is writable.
            unsafe { std::ptr::write_bytes(ptr, 0, pin_len) };
        }
        // Ask for PMD-sized pages where fault-time allocation left base pages.
        // Give up after a couple of refusals: on a fragmented host every
        // attempt fails and the retries cost milliseconds each.
        let mut failures = 0;
        let mut at = 0;
        while at + pmd <= pin_len && failures < 2 {
            // SAFETY: `ptr + at .. ptr + at + pmd` lies inside the mapping above
            // and is PMD aligned.
            let rc = unsafe { libc::madvise(ptr.add(at).cast(), pmd, libc::MADV_COLLAPSE) };
            if rc == 0 {
                failures = 0;
            } else {
                failures += 1;
            }
            at += pmd;
        }
        // Fill before the driver maps the pages for the card: the DMA mapping
        // is then made after these writes, with whatever cache maintenance the
        // host's DMA ops need.
        {
            // SAFETY: `ptr..ptr + pin_len` is the mapped, populated range above.
            let bytes = unsafe { std::slice::from_raw_parts_mut(ptr, pin_len) };
            fill(bytes);
        }
        match ioctl::pin_pages(
            fd.as_fd(),
            ptr as u64,
            pin_len as u64,
            crate::abi::pin::READ_ONLY,
        ) {
            Ok((iova, _)) if iova != 0 && iova % 64 == 0 && tt_isa::dm::host_window(iova) => {
                let pages = Pages {
                    ptr: map_ptr,
                    len: map_len,
                    keep: false,
                };
                Ok(HostBuffer {
                    fd,
                    pages,
                    pinned: ptr,
                    pinned_len: pin_len,
                    iova,
                    noc_address: iova,
                })
            }
            Ok((iova, _)) => {
                // The pin exists, so it must be released before the mapping is.
                let _ = ioctl::unpin_pages(fd.as_fd(), ptr as u64, pin_len as u64);
                // SAFETY: mapped above, pinned range released.
                unsafe { libc::munmap(map_ptr.cast(), map_len) };
                Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "the driver returned host DMA address {iova:#x}, outside the host window"
                    ),
                ))
            }
            Err(e) => {
                // SAFETY: mapped above, nothing pinned it.
                unsafe { libc::munmap(map_ptr.cast(), map_len) };
                Err(e)
            }
        }
    }

    /// The largest reserved hugepage size that is at most `max`, if any hugepage
    /// is reserved at all. Callers with an "as much as this, in one buffer"
    /// request (a session's staging arena) use it to ask for the biggest
    /// hugepage the host can actually give them.
    pub fn largest_reserved_hugepage_at_most(max: usize) -> Option<usize> {
        Self::reserved_hugepages()
            .into_iter()
            .filter(|&s| s <= max)
            .max()
    }

    /// The hugepage sizes the kernel has reserved: the `hugepages-<kB>kB` dirs
    /// under `/sys/kernel/mm/hugepages/` with `nr_hugepages` above zero.
    fn reserved_hugepages() -> Vec<usize> {
        let mut out = Vec::new();
        let Ok(dir) = std::fs::read_dir("/sys/kernel/mm/hugepages") else {
            return out;
        };
        for entry in dir.flatten() {
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            let Some(kb) = name
                .strip_prefix("hugepages-")
                .and_then(|n| n.strip_suffix("kB"))
                .and_then(|n| n.parse::<usize>().ok())
            else {
                continue;
            };
            let count = std::fs::read_to_string(entry.path().join("nr_hugepages"))
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(0);
            if count > 0 {
                out.push(kb * 1024);
            }
        }
        out
    }

    /// Map `len` bytes (one hugepage when `huge_extra` carries MAP_HUGETLB)
    /// and pin the mapping for the card's NoC.
    fn pin_mapped(
        fd: File,
        len: usize,
        huge_extra: libc::c_int,
        flags: u32,
    ) -> std::io::Result<Self> {
        // SAFETY: an anonymous private mapping; nothing else refers to it.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_POPULATE | huge_extra,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }
        let pages = Pages {
            ptr: ptr.cast(),
            len,
            keep: false,
        };
        let (iova, noc_address) = ioctl::pin_pages(
            fd.as_fd(),
            ptr as u64,
            len as u64,
            flags | crate::abi::pin::NOC_DMA,
        )?;
        Ok(HostBuffer {
            fd,
            pages,
            pinned: ptr.cast(),
            pinned_len: len,
            iova,
            noc_address,
        })
    }

    /// The host's view of the pinned bytes, for callers that keep the card
    /// from them (`tt_nvme_kv::bridge::PinnedBuf`).
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `pinned..pinned + pinned_len` is this value's mapped and
        // initialized pinned range, and `&mut self` is its only borrow.
        unsafe { std::slice::from_raw_parts_mut(self.pinned, self.pinned_len) }
    }

    /// The IOVA the PCIe tile's outbound requests carry.
    pub fn iova(&self) -> u64 {
        self.iova
    }
}

impl HostMemory for HostBuffer {
    fn noc_address(&self) -> u64 {
        self.noc_address
    }

    fn len(&self) -> usize {
        self.pinned_len
    }

    unsafe fn with_bytes(&mut self, range: Range<usize>, f: &mut dyn FnMut(&mut [u8])) {
        assert!(
            range.start <= range.end && range.end <= self.pinned_len,
            "bytes {range:?} of {} of pinned host memory",
            self.pinned_len
        );
        // SAFETY: mapped, initialised bytes inside the pinned range this value
        // owns (checked above). On the host `&mut self` is their only borrow, and
        // the caller keeps the card from them.
        f(unsafe { std::slice::from_raw_parts_mut(self.pinned.add(range.start), range.len()) })
    }
}

impl Drop for HostBuffer {
    fn drop(&mut self) {
        if let Err(e) =
            ioctl::unpin_pages(self.fd.as_fd(), self.pinned as u64, self.pinned_len as u64)
        {
            // The card may still reach these pages, and the driver finds a pin by its address:
            // unmapped, the address could be a later buffer's, whose unpin would then release
            // this pin and leave its own. Keep the mapping; the driver's pin ends with the file.
            eprintln!(
                "tt-kmd: could not unpin {} bytes of host memory at {:p} ({e}); they stay \
                 mapped until the process ends",
                self.pinned_len, self.pinned
            );
            self.pages.keep = true;
        }
    }
}

/// The host's base page size (`sysconf(_SC_PAGESIZE)`): 64 KiB on this p150's
/// aarch64 kernel, 4 KiB on x86.
fn page_size() -> usize {
    // SAFETY: a constant sysconf query.
    let v = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if v > 0 {
        v as usize
    } else {
        4096
    }
}

/// The kernel's transparent huge page size, from
/// `/sys/kernel/mm/transparent_hugepage/hpage_pmd_size` (512 MiB on this
/// aarch64 64 KiB-page kernel, 2 MiB on 4 KiB-page ones), or 2 MiB if absent.
fn thp_pmd_size() -> usize {
    let page = page_size();
    std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&s| s >= page && s.is_power_of_two())
        .unwrap_or(2 << 20)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A buffer whose unpin fails (its file is not the driver's) keeps its memory mapped.
    #[test]
    fn memory_the_driver_does_not_unpin_stays_mapped() {
        const LEN: usize = 4096;
        // SAFETY: an anonymous private mapping; nothing else refers to it.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                LEN,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(ptr, libc::MAP_FAILED);
        drop(HostBuffer {
            fd: File::open("/dev/null").unwrap(),
            pages: Pages {
                ptr: ptr.cast(),
                len: LEN,
                keep: false,
            },
            pinned: ptr.cast(),
            pinned_len: LEN,
            iova: 0,
            noc_address: 0,
        });
        // SAFETY: `msync` only asks about the range: `ENOMEM` where it is not mapped.
        let mapped = unsafe { libc::msync(ptr, LEN, libc::MS_ASYNC) } == 0;
        assert!(mapped, "unmapped while the card may still reach it");
        // SAFETY: mapped above, still mapped, and no longer referred to.
        unsafe { libc::munmap(ptr, LEN) };
    }
}
