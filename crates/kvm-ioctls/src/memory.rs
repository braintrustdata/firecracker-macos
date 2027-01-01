// Copyright 2026 The firecracker-macos authors.
// SPDX-License-Identifier: Apache-2.0

//! Guest memory: KVM's memory slots, with a log of the pages the guest wrote.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, Ordering};

use kvm_bindings::{KVM_MEM_LOG_DIRTY_PAGES, KVM_MEM_READONLY, kvm_userspace_memory_region};

use crate::hv::*;
use crate::{Result, err};

/// Page size of the host, which is the unit of mapping guest memory.
pub const PAGE_SIZE: u64 = 16384;

const READ_ONLY: u64 = HV_MEMORY_READ | HV_MEMORY_EXEC;
const READ_WRITE: u64 = READ_ONLY | HV_MEMORY_WRITE;

#[derive(Debug)]
struct Slot {
    id: u32,
    size: u64,
    host: u64,
    read_only: bool,
    /// One bit per page written since the log was last read. A page whose bit is clear is mapped
    /// read-only, so that the first write to it is noticed.
    dirty: Option<Vec<AtomicU64>>,
}

impl Slot {
    fn map(&self, guest: u64, offset: u64, size: u64) -> Result<()> {
        let flags = if self.read_only || self.dirty.is_some() {
            READ_ONLY
        } else {
            READ_WRITE
        };
        let host = (self.host + offset) as *mut c_void;
        // SAFETY: the caller of `set_user_memory_region` vouches for the host memory.
        check(unsafe { hv_vm_map(host, guest + offset, size as usize, flags) })
    }
}

/// What to do about a guest access that memory did not satisfy.
#[derive(Debug, PartialEq, Eq)]
pub enum Fault {
    /// The access can be made now.
    Retry,
    /// There is no memory at this address, or it is read-only: the access is for a device.
    Mmio,
}

/// The memory slots, by guest address.
#[derive(Debug, Default)]
pub struct Memory {
    slots: RwLock<BTreeMap<u64, Slot>>,
}

impl Memory {
    /// Add, change or remove a slot.
    pub fn set(&self, region: kvm_userspace_memory_region) -> Result<()> {
        let mut slots = self.slots.write().unwrap();
        let existing = slots
            .iter()
            .find(|(_, slot)| slot.id == region.slot)
            .map(|(&guest, _)| guest);
        if region.memory_size == 0 {
            let Some(guest) = existing else {
                return err(libc::EINVAL);
            };
            let slot = slots.remove(&guest).unwrap();
            // SAFETY: removes a mapping that `map` made. The guest cannot use it afterwards.
            return check(unsafe { hv_vm_unmap(guest, slot.size as usize) });
        }
        let unaligned = region.guest_phys_addr | region.memory_size | region.userspace_addr;
        if unaligned % PAGE_SIZE != 0 {
            return err(libc::EINVAL);
        }
        if let Some(guest) = existing {
            if guest != region.guest_phys_addr {
                return err(libc::EINVAL);
            }
            let slot = slots.remove(&guest).unwrap();
            // SAFETY: as above.
            check(unsafe { hv_vm_unmap(guest, slot.size as usize) })?;
        }
        let overlaps = slots
            .range(..region.guest_phys_addr + region.memory_size)
            .next_back()
            .is_some_and(|(guest, slot)| guest + slot.size > region.guest_phys_addr);
        if overlaps {
            return err(libc::EEXIST);
        }
        let words = (region.memory_size / PAGE_SIZE).div_ceil(64);
        let slot = Slot {
            id: region.slot,
            size: region.memory_size,
            host: region.userspace_addr,
            read_only: region.flags & KVM_MEM_READONLY != 0,
            dirty: (region.flags & KVM_MEM_LOG_DIRTY_PAGES != 0)
                .then(|| (0..words).map(|_| AtomicU64::new(0)).collect()),
        };
        slot.map(region.guest_phys_addr, 0, slot.size)?;
        slots.insert(region.guest_phys_addr, slot);
        Ok(())
    }

    /// Take the pages written since the last call, one bit per host page.
    pub fn take_dirty_log(&self, id: u32) -> Result<Vec<u64>> {
        // Exclusive, so that no write is logged between protecting a page and taking its bit.
        let mut slots = self.slots.write().unwrap();
        let Some((guest, slot)) = slots.iter_mut().find(|(_, slot)| slot.id == id) else {
            return err(libc::ENOENT);
        };
        let Some(dirty) = &mut slot.dirty else {
            return err(libc::ENOENT);
        };
        take_dirty(dirty, |first, count| {
            let start = guest + first * PAGE_SIZE;
            // SAFETY: only takes write access away from a part of an existing mapping.
            check(unsafe { hv_vm_protect(start, (count * PAGE_SIZE) as usize, READ_ONLY) })
        })
    }

    /// Handle a guest access that faulted. `missing` tells that nothing was mapped there, which is
    /// also how the framework reports the first write to a page that is mapped read-only.
    pub fn fault(&self, address: u64, missing: bool, write: bool) -> Result<Fault> {
        let slots = self.slots.read().unwrap();
        let Some((guest, slot)) = slots.range(..=address).next_back() else {
            return Ok(Fault::Mmio);
        };
        let offset = address - guest;
        if offset >= slot.size {
            return Ok(Fault::Mmio);
        }
        if missing && !(write && (slot.read_only || slot.dirty.is_some())) {
            // `discard` had the page unmapped for a moment. It is back, as it held the lock.
            return Ok(Fault::Retry);
        }
        let Some(dirty) = &slot.dirty else {
            return Ok(Fault::Mmio);
        };
        let page = offset / PAGE_SIZE;
        // SAFETY: gives back write access to a page of an existing mapping.
        check(unsafe {
            hv_vm_protect(guest + page * PAGE_SIZE, PAGE_SIZE as usize, READ_WRITE)
        })?;
        dirty[(page / 64) as usize].fetch_or(1 << (page % 64), Ordering::Relaxed);
        Ok(Fault::Retry)
    }

    /// Replace host memory with `replace` while the guest cannot reach it. The hypervisor keeps
    /// the pages of a mapping, so memory is only returned to macOS by mapping it again.
    pub fn discard(
        &self,
        host: u64,
        size: u64,
        replace: &mut dyn FnMut() -> std::io::Result<()>,
    ) -> std::io::Result<()> {
        let slots = self.slots.write().unwrap();
        let mut mapped = Vec::new();
        for (&guest, slot) in slots.iter() {
            let start = host.max(slot.host);
            let end = (host + size).min(slot.host + slot.size);
            if start < end {
                let (offset, size) = (start - slot.host, end - start);
                // SAFETY: removes a part of an existing mapping, which is put back below.
                check(unsafe { hv_vm_unmap(guest + offset, size as usize) })?;
                mapped.push((slot, guest, offset, size));
            }
        }
        let replaced = replace();
        for (slot, guest, offset, size) in mapped {
            slot.map(guest, offset, size)?;
            // The new pages are mapped read-only again, so the bits of logged ones are dropped,
            // and set again here: their contents changed.
            if slot.dirty.is_some() {
                for page in offset / PAGE_SIZE..(offset + size) / PAGE_SIZE {
                    let word = &slot.dirty.as_ref().unwrap()[(page / 64) as usize];
                    word.fetch_or(1 << (page % 64), Ordering::Relaxed);
                }
                // SAFETY: gives write access to the pages just marked dirty.
                check(unsafe { hv_vm_protect(guest + offset, size as usize, READ_WRITE) })?;
            }
        }
        replaced
    }
}

/// Collect a slot's dirty pages and write-protect each run under the slot lock.
fn take_dirty(
    dirty: &mut [AtomicU64],
    mut protect: impl FnMut(u64, u64) -> Result<()>,
) -> Result<Vec<u64>> {
    let log: Vec<u64> = dirty.iter_mut().map(|word| *word.get_mut()).collect();
    for (first, count) in runs(&log) {
        protect(first, count)?;
    }
    // On error the caller receives no bitmap, so a retry needs even the runs already protected.
    for word in dirty {
        *word.get_mut() = 0;
    }
    Ok(log)
}

/// The runs of set bits, as (first, count).
fn runs(bits: &[u64]) -> Vec<(u64, u64)> {
    let mut runs: Vec<(u64, u64)> = Vec::new();
    for (index, word) in bits.iter().enumerate() {
        let mut rest = *word;
        while rest != 0 {
            let skip = u64::from(rest.trailing_zeros());
            let count = u64::from((!(rest >> skip)).trailing_zeros()).min(64 - skip);
            let first = index as u64 * 64 + skip;
            match runs.last_mut() {
                Some((start, len)) if *start + *len == first => *len += count,
                _ => runs.push((first, count)),
            }
            if skip + count == 64 {
                break;
            }
            rest &= !0 << (skip + count);
        }
    }
    runs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_protection_keeps_the_whole_log_for_retry() {
        let mut dirty = [AtomicU64::new(1), AtomicU64::new(2)];
        let result = take_dirty(&mut dirty, |first, _| {
            if first == 65 { err(libc::EIO) } else { Ok(()) }
        });
        assert_eq!(result.unwrap_err().errno(), libc::EIO);

        let mut protected = Vec::new();
        let log = take_dirty(&mut dirty, |first, count| {
            protected.push((first, count));
            Ok(())
        })
        .unwrap();
        assert_eq!(log, [1, 2]);
        assert_eq!(protected, [(0, 1), (65, 1)]);
        let empty = take_dirty(&mut dirty, |_, _| unreachable!()).unwrap();
        assert_eq!(empty, [0, 0]);
    }

    #[test]
    fn runs_join_across_words() {
        assert_eq!(runs(&[0]), []);
        assert_eq!(runs(&[0b1011]), [(0, 2), (3, 1)]);
        assert_eq!(runs(&[!0, !0, 1]), [(0, 129)]);
        assert_eq!(runs(&[1 << 63, 1 << 63]), [(63, 1), (127, 1)]);
    }
}
