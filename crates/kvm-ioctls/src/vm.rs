// Copyright 2026 The firecracker-macos authors.
// SPDX-License-Identifier: Apache-2.0

//! `/dev/kvm` and the VM.

use std::collections::{BTreeMap, HashMap};
use std::ffi::c_ulong;
use std::os::unix::io::{AsRawFd, RawFd};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock, Weak};

use kvm_bindings::*;
use vmm_sys_util::eventfd::EventFd;

use crate::cap::Cap;
use crate::device::{DeviceFd, GicState};
use crate::hv::*;
use crate::memory::Memory;
use crate::vcpu::{VcpuFd, VcpuShared};
use crate::{Result, err};

/// The first interrupt that is not private to a vCPU. KVM's GSI 0 is this interrupt.
const FIRST_SPI: u32 = 32;

/// A guest address that notifies an eventfd when it is written.
#[derive(Debug, Clone, Copy)]
pub enum IoEventAddress {
    /// An I/O port, which this architecture does not have.
    Pio(u64),
    /// A guest physical address.
    Mmio(u64),
}

/// Any value written to the address notifies the eventfd.
#[derive(Debug)]
pub struct NoDatamatch;

impl From<NoDatamatch> for u64 {
    fn from(_: NoDatamatch) -> u64 {
        0
    }
}

#[derive(Debug)]
struct IoEvent {
    /// The written value to look for, and its length.
    datamatch: Option<(u64, usize)>,
    event: EventFd,
}

/// The state all handles to the VM and its vCPUs share.
#[derive(Debug)]
pub struct VmShared {
    pub memory: Memory,
    io_events: RwLock<HashMap<u64, Vec<IoEvent>>>,
    pub vcpus: Mutex<Vec<Arc<VcpuShared>>>,
    /// How many of `vcpus` exist in the framework. All must before any can run, because the
    /// interrupt controller serves the vCPUs that existed when the first one ran.
    pub created: Mutex<usize>,
    pub all_created: Condvar,
    /// What to subtract from the host's counter to get the guest's.
    pub timer_offset: AtomicU64,
    pub gic: Mutex<GicState>,
}

/// The VM of this process, for `discard_guest_memory`.
static VM: Mutex<Weak<VmShared>> = Mutex::new(Weak::new());
static VM_EXISTS: AtomicBool = AtomicBool::new(false);

impl Drop for VmShared {
    fn drop(&mut self) {
        // SAFETY: no vCPU is left, as each holds a reference to this.
        unsafe { hv_vm_destroy() };
        VM_EXISTS.store(false, Ordering::Release);
    }
}

impl VmShared {
    /// Notify the eventfd registered for this write, if any.
    pub fn notify(&self, address: u64, data: &[u8]) -> bool {
        let events = self.io_events.read().unwrap();
        let Some(events) = events.get(&address) else {
            return false;
        };
        let mut value = [0; 8];
        value[..data.len()].copy_from_slice(data);
        let written = (u64::from_le_bytes(value), data.len());
        for event in events {
            if event.datamatch.is_none_or(|expected| expected == written) {
                // Fails only when the counter is full, and then it is already pending.
                let _ = event.event.write(1);
                return true;
            }
        }
        false
    }
}

/// Replace the host memory at `host` by calling `replace`, for example to map new pages there,
/// while the guest cannot reach it. If this memory is not the guest's, only calls `replace`.
pub fn discard_guest_memory(
    host: *const u8,
    size: usize,
    mut replace: impl FnMut() -> std::io::Result<()>,
) -> std::io::Result<()> {
    let vm = VM.lock().unwrap().upgrade();
    match vm {
        Some(vm) => vm.memory.discard(host as u64, size as u64, &mut replace),
        None => replace(),
    }
}

/// Stands for `/dev/kvm`.
#[derive(Debug)]
pub struct Kvm;

impl Kvm {
    /// Succeeds always. Without the hypervisor entitlement, [`Kvm::create_vm`] fails.
    pub fn new() -> Result<Self> {
        Ok(Kvm)
    }

    /// Returns the API version this emulates.
    pub fn get_api_version(&self) -> i32 {
        KVM_API_VERSION as i32
    }

    /// Returns what the capability `c` is worth, or zero if it is missing.
    pub fn check_extension_raw(&self, c: c_ulong) -> i32 {
        match c as u32 {
            KVM_CAP_IOEVENTFD
            | KVM_CAP_IRQFD
            | KVM_CAP_USER_MEMORY
            | KVM_CAP_ARM_PSCI_0_2
            | KVM_CAP_DEVICE_CTRL
            | KVM_CAP_MP_STATE
            | KVM_CAP_ONE_REG
            | KVM_CAP_READONLY_MEM => 1,
            KVM_CAP_NR_MEMSLOTS => 32764,
            KVM_CAP_NR_VCPUS | KVM_CAP_MAX_VCPUS => {
                let mut count = 0;
                // SAFETY: writes to a valid place.
                unsafe { hv_vm_get_max_vcpu_count(&mut count) };
                count as i32
            }
            _ => 0,
        }
    }

    /// Returns whether the capability is present.
    pub fn check_extension(&self, c: Cap) -> bool {
        self.check_extension_raw(c as c_ulong) > 0
    }

    /// Returns how many memory slots a VM can have.
    pub fn get_nr_memslots(&self) -> usize {
        self.check_extension_raw(KVM_CAP_NR_MEMSLOTS.into()) as usize
    }

    /// Returns how many vCPUs a VM can have.
    pub fn get_max_vcpus(&self) -> usize {
        self.check_extension_raw(KVM_CAP_MAX_VCPUS.into()) as usize
    }

    /// Creates the VM of this process. There can be only one at a time.
    pub fn create_vm(&self) -> Result<VmFd> {
        if VM_EXISTS.swap(true, Ordering::AcqRel) {
            return err(libc::EBUSY);
        }
        // SAFETY: `config` is a valid configuration until it is released.
        let created = unsafe {
            let config = hv_vm_config_create();
            let mut bits = 0;
            let created = check(hv_vm_config_get_max_ipa_size(&mut bits))
                .and_then(|()| check(hv_vm_config_set_ipa_size(config, bits)))
                .and_then(|()| check(hv_vm_create(config)));
            release(config);
            created
        };
        if let Err(err) = created {
            VM_EXISTS.store(false, Ordering::Release);
            return Err(err);
        }
        let shared = Arc::new(VmShared {
            memory: Memory::default(),
            io_events: RwLock::default(),
            vcpus: Mutex::default(),
            created: Mutex::new(0),
            all_created: Condvar::new(),
            // The guest's counter starts at zero, as with KVM.
            timer_offset: AtomicU64::new(mach_absolute_time()),
            gic: Mutex::new(GicState {
                bases: BTreeMap::new(),
                created: false,
                restore: Vec::new(),
            }),
        });
        *VM.lock().unwrap() = Arc::downgrade(&shared);
        Ok(VmFd { shared })
    }
}

/// The VM.
#[derive(Debug)]
pub struct VmFd {
    shared: Arc<VmShared>,
}

/// There is no descriptor. This only exists for calls that KVM's capabilities rule out.
impl AsRawFd for VmFd {
    fn as_raw_fd(&self) -> RawFd {
        -1
    }
}

impl VmFd {
    /// Creates, changes or removes a slot of guest memory.
    ///
    /// # Safety
    ///
    /// The host memory must stay mapped for as long as the slot exists.
    pub unsafe fn set_user_memory_region(&self, region: kvm_userspace_memory_region) -> Result<()> {
        self.shared.memory.set(region)
    }

    /// Returns the pages of a slot that the guest wrote since the last call.
    pub fn get_dirty_log(&self, slot: u32, _memory_size: usize) -> Result<Vec<u64>> {
        self.shared.memory.take_dirty_log(slot)
    }

    /// Adds a vCPU.
    pub fn create_vcpu(&self, id: u64) -> Result<VcpuFd> {
        let vcpu = Arc::new(VcpuShared::new(id));
        self.shared.vcpus.lock().unwrap().push(vcpu.clone());
        Ok(VcpuFd::new(self.shared.clone(), vcpu))
    }

    /// Creates the interrupt controller, or an ITS that does nothing.
    pub fn create_device(&self, device: &mut kvm_create_device) -> Result<DeviceFd> {
        match device.type_ {
            kvm_device_type_KVM_DEV_TYPE_ARM_VGIC_V3 => {
                Ok(DeviceFd::gic(Arc::clone(&self.shared)))
            }
            kvm_device_type_KVM_DEV_TYPE_ARM_VGIC_ITS => Ok(DeviceFd::its()),
            _ => err(libc::ENODEV),
        }
    }

    /// Writes the vCPU type to use with `vcpu_init`.
    pub fn get_preferred_target(&self, kvi: &mut kvm_vcpu_init) -> Result<()> {
        kvi.target = KVM_ARM_TARGET_GENERIC_V8;
        Ok(())
    }

    /// Notifies `fd` when the guest writes to `addr`, instead of leaving the guest.
    pub fn register_ioevent<T: Into<u64>>(
        &self,
        fd: &EventFd,
        addr: &IoEventAddress,
        datamatch: T,
    ) -> Result<()> {
        let IoEventAddress::Mmio(address) = *addr else {
            return err(libc::EINVAL);
        };
        let event = IoEvent {
            datamatch: datamatch_of(datamatch),
            event: fd.try_clone().map_err(|_| crate::Error::last())?,
        };
        let mut events = self.shared.io_events.write().unwrap();
        let events = events.entry(address).or_default();
        if events.iter().any(|e| e.datamatch == event.datamatch) {
            return err(libc::EEXIST);
        }
        events.push(event);
        Ok(())
    }

    /// Undoes [`VmFd::register_ioevent`].
    pub fn unregister_ioevent<T: Into<u64>>(
        &self,
        _fd: &EventFd,
        addr: &IoEventAddress,
        datamatch: T,
    ) -> Result<()> {
        let IoEventAddress::Mmio(address) = *addr else {
            return err(libc::EINVAL);
        };
        let datamatch = datamatch_of(datamatch);
        let mut all = self.shared.io_events.write().unwrap();
        let Some(events) = all.get_mut(&address) else {
            return err(libc::ENOENT);
        };
        let before = events.len();
        events.retain(|event| event.datamatch != datamatch);
        if events.len() == before {
            return err(libc::ENOENT);
        }
        Ok(())
    }

    /// Raises the interrupt `gsi` whenever `fd` is written.
    pub fn register_irqfd(&self, fd: &EventFd, gsi: u32) -> Result<()> {
        let intid = FIRST_SPI + gsi;
        let vm = Arc::downgrade(&self.shared);
        let ready = OnceLock::new();
        fd.set_hook(Some(Arc::new(move || {
            if ready.get().is_none() {
                match vm.upgrade() {
                    Some(vm) if vm.gic.lock().unwrap().created => ready.get_or_init(|| ()),
                    _ => return Err(std::io::Error::from_raw_os_error(libc::ENODEV)),
                };
            }
            // SAFETY: no memory is passed. Firecracker's interrupts are edge-triggered.
            unsafe {
                check(hv_gic_set_spi(intid, true))?;
                check(hv_gic_set_spi(intid, false))?;
            }
            Ok(())
        })))?;
        Ok(())
    }

    /// Undoes [`VmFd::register_irqfd`].
    pub fn unregister_irqfd(&self, fd: &EventFd, _gsi: u32) -> Result<()> {
        fd.set_hook(None)?;
        Ok(())
    }

    /// Routing is fixed: GSI n is the shared interrupt n. Message-signalled interrupts, which
    /// only PCI devices use, are not supported.
    pub fn set_gsi_routing(&self, routing: &KvmIrqRouting) -> Result<()> {
        if routing
            .as_slice()
            .iter()
            .any(|entry| entry.type_ != KVM_IRQ_ROUTING_IRQCHIP)
        {
            return err(libc::ENOTSUP);
        }
        Ok(())
    }

    /// See [`Kvm::check_extension_raw`].
    pub fn check_extension_raw(&self, c: c_ulong) -> i32 {
        Kvm.check_extension_raw(c)
    }

    /// See [`Kvm::check_extension`].
    pub fn check_extension(&self, c: Cap) -> bool {
        Kvm.check_extension(c)
    }
}

fn datamatch_of<T: Into<u64>>(datamatch: T) -> Option<(u64, usize)> {
    let size = size_of::<T>();
    (size > 0).then(|| (datamatch.into(), size))
}
