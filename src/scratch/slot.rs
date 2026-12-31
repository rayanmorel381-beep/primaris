use core::cell::Cell;
use core::marker::PhantomData;
use core::slice;

use crate::scratch::carve::{carve_split, Carve, CarveError, CarveKind, CarveRegion, FromCarve};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SlotHandle {
    pub index: usize,
    pub offset: usize,
}

pub struct SlotArena<'a> {
    base: *mut u8,
    len: usize,
    slot_size: usize,
    alignment: usize,
    slot_count: usize,
    used: Cell<usize>,
    live_lo: Cell<usize>,
    live_hi: Cell<usize>,
    marker: PhantomData<&'a mut [u8]>,
}

impl<'a> SlotArena<'a> {
    pub fn new(
        storage: &'a mut [u8],
        slot_size: usize,
        alignment: usize,
    ) -> Result<Self, CarveError> {
        if slot_size == 0 {
            return Err(CarveError::SizeMismatch);
        }

        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(CarveError::InvalidAlignment);
        }

        if !slot_size.is_multiple_of(alignment) {
            return Err(CarveError::InvalidAlignment);
        }

        if !(storage.as_ptr() as usize).is_multiple_of(alignment) {
            return Err(CarveError::Misaligned);
        }

        let slot_count = storage.len() / slot_size;

        Ok(Self {
            base: storage.as_mut_ptr(),
            len: storage.len(),
            slot_size,
            alignment,
            slot_count,
            used: Cell::new(0),
            live_lo: Cell::new(0),
            live_hi: Cell::new(0),
            marker: PhantomData,
        })
    }

    pub fn slot_size(&self) -> usize {
        self.slot_size
    }

    pub fn alignment(&self) -> usize {
        self.alignment
    }

    pub fn capacity(&self) -> usize {
        self.slot_count
    }

    pub fn used(&self) -> usize {
        self.used.get()
    }

    pub fn remaining(&self) -> usize {
        self.slot_count.saturating_sub(self.used())
    }

    pub fn offset_of(&self, index: usize) -> Option<usize> {
        if index >= self.slot_count {
            return None;
        }

        index.checked_mul(self.slot_size)
    }

    pub fn handle(&self, index: usize) -> Option<SlotHandle> {
        Some(SlotHandle {
            index,
            offset: self.offset_of(index)?,
        })
    }

    pub fn acquire(&self) -> Result<SlotHandle, CarveError> {
        if self.used() >= self.slot_count {
            return Err(CarveError::OutOfMemory);
        }

        let index = self.used();

        let handle = self.handle(index).ok_or(CarveError::Overflow)?;

        self.used.set(index + 1);

        Ok(handle)
    }

    pub fn carve_slot(&self) -> Result<Carve<'_>, CarveError> {
        let handle = self.acquire()?;

        self.carve_handle(handle)
    }

    pub fn carve_handle(&self, handle: SlotHandle) -> Result<Carve<'_>, CarveError> {
        let index = self.can_carve(handle)?;

        let slot_size = self.slot_size;
        let alignment = self.alignment;

        let slot = unsafe { self.slot_ptr(index) }
            .map(|ptr| unsafe { slice::from_raw_parts_mut(ptr, self.slot_size) })
            .ok_or(CarveError::OutOfMemory)?;

        let mut carve: Carve<'_> = Carve::for_bytes(
            slot_size,
            alignment,
            CarveKind::From(FromCarve::Slot {
                slot_size,
                count: 1,
            }),
        )?;

        carve_split(slot, &mut carve)?;

        self.mark_live(index);

        Ok(carve.with_region(CarveRegion::Slot { index }))
    }

    pub fn get_mut(&mut self, handle: SlotHandle) -> Option<&mut [u8]> {
        let index = self.validate(handle).ok()?;

        if self.is_live(index) {
            return None;
        }

        unsafe { self.slot_ptr(index) }
            .map(|ptr| unsafe { slice::from_raw_parts_mut(ptr, self.slot_size) })
    }

    fn can_carve(&self, handle: SlotHandle) -> Result<usize, CarveError> {
        let index = self.validate(handle)?;

        if self.used() == 0 || index + 1 != self.used() {
            return Err(CarveError::SizeMismatch);
        }

        if self.is_live(index) {
            return Err(CarveError::SizeMismatch);
        }

        Ok(index)
    }

    fn can_release(&self, handle: SlotHandle) -> Result<usize, CarveError> {
        let index = self.validate(handle)?;

        if !self.is_live(index) || index + 1 != self.live_hi.get() {
            return Err(CarveError::SizeMismatch);
        }

        Ok(index)
    }

    fn is_live(&self, index: usize) -> bool {
        self.live_lo.get() <= index && index < self.live_hi.get()
    }

    fn mark_live(&self, index: usize) {
        if self.live_lo.get() == self.live_hi.get() {
            self.live_lo.set(index);
        }

        self.live_hi.set(index + 1);
    }

    fn unmark_live(&self, index: usize) {
        self.live_hi.set(index);
    }

    fn validate(&self, handle: SlotHandle) -> Result<usize, CarveError> {
        let expected = self.handle(handle.index).ok_or(CarveError::OutOfMemory)?;

        if expected.offset != handle.offset {
            return Err(CarveError::SizeMismatch);
        }

        Ok(handle.index)
    }

    pub fn release(&mut self, handle: SlotHandle) -> Result<(), CarveError> {
        let index = self.can_release(handle)?;

        self.unmark_live(index);

        self.used.set(index);

        Ok(())
    }

    #[inline]
    unsafe fn slot_ptr(&self, index: usize) -> Option<*mut u8> {
        let offset = self.offset_of(index)?;

        let end = offset.checked_add(self.slot_size)?;

        if end > self.len {
            return None;
        }

        Some(unsafe { self.base.add(offset) })
    }
}
