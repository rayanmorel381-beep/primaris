use core::alloc::{GlobalAlloc, Layout};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GateAllocError {
    Disabled,
    InvalidLayout,
    AllocationFailed,
}

pub struct GateAlloc<A> {
    allocator: A,
    enabled: bool,
}

impl<A> GateAlloc<A> {
    pub const fn new(allocator: A, enabled: bool) -> Self {
        Self { allocator, enabled }
    }

    pub const fn disabled(allocator: A) -> Self {
        Self {
            allocator,
            enabled: false,
        }
    }

    pub const fn enabled(&self) -> bool {
        self.enabled
    }

    pub fn allocate(&self, size: usize, alignment: usize) -> Result<*mut u8, GateAllocError>
    where
        A: GlobalAlloc,
    {
        if !self.enabled {
            return Err(GateAllocError::Disabled);
        }

        if size == 0 {
            return Err(GateAllocError::InvalidLayout);
        }

        let layout =
            Layout::from_size_align(size, alignment).map_err(|_| GateAllocError::InvalidLayout)?;

        let ptr = unsafe { self.allocator.alloc(layout) };

        if ptr.is_null() {
            return Err(GateAllocError::AllocationFailed);
        }

        Ok(ptr)
    }

    /// # Safety
    /// When the gate is enabled and the layout is valid, `ptr` must denote a live
    /// allocation made by this allocator with exactly the supplied size and alignment.
    /// It must not have been freed, and no access to the region may occur after
    /// deallocation. The allocator and layout must satisfy `GlobalAlloc` requirements.
    pub unsafe fn deallocate(
        &self,
        ptr: *mut u8,
        size: usize,
        alignment: usize,
    ) -> Result<(), GateAllocError>
    where
        A: GlobalAlloc,
    {
        if !self.enabled {
            return Err(GateAllocError::Disabled);
        }

        let layout =
            Layout::from_size_align(size, alignment).map_err(|_| GateAllocError::InvalidLayout)?;

        self.allocator.dealloc(ptr, layout);

        Ok(())
    }
}
