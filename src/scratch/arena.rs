use core::slice;

use crate::scratch::carve::{
    carve_span, check_split, Carve, CarveError, CarveKind, CarveState, FromCarve, ReuseCarve,
};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ScratchMark {
    cursor: usize,
}

pub struct Scratch<'a> {
    storage: &'a mut [u8],
    base: *mut u8,
    total: usize,
    cursor: usize,
}

impl<'a> Scratch<'a> {
    pub fn new(storage: &'a mut [u8]) -> Self {
        Self {
            base: storage.as_mut_ptr(),
            total: storage.len(),
            storage,
            cursor: 0,
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.total
    }

    #[inline]
    pub fn used(&self) -> usize {
        self.cursor
    }

    #[inline]
    pub fn remaining(&self) -> usize {
        self.storage.len()
    }

    pub fn mark(&self) -> ScratchMark {
        ScratchMark {
            cursor: self.cursor,
        }
    }

    pub fn carve_apply(&mut self, req: &mut Carve<'a>) -> Result<(), CarveError> {
        if req.state != CarveState::Planned {
            return Err(CarveError::SizeMismatch);
        }

        let (len, addr) = {
            let s = &*self.storage;
            (s.len(), s.as_ptr() as usize)
        };

        let span = check_split(req, len, addr)?;

        let storage = core::mem::take(&mut self.storage);
        let rest = carve_span(storage, span, req);

        req.offset += self.cursor;

        self.cursor = req.offset + req.len();
        self.storage = rest.after;

        Ok(())
    }

    pub fn carve_bytes(
        &mut self,
        size: usize,
        alignment: usize,
    ) -> Result<&'a mut [u8], CarveError> {
        let mut carve = Carve::for_bytes(
            size,
            alignment,
            CarveKind::From(FromCarve::Bytes { size, alignment }),
        )?;

        self.carve_apply(&mut carve)?;

        Ok(carve.data)
    }

    pub fn carve_align(
        &mut self,
        size: usize,
        alignment: usize,
    ) -> Result<&'a mut [u8], CarveError> {
        self.carve_bytes(size, alignment)
    }

    #[inline]
    pub fn carve<T>(&mut self, len: usize) -> Result<&'a mut [T], CarveError> {
        let size = core::mem::size_of::<T>()
            .checked_mul(len)
            .ok_or(CarveError::Overflow)?;

        let alignment = core::mem::align_of::<T>();

        let mut carve = Carve::for_bytes(
            size,
            alignment,
            CarveKind::From(FromCarve::Typed {
                count: len,
                alignment,
            }),
        )?;

        self.carve_apply(&mut carve)?;

        let ptr = carve.as_mut_ptr();

        Ok(unsafe { slice::from_raw_parts_mut(ptr as *mut T, len) })
    }

    /// # Safety
    /// `req` must describe a carved allocation from this arena with valid offsets
    /// and a valid reclamation boundary for its reuse kind. No other live reference
    /// or pointer may access the reclaimed bytes, including allocations after that
    /// boundary. The request must not be used to access its released region again.
    pub unsafe fn reuse(&mut self, req: &mut Carve<'_>) -> Result<&mut [u8], CarveError> {
        let reuse = req.reuse_kind().ok_or(CarveError::SizeMismatch)?;

        req.validate()?;

        if !req.is_carved() {
            return Err(CarveError::SizeMismatch);
        }

        let reclaimed = match reuse {
            ReuseCarve::Marked(bytes) => {
                if bytes == 0 || bytes > self.cursor {
                    return Err(CarveError::SizeMismatch);
                }

                self.cursor = bytes;

                unsafe { self.rebuild() }
            }

            ReuseCarve::Last => {
                if req.offset > self.cursor {
                    return Err(CarveError::SizeMismatch);
                }

                self.cursor = req.offset;

                unsafe { self.rebuild() }
            }

            ReuseCarve::Reset => {
                self.cursor = 0;

                unsafe { self.rebuild() }
            }
        };

        req.data = &mut [];
        req.state = CarveState::Released;

        Ok(reclaimed)
    }

    unsafe fn rebuild(&mut self) -> &mut [u8] {
        let start = self.base.add(self.cursor);

        self.storage = slice::from_raw_parts_mut(start, self.total - self.cursor);

        self.storage
    }

    #[inline]
    pub fn available(&self) -> &[u8] {
        self.storage
    }

    pub fn available_mut(&mut self) -> &mut [u8] {
        self.storage
    }

    /// # Safety
    /// `mark` must belong to this arena and identify a valid allocation boundary.
    /// No live references or pointers may access storage reclaimed by the release.
    pub unsafe fn release(&mut self, mark: ScratchMark) -> Result<(), CarveError> {
        if mark.cursor > self.cursor {
            return Err(CarveError::SizeMismatch);
        }

        self.cursor = mark.cursor;

        self.rebuild();

        Ok(())
    }

    /// # Safety
    /// No live references or pointers may access any previously carved storage
    /// after resetting the arena. All previous allocation marks become invalid.
    pub unsafe fn reset(&mut self) {
        self.cursor = 0;

        self.rebuild();
    }
}
