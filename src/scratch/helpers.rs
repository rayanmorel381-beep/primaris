use core::alloc::{GlobalAlloc, Layout};
use core::ptr::null_mut;

use crate::scratch::align::{align_down, align_of_size, is_aligned};
use crate::scratch::arena::{Scratch, ScratchMark};
use crate::scratch::carve::{
    alignment_of, carve_from, carve_required, carve_split, plan_bytes as plan_carve_bytes,
    required_of, Carve, CarveError, CarveKind, FromCarve, RequiredBytes, ReuseCarve, Shape,
    SplitCarve,
};
use crate::scratch::descriptor::{DescSizes, ScratchDesc};
use crate::scratch::frame::{Frame, FrameState};
use crate::scratch::galloc::GateAlloc;
use crate::scratch::layout::ArenaLayout;
use crate::scratch::logbuf::LoggerBuffer;
use crate::scratch::mut_ptr::{SyncMutPtr, SyncSlice};
use crate::scratch::pool::Pool;
use crate::scratch::slot::SlotArena;
use crate::scratch::typed::Buf;

struct NopAllocator;

unsafe impl GlobalAlloc for NopAllocator {
    unsafe fn alloc(&self, _layout: Layout) -> *mut u8 {
        null_mut()
    }

    unsafe fn dealloc(&self, _ptr: *mut u8, _layout: Layout) {}
}

pub type PoolCarveReport = (usize, usize, usize, usize, usize, usize, usize);

pub struct ScratchArena<'a> {
    arena: Scratch<'a>,
}

impl<'a> ScratchArena<'a> {
    pub fn new(storage: &'a mut [u8]) -> Self {
        Self::from_arena(Scratch::new(storage))
    }

    pub fn from_arena(arena: Scratch<'a>) -> Self {
        Self { arena }
    }

    pub fn arena(&self) -> &Scratch<'a> {
        &self.arena
    }

    pub fn arena_mut(&mut self) -> &mut Scratch<'a> {
        &mut self.arena
    }

    pub fn capacity(&self) -> usize {
        self.arena().capacity()
    }

    pub fn used(&self) -> usize {
        self.arena().used()
    }

    pub fn remaining(&self) -> usize {
        self.arena().remaining()
    }

    pub fn mark(&self) -> ScratchMark {
        self.arena().mark()
    }

    pub fn carve_bytes(
        &mut self,
        size: usize,
        alignment: usize,
    ) -> Result<&'a mut [u8], CarveError> {
        self.arena_mut().carve_align(size, alignment)
    }

    pub fn carve<T>(&mut self, len: usize) -> Result<&'a mut [T], CarveError> {
        self.arena_mut().carve::<T>(len)
    }

    pub fn carve_apply(&mut self, req: &mut Carve<'a>) -> Result<(), CarveError> {
        self.arena_mut().carve_apply(req)
    }

    pub fn buf<T>(&mut self, len: usize) -> Result<Buf<'a, T>, CarveError> {
        Buf::from_carve(self.carve_typed::<T>(len)?)
    }

    pub fn carve_typed<T>(&mut self, len: usize) -> Result<Carve<'a>, CarveError> {
        let mut carve = Carve::for_type::<T>(
            len,
            CarveKind::From(FromCarve::Typed {
                count: len,
                alignment: align_of_size::<T>(),
            }),
        )?;

        debug_assert!(carve.is_planned());

        let region = self.arena_mut().carve_bytes(
            core::mem::size_of::<T>()
                .checked_mul(len)
                .ok_or(CarveError::Overflow)?,
            align_of_size::<T>(),
        )?;

        let carved = carve_from::<T>(region, &mut carve)?;

        debug_assert_eq!(carved, len);
        debug_assert!(carve.is_valid_layout::<T>());
        debug_assert_eq!(carve.bytes().len(), carved * core::mem::size_of::<T>());
        debug_assert!(carve.shape().is_empty());

        Ok(carve)
    }

    pub fn desc<T: 'a>(&mut self, sizes: &DescSizes) -> Result<ScratchDesc<'a, T>, CarveError> {
        let _footprint = self.footprint::<T>(sizes)?;

        let alignment = align_of_size::<T>();

        let address = self.arena_mut().available_mut().as_ptr() as usize;

        if align_down(address, alignment) != Some(address) || !is_aligned(address, alignment) {
            return Err(CarveError::Misaligned);
        }

        ScratchDesc::carve(self.arena_mut(), sizes)
    }

    pub fn footprint<T>(&self, sizes: &DescSizes) -> Result<usize, CarveError> {
        let plan: [Carve<'_>; 8] = [
            self.plan_one::<T>(sizes.state)?,
            self.plan_one::<T>(sizes.input)?,
            self.plan_one::<T>(sizes.output)?,
            self.plan_one::<T>(sizes.weights)?,
            self.plan_one::<T>(sizes.bias)?,
            self.plan_one::<T>(sizes.gradient)?,
            self.plan_one::<T>(sizes.memory)?,
            self.plan_one::<T>(sizes.aux)?,
        ];

        let total = plan_carve_bytes(&plan).ok_or(CarveError::Overflow)?;

        let mut regions = plan.into_iter();

        let mut joined = regions.next().ok_or(CarveError::Overflow)?;

        for region in regions {
            joined = joined.extend(region)?;
        }

        debug_assert_eq!(total, joined.required());

        Ok(total)
    }

    pub fn split_take<T>(&mut self, len: usize) -> Result<(usize, usize, usize), CarveError> {
        let mut req = Carve::for_type::<T>(
            len,
            CarveKind::From(FromCarve::Typed {
                count: len,
                alignment: align_of_size::<T>(),
            }),
        )?;

        let region = self.arena_mut().carve_bytes(
            core::mem::size_of::<T>()
                .checked_mul(len)
                .ok_or(CarveError::Overflow)?,
            align_of_size::<T>(),
        )?;

        let rest = carve_split(region, &mut req)?;

        let skipped = rest.skipped.len();
        let after = rest.after.len();
        let carved = req.len();

        Ok((skipped, after, carved))
    }

    pub fn divest_typed<T>(&mut self, len: usize) -> Result<usize, CarveError> {
        let mut carve = self.carve_typed::<T>(len)?;

        let payload = carve.bytes().len();

        carve.release();

        let _released = carve.is_released();

        let emptied = carve.bytes_mut().len();

        Ok(payload + emptied)
    }

    fn plan_one<T>(&self, count: usize) -> Result<Carve<'_>, CarveError> {
        Carve::for_type::<T>(
            count,
            CarveKind::From(FromCarve::Typed {
                count,
                alignment: align_of_size::<T>(),
            }),
        )
    }

    pub fn needed<T>(&self, len: usize) -> Result<usize, CarveError> {
        let carve = Carve::for_type::<T>(
            len,
            CarveKind::From(FromCarve::Typed {
                count: len,
                alignment: align_of_size::<T>(),
            }),
        )?;

        let required = carve_required(&carve);

        debug_assert_eq!(required.alignment(), alignment_of(&carve));

        Ok(required.bytes())
    }

    pub fn matrix_footprint<T>(&self, rows: usize, cols: usize) -> Result<usize, CarveError> {
        self.shaped_footprint::<T>(Shape::for_matrix(rows, cols))
    }

    pub fn vector_footprint<T>(&self, len: usize) -> Result<usize, CarveError> {
        self.shaped_footprint::<T>(Shape::for_vector(len))
    }

    fn shaped_footprint<T>(&self, shape: Shape) -> Result<usize, CarveError> {
        if shape.is_empty() {
            return Err(CarveError::SizeMismatch);
        }

        let count = shape.count()?;

        let carve = Carve::for_shape::<T>(
            shape,
            CarveKind::From(FromCarve::Typed {
                count,
                alignment: align_of_size::<T>(),
            }),
        )?;

        Ok(carve_required(&carve).bytes())
    }

    pub fn slice_footprint<T>(&self, slice: &[T]) -> Result<usize, CarveError> {
        let carve = Carve::for_slice::<T>(
            slice,
            CarveKind::From(FromCarve::Slice { len: slice.len() }),
        )?;

        Ok(carve_required(&carve).bytes())
    }

    pub fn split_scan(&self, at: usize, tail: usize, middle: usize) -> Result<usize, CarveError> {
        let at_req = Carve::new(CarveKind::Split(SplitCarve::At(at)), RequiredBytes::zero());
        let head_req = Carve::new(
            CarveKind::Split(SplitCarve::Head(at)),
            RequiredBytes::zero(),
        );
        let tail_req = Carve::new(
            CarveKind::Split(SplitCarve::Tail(tail)),
            RequiredBytes::zero(),
        );
        let middle_req = Carve::new(
            CarveKind::Split(SplitCarve::Middle { at, len: middle }),
            RequiredBytes::zero(),
        );

        middle_req.validate()?;

        Ok([
            required_of(&at_req),
            required_of(&head_req),
            required_of(&tail_req),
            required_of(&middle_req),
        ]
        .iter()
        .sum())
    }

    pub fn layout_scan(
        &self,
        stack: usize,
        heap: usize,
        slot_size: usize,
        alignment: usize,
    ) -> Result<(usize, usize, usize, usize), CarveError> {
        let layout = ArenaLayout::new(stack, heap, slot_size, alignment)?;

        let stack_end = layout.stack.region.end().ok_or(CarveError::Overflow)?;
        let heap_end = layout.heap.region.end().ok_or(CarveError::Overflow)?;

        let _stack = layout.plan_stack(1, alignment)?;
        let _heap = layout.plan_heap(1, alignment)?;
        let _slot = layout.plan_slot(1, alignment)?;

        let first = layout.slot(0, slot_size, alignment)?;
        let _first_end = first
            .offset
            .checked_add(first.size)
            .ok_or(CarveError::Overflow)?;

        Ok((stack_end, heap_end, layout.slot_size, layout.total_bytes()))
    }

    /// # Safety
    /// The storage carved for `T` must contain valid initialized `T` values, including
    /// for zero-sized types. `len * size_of::<T>()` must be representable, and `classes`
    /// must remain valid and immutable while the pool is in use. No live aliases may
    /// access any reclaimed storage.
    pub unsafe fn pool_carve<T>(
        &mut self,
        classes: &'a [usize],
        len: usize,
    ) -> Result<PoolCarveReport, CarveError> {
        let alignment = align_of_size::<T>();

        let storage = self
            .arena_mut()
            .carve_bytes(len * core::mem::size_of::<T>(), alignment)?;

        let mut pool = Pool::with_alignment(storage, classes, alignment)?;

        let capacity = pool.capacity();
        let used_before = pool.used();
        let remaining_before = pool.remaining();
        let effective_alignment = pool.alignment();
        let class_table = pool.classes().len();

        let data = pool.carve::<T>(len)?;

        let mark = pool.mark().ok_or(CarveError::SizeMismatch)?;
        let class = mark.class;

        let class_capacity = pool.class_capacity(class).ok_or(CarveError::EmptyClasses)?;

        let bytes_written = {
            let carve = pool.carve_bytes(core::mem::size_of::<T>(), alignment)?;

            carve.len()
        };

        let class_written = {
            let carve = pool.carve_class(class)?;

            carve.len()
        };

        let written = data.len();

        pool.release(mark)?;

        pool.reset();

        Ok((
            capacity,
            used_before,
            remaining_before,
            effective_alignment,
            class_table,
            class_capacity,
            written + bytes_written + class_written,
        ))
    }

    pub fn slot_carve<T>(
        &mut self,
        slot_count: usize,
    ) -> Result<(usize, usize, usize, usize, usize), CarveError> {
        let slot_size = core::mem::size_of::<T>();
        let alignment = align_of_size::<T>();

        let storage = self
            .arena_mut()
            .carve_bytes(slot_size.saturating_mul(slot_count), alignment)?;

        let mut arena = SlotArena::new(storage, slot_size, alignment)?;

        let capacity = arena.capacity();
        let slot_bytes = arena.slot_size();
        let alignment_of_slot = arena.alignment();

        let first = arena.acquire()?;
        let _second = arena.acquire()?;

        let first_len = {
            let carve = arena.carve_handle(first)?;

            carve.data.len()
        };

        let carve_slot = arena.carve_slot()?;
        let second_len = carve_slot.data.len();

        let third = arena.handle(2).ok_or(CarveError::OutOfMemory)?;

        let used = arena.used();
        let remaining = arena.remaining();

        let carved_len = first_len + second_len;

        arena.release(third)?;

        let released_len = {
            let slot = arena.get_mut(third).ok_or(CarveError::SizeMismatch)?;

            slot.len()
        };

        Ok((
            capacity,
            slot_bytes,
            alignment_of_slot,
            remaining,
            used + carved_len + released_len,
        ))
    }

    pub fn log_bytes(
        &mut self,
        capacity: usize,
        bytes: &[u8],
    ) -> Result<(usize, usize), CarveError> {
        let mut carve = Carve::uncarved(
            CarveKind::From(FromCarve::Bytes {
                size: capacity,
                alignment: 1,
            }),
            RequiredBytes::new(capacity, 1)?,
        );

        self.carve_apply(&mut carve)?;

        let mut carve_log = LoggerBuffer::from_carve(carve)?;

        let _capacity = carve_log.capacity();
        let _empty = carve_log.is_empty();

        let written = carve_log.write_bytes(bytes);

        let dropped = carve_log.dropped();

        let _len = carve_log.len();

        carve_log.clear();

        let buffer = self.arena_mut().carve_bytes(capacity, 1)?;

        let mut log = LoggerBuffer::new(buffer);

        let direct_written = log.write_bytes(bytes);

        let direct_dropped = log.dropped();

        if log.as_bytes().is_empty() {
            let _ = log.write_fmt(core::format_args!("{}", direct_written));
        }

        Ok((written + direct_written, dropped + direct_dropped))
    }

    pub fn gate_closed(&self) -> bool {
        !GateAlloc::disabled(NopAllocator).enabled()
    }

    /// # Safety
    /// This implementation uses a disabled allocation gate and imposes no extra
    /// requirements on the caller; no returned pointer can be dereferenced or freed.
    pub unsafe fn allocation_test(&self, size: usize, alignment: usize) -> (Option<usize>, bool) {
        let gate = GateAlloc::new(NopAllocator, false);

        let allocated = match gate.allocate(size, alignment) {
            Ok(ptr) => Some(unsafe {
                let _ = gate.deallocate(ptr, size, alignment);
                size
            }),
            Err(_) => None,
        };

        let deallocation_gated = !gate.enabled();

        (allocated, deallocation_gated)
    }

    /// # Safety
    /// `data` must contain at least one initialized element. The slice must remain
    /// exclusively accessible during the call, including through any raw aliases.
    pub unsafe fn front_back<T: Copy>(&mut self, data: &'a mut [T]) -> (T, T) {
        let mut pointer = SyncMutPtr::new(data.as_mut_ptr());

        pointer.set(data.as_mut_ptr());

        let first_owned = *unsafe { pointer.as_mut() };

        let mut shared = SyncSlice::new(pointer.get(), data.len());

        let count = shared.len();
        let _empty = shared.is_empty();

        shared.set(pointer.get(), count);

        let whole = unsafe { shared.as_slice() };

        let first = whole.first().copied().unwrap_or(first_owned);
        let last = whole.last().copied().unwrap_or(first_owned);

        let _ = unsafe { shared.as_mut_slice() };

        (first, last)
    }

    /// # Safety
    /// The carved storage must be valid for initialized values of `T`.
    /// `len * size_of::<T>()` must be representable. No live references or pointers
    /// may access the storage reclaimed when the frame is released.
    pub unsafe fn frame_carve<T: 'a>(
        &mut self,
        len: usize,
    ) -> Result<(ScratchMark, usize), CarveError> {
        let mut frame = Frame::new(self.arena_mut());

        let state = frame.state();
        let _alive = frame.is_alive();

        if state != FrameState::Alive {
            return Err(CarveError::SizeMismatch);
        }

        let mark = frame.mark();

        let _planned = frame.plan(len, align_of_size::<T>())?;
        let _planned_of = frame.plan_of::<T>(len)?;

        let data = frame.carve_of::<T>(len)?;

        let bytes = frame.carve_bytes(core::mem::size_of::<T>() * len, align_of_size::<T>())?;

        let n = data.len();

        let bits = bytes.len();

        frame.release()?;

        Ok((mark, n + bits))
    }

    /// # Safety
    /// `mark` must belong to this arena and identify a valid allocation boundary.
    /// No live references or pointers may access storage reclaimed by the release.
    pub unsafe fn release(&mut self, mark: ScratchMark) -> Result<(), CarveError> {
        self.arena_mut().release(mark)
    }

    /// # Safety
    /// `bytes` must identify a valid allocation boundary in this arena. No live
    /// references or pointers may access storage reclaimed at or above that boundary.
    pub unsafe fn reuse_marked(&mut self, bytes: usize) -> Result<usize, CarveError> {
        let mut req = Carve::reuse(ReuseCarve::Marked(bytes), Shape::new([1, 1, 1, 1, bytes]))?;

        self.arena_mut().carve_apply(&mut req)?;

        Ok(self.arena_mut().reuse(&mut req)?.len())
    }

    /// # Safety
    /// No live references or pointers may access any storage reclaimed by the last
    /// reuse operation or subsequently allocated from that region.
    pub unsafe fn reuse_last(&mut self) -> Result<usize, CarveError> {
        let mut req = Carve::reuse(ReuseCarve::Last, Shape::new([1, 1, 1, 1, 1]))?;

        self.arena_mut().carve_apply(&mut req)?;

        Ok(self.arena_mut().reuse(&mut req)?.len())
    }

    /// # Safety
    /// No live references or pointers may access any previously carved storage
    /// after resetting the arena. All previous allocation marks become invalid.
    pub unsafe fn reuse_reset(&mut self) -> Result<usize, CarveError> {
        let mut req = Carve::reuse(ReuseCarve::Reset, Shape::new([1, 1, 1, 1, 1]))?;

        if self.arena_mut().remaining() == 0 {
            self.arena_mut().reset();
            return Ok(0);
        }

        self.arena_mut().carve_apply(&mut req)?;

        Ok(self.arena_mut().reuse(&mut req)?.len())
    }

    /// # Safety
    /// No live references or pointers may access any previously carved storage
    /// after resetting the arena. All previous allocation marks become invalid.
    pub unsafe fn reset(&mut self) {
        self.arena_mut().reset();
    }
}
