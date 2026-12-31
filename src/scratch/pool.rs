use crate::scratch::arena::{Scratch, ScratchMark};
use crate::scratch::carve::{Carve, CarveError, CarveKind, CarveRegion, FromCarve};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PoolMark {
    pub mark: ScratchMark,
    pub class: usize,
}

pub struct Pool<'a> {
    arena: Scratch<'a>,
    classes: &'a [usize],
    default_alignment: usize,
    last_class: Option<usize>,
}

impl<'a> Pool<'a> {
    pub fn new(storage: &'a mut [u8], classes: &'a [usize]) -> Result<Self, CarveError> {
        if !classes_are_ascending(classes) {
            return Err(CarveError::MisorderedClasses);
        }

        Ok(Self {
            arena: Scratch::new(storage),
            classes,
            default_alignment: 1,
            last_class: None,
        })
    }

    pub fn with_alignment(
        storage: &'a mut [u8],
        classes: &'a [usize],
        alignment: usize,
    ) -> Result<Self, CarveError> {
        let mut pool = Self::new(storage, classes)?;

        pool.default_alignment = if alignment == 0 || !alignment.is_power_of_two() {
            1
        } else {
            alignment
        };

        Ok(pool)
    }

    pub fn capacity(&self) -> usize {
        self.arena.capacity()
    }

    pub fn used(&self) -> usize {
        self.arena.used()
    }

    pub fn remaining(&self) -> usize {
        self.arena.remaining()
    }

    pub fn alignment(&self) -> usize {
        self.default_alignment
    }

    pub fn classes(&self) -> &'a [usize] {
        self.classes
    }

    pub fn capacity_class(&self, required: usize) -> Option<usize> {
        self.classes
            .iter()
            .position(|&capacity| capacity != 0 && capacity >= required)
    }

    pub fn class_capacity(&self, class: usize) -> Option<usize> {
        self.classes.get(class).copied()
    }

    pub fn mark(&self) -> Option<PoolMark> {
        self.last_class.map(|class| PoolMark {
            mark: self.arena.mark(),
            class,
        })
    }

    pub fn plan<T>(&self, len: usize) -> Result<Carve<'a>, CarveError> {
        let bytes = len
            .checked_mul(core::mem::size_of::<T>())
            .ok_or(CarveError::Overflow)?;

        self.plan_bytes(bytes, core::mem::align_of::<T>())
    }

    pub fn plan_bytes(&self, required: usize, alignment: usize) -> Result<Carve<'a>, CarveError> {
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(CarveError::InvalidAlignment);
        }

        let class = self
            .capacity_class(required)
            .ok_or(CarveError::EmptyClasses)?;

        let capacity = self.classes[class];

        let carve = Carve::for_bytes(
            capacity,
            alignment,
            CarveKind::From(FromCarve::Bytes {
                size: capacity,
                alignment,
            }),
        )?;

        Ok(carve.with_region(CarveRegion::Pool { class }))
    }

    pub fn carve_bytes(
        &mut self,
        required: usize,
        alignment: usize,
    ) -> Result<Carve<'a>, CarveError> {
        let mut carve = self.plan_bytes(required, alignment)?;

        self.arena.carve_apply(&mut carve)?;

        self.last_class = Some(match carve.region {
            CarveRegion::Pool { class } => class,
            _ => 0,
        });

        Ok(carve)
    }

    pub fn carve_class(&mut self, class: usize) -> Result<Carve<'a>, CarveError> {
        let capacity = self
            .class_capacity(class)
            .filter(|&capacity| capacity != 0)
            .ok_or(CarveError::EmptyClasses)?;

        let alignment = self.default_alignment;

        let mut carve = Carve::for_bytes(
            capacity,
            alignment,
            CarveKind::From(FromCarve::Bytes {
                size: capacity,
                alignment,
            }),
        )?
        .with_region(CarveRegion::Pool { class });

        self.arena.carve_apply(&mut carve)?;

        self.last_class = Some(class);

        Ok(carve)
    }

    #[inline]
    pub fn carve<T>(&mut self, len: usize) -> Result<&'a mut [T], CarveError> {
        let mut carve = self.plan::<T>(len)?;

        self.arena.carve_apply(&mut carve)?;

        self.last_class = Some(match carve.region {
            CarveRegion::Pool { class } => class,
            _ => 0,
        });

        let ptr = carve.as_mut_ptr();

        Ok(unsafe { core::slice::from_raw_parts_mut(ptr as *mut T, len) })
    }

    /// # Safety
    /// `mark` must have been obtained from this pool and remain a valid allocation
    /// boundary. No live reference or pointer may access any bytes reclaimed by
    /// the release; marks invalidated by reclamation must not be reused.
    pub unsafe fn release(&mut self, mark: PoolMark) -> Result<(), CarveError> {
        self.last_class = Some(mark.class);

        self.arena.release(mark.mark)
    }

    /// # Safety
    /// No live references or pointers may access any previously carved storage
    /// after resetting the arena. All previous allocation marks become invalid.
    pub unsafe fn reset(&mut self) {
        self.arena.reset();
        self.last_class = None;
    }
}

fn classes_are_ascending(classes: &[usize]) -> bool {
    classes.windows(2).all(|pair| pair[0] < pair[1])
}
