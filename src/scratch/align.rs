pub const fn is_aligned(address: usize, alignment: usize) -> bool {
    if alignment == 0 || !alignment.is_power_of_two() {
        return false;
    }

    address & (alignment - 1) == 0
}

pub const fn align_up(value: usize, alignment: usize) -> Option<usize> {
    if alignment == 0 || !alignment.is_power_of_two() {
        return None;
    }

    let mask = alignment - 1;

    match value.checked_add(mask) {
        Some(sum) => Some(sum & !mask),
        None => None,
    }
}

pub const fn align_down(value: usize, alignment: usize) -> Option<usize> {
    if alignment == 0 || !alignment.is_power_of_two() {
        return None;
    }

    Some(value & !(alignment - 1))
}

pub const fn align_of_size<T>() -> usize {
    core::mem::align_of::<T>()
}
