pub struct BlockMap<'a> {
    words: &'a mut [u64],
    blocks: usize,
    occupied: usize,
}
impl<'a> BlockMap<'a> {
    pub fn new(words: &'a mut [u64], blocks: usize) -> Option<Self> {
        if blocks == 0 || words.len() < blocks.div_ceil(64) {
            return None;
        }
        words.fill(0);
        Some(Self {
            words,
            blocks,
            occupied: 0,
        })
    }
    pub fn capacity(&self) -> usize {
        self.blocks
    }
    pub fn available(&self) -> usize {
        self.blocks - self.occupied
    }
    pub fn contains(&self, start: usize, count: usize) -> bool {
        count != 0 && start < self.blocks && count <= self.blocks - start
    }
    pub fn occupied(&self, block: usize) -> Option<bool> {
        (block < self.blocks).then(|| self.words[block / 64] & (1 << (block % 64)) != 0)
    }
    pub fn claim(&mut self, start: usize, count: usize) -> bool {
        if !self.contains(start, count)
            || (start..start + count).any(|b| self.occupied(b) != Some(false))
        {
            return false;
        }
        for block in start..start + count {
            self.words[block / 64] |= 1 << (block % 64);
        }
        self.occupied += count;
        true
    }
    pub fn release(&mut self, start: usize, count: usize) -> bool {
        if !self.contains(start, count)
            || (start..start + count).any(|b| self.occupied(b) != Some(true))
        {
            return false;
        }
        for block in start..start + count {
            self.words[block / 64] &= !(1 << (block % 64));
        }
        self.occupied -= count;
        true
    }
    pub fn allocate(
        &mut self,
        count: usize,
        alignment: usize,
        first: usize,
        end: usize,
    ) -> Option<usize> {
        if count == 0 || !alignment.is_power_of_two() || first >= end || end > self.blocks {
            return None;
        }
        let start = first.checked_add(alignment - 1)? & !(alignment - 1);
        self.allocate_from(count, alignment, start, end)
    }
    pub fn allocate_from(
        &mut self,
        count: usize,
        stride: usize,
        first: usize,
        end: usize,
    ) -> Option<usize> {
        if count == 0 || !stride.is_power_of_two() || first >= end || end > self.blocks {
            return None;
        }
        let mut start = first;
        while start < end && count <= end - start {
            if let Some(block) = (start..start + count).find(|&b| self.occupied(b) != Some(false)) {
                start =
                    first.checked_add((block - first + 1).div_ceil(stride).checked_mul(stride)?)?;
            } else {
                return self.claim(start, count).then_some(start);
            }
        }
        None
    }
    pub fn largest_free(&self) -> usize {
        let mut largest = 0;
        let mut run = 0;
        for block in 0..self.blocks {
            if self.occupied(block) == Some(false) {
                run += 1;
                largest = largest.max(run);
            } else {
                run = 0;
            }
        }
        largest
    }
}
