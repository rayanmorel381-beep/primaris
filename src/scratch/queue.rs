#[derive(Clone)]
pub struct BoundedQueue<T: Copy, const N: usize> {
    values: [Option<T>; N],
    head: usize,
    length: usize,
}
impl<T: Copy, const N: usize> BoundedQueue<T, N> {
    pub const fn new() -> Self {
        Self {
            values: [None; N],
            head: 0,
            length: 0,
        }
    }
    pub const fn capacity(&self) -> usize {
        N
    }
    pub fn len(&self) -> usize {
        self.length
    }
    pub fn is_empty(&self) -> bool {
        self.length == 0
    }
    pub fn get(&self, index: usize) -> Option<&T> {
        if index >= self.length {
            return None;
        }
        self.values[(self.head + index) % N].as_ref()
    }
    pub fn push(&mut self, value: T) -> Result<(), T> {
        if self.length == N {
            return Err(value);
        }
        self.values[(self.head + self.length) % N] = Some(value);
        self.length += 1;
        Ok(())
    }
    pub fn pop(&mut self) -> Option<T> {
        if self.length == 0 {
            return None;
        }
        let value = self.values[self.head].take();
        self.head = (self.head + 1) % N;
        self.length -= 1;
        value
    }
    pub fn insert(&mut self, index: usize, value: T) -> Result<(), T> {
        if self.length == N || index > self.length {
            return Err(value);
        }
        for i in (index..self.length).rev() {
            self.values[(self.head + i + 1) % N] = self.values[(self.head + i) % N];
        }
        self.values[(self.head + index) % N] = Some(value);
        self.length += 1;
        Ok(())
    }
    pub fn clear(&mut self) {
        while self.pop().is_some() {}
    }
    pub fn remove(&mut self, index: usize) -> Option<T> {
        if index >= self.length {
            return None;
        }
        let removed = self.values[(self.head + index) % N].take();
        for i in index + 1..self.length {
            self.values[(self.head + i - 1) % N] = self.values[(self.head + i) % N];
        }
        self.values[(self.head + self.length - 1) % N] = None;
        self.length -= 1;
        removed
    }
}
impl<T: Copy, const N: usize> Default for BoundedQueue<T, N> {
    fn default() -> Self {
        Self::new()
    }
}
