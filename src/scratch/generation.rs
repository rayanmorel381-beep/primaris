#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GenerationKey {
    pub index: u16,
    pub generation: u16,
}
struct Entry<T> {
    generation: u16,
    value: Option<T>,
}
pub struct GenerationPool<T, const N: usize> {
    entries: [Entry<T>; N],
    length: usize,
}
impl<T, const N: usize> GenerationPool<T, N> {
    pub const fn new() -> Self {
        assert!(N <= u16::MAX as usize);
        Self {
            entries: [const {
                Entry {
                    generation: 1,
                    value: None,
                }
            }; N],
            length: 0,
        }
    }
    pub fn len(&self) -> usize {
        self.length
    }
    pub fn is_empty(&self) -> bool {
        self.length == 0
    }
    pub fn available(&self) -> usize {
        self.entries
            .iter()
            .filter(|e| e.value.is_none() && e.generation != 0)
            .count()
    }
    pub fn insert(&mut self, value: T) -> Result<GenerationKey, T> {
        let Some((index, entry)) = self
            .entries
            .iter_mut()
            .enumerate()
            .find(|(_, e)| e.value.is_none() && e.generation != 0)
        else {
            return Err(value);
        };
        entry.value = Some(value);
        self.length += 1;
        Ok(GenerationKey {
            index: index as u16,
            generation: entry.generation,
        })
    }
    pub fn get(&self, key: GenerationKey) -> Option<&T> {
        let entry = self.entries.get(key.index as usize)?;
        if entry.generation != key.generation {
            return None;
        }
        entry.value.as_ref()
    }
    pub fn get_mut(&mut self, key: GenerationKey) -> Option<&mut T> {
        let entry = self.entries.get_mut(key.index as usize)?;
        if entry.generation != key.generation {
            return None;
        }
        entry.value.as_mut()
    }
    pub fn remove(&mut self, key: GenerationKey) -> Option<T> {
        let entry = self.entries.get_mut(key.index as usize)?;
        if entry.generation != key.generation {
            return None;
        }
        let value = entry.value.take()?;
        entry.generation = entry.generation.checked_add(1).unwrap_or(0);
        self.length -= 1;
        Some(value)
    }
    pub fn erase(&mut self, key: GenerationKey) -> bool {
        let Some(entry) = self.entries.get_mut(key.index as usize) else {
            return false;
        };
        if entry.generation != key.generation || entry.value.is_none() {
            return false;
        }
        entry.value = None;
        entry.generation = entry.generation.checked_add(1).unwrap_or(0);
        self.length -= 1;
        true
    }
    pub fn iter(&self) -> impl Iterator<Item = (GenerationKey, &T)> {
        self.entries
            .iter()
            .enumerate()
            .filter_map(|(index, entry)| {
                entry.value.as_ref().map(|value| {
                    (
                        GenerationKey {
                            index: index as u16,
                            generation: entry.generation,
                        },
                        value,
                    )
                })
            })
    }
}
impl<T, const N: usize> Default for GenerationPool<T, N> {
    fn default() -> Self {
        Self::new()
    }
}
