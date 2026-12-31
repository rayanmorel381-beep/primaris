fn multiply(mut x: u8, mut y: u8) -> u8 {
    let mut result = 0;
    for _ in 0..8 {
        result ^= x & 0u8.wrapping_sub(y & 1);
        x = (x << 1) ^ (0x1b & 0u8.wrapping_sub(x >> 7));
        y >>= 1;
    }
    result
}
fn inverse(x: u8) -> u8 {
    let squared = multiply(x, x);
    let cubed = multiply(squared, x);
    let sixth = multiply(cubed, cubed);
    let twelfth = multiply(sixth, sixth);
    let mut power = multiply(twelfth, cubed);
    for _ in 0..4 {
        power = multiply(power, power);
    }
    multiply(power, multiply(twelfth, squared))
}
fn double(x: u8) -> u8 {
    (x << 1) ^ (0x1b & 0u8.wrapping_sub(x >> 7))
}
fn substitute(x: u8) -> u8 {
    let value = inverse(x);
    value
        ^ value.rotate_left(1)
        ^ value.rotate_left(2)
        ^ value.rotate_left(3)
        ^ value.rotate_left(4)
        ^ 0x63
}
pub struct Aes256 {
    rounds: [u32; 60],
}
impl Aes256 {
    pub fn new(key: &[u8; 32]) -> Self {
        let mut rounds = [0; 60];
        for (word, bytes) in rounds[..8].iter_mut().zip(key.as_chunks::<4>().0) {
            *word = u32::from_be_bytes(*bytes);
        }
        let mut constant = 1;
        for i in 8..60 {
            let mut word = rounds[i - 1];
            if i % 8 == 0 || i % 8 == 4 {
                if i % 8 == 0 {
                    word = word.rotate_left(8);
                }
                word = u32::from_be_bytes(word.to_be_bytes().map(substitute));
                if i % 8 == 0 {
                    word ^= u32::from(constant) << 24;
                    constant = multiply(constant, 2);
                }
            }
            rounds[i] = rounds[i - 8] ^ word;
        }
        Self { rounds }
    }
    fn add(&self, bytes: &mut [u8; 16], round: usize) {
        for (column, word) in bytes
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(&self.rounds[round * 4..round * 4 + 4])
        {
            for (byte, key) in column.iter_mut().zip(word.to_be_bytes()) {
                *byte ^= key;
            }
        }
    }
    fn mix(bytes: &mut [u8; 16], reverse: bool) {
        for column in bytes.as_chunks_mut::<4>().0 {
            if reverse {
                let even = double(double(column[0] ^ column[2]));
                let odd = double(double(column[1] ^ column[3]));
                column[0] ^= even;
                column[2] ^= even;
                column[1] ^= odd;
                column[3] ^= odd;
            }
            let previous = *column;
            let sum = previous.iter().fold(0, |a, b| a ^ b);
            for (row, byte) in column.iter_mut().enumerate() {
                *byte ^= sum ^ double(previous[row] ^ previous[(row + 1) & 3]);
            }
        }
    }
    fn shift(bytes: &mut [u8; 16], reverse: bool) {
        let previous = *bytes;
        for column in 0..4 {
            for row in 0..4 {
                bytes[column * 4 + row] =
                    previous[((column + if reverse { 4 - row } else { row }) & 3) * 4 + row];
            }
        }
    }
    pub fn crypt(&self, bytes: &mut [u8; 16], reverse: bool) {
        self.add(bytes, if reverse { 14 } else { 0 });
        for step in 1..=14 {
            if reverse {
                Self::shift(bytes, true);
                for byte in bytes.iter_mut() {
                    *byte = inverse(
                        byte.rotate_left(1) ^ byte.rotate_left(3) ^ byte.rotate_left(6) ^ 5,
                    );
                }
                self.add(bytes, 14 - step);
                if step != 14 {
                    Self::mix(bytes, true);
                }
            } else {
                for byte in bytes.iter_mut() {
                    *byte = substitute(*byte);
                }
                Self::shift(bytes, false);
                if step != 14 {
                    Self::mix(bytes, false);
                }
                self.add(bytes, step);
            }
        }
    }
}
impl Drop for Aes256 {
    fn drop(&mut self) {
        for word in &mut self.rounds {
            unsafe { core::ptr::write_volatile(word, 0) };
        }
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
}
