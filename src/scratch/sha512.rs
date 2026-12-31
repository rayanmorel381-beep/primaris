const K: [u64; 80] = [
    0x428a2f98d728ae22,
    0x7137449123ef65cd,
    0xb5c0fbcfec4d3b2f,
    0xe9b5dba58189dbbc,
    0x3956c25bf348b538,
    0x59f111f1b605d019,
    0x923f82a4af194f9b,
    0xab1c5ed5da6d8118,
    0xd807aa98a3030242,
    0x12835b0145706fbe,
    0x243185be4ee4b28c,
    0x550c7dc3d5ffb4e2,
    0x72be5d74f27b896f,
    0x80deb1fe3b1696b1,
    0x9bdc06a725c71235,
    0xc19bf174cf692694,
    0xe49b69c19ef14ad2,
    0xefbe4786384f25e3,
    0xfc19dc68b8cd5b5,
    0x240ca1cc77ac9c65,
    0x2de92c6f592b0275,
    0x4a7484aa6ea6e483,
    0x5cb0a9dcbd41fbd4,
    0x76f988da831153b5,
    0x983e5152ee66dfab,
    0xa831c66d2db43210,
    0xb00327c898fb213f,
    0xbf597fc7beef0ee4,
    0xc6e00bf33da88fc2,
    0xd5a79147930aa725,
    0x6ca6351e003826f,
    0x142929670a0e6e70,
    0x27b70a8546d22ffc,
    0x2e1b21385c26c926,
    0x4d2c6dfc5ac42aed,
    0x53380d139d95b3df,
    0x650a73548baf63de,
    0x766a0abb3c77b2a8,
    0x81c2c92e47edaee6,
    0x92722c851482353b,
    0xa2bfe8a14cf10364,
    0xa81a664bbc423001,
    0xc24b8b70d0f89791,
    0xc76c51a30654be30,
    0xd192e819d6ef5218,
    0xd69906245565a910,
    0xf40e35855771202a,
    0x106aa07032bbd1b8,
    0x19a4c116b8d2d0c8,
    0x1e376c085141ab53,
    0x2748774cdf8eeb99,
    0x34b0bcb5e19b48a8,
    0x391c0cb3c5c95a63,
    0x4ed8aa4ae3418acb,
    0x5b9cca4f7763e373,
    0x682e6ff3d6b2b8a3,
    0x748f82ee5defb2fc,
    0x78a5636f43172f60,
    0x84c87814a1f0ab72,
    0x8cc702081a6439ec,
    0x90befffa23631e28,
    0xa4506cebde82bde9,
    0xbef9a3f7b2c67915,
    0xc67178f2e372532b,
    0xca273eceea26619c,
    0xd186b8c721c0c207,
    0xeada7dd6cde0eb1e,
    0xf57d4f7fee6ed178,
    0x6f067aa72176fba,
    0xa637dc5a2c898a6,
    0x113f9804bef90dae,
    0x1b710b35131c471b,
    0x28db77f523047d84,
    0x32caab7b40c72493,
    0x3c9ebe0a15c9bebc,
    0x431d67c49c100d4c,
    0x4cc5d4becb3e42b6,
    0x597f299cfc657e2a,
    0x5fcb6fab3ad6faec,
    0x6c44198c4a475817,
];
fn compress(state: &mut [u64; 8], block: &[u8; 128]) {
    let mut words = [0u64; 80];
    for (word, bytes) in words[..16].iter_mut().zip(block.as_chunks::<8>().0) {
        *word = u64::from_be_bytes(*bytes);
    }
    for i in 16..80 {
        let x = words[i - 15];
        let y = words[i - 2];
        let small0 = x.rotate_right(1) ^ x.rotate_right(8) ^ (x >> 7);
        let small1 = y.rotate_right(19) ^ y.rotate_right(61) ^ (y >> 6);
        words[i] = words[i - 16]
            .wrapping_add(small0)
            .wrapping_add(words[i - 7])
            .wrapping_add(small1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..80 {
        let big1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
        let choose = (e & f) ^ (!e & g);
        let first = h
            .wrapping_add(big1)
            .wrapping_add(choose)
            .wrapping_add(K[i])
            .wrapping_add(words[i]);
        let big0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
        let majority = (a & b) ^ (a & c) ^ (b & c);
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(first);
        d = c;
        c = b;
        b = a;
        a = first.wrapping_add(big0).wrapping_add(majority);
    }
    for (saved, value) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
        *saved = saved.wrapping_add(value);
    }
}

#[derive(Clone)]
pub struct Sha512 {
    state: [u64; 8],
    buffer: [u8; 128],
    length: u128,
    used: usize,
}
impl Sha512 {
    pub const fn new() -> Self {
        Self {
            state: [
                0x6a09e667f3bcc908,
                0xbb67ae8584caa73b,
                0x3c6ef372fe94f82b,
                0xa54ff53a5f1d36f1,
                0x510e527fade682d1,
                0x9b05688c2b3e6c1f,
                0x1f83d9abfb41bd6b,
                0x5be0cd19137e2179,
            ],
            buffer: [0; 128],
            length: 0,
            used: 0,
        }
    }
    pub fn update(&mut self, mut bytes: &[u8]) {
        self.length = self.length.wrapping_add(bytes.len() as u128);
        if self.used != 0 {
            let n = (128 - self.used).min(bytes.len());
            self.buffer[self.used..self.used + n].copy_from_slice(&bytes[..n]);
            self.used += n;
            bytes = &bytes[n..];
            if self.used != 128 {
                return;
            }
            compress(&mut self.state, &self.buffer);
            self.used = 0;
        }
        let (blocks, tail) = bytes.as_chunks::<128>();
        for block in blocks {
            compress(&mut self.state, block);
        }
        self.buffer[..tail.len()].copy_from_slice(tail);
        self.used = tail.len();
    }
    pub fn finish(mut self) -> [u8; 64] {
        self.buffer[self.used] = 0x80;
        self.buffer[self.used + 1..].fill(0);
        if self.used >= 112 {
            compress(&mut self.state, &self.buffer);
            self.buffer.fill(0);
        }
        self.buffer[112..].copy_from_slice(&self.length.wrapping_mul(8).to_be_bytes());
        compress(&mut self.state, &self.buffer);
        let mut output = [0; 64];
        for (bytes, word) in output.as_chunks_mut::<8>().0.iter_mut().zip(self.state) {
            *bytes = word.to_be_bytes();
        }
        output
    }
    pub fn digest(bytes: impl AsRef<[u8]>) -> [u8; 64] {
        let mut hash = Self::new();
        hash.update(bytes.as_ref());
        hash.finish()
    }
}
impl Default for Sha512 {
    fn default() -> Self {
        Self::new()
    }
}
impl Drop for Sha512 {
    fn drop(&mut self) {
        for word in &mut self.state {
            unsafe { core::ptr::write_volatile(word, 0) };
        }
        for byte in &mut self.buffer {
            unsafe { core::ptr::write_volatile(byte, 0) };
        }
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use super::Sha512;
    #[test]
    fn independent_padding_and_chunk_boundaries() {
        let message: [u8; 1023] =
            core::array::from_fn(|i| (i as u8).wrapping_mul(37).wrapping_add(11));
        for chunk in [1, 7, 128, 257] {
            let mut hash = Sha512::new();
            for part in message[..0].chunks(chunk) {
                hash.update(part);
            }
            assert_eq!(
                hash.finish(),
                [
                    207, 131, 225, 53, 126, 239, 184, 189, 241, 84, 40, 80, 214, 109, 128, 7, 214,
                    32, 228, 5, 11, 87, 21, 220, 131, 244, 169, 33, 211, 108, 233, 206, 71, 208,
                    209, 60, 93, 133, 242, 176, 255, 131, 24, 210, 135, 126, 236, 47, 99, 185, 49,
                    189, 71, 65, 122, 129, 165, 56, 50, 122, 249, 39, 218, 62
                ]
            );
        }
        for chunk in [1, 7, 128, 257] {
            let mut hash = Sha512::new();
            for part in message[..1].chunks(chunk) {
                hash.update(part);
            }
            assert_eq!(
                hash.finish(),
                [
                    82, 124, 255, 43, 111, 223, 188, 15, 84, 254, 9, 43, 23, 214, 216, 199, 226,
                    37, 0, 36, 38, 53, 250, 86, 152, 30, 133, 166, 77, 166, 206, 138, 18, 163, 166,
                    108, 246, 159, 212, 143, 88, 139, 203, 169, 186, 209, 65, 184, 227, 81, 160,
                    205, 212, 146, 90, 229, 114, 137, 147, 62, 236, 31, 193, 83
                ]
            );
        }
        for chunk in [1, 7, 128, 257] {
            let mut hash = Sha512::new();
            for part in message[..111].chunks(chunk) {
                hash.update(part);
            }
            assert_eq!(
                hash.finish(),
                [
                    77, 29, 185, 0, 37, 12, 150, 67, 96, 82, 251, 202, 121, 193, 58, 203, 243, 120,
                    170, 217, 195, 91, 135, 217, 76, 56, 3, 38, 77, 246, 31, 210, 44, 189, 50, 124,
                    137, 56, 208, 36, 219, 55, 42, 191, 66, 8, 147, 78, 224, 147, 103, 213, 113,
                    214, 198, 112, 191, 116, 238, 7, 184, 62, 117, 6
                ]
            );
        }
        for chunk in [1, 7, 128, 257] {
            let mut hash = Sha512::new();
            for part in message[..112].chunks(chunk) {
                hash.update(part);
            }
            assert_eq!(
                hash.finish(),
                [
                    223, 183, 21, 202, 52, 120, 168, 148, 48, 42, 206, 57, 196, 45, 29, 102, 70,
                    225, 4, 79, 34, 71, 166, 39, 77, 139, 66, 209, 85, 210, 253, 190, 112, 23, 25,
                    94, 133, 207, 186, 150, 190, 220, 81, 248, 76, 68, 99, 137, 120, 165, 64, 3,
                    159, 240, 156, 100, 206, 246, 192, 197, 204, 200, 247, 182
                ]
            );
        }
        for chunk in [1, 7, 128, 257] {
            let mut hash = Sha512::new();
            for part in message[..127].chunks(chunk) {
                hash.update(part);
            }
            assert_eq!(
                hash.finish(),
                [
                    249, 58, 14, 116, 101, 178, 148, 24, 142, 138, 162, 177, 204, 46, 152, 188,
                    141, 81, 21, 212, 111, 81, 199, 169, 236, 89, 155, 157, 159, 150, 168, 15, 239,
                    106, 79, 34, 107, 100, 140, 137, 189, 158, 172, 35, 179, 214, 66, 100, 137,
                    139, 86, 141, 145, 92, 102, 102, 108, 68, 205, 3, 25, 226, 239, 86
                ]
            );
        }
        for chunk in [1, 7, 128, 257] {
            let mut hash = Sha512::new();
            for part in message[..128].chunks(chunk) {
                hash.update(part);
            }
            assert_eq!(
                hash.finish(),
                [
                    11, 72, 21, 211, 95, 157, 7, 177, 163, 13, 226, 121, 14, 27, 226, 167, 32, 35,
                    66, 149, 205, 123, 77, 158, 154, 245, 23, 25, 255, 144, 1, 159, 31, 230, 212,
                    228, 2, 167, 220, 196, 23, 112, 133, 2, 61, 196, 96, 171, 116, 61, 173, 155,
                    44, 29, 218, 66, 102, 43, 218, 93, 59, 46, 21, 91
                ]
            );
        }
        for chunk in [1, 7, 128, 257] {
            let mut hash = Sha512::new();
            for part in message[..129].chunks(chunk) {
                hash.update(part);
            }
            assert_eq!(
                hash.finish(),
                [
                    24, 9, 219, 4, 208, 39, 23, 72, 62, 4, 188, 67, 51, 161, 67, 8, 189, 45, 2, 19,
                    186, 123, 242, 198, 63, 17, 235, 27, 138, 10, 248, 37, 46, 103, 253, 16, 79,
                    212, 102, 251, 149, 249, 69, 83, 152, 36, 216, 228, 24, 49, 85, 250, 92, 237,
                    11, 238, 61, 173, 70, 217, 56, 74, 11, 213
                ]
            );
        }
        for chunk in [1, 7, 128, 257] {
            let mut hash = Sha512::new();
            for part in message[..255].chunks(chunk) {
                hash.update(part);
            }
            assert_eq!(
                hash.finish(),
                [
                    229, 206, 141, 103, 140, 53, 5, 14, 179, 155, 255, 81, 82, 96, 125, 46, 250,
                    196, 140, 226, 151, 207, 111, 202, 252, 112, 81, 42, 248, 8, 156, 28, 194, 245,
                    166, 96, 216, 109, 67, 247, 71, 75, 123, 183, 122, 65, 69, 198, 15, 242, 157,
                    197, 238, 72, 40, 123, 52, 196, 129, 255, 149, 92, 42, 204
                ]
            );
        }
        for chunk in [1, 7, 128, 257] {
            let mut hash = Sha512::new();
            for part in message[..256].chunks(chunk) {
                hash.update(part);
            }
            assert_eq!(
                hash.finish(),
                [
                    0, 8, 106, 166, 252, 180, 187, 89, 242, 132, 254, 128, 121, 3, 130, 147, 170,
                    44, 67, 12, 76, 99, 86, 99, 204, 4, 35, 158, 92, 19, 211, 141, 151, 234, 244,
                    37, 237, 240, 170, 185, 28, 250, 236, 153, 21, 166, 226, 151, 239, 230, 77,
                    189, 163, 141, 56, 134, 134, 42, 181, 35, 43, 30, 113, 96
                ]
            );
        }
        for chunk in [1, 7, 128, 257] {
            let mut hash = Sha512::new();
            for part in message[..1023].chunks(chunk) {
                hash.update(part);
            }
            assert_eq!(
                hash.finish(),
                [
                    186, 154, 133, 65, 150, 131, 208, 75, 240, 253, 166, 223, 29, 114, 114, 108,
                    185, 249, 48, 232, 111, 164, 146, 246, 254, 229, 142, 219, 3, 42, 30, 251, 192,
                    181, 48, 128, 201, 58, 147, 171, 186, 159, 246, 31, 184, 244, 198, 185, 188,
                    127, 161, 132, 89, 13, 205, 131, 202, 30, 76, 77, 114, 211, 88, 192
                ]
            );
        }
    }
}
