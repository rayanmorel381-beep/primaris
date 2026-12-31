const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut words = [0u32; 64];
    for (word, bytes) in words[..16].iter_mut().zip(block.as_chunks::<4>().0) {
        *word = u32::from_be_bytes(*bytes);
    }
    for i in 16..64 {
        let x = words[i - 15];
        let y = words[i - 2];
        let small0 = x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3);
        let small1 = y.rotate_right(17) ^ y.rotate_right(19) ^ (y >> 10);
        words[i] = words[i - 16]
            .wrapping_add(small0)
            .wrapping_add(words[i - 7])
            .wrapping_add(small1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let big1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let choose = (e & f) ^ (!e & g);
        let first = h
            .wrapping_add(big1)
            .wrapping_add(choose)
            .wrapping_add(K[i])
            .wrapping_add(words[i]);
        let big0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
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
pub struct Sha256 {
    state: [u32; 8],
    buffer: [u8; 64],
    length: u64,
    used: usize,
}
impl Sha256 {
    pub const fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buffer: [0; 64],
            length: 0,
            used: 0,
        }
    }
    /// Execute the same SHA-256 compression on a run of complete blocks.
    #[doc(hidden)]
    pub fn compress_blocks(state: &mut [u32; 8], blocks: &[[u8; 64]]) {
        for block in blocks {
            compress(state, block);
        }
    }

    #[allow(unexpected_cfgs)]
    pub fn update(&mut self, mut bytes: &[u8]) {
        self.length = self.length.wrapping_add(bytes.len() as u64);
        if self.used != 0 {
            let n = (64 - self.used).min(bytes.len());
            self.buffer[self.used..self.used + n].copy_from_slice(&bytes[..n]);
            self.used += n;
            bytes = &bytes[n..];
            if self.used != 64 {
                return;
            }
            compress(&mut self.state, &self.buffer);
            self.used = 0;
        }
        let (blocks, tail) = bytes.as_chunks::<64>();
        #[cfg(all(nnn_bulk, target_arch = "riscv64"))]
        for chunk in blocks.chunks(super::bulk::BYTES / 64) {
            if chunk.len() < 4 || !super::bulk::hash(&mut self.state, chunk) {
                Self::compress_blocks(&mut self.state, chunk);
            }
        }
        #[cfg(not(all(nnn_bulk, target_arch = "riscv64")))]
        Self::compress_blocks(&mut self.state, blocks);
        self.buffer[..tail.len()].copy_from_slice(tail);
        self.used = tail.len();
    }
    pub fn finish(mut self) -> [u8; 32] {
        self.buffer[self.used] = 0x80;
        self.buffer[self.used + 1..].fill(0);
        if self.used >= 56 {
            compress(&mut self.state, &self.buffer);
            self.buffer.fill(0);
        }
        self.buffer[56..].copy_from_slice(&self.length.wrapping_mul(8).to_be_bytes());
        compress(&mut self.state, &self.buffer);
        let mut output = [0; 32];
        for (bytes, word) in output.as_chunks_mut::<4>().0.iter_mut().zip(self.state) {
            *bytes = word.to_be_bytes();
        }
        output
    }
    pub fn digest(bytes: impl AsRef<[u8]>) -> [u8; 32] {
        let mut hash = Self::new();
        hash.update(bytes.as_ref());
        hash.finish()
    }
}
impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}
impl Drop for Sha256 {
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
    use super::Sha256;
    fn digest(bytes: impl AsRef<[u8]>) -> [u8; 32] {
        Sha256::digest(bytes)
    }
    fn hex(bytes: [u8; 32]) -> std::string::String {
        use std::fmt::Write;
        bytes
            .iter()
            .fold(std::string::String::new(), |mut out, byte| {
                write!(out, "{byte:02x}").unwrap();
                out
            })
    }
    #[test]
    fn nist_known_answers() {
        for (input, expected) in [
            (
                &b""[..],
                "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            ),
            (
                &b"abc"[..],
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            ),
            (
                &b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"[..],
                "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
            ),
        ] {
            assert_eq!(hex(digest(input)), expected);
        }
        assert_eq!(
            hex(digest(std::vec![b'a'; 1_000_000])),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }
    #[test]
    fn padding_boundaries_match_independent_hashlib_results() {
        for (len, expected) in [
            (
                1,
                "084fed08b978af4d7d196a7446a86b58009e636b611db16211b65a9aadff29c5",
            ),
            (
                54,
                "b049958c18299b973766328ea0198d5a131af151d2e799f2a646ebd5de3604ba",
            ),
            (
                55,
                "c40dbcd18dfdb34a5c52a791f09286986b5e9d61f867278c03adda227684e897",
            ),
            (
                56,
                "ca6c4804e2170c368f94d2da606adf4552eb0b1d35bc2ad1dc12887627a028eb",
            ),
            (
                57,
                "6f622dcd0a7f01cc588f376ac71fd2d8e787dba4b101d0006a9c512212ecbe7c",
            ),
            (
                63,
                "7f963102afccacb03458e0e3ee8f51a234359aed99cb7ebfd33d5e47a095fcba",
            ),
            (
                64,
                "30a1b375b49e0f1d5e00b6868bbfd471cbe5387806456cc11fd153c689bfe747",
            ),
            (
                65,
                "ce4c5c9097270aaca5630ec6ca4b48c145a1bb24462589a0ec3f69cd5c9b2a5c",
            ),
            (
                119,
                "c9b7b15a882bf470dc6a27daf5486f9222f0ec5193069462d1ae5d729bbcc3eb",
            ),
            (
                120,
                "53416ddca73fa04063bbedf24baf10637cde9f47c447586231115c0cc944645d",
            ),
            (
                127,
                "fc7d260501b641289fe7df7d943df65d93c782f2f3a1e2a4e69c6f763d88f8c5",
            ),
            (
                128,
                "5a878aab98a988c5479b48c00d8e2bef988c946dc648583ffe7ac598d76bacd5",
            ),
            (
                129,
                "a1253e220a0a60177ba22d6f1ae079f6b8f0b8fa598b0adc1390b0d7c81756fa",
            ),
            (
                1024,
                "f1305624e9a6d905a63dc5ec25bee729df52db7ce7ff2c25716dd91303e8a699",
            ),
            (
                4097,
                "06cf8609a22d2b0cff7a4b42237f8c72b522141d9aa9ac3c1387cba05cb77fec",
            ),
        ] {
            let input: std::vec::Vec<u8> = (0..len).map(|i| (i * 17 + 3) as u8).collect();
            assert_eq!(hex(digest(&input)), expected, "length {len}");
        }
    }

    #[test]
    fn streaming_matches_independent_sha256_vectors() {
        let input = core::array::from_fn::<_, 4099, _>(|i| (i * 13 + 19) as u8);
        for (size, expected) in [
            (0, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
            (1, "ab897fbdedfa502b2d839b6a56100887dccdc507555c282e59589e06300a62e2"),
            (55, "3888c5a32bcd7b1d317e13a4662de9bf9f7c9f95fec195bfb312434093626d02"),
            (56, "5cc9677f44e19ac42fe145cf5bdb2476245a51414a96304747237673a7b1c90c"),
            (63, "70235238a736777eb00b9b94cd2598a749f11612439745dc7b05f358ce6b8730"),
            (64, "e0cf5f672ac4b4e6042693b73380b8c3923e358fbbfef6d55665d09278e6a3bc"),
            (65, "0c5cf9aa4a76f331fcf08f5fa258ab98527f04213f7f73920640b3d5afb71dd4"),
            (1023, "7324875994581c99beab54c0f6b61abf653ab1a894b767cde75c78e2d213cd20"),
            (1024, "308db1ef7d11337c01818f43230a8ab6f868aa0966c5ccbd1c1c4dddd19e36e7"),
            (1025, "69b1d39adc8ae8965bee0ceeed9cf146cfd9204d878be53a822e1138c3ae5645"),
            (4099, "26e2fb327ecdc56e0ec9e3a8411d24ed442cafb3d10f06b77ad28cb2dd983ae0"),
        ] {
            let data = &input[..size];
            assert_eq!(hex(Sha256::digest(data)), expected);
            let mut h = Sha256::new();
            for part in data.chunks(1091) {
                h.update(part);
            }
            assert_eq!(hex(h.finish()), expected);
        }
    }
}
