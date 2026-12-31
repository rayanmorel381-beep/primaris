use super::{constant_time_eq, curve25519::Field, SecretBytes};

pub struct X25519;

fn swap(a: &mut Field, b: &mut Field, bit: u8) {
    (*a, *b) = (a.select(*b, bit), b.select(*a, bit));
}

impl X25519 {
    fn multiply(seed: &[u8; 32], point: &[u8; 32]) -> [u8; 32] {
        let mut scalar = SecretBytes::new(*seed);
        scalar[0] &= 248;
        scalar[31] = (scalar[31] & 127) | 64;

        let u = Field::from_low_255_bits(point);
        let (mut x, mut z) = (Field::ONE, Field::ZERO);
        let (mut next_x, mut next_z) = (u, Field::ONE);
        let mut previous = 0;
        for i in (0..255).rev() {
            let bit = (scalar[i / 8] >> (i % 8)) & 1;
            swap(&mut x, &mut next_x, previous ^ bit);
            swap(&mut z, &mut next_z, previous ^ bit);
            previous = bit;

            let sum = x.add(z);
            let diff = x.sub(z);
            let aa = sum.square();
            let bb = diff.square();
            let e = aa.sub(bb);
            let da = next_x.sub(next_z).mul(sum);
            let cb = next_x.add(next_z).mul(diff);
            next_x = da.add(cb).square();
            next_z = u.mul(da.sub(cb).square());
            x = aa.mul(bb);
            z = e.mul(aa.add(Field([121665, 0, 0, 0, 0]).mul(e)));
        }
        swap(&mut x, &mut next_x, previous);
        swap(&mut z, &mut next_z, previous);
        x.mul(z.inverse()).encode()
    }

    pub fn public_key(seed: &[u8; 32]) -> [u8; 32] {
        let mut base = [0; 32];
        base[0] = 9;
        Self::multiply(seed, &base)
    }

    pub fn shared_secret(seed: &[u8; 32], peer: &[u8; 32]) -> Option<SecretBytes<32>> {
        let shared = SecretBytes::new(Self::multiply(seed, peer));
        if constant_time_eq(&shared[..], &[0; 32]) {
            return None;
        }
        Some(shared)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(s: &str) -> [u8; 32] {
        core::array::from_fn(|i| u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).unwrap())
    }

    #[test]
    fn rfc7748_exchange_and_input_encoding() {
        let alice = hex("77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a");
        let bob = hex("5dab087e624a8a4b79e17f8b83800ee66f3bb1292618b6fd1c2f8b27ff88e0eb");
        let expected = hex("4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376f09b3c1e161742");
        let a = X25519::public_key(&alice);
        let mut b = X25519::public_key(&bob);
        assert_eq!(*X25519::shared_secret(&alice, &b).unwrap(), expected);
        assert_eq!(*X25519::shared_secret(&bob, &a).unwrap(), expected);
        b[31] |= 128;
        assert_eq!(*X25519::shared_secret(&alice, &b).unwrap(), expected);
        assert!(X25519::shared_secret(&alice, &[0; 32]).is_none());
        let mut alternate_base = [255; 32];
        alternate_base[0] = 246;
        alternate_base[31] = 127;
        assert_eq!(*X25519::shared_secret(&alice, &alternate_base).unwrap(), a);
    }
}
