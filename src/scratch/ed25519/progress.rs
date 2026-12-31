use super::{
    engine::{Ed25519, Point, Secret},
    scalar::Scalar,
};
use crate::Sha512;

struct Multiply {
    base: Point,
    point: Point,
    scalar: Secret<32>,
    remaining: usize,
}
impl Multiply {
    fn new(base: Point, scalar: [u8; 32]) -> Self {
        Self {
            base,
            point: Point::IDENTITY,
            scalar: Secret(scalar),
            remaining: 256,
        }
    }
    fn step(&mut self) -> Option<Point> {
        let end = self.remaining.saturating_sub(8);
        while self.remaining > end {
            self.remaining -= 1;
            let bit = self.remaining;
            self.point = self.point.double();
            self.point = self.point.select(
                self.point.add(self.base),
                self.scalar.0[bit / 8] >> (bit % 8),
            );
        }
        (self.remaining == 0).then_some(self.point)
    }
}
impl Drop for Multiply {
    fn drop(&mut self) {
        unsafe {
            core::ptr::write_volatile(&mut self.point, Point::IDENTITY);
            core::ptr::write_volatile(&mut self.base, Point::IDENTITY);
        }
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
}

pub struct Ed25519PublicKey {
    multiplication: Multiply,
    result: Option<[u8; 32]>,
}
impl Ed25519PublicKey {
    pub fn new(seed: &[u8; 32]) -> Self {
        let expanded = Ed25519::expand(seed);
        Self {
            multiplication: Multiply::new(Point::base(), expanded.0[..32].try_into().unwrap()),
            result: None,
        }
    }
    pub fn step(&mut self) -> Option<[u8; 32]> {
        if self.result.is_none() {
            self.result = self.multiplication.step().map(Point::encode);
        }
        self.result
    }
}

pub struct Ed25519PublicKeyValidation {
    multiplication: Multiply,
    result: Option<bool>,
}
impl Ed25519PublicKeyValidation {
    pub fn new(public: &[u8; 32]) -> Self {
        let point = Point::decode(public).filter(|point| !point.equals(Point::IDENTITY));
        Self {
            multiplication: Multiply::new(point.unwrap_or(Point::IDENTITY), Scalar::order_bytes()),
            result: point.is_none().then_some(false),
        }
    }
    pub fn step(&mut self) -> Option<bool> {
        if self.result.is_none() {
            self.result = self
                .multiplication
                .step()
                .map(|point| point.equals(Point::IDENTITY));
        }
        self.result
    }
}

enum SigningPhase {
    Public,
    NonceHash,
    NoncePoint,
    Challenge,
    Response,
    Done,
}
pub struct Ed25519Signing<M> {
    message: M,
    expanded: Secret<64>,
    public: [u8; 32],
    signature: [u8; 64],
    nonce: Option<Scalar>,
    multiplication: Multiply,
    hash: Option<Sha512>,
    offset: usize,
    phase: SigningPhase,
}
impl<M: AsRef<[u8]>> Ed25519Signing<M> {
    pub fn new(seed: &[u8; 32], message: M) -> Self {
        let expanded = Ed25519::expand(seed);
        let multiplication = Multiply::new(Point::base(), expanded.0[..32].try_into().unwrap());
        Self {
            message,
            expanded,
            public: [0; 32],
            signature: [0; 64],
            nonce: None,
            multiplication,
            hash: None,
            offset: 0,
            phase: SigningPhase::Public,
        }
    }
    pub fn step(&mut self) -> Option<[u8; 64]> {
        match self.phase {
            SigningPhase::Public => {
                if let Some(point) = self.multiplication.step() {
                    self.public = point.encode();
                    let mut hash = Sha512::new();
                    hash.update(&self.expanded.0[32..]);
                    self.hash = Some(hash);
                    self.phase = SigningPhase::NonceHash;
                }
            }
            SigningPhase::NonceHash | SigningPhase::Challenge => {
                let message = self.message.as_ref();
                let end = self.offset.saturating_add(4096).min(message.len());
                self.hash
                    .as_mut()
                    .unwrap()
                    .update(&message[self.offset..end]);
                self.offset = end;
                if end == message.len() {
                    if matches!(self.phase, SigningPhase::NonceHash) {
                        let digest = Secret(self.hash.take().unwrap().finish());
                        let nonce = Scalar::reduce(&digest.0);
                        self.multiplication = Multiply::new(Point::base(), nonce.encode());
                        self.nonce = Some(nonce);
                        self.phase = SigningPhase::NoncePoint;
                    } else {
                        self.phase = SigningPhase::Response;
                    }
                    self.offset = 0;
                }
            }
            SigningPhase::NoncePoint => {
                if let Some(point) = self.multiplication.step() {
                    self.signature[..32].copy_from_slice(&point.encode());
                    let mut hash = Sha512::new();
                    hash.update(&self.signature[..32]);
                    hash.update(&self.public);
                    self.hash = Some(hash);
                    self.phase = SigningPhase::Challenge;
                }
            }
            SigningPhase::Response => {
                let digest = Secret(self.hash.take().unwrap().finish());
                let challenge = Scalar::reduce(&digest.0);
                let secret = Scalar::reduce(&self.expanded.0[..32]);
                let response = self.nonce.take().unwrap().add(&challenge.mul(&secret));
                self.signature[32..].copy_from_slice(&response.encode());
                self.phase = SigningPhase::Done;
                return Some(self.signature);
            }
            SigningPhase::Done => return Some(self.signature),
        }
        None
    }
}

enum VerificationPhase {
    Subgroup,
    Hash,
    Response,
    Challenge,
    Done,
}
pub struct Ed25519Verification<M> {
    message: M,
    public: Point,
    commitment: Point,
    response: Point,
    signature: [u8; 64],
    multiplication: Multiply,
    hash: Option<Sha512>,
    offset: usize,
    phase: VerificationPhase,
    result: bool,
}
impl<M: AsRef<[u8]>> Ed25519Verification<M> {
    pub fn new(public: &[u8; 32], message: M, signature: &[u8; 64]) -> Self {
        let public_point = Point::decode(public);
        let commitment = Point::decode(signature[..32].try_into().unwrap());
        let valid = public_point.is_some_and(|point| !point.equals(Point::IDENTITY))
            && commitment.is_some()
            && Scalar::canonical(signature[32..].try_into().unwrap());
        let public_point = public_point.unwrap_or(Point::IDENTITY);
        let mut hash = Sha512::new();
        hash.update(&signature[..32]);
        hash.update(public);
        Self {
            message,
            public: public_point,
            commitment: commitment.unwrap_or(Point::IDENTITY),
            response: Point::IDENTITY,
            signature: *signature,
            multiplication: Multiply::new(public_point, Scalar::order_bytes()),
            hash: Some(hash),
            offset: 0,
            phase: if valid {
                VerificationPhase::Subgroup
            } else {
                VerificationPhase::Done
            },
            result: false,
        }
    }
    pub fn step(&mut self) -> Option<bool> {
        match self.phase {
            VerificationPhase::Subgroup => {
                if let Some(point) = self.multiplication.step() {
                    if !point.equals(Point::IDENTITY) {
                        self.phase = VerificationPhase::Done;
                        return Some(false);
                    }
                    self.phase = VerificationPhase::Hash;
                }
            }
            VerificationPhase::Hash => {
                let message = self.message.as_ref();
                let end = self.offset.saturating_add(4096).min(message.len());
                self.hash
                    .as_mut()
                    .unwrap()
                    .update(&message[self.offset..end]);
                self.offset = end;
                if end == message.len() {
                    self.multiplication =
                        Multiply::new(Point::base(), self.signature[32..].try_into().unwrap());
                    self.phase = VerificationPhase::Response;
                }
            }
            VerificationPhase::Response => {
                if let Some(point) = self.multiplication.step() {
                    self.response = point;
                    let challenge = Scalar::reduce(&self.hash.take().unwrap().finish());
                    self.multiplication = Multiply::new(self.public, challenge.encode());
                    self.phase = VerificationPhase::Challenge;
                }
            }
            VerificationPhase::Challenge => {
                if let Some(point) = self.multiplication.step() {
                    self.result = self.response.equals(self.commitment.add(point));
                    self.phase = VerificationPhase::Done;
                    return Some(self.result);
                }
            }
            VerificationPhase::Done => return Some(self.result),
        }
        None
    }
}
