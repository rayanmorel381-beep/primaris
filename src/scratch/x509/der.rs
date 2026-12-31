use super::certificate::X509Error;
pub(super) type Result<T> = core::result::Result<T, X509Error>;
#[derive(Clone, Copy)]
pub(super) struct Element<'a> {
    pub tag: u8,
    pub encoded: &'a [u8],
    pub value: &'a [u8],
}
pub(super) struct Reader<'a> {
    bytes: &'a [u8],
}
impl<'a> Reader<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Self { bytes }
    }
    pub fn peek(&self) -> Option<u8> {
        self.bytes.first().copied()
    }
    pub fn finish(self) -> Result<()> {
        if self.bytes.is_empty() {
            Ok(())
        } else {
            Err(X509Error::Encoding)
        }
    }
    pub fn read(&mut self) -> Result<Element<'a>> {
        let bytes = self.bytes;
        if bytes.len() < 2 || matches!(bytes[0], 0 | 0x20) || bytes[0] & 31 == 31 {
            return Err(X509Error::Encoding);
        }
        let mut offset = 2;
        let length = if bytes[1] < 128 {
            usize::from(bytes[1])
        } else {
            let count = usize::from(bytes[1] & 127);
            if count == 0
                || count > core::mem::size_of::<usize>()
                || bytes.len() < 2 + count
                || bytes[2] == 0
            {
                return Err(X509Error::Encoding);
            }
            let mut value = 0usize;
            for &byte in &bytes[2..2 + count] {
                value = value
                    .checked_mul(256)
                    .and_then(|n| n.checked_add(usize::from(byte)))
                    .ok_or(X509Error::Encoding)?;
            }
            if value < 128 {
                return Err(X509Error::Encoding);
            }
            offset += count;
            value
        };
        let end = offset
            .checked_add(length)
            .filter(|&n| n <= bytes.len())
            .ok_or(X509Error::Encoding)?;
        self.bytes = &bytes[end..];
        Ok(Element {
            tag: bytes[0],
            encoded: &bytes[..end],
            value: &bytes[offset..end],
        })
    }
    pub fn take(&mut self, tag: u8) -> Result<Element<'a>> {
        let value = self.read()?;
        if value.tag != tag {
            return Err(X509Error::Encoding);
        }
        Ok(value)
    }
}
pub(super) fn one(bytes: &[u8], tag: u8) -> Result<Element<'_>> {
    let mut r = Reader::new(bytes);
    let e = r.take(tag)?;
    r.finish()?;
    Ok(e)
}
pub(super) fn oid(bytes: &[u8]) -> Result<()> {
    if bytes.is_empty() {
        return Err(X509Error::Encoding);
    }
    let mut start = true;
    for &b in bytes {
        if start && b == 128 {
            return Err(X509Error::Encoding);
        }
        start = b & 128 == 0;
    }
    if start {
        Ok(())
    } else {
        Err(X509Error::Encoding)
    }
}
pub(super) fn positive(bytes: &[u8]) -> Result<&[u8]> {
    if bytes.is_empty()
        || bytes[0] & 128 != 0
        || (bytes.len() > 1 && bytes[0] == 0 && bytes[1] & 128 == 0)
    {
        return Err(X509Error::Encoding);
    }
    Ok(if bytes.len() > 1 && bytes[0] == 0 {
        &bytes[1..]
    } else {
        bytes
    })
}
pub(super) fn integer(bytes: &[u8]) -> Result<u32> {
    let mut value = 0u32;
    for &b in positive(bytes)? {
        value = value
            .checked_mul(256)
            .and_then(|v| v.checked_add(u32::from(b)))
            .ok_or(X509Error::Encoding)?;
    }
    Ok(value)
}
pub(super) fn bits(bytes: &[u8]) -> Result<&[u8]> {
    let (&unused, data) = bytes.split_first().ok_or(X509Error::Encoding)?;
    if unused > 7
        || (data.is_empty() && unused != 0)
        || data.last().is_some_and(|b| b & ((1u8 << unused) - 1) != 0)
    {
        return Err(X509Error::Encoding);
    }
    Ok(data)
}
