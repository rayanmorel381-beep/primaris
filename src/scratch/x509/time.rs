use super::{
    certificate::X509Error,
    der::{Element, Result},
};
pub(super) fn timestamp(element: Element<'_>) -> Result<i64> {
    let bytes = element.value;
    let year_bytes = match (element.tag, bytes.len()) {
        (0x17, 13) => 2,
        (0x18, 15) => 4,
        _ => return Err(X509Error::Encoding),
    };
    if bytes.last() != Some(&b'Z') || !bytes[..bytes.len() - 1].iter().all(u8::is_ascii_digit) {
        return Err(X509Error::Encoding);
    }
    let number = |start: usize, count: usize| -> i64 {
        bytes[start..start + count]
            .iter()
            .fold(0, |n, b| n * 10 + i64::from(b - b'0'))
    };
    let mut year = number(0, year_bytes);
    if year_bytes == 2 {
        year += if year >= 50 { 1900 } else { 2000 };
    }
    let month = number(year_bytes, 2);
    let day = number(year_bytes + 2, 2);
    let hour = number(year_bytes + 4, 2);
    let minute = number(year_bytes + 6, 2);
    let second = number(year_bytes + 8, 2);
    if year == 0 || !(1..=12).contains(&month) || hour > 23 || minute > 59 || second > 59 {
        return Err(X509Error::Encoding);
    }
    let leap = |y: i64| y % 4 == 0 && (y % 100 != 0 || y % 400 == 0);
    let months = [
        31,
        if leap(year) { 29 } else { 28 },
        31,
        30,
        31,
        30,
        31,
        31,
        30,
        31,
        30,
        31,
    ];
    if day < 1 || day > months[month as usize - 1] {
        return Err(X509Error::Encoding);
    }
    let preceding = |y: i64| {
        let y = y - 1;
        y * 365 + y / 4 - y / 100 + y / 400
    };
    let days =
        preceding(year) - preceding(1970) + months[..month as usize - 1].iter().sum::<i64>() + day
            - 1;
    Ok(((days * 24 + hour) * 60 + minute) * 60 + second)
}
