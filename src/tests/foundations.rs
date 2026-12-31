use crate::{AtomicCell, AtomicU64, Bytes, BytesMut, CallbackCell, Ordering, Region};

#[test]
fn crc32_matches_standard_vectors_and_arbitrary_stream_boundaries() {
    let mut crc = crate::Crc32::new();
    assert_eq!(crc.finish(), 0);
    crc.update(b"123456789");
    assert_eq!(crc.finish(), 0xcbf4_3926);
    for split in 0..=9 {
        let mut streamed = crate::Crc32::default();
        streamed.update(&b"123456789"[..split]);
        streamed.update(&[]);
        streamed.update(&b"123456789"[split..]);
        assert_eq!(streamed.finish(), 0xcbf4_3926);
    }
    let mut crc = crate::Crc32::new();
    crc.update(b"The quick brown fox jumps over the lazy dog");
    assert_eq!(crc.finish(), 0x414f_a339);
}

#[test]
fn regions_match_half_open_intervals_and_reject_overflow() {
    for origin in 0..8 {
        for size in 0..8 {
            let region = Region::new(origin, size);
            for start in 0..20 {
                for length in 0..20 {
                    let expected = start >= origin && start + length <= origin + size;
                    assert_eq!(region.contains(start, length), expected);
                    if expected {
                        assert_eq!(
                            region.range(start, length),
                            Some(start - origin..start - origin + length)
                        );
                    }
                }
            }
        }
    }
    assert_eq!(
        Region::new(usize::MAX - 3, 3).range(usize::MAX, 0),
        Some(3..3)
    );
    assert!(Region::new(usize::MAX - 3, 3)
        .range(usize::MAX, 1)
        .is_none());
    assert!(Region::new(usize::MAX, 1).range(usize::MAX, 0).is_none());
    assert!(Region::new(0, 8).range(1, usize::MAX).is_none());
}

#[test]
fn byte_views_share_checked_bounds_and_do_not_partially_write() {
    let mut storage = [0x55; 8];
    let mut bytes = BytesMut::new(&mut storage);
    assert!(bytes.copy_from_slice(4, &[0x78, 0x56, 0x34, 0x12]));
    assert_eq!(bytes.as_bytes().u32_at(4), Some(0x12345678));
    assert!(!bytes.copy_from_slice(7, &[1, 2]));
    assert!(!bytes.copy_from_slice(usize::MAX, &[1]));
    assert_eq!(
        bytes.slice_len(4, 4),
        Some([0x78, 0x56, 0x34, 0x12].as_slice())
    );
    assert_eq!(bytes.slice_len(8, 0), Some([].as_slice()));
    assert!(bytes.slice_len(9, 0).is_none());
    assert!(bytes.slice_len(1, usize::MAX).is_none());
    bytes.slice_len_mut(0, 4).unwrap().copy_from_slice(b"base");
    assert_eq!(bytes.as_bytes().str_at(0, 4), Some("base"));
    let view = Bytes::new(bytes.as_slice());
    assert_eq!(view.slice_len(0, 4), Some(b"base".as_slice()));
    assert_eq!(view.u32_at(5), None);
}

#[test]
fn portable_atomic_rmw_operations_remain_atomic_under_contention() {
    let counter = AtomicU64::new(0);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                for _ in 0..2000 {
                    counter.fetch_add(1, Ordering::Relaxed);
                }
            });
        }
    });
    assert_eq!(counter.load(Ordering::SeqCst), 8000);
    assert_eq!(counter.swap(u64::MAX, Ordering::AcqRel), 8000);
    assert_eq!(counter.fetch_add(1, Ordering::Relaxed), u64::MAX);
    assert_eq!(
        counter.compare_exchange(0, 7, Ordering::AcqRel, Ordering::Acquire),
        Ok(0)
    );
    assert_eq!(
        counter.compare_exchange(0, 9, Ordering::SeqCst, Ordering::Relaxed),
        Err(7)
    );
    assert_eq!(counter.load(Ordering::Acquire), 7);
}

#[test]
fn atomic_update_executes_user_code_outside_the_internal_lock() {
    let value = AtomicU64::new(4);
    let increment = AtomicCell::new(3u64);
    assert_eq!(
        value.fetch_update(Ordering::SeqCst, Ordering::Acquire, |n| Some(
            n + increment.load(Ordering::Acquire)
        )),
        Ok(4)
    );
    assert_eq!(value.load(Ordering::Acquire), 7);
    assert_eq!(
        value.fetch_update(Ordering::SeqCst, Ordering::Relaxed, |_| None),
        Err(7)
    );
}

fn add_one(value: usize) -> usize {
    value + 1
}
fn add_two(value: usize) -> usize {
    value + 2
}

#[test]
fn callbacks_preserve_function_types_during_publication_and_removal() {
    let cell = CallbackCell::<fn(usize) -> usize>::new(Some(add_one));
    std::thread::scope(|scope| {
        scope.spawn(|| {
            for i in 0..2000 {
                cell.set(if i % 3 == 0 {
                    None
                } else if i % 2 == 0 {
                    Some(add_one)
                } else {
                    Some(add_two)
                });
            }
        });
        for _ in 0..3 {
            scope.spawn(|| {
                for _ in 0..2000 {
                    if let Some(callback) = cell.get() {
                        assert!([6, 7].contains(&callback(5)));
                    }
                }
            });
        }
    });
    cell.set(Some(add_two));
    assert_eq!(cell.take().unwrap()(10), 12);
    assert!(cell.get().is_none());
}

#[test]
#[should_panic(expected = "invalid load ordering")]
fn portable_atomic_rejects_release_loads() {
    AtomicU64::new(0).load(Ordering::Release);
}

#[test]
#[should_panic(expected = "invalid store ordering")]
fn portable_atomic_rejects_acquire_stores() {
    AtomicU64::new(0).store(1, Ordering::Acquire);
}

#[test]
#[should_panic(expected = "invalid load ordering")]
fn portable_atomic_rejects_release_failure_ordering() {
    let _ = AtomicU64::new(0).compare_exchange(0, 1, Ordering::SeqCst, Ordering::Release);
}

#[test]
fn hmac_sha256_long_key_matches_rfc4231_across_chunk_boundaries() {
    let expected = [
        0x60, 0xe4, 0x31, 0x59, 0x1e, 0xe0, 0xb6, 0x7f, 0x0d, 0x8a, 0x26, 0xaa, 0xcb, 0xf5, 0xb7,
        0x7f, 0x8e, 0x0b, 0xc6, 0x21, 0x37, 0x28, 0xc5, 0x14, 0x05, 0x46, 0x04, 0x0f, 0x0e, 0xe3,
        0x7f, 0x54,
    ];
    let text = b"Test Using Larger Than Block-Size Key - Hash Key First";
    for split in 0..=text.len() {
        let mut state = crate::HmacSha256::new(&[0xaa; 131]);
        state.update(&text[..split]);
        let mut copy = state.clone();
        copy.update(&text[split..]);
        assert_eq!(copy.finish(), expected);
    }
}
#[test]
fn bounded_queue_and_block_map_recycle_without_losing_live_entries() {
    let mut queue = crate::BoundedQueue::<u64, 3>::new();
    for i in 0..3 {
        assert_eq!(queue.push(i), Ok(()));
    }
    assert_eq!(queue.push(99), Err(99));
    assert_eq!(queue.pop(), Some(0));
    assert_eq!(queue.push(3), Ok(()));
    assert_eq!(queue.get(2), Some(&3));
    assert_eq!(
        (queue.pop(), queue.pop(), queue.pop(), queue.pop()),
        (Some(1), Some(2), Some(3), None)
    );
    assert_eq!(crate::BoundedQueue::<u64, 0>::new().push(1), Err(1));
    let mut words = [0; 2];
    let mut map = crate::BlockMap::new(&mut words, 70).unwrap();
    assert!(map.claim(63, 2));
    assert!(!map.claim(62, 3));
    assert_eq!(map.available(), 68);
    assert_eq!(map.allocate(3, 4, 62, 70), None);
    assert_eq!(map.allocate_from(3, 4, 65, 70), Some(65));
    assert!(map.release(63, 5));
    assert_eq!(map.largest_free(), 70);
    assert!(!map.release(0, 1));
}

#[test]
fn generations_retire_and_priority_queue_insertion_preserves_order() {
    struct Tracked<'a>(&'a core::cell::Cell<usize>);
    impl Drop for Tracked<'_> {
        fn drop(&mut self) {
            self.0.set(core::ptr::from_ref(self) as usize);
        }
    }
    let dropped_at = core::cell::Cell::new(0);
    let mut tracked = crate::GenerationPool::<Tracked<'_>, 1>::new();
    let key = match tracked.insert(Tracked(&dropped_at)) {
        Ok(key) => key,
        Err(_) => panic!("empty pool"),
    };
    let stored_at = core::ptr::from_ref(tracked.get(key).unwrap()) as usize;
    assert!(tracked.erase(key));
    assert_eq!(dropped_at.get(), stored_at);
    assert!(!tracked.erase(key));
    assert!(tracked.is_empty());
    assert_eq!(tracked.available(), 1);
    let mut pool = crate::GenerationPool::<u32, 1>::new();
    let first = pool.insert(42).unwrap();
    assert_eq!(pool.remove(first), Some(42));
    let second = pool.insert(43).unwrap();
    assert!(pool.get(first).is_none());
    assert_eq!(pool.get(second), Some(&43));
    assert_eq!(pool.remove(second), Some(43));
    for _ in 2..u16::MAX {
        let key = pool.insert(44).unwrap();
        assert_eq!(pool.remove(key), Some(44));
    }
    assert_eq!(pool.available(), 0);
    assert_eq!(pool.insert(45), Err(45));
    let mut queue = crate::BoundedQueue::<u32, 4>::new();
    queue.push(2).unwrap();
    queue.push(4).unwrap();
    queue.insert(1, 3).unwrap();
    queue.insert(0, 1).unwrap();
    assert_eq!(queue.remove(2), Some(3));
    assert_eq!(queue.insert(1, 8), Ok(()));
    assert_eq!(
        (queue.pop(), queue.pop(), queue.pop(), queue.pop()),
        (Some(1), Some(8), Some(2), Some(4))
    );
}

#[test]
fn x509_verifies_independently_signed_chain_and_enforces_ca_time_usage() {
    use crate::{X509Certificate as C, X509Error as E};
    let root = C::parse(include_bytes!("../../tests/fixtures/x509/root.der")).unwrap();
    let middle = C::parse(include_bytes!("../../tests/fixtures/x509/middle.der")).unwrap();
    let leaf = C::parse(include_bytes!("../../tests/fixtures/x509/leaf.der")).unwrap();
    assert_eq!(leaf.validate_at(1767225600, 1, 1), Ok(()));
    assert_eq!(leaf.verify_issued_by(&middle, 0), Ok(()));
    assert_eq!(middle.verify_issued_by(&root, 1), Ok(()));
    assert_eq!(root.verify_issued_by(&root, 0), Ok(()));
    assert_eq!(leaf.validate_at(0, 1, 1), Err(E::Expired));
    assert_eq!(leaf.validate_at(1767225600, 1, 2), Err(E::Constraint));
    assert_eq!(leaf.validate_at(1767225600, 32, 1), Err(E::Constraint));
    assert_eq!(leaf.verify_issued_by(&root, 0), Err(E::Constraint));
    for der in [
        include_bytes!("../../tests/fixtures/x509/middle-not-ca.der").as_slice(),
        include_bytes!("../../tests/fixtures/x509/middle-no-keycertsign.der").as_slice(),
    ] {
        assert_eq!(
            leaf.verify_issued_by(&C::parse(der).unwrap(), 0),
            Err(E::Constraint)
        );
    }
    let root = C::parse(include_bytes!(
        "../../tests/fixtures/x509/root-no-intermediate.der"
    ))
    .unwrap();
    assert_eq!(middle.verify_issued_by(&root, 1), Err(E::Constraint));
    for der in [
        include_bytes!("../../tests/fixtures/x509/leaf-unknown-critical.der").as_slice(),
        include_bytes!("../../tests/fixtures/x509/leaf-name-constraints.der").as_slice(),
    ] {
        assert_eq!(
            C::parse(der).unwrap().validate_at(1767225600, 1, 1),
            Err(E::Unsupported)
        );
    }
}
#[test]
fn x509_rejects_noncanonical_der_truncation_invalid_time_and_signature() {
    use crate::{X509Certificate as C, X509Error as E};
    let leaf = include_bytes!("../../tests/fixtures/x509/leaf.der");
    for end in 0..leaf.len() {
        assert!(C::parse(&leaf[..end]).is_err());
    }
    assert_eq!(
        C::parse(include_bytes!(
            "../../tests/fixtures/x509/leaf-duplicate.der"
        ))
        .err(),
        Some(E::Encoding)
    );
    let mut corrupt = *leaf;
    let end = corrupt.len() - 1;
    corrupt[end] ^= 1;
    assert_eq!(
        C::parse(&corrupt).unwrap().verify_issued_by(
            &C::parse(include_bytes!("../../tests/fixtures/x509/middle.der")).unwrap(),
            0
        ),
        Err(E::Signature)
    );
    let date = leaf
        .windows(13)
        .position(|s| s == b"250101000000Z")
        .unwrap();
    for invalid in [
        b"250230000000Z",
        b"250101000060Z",
        b"250101000000x",
        b"251301000000Z",
    ] {
        let mut invalid_cert = *leaf;
        invalid_cert[date..date + 13].copy_from_slice(invalid);
        assert_eq!(C::parse(&invalid_cert).err(), Some(E::Encoding));
    }
    let mut indefinite = *leaf;
    indefinite[1] = 128;
    assert_eq!(C::parse(&indefinite).err(), Some(E::Encoding));
}
