//! The parser must not reserve memory for a tensor count it has not read yet.
//!
//! This file is its own test crate, so the counting allocator below sees only this test.

use std::alloc::{GlobalAlloc, Layout, System};
use std::io::Cursor;
use std::sync::atomic::{AtomicUsize, Ordering};

use elastic::gguf::{parse_reader, testutil::GgufBuilder};

struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let live = LIVE.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
        PEAK.fetch_max(live, Ordering::Relaxed);
        // SAFETY: forwarding the caller's layout to the system allocator.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
        // SAFETY: `ptr` came from `alloc` above with this layout.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

#[test]
fn a_large_declared_tensor_count_is_not_reserved_up_front() {
    // 64 MiB of input passes the count check for about 2.8 million tensors (24 bytes is the
    // smallest tensor record). The bytes after the header are zeros, so the first record has an
    // empty name and zero dims and is rejected. Reserving the declared count first would take
    // hundreds of MiB before that.
    let mut bytes = GgufBuilder::new().build();
    let len = 64u64 << 20;
    let count = len / 24 - 1024;
    bytes[8..16].copy_from_slice(&count.to_le_bytes());
    bytes.resize(len as usize, 0);

    let before = LIVE.load(Ordering::Relaxed);
    PEAK.store(before, Ordering::Relaxed);
    let result = parse_reader(Cursor::new(&bytes), len);
    let peak = PEAK.load(Ordering::Relaxed) - before;

    assert!(result.is_err(), "zeroed records must not parse");
    assert!(
        peak < 1 << 20,
        "parse allocated {peak} bytes for a {count}-tensor header"
    );
}
