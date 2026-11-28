//! Memory-pressure events from the kernel.
//!
//! [`subscribe`] yields the current level first, then one event per transition. Dropping the
//! [`Subscription`] cancels the dispatch source. All FFI lives in [`sys`].

mod sys;

use std::{
    io,
    sync::{
        Arc, Mutex,
        mpsc::{self, Receiver},
    },
    time::{Duration, SystemTime},
};

use crate::stats::{PressureLevel, SystemMemory};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PressureEvent {
    pub at: SystemTime,
    pub level: PressureLevel,
}

/// `DISPATCH_MEMORYPRESSURE_NORMAL | WARN | CRITICAL`, the bits a dispatch event can carry.
const PRESSURE_BITS: usize = 0x1 | 0x2 | 0x4;

/// The last level handed to the callback, `None` until the first one.
///
/// libdispatch ORs the bits of every kernel note that arrives before the handler runs, so a
/// Critical then Normal pair arrives as 0x5. The mask only says the level moved; the level
/// itself is re-read.
struct Emitted(Option<PressureLevel>);

impl Emitted {
    /// The event to emit for a dispatch event with `mask`, given the level read after it.
    fn on_signal(&mut self, mask: usize, current: PressureLevel) -> Option<PressureLevel> {
        let last = self.0?;
        if mask & PRESSURE_BITS == 0 || current == last {
            return None;
        }
        self.0 = Some(current);
        Some(current)
    }
}

/// Pressure events, oldest first. Iterating blocks until the next event.
pub struct Subscription {
    events: Receiver<PressureEvent>,
    _listener: Listener,
}

impl Subscription {
    /// Blocks for the next event.
    pub fn recv(&self) -> Option<PressureEvent> {
        self.events.recv().ok()
    }

    /// Waits up to `timeout` for the next event.
    pub fn recv_timeout(&self, timeout: Duration) -> Option<PressureEvent> {
        self.events.recv_timeout(timeout).ok()
    }
}

impl Iterator for Subscription {
    type Item = PressureEvent;

    fn next(&mut self) -> Option<PressureEvent> {
        self.recv()
    }
}

/// A running [`subscribe_with`]. Dropping it cancels delivery.
pub struct Listener {
    _source: sys::Source,
}

/// Starts listening. The first event is the level at subscribe time, so a consumer knows its
/// starting state; later events are transitions reported by the kernel.
///
/// The kernel notifies only processes with a large enough footprint: on a macos-15 runner an
/// 8 MB process got no transitions and a 16 MB one got all of them. A process with nothing to
/// give back sees only the first event.
pub fn subscribe() -> io::Result<Subscription> {
    let (tx, events) = mpsc::channel();
    let listener = subscribe_with(move |event| {
        // The receiver is gone once the subscription drops; the cancel is already in flight.
        let _ = tx.send(event);
    })?;
    Ok(Subscription {
        events,
        _listener: listener,
    })
}

/// [`subscribe`] with a callback. `f` gets the current level on the calling thread before this
/// returns, then each transition on a dispatch queue.
pub fn subscribe_with(f: impl FnMut(PressureEvent) + Send + 'static) -> io::Result<Listener> {
    let state = Arc::new(Mutex::new((f, Emitted(None))));
    // Held until the first event is out, so a transition cannot be emitted ahead of it.
    let mut first = state.lock().unwrap();
    let shared = Arc::clone(&state);
    // Live before the first read, so a transition right after that read is still delivered.
    let source = sys::Source::new(move |mask| {
        let Ok(mut state) = shared.lock() else { return };
        let (f, emitted) = &mut *state;
        let Ok(memory) = SystemMemory::read() else {
            return;
        };
        if let Some(level) = emitted.on_signal(mask, memory.pressure) {
            f(PressureEvent {
                at: SystemTime::now(),
                level,
            });
        }
    })?;
    let level = SystemMemory::read()?.pressure;
    let (f, emitted) = &mut *first;
    f(PressureEvent {
        at: SystemTime::now(),
        level,
    });
    emitted.0 = Some(level);
    drop(first);
    Ok(Listener { _source: source })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coalesced_mask_reports_the_level_read_after_it() {
        // Critical then Normal, ORed into one event, while the system is back at Normal.
        let mut emitted = Emitted(Some(PressureLevel::Warn));
        assert_eq!(
            emitted.on_signal(0x5, PressureLevel::Normal),
            Some(PressureLevel::Normal)
        );
    }

    #[test]
    fn an_event_with_no_level_change_emits_nothing() {
        let mut emitted = Emitted(Some(PressureLevel::Normal));
        assert_eq!(emitted.on_signal(0x5, PressureLevel::Normal), None);
        assert_eq!(
            emitted.on_signal(0x2, PressureLevel::Warn),
            Some(PressureLevel::Warn)
        );
        assert_eq!(emitted.on_signal(0x2, PressureLevel::Warn), None);
    }

    #[test]
    fn nothing_is_emitted_before_the_first_level_or_without_pressure_bits() {
        assert_eq!(Emitted(None).on_signal(0x4, PressureLevel::Critical), None);
        let mut emitted = Emitted(Some(PressureLevel::Normal));
        assert_eq!(emitted.on_signal(0, PressureLevel::Warn), None);
        assert_eq!(emitted.on_signal(0x8, PressureLevel::Warn), None);
    }

    #[test]
    fn subscribe_yields_the_current_level_first() {
        let before = SystemMemory::read().unwrap().pressure;
        let sub = subscribe().unwrap();
        let after = SystemMemory::read().unwrap().pressure;
        let first = sub.recv_timeout(Duration::from_secs(1)).unwrap();
        // The level could change between reads, but not to something neither read saw.
        assert!([before, after].contains(&first.level));
    }

    #[test]
    fn dropping_a_subscription_is_clean() {
        for _ in 0..50 {
            drop(subscribe().unwrap());
        }
    }
}
