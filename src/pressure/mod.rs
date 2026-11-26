//! Memory-pressure events from the kernel.
//!
//! [`subscribe`] yields the current level first, then one event per transition. Dropping the
//! [`Subscription`] cancels the dispatch source. All FFI lives in [`sys`].

mod sys;

use std::{
    io,
    sync::mpsc::{self, Receiver},
    time::{Duration, SystemTime},
};

use crate::stats::{PressureLevel, SystemMemory};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PressureEvent {
    pub at: SystemTime,
    pub level: PressureLevel,
}

/// Decodes a `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` data mask. The mask can hold several bits;
/// the most severe wins.
fn decode_mask(mask: usize) -> Option<PressureLevel> {
    [
        (0x4, PressureLevel::Critical),
        (0x2, PressureLevel::Warn),
        (0x1, PressureLevel::Normal),
    ]
    .into_iter()
    .find_map(|(bit, level)| (mask & bit != 0).then_some(level))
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
pub fn subscribe_with(mut f: impl FnMut(PressureEvent) + Send + 'static) -> io::Result<Listener> {
    f(PressureEvent {
        at: SystemTime::now(),
        level: SystemMemory::read()?.pressure,
    });
    let source = sys::Source::new(move |mask| {
        if let Some(level) = decode_mask(mask) {
            f(PressureEvent {
                at: SystemTime::now(),
                level,
            });
        }
    })?;
    Ok(Listener { _source: source })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_decodes_each_level() {
        assert_eq!(decode_mask(0x1), Some(PressureLevel::Normal));
        assert_eq!(decode_mask(0x2), Some(PressureLevel::Warn));
        assert_eq!(decode_mask(0x4), Some(PressureLevel::Critical));
    }

    #[test]
    fn mask_with_several_bits_takes_the_most_severe() {
        assert_eq!(decode_mask(0x3), Some(PressureLevel::Warn));
        assert_eq!(decode_mask(0x7), Some(PressureLevel::Critical));
    }

    #[test]
    fn empty_or_unknown_mask_decodes_to_nothing() {
        assert_eq!(decode_mask(0), None);
        assert_eq!(decode_mask(0x8), None);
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
