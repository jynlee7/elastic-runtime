//! Access trace: what the ledger did, in lock order. Stage 4 learns over these records.

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

use crate::gguf::TensorId;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum TraceKind {
    Hit = 0,
    Miss = 1,
    Prefetch = 2,
    Evict = 3,
    Stolen = 4,
}

impl TraceKind {
    fn from_u8(b: u8) -> Option<Self> {
        Some(match b {
            0 => Self::Hit,
            1 => Self::Miss,
            2 => Self::Prefetch,
            3 => Self::Evict,
            4 => Self::Stolen,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TraceEvent {
    pub at_ns: u64,
    pub tensor: TensorId,
    pub kind: TraceKind,
}

/// Size of one encoded record: `at_ns` (u64 LE), `tensor` (u32 LE), `kind` (u8), 3 bytes of zero.
pub const RECORD_LEN: usize = 16;

#[derive(PartialEq, Eq, Debug)]
pub enum DecodeError {
    /// The input length is not a multiple of [`RECORD_LEN`].
    Truncated,
    BadKind(u8),
}

impl TraceEvent {
    pub fn encode(&self) -> [u8; RECORD_LEN] {
        let mut out = [0u8; RECORD_LEN];
        out[..8].copy_from_slice(&self.at_ns.to_le_bytes());
        out[8..12].copy_from_slice(&self.tensor.0.to_le_bytes());
        out[12] = self.kind as u8;
        out
    }

    pub fn decode(rec: &[u8; RECORD_LEN]) -> Result<Self, DecodeError> {
        let kind = TraceKind::from_u8(rec[12]).ok_or(DecodeError::BadKind(rec[12]))?;
        Ok(Self {
            at_ns: u64::from_le_bytes(rec[..8].try_into().unwrap()),
            tensor: TensorId(u32::from_le_bytes(rec[8..12].try_into().unwrap())),
            kind,
        })
    }
}

/// Where the ledger's events go: kept in memory, or appended to a file as fixed 16-byte records.
#[derive(Default, Debug)]
pub struct TraceSink {
    events: Vec<TraceEvent>,
    file: Option<BufWriter<File>>,
    /// The first write error, reported by [`TraceSink::flush`].
    error: Option<io::Error>,
}

impl TraceSink {
    /// A sink that keeps events in memory, for [`TraceSink::events`].
    pub fn new() -> Self {
        Self::default()
    }

    /// A sink that writes each event to `path`, which is created or truncated. It keeps nothing in
    /// memory, so [`TraceSink::events`] stays empty. Call [`TraceSink::flush`] to learn whether
    /// every write succeeded.
    pub fn to_file(path: &Path) -> io::Result<Self> {
        Ok(Self {
            file: Some(BufWriter::new(File::create(path)?)),
            ..Self::default()
        })
    }

    pub fn record(&mut self, event: TraceEvent) {
        match &mut self.file {
            Some(file) if self.error.is_none() => {
                if let Err(e) = file.write_all(&event.encode()) {
                    self.error = Some(e);
                }
            }
            Some(_) => {}
            None => self.events.push(event),
        }
    }

    /// Writes buffered records out. Returns the first error a write hit since the sink was made.
    pub fn flush(&mut self) -> io::Result<()> {
        if let Some(e) = self.error.take() {
            return Err(e);
        }
        self.file.as_mut().map_or(Ok(()), Write::flush)
    }

    pub fn events(&self) -> &[TraceEvent] {
        &self.events
    }

    pub fn encode(&self) -> Vec<u8> {
        self.events.iter().flat_map(TraceEvent::encode).collect()
    }

    pub fn decode(bytes: &[u8]) -> Result<Vec<TraceEvent>, DecodeError> {
        let (records, rest) = bytes.as_chunks::<RECORD_LEN>();
        if !rest.is_empty() {
            return Err(DecodeError::Truncated);
        }
        records.iter().map(TraceEvent::decode).collect()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;
    use std::thread;

    use super::*;
    use crate::gguf::testutil::TempFile;

    #[test]
    fn records_round_trip_through_fixed_16_byte_encoding() {
        let mut sink = TraceSink::new();
        for (i, kind) in [
            TraceKind::Hit,
            TraceKind::Miss,
            TraceKind::Prefetch,
            TraceKind::Evict,
            TraceKind::Stolen,
        ]
        .into_iter()
        .enumerate()
        {
            sink.record(TraceEvent {
                at_ns: u64::MAX - i as u64,
                tensor: TensorId(i as u32 * 1000),
                kind,
            });
        }
        let bytes = sink.encode();
        assert_eq!(bytes.len(), 5 * RECORD_LEN);
        assert_eq!(TraceSink::decode(&bytes).unwrap(), sink.events());
    }

    #[test]
    fn a_file_sink_writes_the_same_records_it_would_keep() {
        let file = TempFile::with_bytes(&[]).unwrap();
        let events = [
            TraceEvent {
                at_ns: 7,
                tensor: TensorId(3),
                kind: TraceKind::Miss,
            },
            TraceEvent {
                at_ns: 9,
                tensor: TensorId(4),
                kind: TraceKind::Evict,
            },
        ];
        let mut sink = TraceSink::to_file(file.path()).unwrap();
        for e in events {
            sink.record(e);
        }
        sink.flush().unwrap();
        assert!(
            sink.events().is_empty(),
            "a file sink keeps nothing in memory"
        );
        let written = std::fs::read(file.path()).unwrap();
        assert_eq!(TraceSink::decode(&written).unwrap(), events);
    }

    #[test]
    fn file_sinks_open_at_once_write_to_separate_files() {
        // Tests run in parallel in one process, so a path may not depend on the process alone.
        let barrier = Barrier::new(4);
        thread::scope(|scope| {
            for t in 0..4 {
                let barrier = &barrier;
                scope.spawn(move || {
                    let file = TempFile::with_bytes(&[]).unwrap();
                    let mut sink = TraceSink::to_file(file.path()).unwrap();
                    barrier.wait();
                    let events: Vec<_> = (0..50)
                        .map(|at_ns| TraceEvent {
                            at_ns,
                            tensor: TensorId(t),
                            kind: TraceKind::Hit,
                        })
                        .collect();
                    for e in &events {
                        sink.record(*e);
                    }
                    sink.flush().unwrap();
                    barrier.wait();
                    let written = TraceSink::decode(&std::fs::read(file.path()).unwrap()).unwrap();
                    assert!(
                        written == events,
                        "sink {t} read back records it did not write"
                    );
                });
            }
        });
    }

    #[test]
    fn rejects_truncated_and_unknown_kinds() {
        assert_eq!(TraceSink::decode(&[0; 17]), Err(DecodeError::Truncated));
        let mut rec = [0u8; RECORD_LEN];
        rec[12] = 9;
        assert_eq!(TraceSink::decode(&rec), Err(DecodeError::BadKind(9)));
    }
}
