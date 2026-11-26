//! Access trace: what the ledger did, in lock order. Stage 4 learns over these records.

use super::ledger::TensorId;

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

/// Collects events in memory. PR 4 adds the file writer over [`TraceSink::encode`].
#[derive(Default, Debug)]
pub struct TraceSink {
    events: Vec<TraceEvent>,
}

impl TraceSink {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record(&mut self, event: TraceEvent) {
        self.events.push(event);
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
    use super::*;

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
    fn rejects_truncated_and_unknown_kinds() {
        assert_eq!(TraceSink::decode(&[0; 17]), Err(DecodeError::Truncated));
        let mut rec = [0u8; RECORD_LEN];
        rec[12] = 9;
        assert_eq!(TraceSink::decode(&rec), Err(DecodeError::BadKind(9)));
    }
}
