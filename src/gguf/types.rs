//! ggml tensor types. A closed enum: an id this table does not know is a parse error.

/// The ggml tensor types this parser understands.
///
/// Ids, block sizes and type sizes come from ggml's type traits table
/// (`type_traits[]` in `ggml/src/ggml.c`, ids from `enum ggml_type` in `ggml/include/ggml.h`;
/// `QK4_0`/`QK_K` and the `block_*` structs fix the sizes). Ids 4 and 5 (Q4_2, Q4_3),
/// 31 to 33 (the Q4_0 repack variants) and 36 to 38 (the IQ4_NL repack variants) are removed or
/// never stored in files, so they are unknown.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    Iq2Xxs,
    Iq2Xs,
    Iq3Xxs,
    Iq1S,
    Iq4Nl,
    Iq3S,
    Iq2S,
    Iq4Xs,
    I8,
    I16,
    I32,
    I64,
    F64,
    Iq1M,
    Bf16,
    Tq1_0,
    Tq2_0,
    Mxfp4,
}

impl GgmlType {
    /// `(type, ggml id, elements per block, bytes per block)`.
    const TABLE: [(GgmlType, u32, u64, u64); 32] = [
        (GgmlType::F32, 0, 1, 4),
        (GgmlType::F16, 1, 1, 2),
        (GgmlType::Q4_0, 2, 32, 18),
        (GgmlType::Q4_1, 3, 32, 20),
        (GgmlType::Q5_0, 6, 32, 22),
        (GgmlType::Q5_1, 7, 32, 24),
        (GgmlType::Q8_0, 8, 32, 34),
        (GgmlType::Q8_1, 9, 32, 36),
        (GgmlType::Q2K, 10, 256, 84),
        (GgmlType::Q3K, 11, 256, 110),
        (GgmlType::Q4K, 12, 256, 144),
        (GgmlType::Q5K, 13, 256, 176),
        (GgmlType::Q6K, 14, 256, 210),
        (GgmlType::Q8K, 15, 256, 292),
        (GgmlType::Iq2Xxs, 16, 256, 66),
        (GgmlType::Iq2Xs, 17, 256, 74),
        (GgmlType::Iq3Xxs, 18, 256, 98),
        (GgmlType::Iq1S, 19, 256, 50),
        (GgmlType::Iq4Nl, 20, 32, 18),
        (GgmlType::Iq3S, 21, 256, 110),
        (GgmlType::Iq2S, 22, 256, 82),
        (GgmlType::Iq4Xs, 23, 256, 136),
        (GgmlType::I8, 24, 1, 1),
        (GgmlType::I16, 25, 1, 2),
        (GgmlType::I32, 26, 1, 4),
        (GgmlType::I64, 27, 1, 8),
        (GgmlType::F64, 28, 1, 8),
        (GgmlType::Iq1M, 29, 256, 56),
        (GgmlType::Bf16, 30, 1, 2),
        (GgmlType::Tq1_0, 34, 256, 54),
        (GgmlType::Tq2_0, 35, 256, 66),
        (GgmlType::Mxfp4, 39, 32, 17),
    ];

    fn row(self) -> &'static (GgmlType, u32, u64, u64) {
        Self::TABLE
            .iter()
            .find(|r| r.0 == self)
            .expect("every variant is in TABLE")
    }

    pub fn from_id(id: u32) -> Option<Self> {
        Self::TABLE.iter().find(|r| r.1 == id).map(|r| r.0)
    }

    /// The id stored in the file.
    pub fn id(self) -> u32 {
        self.row().1
    }

    /// Elements per quantization block (1 for unquantized types).
    pub fn block_size(self) -> u64 {
        self.row().2
    }

    /// Bytes per block.
    pub fn type_size(self) -> u64 {
        self.row().3
    }

    /// Bytes for a tensor of these dims. `None` when the first dim is not a whole number of
    /// blocks (ggml requires rows to be block multiples), or on overflow.
    pub fn tensor_bytes(self, dims: &[u64]) -> Option<u64> {
        let (&row, rest) = dims.split_first()?;
        if row % self.block_size() != 0 {
            return None;
        }
        let mut n = row / self.block_size();
        for &d in rest {
            n = n.checked_mul(d)?;
        }
        n.checked_mul(self.type_size())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_round_trip_and_are_unique() {
        for (ty, id, _, _) in GgmlType::TABLE {
            assert_eq!(GgmlType::from_id(id), Some(ty));
            assert_eq!(ty.id(), id);
        }
        for removed in [4, 5, 31, 32, 33, 36, 37, 38] {
            assert_eq!(GgmlType::from_id(removed), None);
        }
        assert_eq!(GgmlType::from_id(34), Some(GgmlType::Tq1_0));
        assert_eq!(GgmlType::from_id(35), Some(GgmlType::Tq2_0));
        assert_eq!(GgmlType::from_id(39), Some(GgmlType::Mxfp4));
        assert_eq!(GgmlType::from_id(9999), None);
    }

    #[test]
    fn byte_lengths() {
        assert_eq!(GgmlType::F32.tensor_bytes(&[4, 3]), Some(48));
        assert_eq!(GgmlType::Q4_0.tensor_bytes(&[64, 2]), Some(2 * 2 * 18));
        assert_eq!(GgmlType::Q4K.tensor_bytes(&[256]), Some(144));
        assert_eq!(GgmlType::Q4K.tensor_bytes(&[100]), None);
        assert_eq!(GgmlType::Mxfp4.tensor_bytes(&[32]), Some(17));
        assert_eq!(GgmlType::Tq1_0.tensor_bytes(&[256]), Some(54));
        assert_eq!(GgmlType::Tq2_0.tensor_bytes(&[256]), Some(66));
        assert_eq!(GgmlType::F32.tensor_bytes(&[u64::MAX, 2]), None);
        assert_eq!(GgmlType::F32.tensor_bytes(&[]), None);
    }
}
