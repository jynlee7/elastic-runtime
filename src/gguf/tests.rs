use std::io::Cursor;

use super::testutil::{GgufBuilder, sample};
use super::*;

fn parse_bytes(bytes: &[u8]) -> Result<ModelIndex, GgufError> {
    parse_reader(Cursor::new(bytes), bytes.len() as u64)
}

#[test]
fn round_trips_the_synthetic_file() {
    let bytes = sample().build();
    let idx = parse_bytes(&bytes).unwrap();

    assert_eq!(idx.len(), 6);
    assert_eq!(idx.architecture(), Some("llama"));
    assert_eq!(idx.alignment(), 32);
    assert_eq!(idx.data_start() % 32, 0);
    assert_eq!(idx.file_len(), Bytes(bytes.len() as u64));

    let names: Vec<_> = idx.iter().map(|(_, t)| t.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "token_embd.weight",
            "blk.0.attn_norm.weight",
            "blk.0.attn_q.weight",
            "blk.1.attn_norm.weight",
            "blk.1.attn_q.weight",
            "output_norm.weight",
        ]
    );

    let q = idx.get(idx.by_name("blk.0.attn_q.weight").unwrap());
    assert_eq!(q.dtype, GgmlType::Q4K);
    assert_eq!(q.dims, [256, 4]);
    assert_eq!(q.len, Bytes(4 * 144));
    // Tensor bytes are filled with index + 1, so offset and length are checked against content.
    let span = &bytes[q.offset as usize..(q.offset + q.len.0) as usize];
    assert!(span.iter().all(|&b| b == 3));

    let embd = idx.get(idx.by_name("token_embd.weight").unwrap());
    assert_eq!(embd.offset, idx.data_start());
    assert_eq!(embd.len, Bytes(8 * 2 * 34));
    assert!(idx.by_name("missing").is_none());
}

#[test]
fn offsets_follow_the_stated_alignment() {
    let bytes = sample().alignment(64).build();
    let idx = parse_bytes(&bytes).unwrap();
    assert_eq!(idx.alignment(), 64);
    assert_eq!(idx.data_start() % 64, 0);
    for (_, t) in idx.iter() {
        assert_eq!((t.offset - idx.data_start()) % 64, 0);
    }
}

#[test]
fn missing_architecture_is_none() {
    let bytes = sample().architecture(None).build();
    assert_eq!(parse_bytes(&bytes).unwrap().architecture(), None);
}

#[test]
fn block_groups() {
    let idx = parse_bytes(&sample().build()).unwrap();
    let q1 = idx.by_name("blk.1.attn_q.weight").unwrap();
    let group: Vec<_> = idx
        .block_group(q1)
        .iter()
        .map(|&i| idx.get(i).name.as_str())
        .collect();
    assert_eq!(group, ["blk.1.attn_norm.weight", "blk.1.attn_q.weight"]);
    assert_eq!(idx.get(q1).block(), Some(1));

    let embd = idx.by_name("token_embd.weight").unwrap();
    assert!(idx.block_group(embd).is_empty());
    assert!(idx.block_tensors(7).is_empty());
}

#[test]
fn block_parsing_is_strict() {
    let t = |name: &str| TensorInfo {
        name: name.into(),
        dtype: GgmlType::F32,
        dims: vec![1],
        offset: 0,
        len: Bytes(4),
    };
    assert_eq!(t("blk.12.ffn_up.weight").block(), Some(12));
    assert_eq!(t("blk..x").block(), None);
    assert_eq!(t("blk.x.y").block(), None);
    assert_eq!(t("blk.3").block(), None);
    assert_eq!(t("blk.99999999999.x").block(), None);
}

#[test]
fn truncation_at_every_point_is_an_error() {
    let bytes = sample().build();
    let data_start = parse_bytes(&bytes).unwrap().data_start() as usize;
    // Every cut inside the header fails. Cuts inside the data fail as a span past EOF.
    for cut in 0..bytes.len() {
        let r = parse_bytes(&bytes[..cut]);
        assert!(
            r.is_err(),
            "cut at {cut} of {} (data starts {data_start}) parsed",
            bytes.len()
        );
    }
}

#[test]
fn truncation_reports_the_right_kind() {
    let bytes = sample().build();
    assert!(matches!(
        parse_bytes(&bytes[..2]),
        Err(GgufError::Truncated { .. })
    ));
    assert!(matches!(
        parse_bytes(&bytes[..20]),
        Err(GgufError::Truncated { .. })
    ));
    let last = bytes.len() - 1;
    assert!(matches!(
        parse_bytes(&bytes[..last]),
        Err(GgufError::SpanPastEof { .. })
    ));
}

#[test]
fn bad_magic_and_version() {
    let mut bytes = sample().build();
    bytes[0] = b'X';
    assert!(matches!(parse_bytes(&bytes), Err(GgufError::BadMagic(_))));

    let mut bytes = sample().build();
    bytes[4] = 2;
    assert!(matches!(
        parse_bytes(&bytes),
        Err(GgufError::UnsupportedVersion(2))
    ));
}

#[test]
fn unknown_type_is_an_error() {
    for id in [4, 31, 9999] {
        let bytes = GgufBuilder::new().tensor_raw_type("w", id, &[32]).build();
        match parse_bytes(&bytes) {
            Err(GgufError::UnknownTensorType { id: got, .. }) => assert_eq!(got, id),
            other => panic!("expected unknown type, got {other:?}"),
        }
    }
}

#[test]
fn parses_gpt_oss_mxfp4_experts() {
    // gpt-oss stores its MoE expert tensors as MXFP4 (ggml id 39): 17 bytes per 32 elements.
    let mxfp4 = GgmlType::from_id(39).expect("MXFP4 is a known type");
    let builder = GgufBuilder::new().tensor("blk.0.ffn_down_exps.weight", mxfp4, &[2880, 2880, 32]);
    let idx = parse_bytes(&builder.build()).unwrap();

    let table: Vec<_> = idx.iter().map(|(_, t)| t.clone()).collect();
    assert_eq!(table, builder.expected_table());
    assert_eq!(table[0].len, Bytes(2880 / 32 * 17 * 2880 * 32));
}

#[test]
fn parses_gguf_py_types_40_to_43() {
    // Written by llama.cpp 9fa7a33's gguf-py (testdata/write_types_40_43.py). The expected
    // (name, id, dims, offset, len) rows are what gguf-py's GGUFReader prints for the file.
    let bytes = include_bytes!("testdata/types_40_43.gguf");
    let idx = parse_bytes(bytes).unwrap();

    let got: Vec<_> = idx
        .iter()
        .map(|(_, t)| {
            (
                t.name.as_str(),
                t.dtype.id(),
                t.dims.clone(),
                t.offset,
                t.len.0,
            )
        })
        .collect();
    assert_eq!(
        got,
        [
            ("nvfp4", 40, vec![64, 2], 256, 72),
            ("q1_0", 41, vec![128, 1], 352, 18),
            ("q2_0", 42, vec![128, 3], 384, 108),
            ("f8_e4m3", 43, vec![5, 2], 512, 10),
        ]
    );
    assert_eq!(idx.iter().map(|(_, t)| t.len.0).sum::<u64>(), 208);
    for (i, (_, t)) in idx.iter().enumerate() {
        let span = &bytes[t.offset as usize..(t.offset + t.len.0) as usize];
        assert!(span.iter().all(|&b| b == i as u8 + 1), "{} bytes", t.name);
    }
}

#[test]
fn span_past_eof_is_an_error() {
    let mut bytes = GgufBuilder::new().tensor("w", GgmlType::F32, &[16]).build();
    bytes.truncate(bytes.len() - 1);
    assert!(matches!(
        parse_bytes(&bytes),
        Err(GgufError::SpanPastEof { .. })
    ));

    // Patch the one tensor's offset field, the last 8 header bytes when alignment is 1.
    let mut far = GgufBuilder::new()
        .alignment(1)
        .tensor("w", GgmlType::F32, &[16])
        .build();
    let data_start = far.len() - 64;
    far[data_start - 8..data_start].copy_from_slice(&(u64::MAX - 8).to_le_bytes());
    assert!(matches!(
        parse_bytes(&far),
        Err(GgufError::SpanPastEof { .. })
    ));
}

#[test]
fn overlap_is_an_error() {
    let bytes = GgufBuilder::new()
        .tensor("a", GgmlType::F32, &[16])
        .tensor_at("b", GgmlType::F32, &[16], 32)
        .build();
    match parse_bytes(&bytes) {
        Err(GgufError::Overlap { a, b }) => assert_eq!((a.as_str(), b.as_str()), ("a", "b")),
        other => panic!("expected overlap, got {other:?}"),
    }
}

#[test]
fn touching_spans_and_empty_tensors_are_fine() {
    let bytes = GgufBuilder::new()
        .tensor("a", GgmlType::F32, &[16])
        .tensor_at("b", GgmlType::F32, &[8], 64)
        .tensor_at("empty", GgmlType::F32, &[0], 32)
        .build();
    assert_eq!(parse_bytes(&bytes).unwrap().len(), 3);
}

#[test]
fn duplicate_names_and_bad_dims_are_errors() {
    let dup = GgufBuilder::new()
        .tensor("a", GgmlType::F32, &[8])
        .tensor("a", GgmlType::F32, &[8])
        .build();
    assert!(matches!(
        parse_bytes(&dup),
        Err(GgufError::DuplicateTensor(_))
    ));

    // Q4_0 rows must be multiples of 32; the builder refuses, so patch the dim in place.
    let mut bytes = GgufBuilder::new()
        .tensor("w", GgmlType::Q4_0, &[32])
        .build();
    // Name is length-prefixed, then a u32 dim count, then the first dim.
    let name = bytes
        .windows(9)
        .position(|w| w == [1, 0, 0, 0, 0, 0, 0, 0, b'w'])
        .unwrap();
    let dim_at = name + 9 + 4;
    bytes[dim_at..dim_at + 8].copy_from_slice(&33u64.to_le_bytes());
    assert!(matches!(
        parse_bytes(&bytes),
        Err(GgufError::BadTensor { .. })
    ));
}

#[test]
fn absurd_counts_are_rejected_without_allocating() {
    let good = sample().build();

    let mut bytes = good.clone();
    bytes[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(matches!(
        parse_bytes(&bytes),
        Err(GgufError::AbsurdCount { what: "tensor", .. })
    ));

    let mut bytes = good.clone();
    bytes[16..24].copy_from_slice(&(1u64 << 40).to_le_bytes());
    assert!(matches!(
        parse_bytes(&bytes),
        Err(GgufError::AbsurdCount {
            what: "metadata",
            ..
        })
    ));

    // A string length bigger than the file.
    let mut bytes = good.clone();
    bytes[24..32].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(parse_bytes(&bytes).is_err());
}

#[test]
fn absurd_array_count_is_rejected() {
    // One kv pair: key "k", type array of u8 with a count far past EOF.
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"GGUF");
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    bytes.extend_from_slice(&1u64.to_le_bytes());
    bytes.extend_from_slice(&1u64.to_le_bytes());
    bytes.push(b'k');
    bytes.extend_from_slice(&9u32.to_le_bytes());
    bytes.extend_from_slice(&0u32.to_le_bytes());
    bytes.extend_from_slice(&u64::MAX.to_le_bytes());
    assert!(matches!(
        parse_bytes(&bytes),
        Err(GgufError::AbsurdCount { what: "array", .. })
    ));
}

#[test]
fn zero_alignment_is_an_error() {
    let bytes = sample().alignment(0).build();
    assert!(matches!(
        parse_bytes(&bytes),
        Err(GgufError::BadMetadata(_))
    ));
}

#[test]
fn alignment_must_be_a_power_of_two() {
    for alignment in [3, 24] {
        let bytes = sample().alignment(alignment).build();
        assert!(
            matches!(parse_bytes(&bytes), Err(GgufError::BadMetadata(_))),
            "alignment {alignment} parsed"
        );
    }
    let idx = parse_bytes(&sample().alignment(1).build()).unwrap();
    assert_eq!(idx.alignment(), 1);
}

#[test]
fn misaligned_tensor_offset_is_an_error() {
    let bytes = GgufBuilder::new()
        .tensor("a", GgmlType::F32, &[4])
        .tensor_at("b", GgmlType::F32, &[4], 17)
        .build();
    match parse_bytes(&bytes) {
        Err(GgufError::BadTensor { tensor, .. }) => assert_eq!(tensor, "b"),
        other => panic!("expected a misaligned tensor error, got {other:?}"),
    }
}

#[test]
fn random_mutations_never_panic() {
    let good = sample().build();
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for _ in 0..20_000 {
        let mut bytes = good.clone();
        for _ in 0..1 + next() % 4 {
            let at = (next() % bytes.len() as u64) as usize;
            bytes[at] = next() as u8;
        }
        if next() % 4 == 0 {
            bytes.truncate((next() % bytes.len() as u64) as usize);
        }
        // Any outcome is fine except a panic or an allocation blow-up.
        let _ = parse_bytes(&bytes);
    }
}

#[test]
fn builds_and_parses_more_than_255_tensors() {
    let mut b = GgufBuilder::new();
    for i in 0..300 {
        b = b.tensor(&format!("blk.{i}.attn_norm.weight"), GgmlType::F32, &[8]);
    }
    let idx = parse_bytes(&b.build()).unwrap();
    assert_eq!(idx.len(), 300);
}
