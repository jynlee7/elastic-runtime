use std::fs::File;
use std::path::Path;

use elastic::gguf::testutil::{TempFile, sample};
use elastic::gguf::{GgmlType, parse};

#[test]
fn parses_a_synthetic_file_from_disk() {
    let tmp = TempFile::with_bytes(&sample().build()).unwrap();
    let idx = parse(&File::open(tmp.path()).unwrap()).unwrap();
    assert_eq!(idx.len(), 6);
    let t = idx.get(idx.by_name("output_norm.weight").unwrap());
    assert_eq!(t.dtype, GgmlType::Bf16);
}

#[test]
fn real_file_index_is_consistent() {
    let path =
        Path::new("/Users/leej741/.cache/qmd/models/hf_tobil_qmd-query-expansion-1.7B-q4_k_m.gguf");
    let Ok(file) = File::open(path) else {
        eprintln!("skipping: {} not present", path.display());
        return;
    };
    let file_len = file.metadata().unwrap().len();
    let idx = parse(&file).unwrap();

    assert_eq!(idx.len(), 311);
    assert_eq!(idx.file_len().0, file_len);
    assert!(idx.architecture().is_some());

    let mut prev_end = idx.data_start();
    let mut total = 0u64;
    for (_, t) in idx.iter() {
        assert!(
            t.offset >= prev_end,
            "{} overlaps or is out of order",
            t.name
        );
        assert!(t.offset + t.len.0 <= file_len, "{} runs past EOF", t.name);
        total += t.len.0;
        prev_end = t.offset + t.len.0;
    }

    // Lengths plus alignment padding fill the data section, up to the final tensor's padding.
    let data = file_len - idx.data_start();
    let slack = data - total;
    assert!(
        slack <= idx.len() as u64 * (idx.alignment() - 1),
        "{slack} bytes of padding"
    );
    assert!(file_len - prev_end < idx.alignment());

    let (_, big) = idx.iter().max_by_key(|(_, t)| t.len).unwrap();
    println!(
        "{} tensors, arch {:?}, data_start {}, padding {}; largest {} {:?} {:?} = {} bytes",
        idx.len(),
        idx.architecture(),
        idx.data_start(),
        slack,
        big.name,
        big.dtype,
        big.dims,
        big.len.0
    );
}
