use std::fs;
use std::path::PathBuf;

use pan_tompkins_gedk::PanTompkins;

const VECTORS: &[&str] = &[
    "ecg_real",
    "impulse",
    "silence",
    "extreme_swings",
    "synthetic_qrs_100k",
];

fn oracle_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../oracle")
}

fn load_i16_le(path: &PathBuf) -> Vec<i16> {
    let bytes = fs::read(path).expect("read oracle input");
    assert_eq!(bytes.len() % 2, 0);
    bytes
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect()
}

fn records_to_le_bytes(recs: &[[i32; 14]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(recs.len() * 56);
    for r in recs {
        for &v in r {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

#[test]
fn exact_byte_parity_all_five_oracle_vectors() {
    let dir = oracle_dir();
    for &name in VECTORS {
        let input = load_i16_le(&dir.join("inputs").join(format!("{name}.i16.bin")));
        let expected = fs::read(dir.join("golden").join(format!("{name}.out.bin")))
            .expect("read oracle golden");
        assert_eq!(expected.len(), input.len() * 56);

        let mut engine = PanTompkins::new();
        let mut out = vec![[0i32; 14]; input.len()];
        engine.process_block(&input, &mut out);
        let actual = records_to_le_bytes(&out);

        if actual != expected {
            for (idx, (a, e)) in actual
                .chunks_exact(56)
                .zip(expected.chunks_exact(56))
                .enumerate()
            {
                if a != e {
                    let a_fields: Vec<i32> = a
                        .chunks_exact(4)
                        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    let e_fields: Vec<i32> = e
                        .chunks_exact(4)
                        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    panic!(
                        "vector {name} diverged at sample {idx}: actual={a_fields:?} expected={e_fields:?}"
                    );
                }
            }
        }
        assert_eq!(actual, expected, "vector {name} byte parity failed");

        if name == "synthetic_qrs_100k" {
            // Verify zero MVA accumulator drift over 100,000 samples.
            assert_eq!(
                engine.preproc.mv_sum as u32,
                engine.preproc.recompute_mva_sum(),
                "MVA accumulator drifted on synthetic_qrs_100k"
            );
        }
    }
}

#[test]
fn safe_hr_getters_no_div_by_zero() {
    let mut engine = PanTompkins::new();
    // Initial RR_M = 200 at Fs = 200 Hz => 60 BPM.
    assert_eq!(engine.detector.short_time_hr_bpm(200), Some(60));
    assert_eq!(engine.detector.long_time_hr_bpm(200), Some(60));
    // Fast HR (RR_M = 100 < Fs = 200) caused SIGFPE in upstream PanTompkins.c!
    engine.detector.recent_rr_m = 100;
    engine.detector.rr_m = 100;
    assert_eq!(engine.detector.short_time_hr_bpm(200), Some(120));
    assert_eq!(engine.detector.long_time_hr_bpm(200), Some(120));
    // Zero RR or Fs returns None safely instead of trapping.
    engine.detector.recent_rr_m = 0;
    assert_eq!(engine.detector.short_time_hr_bpm(200), None);
    assert_eq!(engine.detector.long_time_hr_bpm(0), None);
}
