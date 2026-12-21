//! Opt-in verified Rattle kernels for Pan-Tompkins.
//!
//! Runtime selector: `PAN_TOMPKINS_RATTLE=rust|preproc|detector|all|opt`
//! Default when `--features rattle` is enabled and env var is unset: `all`.

use std::sync::OnceLock;

use crate::detector::DetectorState;
use crate::preproc::{PreprocOut, PreprocState};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    Rust,
    Preproc,
    Detector,
    All,
    Opt,
}

impl Kernel {
    pub fn selected() -> Self {
        static SELECTED: OnceLock<Kernel> = OnceLock::new();
        *SELECTED.get_or_init(|| match std::env::var("PAN_TOMPKINS_RATTLE").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("all") => Self::All,
            Ok("rust") => Self::Rust,
            Ok("preproc") => Self::Preproc,
            Ok("detector") => Self::Detector,
            Ok("opt") => Self::Opt,
            other => panic!(
                "PAN_TOMPKINS_RATTLE must be rust, preproc, detector, all, or opt (got {other:?})"
            ),
        })
    }

    #[inline]
    pub fn use_preproc(self) -> bool {
        matches!(self, Self::Preproc | Self::All)
    }

    #[inline]
    pub fn use_detector(self) -> bool {
        matches!(self, Self::Detector | Self::All)
    }

    #[inline]
    pub fn use_opt(self) -> bool {
        matches!(self, Self::Opt)
    }
}

unsafe extern "C" {
    fn pt_preproc_chunk(
        ptrs: &mut [usize; 3],
        st_i16: &mut [i16; 6],
        st_u16: &mut [u16; 3],
        lp_buf: &mut [i16; 12],
        hp_buf: &mut [i16; 32],
        dr_buf: &mut [i16; 4],
        mva_buf: &mut [u16; 30],
        samples_ptr: *const i16,
        samples_len: usize,
        out_i16_ptr: *mut [i16; 3],
        out_i16_len: usize,
        out_u16_ptr: *mut [u16; 2],
        out_u16_len: usize,
    );

    fn pt_detector_chunk(
        det_i16: &mut [i16; 26],
        det_u16: &mut [u16; 10],
        rr_ptrs: &mut [usize; 2],
        rr1_buf: &mut [i16; 8],
        rr2_buf: &mut [i16; 8],
        pre_i16_ptr: *const [i16; 3],
        pre_i16_len: usize,
        pre_u16_ptr: *const [u16; 2],
        pre_u16_len: usize,
        out_ptr: *mut [i32; 14],
        out_len: usize,
    ) -> bool;

    fn pt_opt_process_block(
        ptrs: &mut [usize; 5],
        pre_i16: &mut [i16; 10],
        pre_u16: &mut [u16; 3],
        peak_i16: &mut [i16; 5],
        peak_u16: &mut [u16; 3],
        det_i16: &mut [i16; 21],
        det_u16: &mut [u16; 7],
        lp_ring: &mut [i16; 16],
        hp_ring: &mut [i16; 32],
        mva_ring: &mut [u16; 32],
        rr1_buf: &mut [i16; 8],
        rr2_buf: &mut [i16; 8],
        samples_ptr: *const i16,
        samples_len: usize,
        out_ptr: *mut [i32; 14],
        out_len: usize,
    );

    fn pt_opt_preproc_block(
        ptrs: &mut [usize; 3],
        pre_i16: &mut [i16; 10],
        pre_u16: &mut [u16; 3],
        lp_ring: &mut [i16; 16],
        hp_ring: &mut [i16; 32],
        mva_ring: &mut [u16; 32],
        samples_ptr: *const i16,
        samples_len: usize,
        lpf_ptr: *mut i16,
        lpf_len: usize,
        hpf_ptr: *mut i16,
        hpf_len: usize,
        drf_ptr: *mut i16,
        drf_len: usize,
        sqf_ptr: *mut u16,
        sqf_len: usize,
        mva_ptr: *mut u16,
        mva_len: usize,
    );

    fn pt_opt_detector_block(
        peak_i16: &mut [i16; 5],
        peak_u16: &mut [u16; 3],
        det_i16: &mut [i16; 21],
        det_u16: &mut [u16; 7],
        rr_ptrs: &mut [usize; 2],
        rr1_buf: &mut [i16; 8],
        rr2_buf: &mut [i16; 8],
        lpf_ptr: *const i16,
        lpf_len: usize,
        hpf_ptr: *const i16,
        hpf_len: usize,
        drf_ptr: *const i16,
        drf_len: usize,
        sqf_ptr: *const u16,
        sqf_len: usize,
        mva_ptr: *const u16,
        mva_len: usize,
        out_ptr: *mut [i32; 14],
        out_len: usize,
    ) -> bool;
}

/// Run proved Rattle `pt_preproc::process_chunk_typed` on `PreprocState`.
pub fn preproc_chunk(
    state: &mut PreprocState,
    samples: &[i16],
    out_i16: &mut [[i16; 3]],
    out_u16: &mut [[u16; 2]],
) {
    assert_eq!(samples.len(), out_i16.len());
    assert_eq!(samples.len(), out_u16.len());
    let mut ptrs = [state.lp_pointer, state.hp_pointer, state.mva_pointer];
    let mut st_i16 = [
        state.lp_y_new,
        state.lp_y_old,
        state.y_h,
        state.lpf_val,
        state.hpf_val,
        state.drf_val,
    ];
    let mut st_u16 = [state.mv_sum, state.sqf_val, state.mva_val];
    unsafe {
        pt_preproc_chunk(
            &mut ptrs,
            &mut st_i16,
            &mut st_u16,
            &mut state.lp_buf,
            &mut state.hp_buf,
            &mut state.dr_buf,
            &mut state.mva_buf,
            samples.as_ptr(),
            samples.len(),
            out_i16.as_mut_ptr(),
            out_i16.len(),
            out_u16.as_mut_ptr(),
            out_u16.len(),
        );
    }
    state.lp_pointer = ptrs[0];
    state.hp_pointer = ptrs[1];
    state.mva_pointer = ptrs[2];
    state.lp_y_new = st_i16[0];
    state.lp_y_old = st_i16[1];
    state.y_h = st_i16[2];
    state.lpf_val = st_i16[3];
    state.hpf_val = st_i16[4];
    state.drf_val = st_i16[5];
    state.mv_sum = st_u16[0];
    state.sqf_val = st_u16[1];
    state.mva_val = st_u16[2];
}

/// Run proved Rattle `pt_detector::process_chunk` on `DetectorState`.
pub fn detector_chunk(
    state: &mut DetectorState,
    pre_i16: &[[i16; 3]],
    pre_u16: &[[u16; 2]],
    out: &mut [[i32; 14]],
) -> bool {
    assert_eq!(pre_i16.len(), pre_u16.len());
    assert_eq!(pre_i16.len(), out.len());
    let mut det_i16 = [
        state.pt_state,
        state.recent_rr_m,
        state.th_f1,
        state.spkf,
        state.npkf,
        state.th_f2,
        state.rr_m,
        state.rr_low_l,
        state.rr_high_l,
        state.rr_missed_l,
        state.hr_state,
        state.prev_val_bp,
        state.prev_prev_val_bp,
        state.best_peak_bp,
        state.prev_val_dr,
        state.prev_prev_val_dr,
        state.best_peak_dr,
        state.old_peak_dr,
        state.count_since_rr,
        state.rr1_sum,
        state.rr2_sum,
        state.blank_time_cnt,
        state.sb_cnt_i,
        state.sb_peak_bp,
        state.sb_peak_dr,
        state.st_mean_pk_bp,
    ];
    let mut det_u16 = [
        state.th_i1,
        state.spki,
        state.npki,
        state.th_i2,
        state.peaki_temp,
        state.st_mx_pk,
        state.st_mean_pk,
        state.prev_val,
        state.prev_prev_val,
        state.sb_peak_i,
    ];
    let mut rr_ptrs = [state.rr1_p, state.rr2_p];
    let did_reset = unsafe {
        pt_detector_chunk(
            &mut det_i16,
            &mut det_u16,
            &mut rr_ptrs,
            &mut state.rr_avrg1_buf,
            &mut state.rr_avrg2_buf,
            pre_i16.as_ptr(),
            pre_i16.len(),
            pre_u16.as_ptr(),
            pre_u16.len(),
            out.as_mut_ptr(),
            out.len(),
        )
    };
    state.pt_state = det_i16[0];
    state.recent_rr_m = det_i16[1];
    state.th_f1 = det_i16[2];
    state.spkf = det_i16[3];
    state.npkf = det_i16[4];
    state.th_f2 = det_i16[5];
    state.rr_m = det_i16[6];
    state.rr_low_l = det_i16[7];
    state.rr_high_l = det_i16[8];
    state.rr_missed_l = det_i16[9];
    state.hr_state = det_i16[10];
    state.prev_val_bp = det_i16[11];
    state.prev_prev_val_bp = det_i16[12];
    state.best_peak_bp = det_i16[13];
    state.prev_val_dr = det_i16[14];
    state.prev_prev_val_dr = det_i16[15];
    state.best_peak_dr = det_i16[16];
    state.old_peak_dr = det_i16[17];
    state.count_since_rr = det_i16[18];
    state.rr1_sum = det_i16[19];
    state.rr2_sum = det_i16[20];
    state.blank_time_cnt = det_i16[21];
    state.sb_cnt_i = det_i16[22];
    state.sb_peak_bp = det_i16[23];
    state.sb_peak_dr = det_i16[24];
    state.st_mean_pk_bp = det_i16[25];

    state.th_i1 = det_u16[0];
    state.spki = det_u16[1];
    state.npki = det_u16[2];
    state.th_i2 = det_u16[3];
    state.peaki_temp = det_u16[4];
    state.st_mx_pk = det_u16[5];
    state.st_mean_pk = det_u16[6];
    state.prev_val = det_u16[7];
    state.prev_prev_val = det_u16[8];
    state.sb_peak_i = det_u16[9];

    state.rr1_p = rr_ptrs[0];
    state.rr2_p = rr_ptrs[1];
    did_reset
}

/// Convert `PreprocOut` slice into typed SoA slices for mixed Rust-preproc + Rattle-detector mode.
pub fn pack_preproc_out(pre: &[PreprocOut], out_i16: &mut [[i16; 3]], out_u16: &mut [[u16; 2]]) {
    for ((p, dst_i), dst_u) in pre.iter().zip(out_i16.iter_mut()).zip(out_u16.iter_mut()) {
        *dst_i = [p.lpf_val, p.hpf_val, p.drf_val];
        *dst_u = [p.sqf_val, p.mva_val];
    }
}

/// Unpack typed SoA slices into `PreprocOut` slice for mixed Rattle-preproc + Rust-detector mode.
pub fn unpack_preproc_out(in_i16: &[[i16; 3]], in_u16: &[[u16; 2]], out: &mut [PreprocOut]) {
    for ((src_i, src_u), dst) in in_i16.iter().zip(in_u16.iter()).zip(out.iter_mut()) {
        *dst = PreprocOut {
            lpf_val: src_i[0],
            hpf_val: src_i[1],
            drf_val: src_i[2],
            sqf_val: src_u[0],
            mva_val: src_u[1],
        };
    }
}

/// Run the fused, power-of-2 bitmask, division-free proved Rattle pipeline (`pt_opt_pipeline`).
pub fn opt_process_block(
    pre: &mut PreprocState,
    det: &mut DetectorState,
    samples: &[i16],
    out: &mut [[i32; 14]],
) {
    assert_eq!(samples.len(), out.len());

    // Pack LP (12 -> 16) and MVA (30 -> 32) rings chronologically at block entry.
    let mut lp_ring = [0i16; 16];
    for k in 0..12 {
        lp_ring[k] = pre.lp_buf[(pre.lp_pointer + k) % 12];
    }
    let mut mva_ring = [0u16; 32];
    for k in 0..30 {
        mva_ring[k] = pre.mva_buf[(pre.mva_pointer + k) % 30];
    }

    let mut ptrs = [12usize, pre.hp_pointer, 30usize, det.rr1_p, det.rr2_p];
    let mut pre_i16 = [
        pre.lp_y_new,
        pre.lp_y_old,
        pre.y_h,
        pre.lpf_val,
        pre.hpf_val,
        pre.drf_val,
        pre.dr_buf[0],
        pre.dr_buf[1],
        pre.dr_buf[2],
        pre.dr_buf[3],
    ];
    let mut pre_u16 = [pre.mv_sum, pre.sqf_val, pre.mva_val];
    let mut peak_i16 = [
        det.prev_val_bp,
        det.prev_prev_val_bp,
        det.prev_val_dr,
        det.prev_prev_val_dr,
        det.blank_time_cnt,
    ];
    let mut peak_u16 = [det.peaki_temp, det.prev_val, det.prev_prev_val];
    let mut det_i16 = [
        det.pt_state,
        det.recent_rr_m,
        det.th_f1,
        det.spkf,
        det.npkf,
        det.th_f2,
        det.rr_m,
        det.rr_low_l,
        det.rr_high_l,
        det.rr_missed_l,
        det.hr_state,
        det.best_peak_bp,
        det.best_peak_dr,
        det.old_peak_dr,
        det.count_since_rr,
        det.rr1_sum,
        det.rr2_sum,
        det.sb_cnt_i,
        det.sb_peak_bp,
        det.sb_peak_dr,
        det.st_mean_pk_bp,
    ];
    let mut det_u16 = [
        det.th_i1,
        det.spki,
        det.npki,
        det.th_i2,
        det.st_mx_pk,
        det.st_mean_pk,
        det.sb_peak_i,
    ];

    unsafe {
        pt_opt_process_block(
            &mut ptrs,
            &mut pre_i16,
            &mut pre_u16,
            &mut peak_i16,
            &mut peak_u16,
            &mut det_i16,
            &mut det_u16,
            &mut lp_ring,
            &mut pre.hp_buf,
            &mut mva_ring,
            &mut det.rr_avrg1_buf,
            &mut det.rr_avrg2_buf,
            samples.as_ptr(),
            samples.len(),
            out.as_mut_ptr(),
            out.len(),
        );
    }

    // Unpack power-of-2 rings back into PreprocState for seamless streaming compatibility.
    let lp_w = ptrs[0];
    for k in 0..12 {
        pre.lp_buf[k] = lp_ring[(lp_w + 4 + k) & 15];
    }
    pre.lp_pointer = 0;
    pre.hp_pointer = ptrs[1];

    let mva_w = ptrs[2];
    for k in 0..30 {
        pre.mva_buf[k] = mva_ring[(mva_w + 2 + k) & 31];
    }
    pre.mva_pointer = 0;

    pre.lp_y_new = pre_i16[0];
    pre.lp_y_old = pre_i16[1];
    pre.y_h = pre_i16[2];
    pre.lpf_val = pre_i16[3];
    pre.hpf_val = pre_i16[4];
    pre.drf_val = pre_i16[5];
    pre.dr_buf = [pre_i16[6], pre_i16[7], pre_i16[8], pre_i16[9]];
    pre.mv_sum = pre_u16[0];
    pre.sqf_val = pre_u16[1];
    pre.mva_val = pre_u16[2];

    det.prev_val_bp = peak_i16[0];
    det.prev_prev_val_bp = peak_i16[1];
    det.prev_val_dr = peak_i16[2];
    det.prev_prev_val_dr = peak_i16[3];
    det.blank_time_cnt = peak_i16[4];
    det.peaki_temp = peak_u16[0];
    det.prev_val = peak_u16[1];
    det.prev_prev_val = peak_u16[2];

    det.pt_state = det_i16[0];
    det.recent_rr_m = det_i16[1];
    det.th_f1 = det_i16[2];
    det.spkf = det_i16[3];
    det.npkf = det_i16[4];
    det.th_f2 = det_i16[5];
    det.rr_m = det_i16[6];
    det.rr_low_l = det_i16[7];
    det.rr_high_l = det_i16[8];
    det.rr_missed_l = det_i16[9];
    det.hr_state = det_i16[10];
    det.best_peak_bp = det_i16[11];
    det.best_peak_dr = det_i16[12];
    det.old_peak_dr = det_i16[13];
    det.count_since_rr = det_i16[14];
    det.rr1_sum = det_i16[15];
    det.rr2_sum = det_i16[16];
    det.sb_cnt_i = det_i16[17];
    det.sb_peak_bp = det_i16[18];
    det.sb_peak_dr = det_i16[19];
    det.st_mean_pk_bp = det_i16[20];

    det.th_i1 = det_u16[0];
    det.spki = det_u16[1];
    det.npki = det_u16[2];
    det.th_i2 = det_u16[3];
    det.st_mx_pk = det_u16[4];
    det.st_mean_pk = det_u16[5];
    det.sb_peak_i = det_u16[6];

    det.rr1_p = ptrs[3];
    det.rr2_p = ptrs[4];
}

/// Run proved Rattle optimized preprocessing kernel (`pt_opt_pipeline::process_preproc_opt`).
pub fn opt_preproc_block(
    pre: &mut PreprocState,
    samples: &[i16],
    lpf_out: &mut [i16],
    hpf_out: &mut [i16],
    drf_out: &mut [i16],
    sqf_out: &mut [u16],
    mva_out: &mut [u16],
) {
    let n = samples.len();
    assert_eq!(lpf_out.len(), n);
    assert_eq!(hpf_out.len(), n);
    assert_eq!(drf_out.len(), n);
    assert_eq!(sqf_out.len(), n);
    assert_eq!(mva_out.len(), n);

    let (mut lp_ring, lp_w, mut mva_ring, mva_w) = pre.pack_rings();
    let mut ptrs = [lp_w, pre.hp_pointer, mva_w];
    let mut pre_i16 = [
        pre.lp_y_new,
        pre.lp_y_old,
        pre.y_h,
        pre.lpf_val,
        pre.hpf_val,
        pre.drf_val,
        pre.dr_buf[0],
        pre.dr_buf[1],
        pre.dr_buf[2],
        pre.dr_buf[3],
    ];
    let mut pre_u16 = [pre.mv_sum, pre.sqf_val, pre.mva_val];

    unsafe {
        pt_opt_preproc_block(
            &mut ptrs,
            &mut pre_i16,
            &mut pre_u16,
            &mut lp_ring,
            &mut pre.hp_buf,
            &mut mva_ring,
            samples.as_ptr(),
            n,
            lpf_out.as_mut_ptr(),
            n,
            hpf_out.as_mut_ptr(),
            n,
            drf_out.as_mut_ptr(),
            n,
            sqf_out.as_mut_ptr(),
            n,
            mva_out.as_mut_ptr(),
            n,
        );
    }

    pre.unpack_rings(&lp_ring, ptrs[0], &mva_ring, ptrs[2]);
    pre.hp_pointer = ptrs[1];
    pre.lp_y_new = pre_i16[0];
    pre.lp_y_old = pre_i16[1];
    pre.y_h = pre_i16[2];
    pre.lpf_val = pre_i16[3];
    pre.hpf_val = pre_i16[4];
    pre.drf_val = pre_i16[5];
    pre.dr_buf = [pre_i16[6], pre_i16[7], pre_i16[8], pre_i16[9]];
    pre.mv_sum = pre_u16[0];
    pre.sqf_val = pre_u16[1];
    pre.mva_val = pre_u16[2];
}

/// Run proved Rattle optimized detector kernel (`pt_opt_pipeline::process_detector_opt`).
pub fn opt_detector_block(
    det: &mut DetectorState,
    lpf: &[i16],
    hpf: &[i16],
    drf: &[i16],
    sqf: &[u16],
    mva: &[u16],
    out: &mut [[i32; 14]],
) -> bool {
    let n = lpf.len();
    assert_eq!(hpf.len(), n);
    assert_eq!(drf.len(), n);
    assert_eq!(sqf.len(), n);
    assert_eq!(mva.len(), n);
    assert_eq!(out.len(), n);

    let mut peak_i16 = [
        det.prev_val_bp,
        det.prev_prev_val_bp,
        det.prev_val_dr,
        det.prev_prev_val_dr,
        det.blank_time_cnt,
    ];
    let mut peak_u16 = [det.peaki_temp, det.prev_val, det.prev_prev_val];
    let mut det_i16 = [
        det.pt_state,
        det.recent_rr_m,
        det.th_f1,
        det.spkf,
        det.npkf,
        det.th_f2,
        det.rr_m,
        det.rr_low_l,
        det.rr_high_l,
        det.rr_missed_l,
        det.hr_state,
        det.best_peak_bp,
        det.best_peak_dr,
        det.old_peak_dr,
        det.count_since_rr,
        det.rr1_sum,
        det.rr2_sum,
        det.sb_cnt_i,
        det.sb_peak_bp,
        det.sb_peak_dr,
        det.st_mean_pk_bp,
    ];
    let mut det_u16 = [
        det.th_i1,
        det.spki,
        det.npki,
        det.th_i2,
        det.st_mx_pk,
        det.st_mean_pk,
        det.sb_peak_i,
    ];
    let mut rr_ptrs = [det.rr1_p, det.rr2_p];

    let any_reset = unsafe {
        pt_opt_detector_block(
            &mut peak_i16,
            &mut peak_u16,
            &mut det_i16,
            &mut det_u16,
            &mut rr_ptrs,
            &mut det.rr_avrg1_buf,
            &mut det.rr_avrg2_buf,
            lpf.as_ptr(),
            n,
            hpf.as_ptr(),
            n,
            drf.as_ptr(),
            n,
            sqf.as_ptr(),
            n,
            mva.as_ptr(),
            n,
            out.as_mut_ptr(),
            n,
        )
    };

    det.prev_val_bp = peak_i16[0];
    det.prev_prev_val_bp = peak_i16[1];
    det.prev_val_dr = peak_i16[2];
    det.prev_prev_val_dr = peak_i16[3];
    det.blank_time_cnt = peak_i16[4];
    det.peaki_temp = peak_u16[0];
    det.prev_val = peak_u16[1];
    det.prev_prev_val = peak_u16[2];

    det.pt_state = det_i16[0];
    det.recent_rr_m = det_i16[1];
    det.th_f1 = det_i16[2];
    det.spkf = det_i16[3];
    det.npkf = det_i16[4];
    det.th_f2 = det_i16[5];
    det.rr_m = det_i16[6];
    det.rr_low_l = det_i16[7];
    det.rr_high_l = det_i16[8];
    det.rr_missed_l = det_i16[9];
    det.hr_state = det_i16[10];
    det.best_peak_bp = det_i16[11];
    det.best_peak_dr = det_i16[12];
    det.old_peak_dr = det_i16[13];
    det.count_since_rr = det_i16[14];
    det.rr1_sum = det_i16[15];
    det.rr2_sum = det_i16[16];
    det.sb_cnt_i = det_i16[17];
    det.sb_peak_bp = det_i16[18];
    det.sb_peak_dr = det_i16[19];
    det.st_mean_pk_bp = det_i16[20];

    det.th_i1 = det_u16[0];
    det.spki = det_u16[1];
    det.npki = det_u16[2];
    det.th_i2 = det_u16[3];
    det.st_mx_pk = det_u16[4];
    det.st_mean_pk = det_u16[5];
    det.sb_peak_i = det_u16[6];

    det.rr1_p = rr_ptrs[0];
    det.rr2_p = rr_ptrs[1];
    any_reset
}
