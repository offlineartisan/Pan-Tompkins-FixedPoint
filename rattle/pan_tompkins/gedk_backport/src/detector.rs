//! Pan-Tompkins peak detection, adaptive thresholds, RR averaging, T-wave discrimination,
//! and search-back state machine (exact fixed-point parity with `PanTompkins.c`).
//!
//! Includes all Bucket A pure-Rust backported optimizations discovered during Rattle verification:
//! - Decoupled event-run MVA scanner (`scan_mva_until_peak`) eliminating per-sample RR checks
//! - Auto-vectorizable signed peak scanner (`scan_signed_peaks`) for `PeakDtcBP` / `PeakDtcDR`
//! - Constant-tail output packer (`pack_fast_segment`)
//! - Outlined `#[inline(never)]` cold event handler (`detector_cold_event`)
//! - Bitmask RR ring wrap (`& 7`)
//!
//! 100% safe Rust, zero `unsafe`, zero Rattle coupling, 0 LSB exact parity with upstream.

use crate::preproc::{OPT_TILE, PreprocOut};

pub const PT150MS: i16 = 30;
pub const PT200MS: i16 = 40;
pub const PT360MS: i16 = 72;
pub const PT1000MS: i16 = 200;
pub const PT2000MS: i16 = 400;
pub const PT4000MS: i16 = 800;
pub const GENERAL_DELAY: i16 = 38;

pub const RR92PERCENT: i16 = 184;
pub const RR116PERCENT: i16 = 232;
pub const RR166PERCENT: i16 = 332;
pub const RR_BUFFER_SIZE: usize = 8;

pub const START_UP: i16 = 0;
pub const LEARN_PH_1: i16 = 1;
pub const LEARN_PH_2: i16 = 2;
pub const DETECTING: i16 = 3;

pub const REGULAR_HR: i16 = 0;
pub const IRREGULAR_HR: i16 = 1;

/// Complete state of the Pan-Tompkins decision/detector stage.
#[repr(C)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DetectorState {
    pub pt_state: i16,
    pub recent_rr_m: i16,

    pub th_i1: u16,
    pub spki: u16,
    pub npki: u16,
    pub th_i2: u16,

    pub th_f1: i16,
    pub spkf: i16,
    pub npkf: i16,
    pub th_f2: i16,

    pub rr_m: i16,
    pub rr_low_l: i16,
    pub rr_high_l: i16,
    pub rr_missed_l: i16,
    pub hr_state: i16,

    pub rr_avrg1_buf: [i16; RR_BUFFER_SIZE],
    pub rr_avrg2_buf: [i16; RR_BUFFER_SIZE],

    pub prev_val_bp: i16,
    pub prev_prev_val_bp: i16,
    pub best_peak_bp: i16,

    pub prev_val_dr: i16,
    pub prev_prev_val_dr: i16,
    pub best_peak_dr: i16,
    pub old_peak_dr: i16,

    pub count_since_rr: i16,
    pub rr1_p: usize,
    pub rr2_p: usize,
    pub rr1_sum: i16,
    pub rr2_sum: i16,

    pub blank_time_cnt: i16,
    pub sb_cnt_i: i16,
    pub sb_peak_bp: i16,
    pub sb_peak_dr: i16,
    pub st_mean_pk_bp: i16,

    pub peaki_temp: u16,
    pub st_mx_pk: u16,
    pub st_mean_pk: u16,
    pub prev_val: u16,
    pub prev_prev_val: u16,
    pub sb_peak_i: u16,
}

impl Default for DetectorState {
    fn default() -> Self {
        Self::new()
    }
}

impl DetectorState {
    pub fn new() -> Self {
        Self {
            pt_state: START_UP,
            recent_rr_m: PT1000MS,
            th_i1: 0,
            spki: 0,
            npki: 0,
            th_i2: 0,
            th_f1: 0,
            spkf: 0,
            npkf: 0,
            th_f2: 0,
            rr_m: PT1000MS,
            rr_low_l: RR92PERCENT,
            rr_high_l: RR116PERCENT,
            rr_missed_l: RR166PERCENT,
            hr_state: REGULAR_HR,
            rr_avrg1_buf: [PT1000MS; RR_BUFFER_SIZE],
            rr_avrg2_buf: [PT1000MS; RR_BUFFER_SIZE],
            prev_val_bp: 0,
            prev_prev_val_bp: 0,
            best_peak_bp: 0,
            prev_val_dr: 0,
            prev_prev_val_dr: 0,
            best_peak_dr: 0,
            old_peak_dr: 0,
            count_since_rr: 0,
            rr1_p: 0,
            rr2_p: 0,
            rr1_sum: PT1000MS << 3,
            rr2_sum: PT1000MS << 3,
            blank_time_cnt: 0,
            sb_cnt_i: 0,
            sb_peak_bp: 0,
            sb_peak_dr: 0,
            st_mean_pk_bp: 0,
            peaki_temp: 0,
            st_mx_pk: 0,
            st_mean_pk: 0,
            prev_val: 0,
            prev_prev_val: 0,
            sb_peak_i: 0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Maximum samples that can be processed before `count_since_rr > PT4000MS` could fire.
    #[inline]
    pub fn samples_until_possible_reset(&self) -> usize {
        let rem = (PT4000MS as i32 + 1) - (self.count_since_rr as i32);
        if rem <= 1 { 1 } else { rem as usize }
    }

    /// Safe instantaneous heart rate in BPM (fixing upstream's `Recent_RR_M < Fs` divide-by-zero).
    pub fn short_time_hr_bpm(&self, fs_hz: i16) -> Option<i16> {
        if fs_hz <= 0 || self.recent_rr_m <= 0 {
            return None;
        }
        Some(((60i32 * fs_hz as i32) / (self.recent_rr_m as i32)) as i16)
    }

    /// Safe long-term heart rate in BPM (fixing upstream's `RR_M < Fs` divide-by-zero).
    pub fn long_time_hr_bpm(&self, fs_hz: i16) -> Option<i16> {
        if fs_hz <= 0 || self.rr_m <= 0 {
            return None;
        }
        Some(((60i32 * fs_hz as i32) / (self.rr_m as i32)) as i16)
    }

    #[inline]
    fn peak_dtc_bp(&mut self, mut sample: i16) {
        if sample < 0 {
            sample = sample.wrapping_neg();
        }
        if sample <= self.prev_val_bp && self.prev_val_bp > self.prev_prev_val_bp {
            if self.prev_val_bp > self.best_peak_bp {
                self.best_peak_bp = self.prev_val_bp;
            }
        }
        self.prev_prev_val_bp = self.prev_val_bp;
        self.prev_val_bp = sample;
    }

    #[inline]
    fn peak_dtc_dr(&mut self, mut sample: i16) {
        if sample < 0 {
            sample = sample.wrapping_neg();
        }
        if sample <= self.prev_val_dr && self.prev_val_dr > self.prev_prev_val_dr {
            if self.prev_val_dr > self.best_peak_dr {
                self.best_peak_dr = self.prev_val_dr;
            }
        }
        self.prev_prev_val_dr = self.prev_val_dr;
        self.prev_val_dr = sample;
    }

    #[inline]
    fn peak_dtc_i(&mut self, mva_val: u16) -> u16 {
        let p = if mva_val <= self.prev_val && self.prev_val > self.prev_prev_val {
            self.prev_val
        } else {
            0
        };
        self.prev_prev_val = self.prev_val;
        self.prev_val = mva_val;
        p
    }

    #[inline]
    fn learning_phase_1(&mut self, pk_i: u16, pk_bp: i16) {
        if pk_i > self.st_mx_pk {
            self.st_mx_pk = pk_i;
        }
        if self.pt_state == START_UP {
            self.pt_state = LEARN_PH_1;
            self.st_mean_pk = pk_i;
            self.st_mean_pk_bp = pk_bp;
        } else if self.count_since_rr < PT2000MS {
            self.st_mean_pk = (((self.st_mean_pk as i32) + (pk_i as i32)) >> 1) as u16;
            self.st_mean_pk_bp = (((self.st_mean_pk_bp as i32) + (pk_bp as i32)) >> 1) as i16;
        } else {
            self.pt_state = LEARN_PH_2;
            self.spki = self.st_mx_pk >> 1;
            self.npki = self.st_mean_pk >> 3;
            self.th_i1 =
                ((self.npki as i32) + (((self.spki as i32) - (self.npki as i32)) >> 2)) as u16;
            self.th_i2 = self.th_i1 >> 1;

            self.spkf = self.best_peak_bp >> 1;
            self.npkf = self.st_mean_pk_bp >> 3;
            self.th_f1 =
                ((self.npkf as i32) + (((self.spkf as i32) - (self.npkf as i32)) >> 2)) as i16;
            self.th_f2 = self.th_f1 >> 1;
        }
    }

    #[inline]
    fn update_th_i(&mut self, peaki: u16, is_noise: bool) {
        if is_noise {
            self.npki = self.npki.wrapping_sub(self.npki >> 3);
            self.npki = self.npki.wrapping_add(peaki >> 3);
        } else {
            self.spki = self.spki.wrapping_sub(self.spki >> 3);
            self.spki = self.spki.wrapping_add(peaki >> 3);
        }
        self.th_i1 = ((self.npki as i32) + (((self.spki as i32) - (self.npki as i32)) >> 2)) as u16;
        self.th_i2 = self.th_i1 >> 1;
    }

    #[inline]
    fn update_th_f(&mut self, peakf: i16, is_noise: bool) {
        if is_noise {
            self.npkf = self.npkf.wrapping_sub(self.npkf >> 3);
            self.npkf = self.npkf.wrapping_add(peakf >> 3);
        } else {
            self.spkf = self.spkf.wrapping_sub(self.spkf >> 3);
            self.spkf = self.spkf.wrapping_add(peakf >> 3);
        }
        self.th_f1 = ((self.npkf as i32) + (((self.spkf as i32) - (self.npkf as i32)) >> 2)) as i16;
        self.th_f2 = self.th_f1 >> 1;
    }

    #[inline]
    fn update_rr(&mut self, qrs: i16) {
        self.rr1_sum = self.rr1_sum.wrapping_add(qrs);
        self.rr1_sum = self.rr1_sum.wrapping_sub(self.rr_avrg1_buf[self.rr1_p & 7]);
        self.rr_avrg1_buf[self.rr1_p & 7] = qrs;
        self.recent_rr_m = self.rr1_sum / (RR_BUFFER_SIZE as i16);
        self.rr1_p = (self.rr1_p + 1) & 7;

        if qrs >= self.rr_low_l && qrs <= self.rr_high_l {
            self.rr2_sum = self.rr2_sum.wrapping_add(qrs);
            self.rr2_sum = self.rr2_sum.wrapping_sub(self.rr_avrg2_buf[self.rr2_p & 7]);
            self.rr_avrg2_buf[self.rr2_p & 7] = qrs;
            self.rr_m = self.rr2_sum / (RR_BUFFER_SIZE as i16);
            self.rr2_p = (self.rr2_p + 1) & 7;

            let rrm = self.recent_rr_m as i32;
            self.rr_low_l = (rrm - ((rrm << 1) / 25)) as i16;
            self.rr_high_l = (rrm + ((rrm << 2) / 25)) as i16;
            let rm = self.rr_m as i32;
            self.rr_missed_l = (rm + ((rm * 33) / 50)) as i16;
            self.hr_state = REGULAR_HR;
        } else {
            let rrm = self.recent_rr_m as i32;
            self.rr_missed_l = (rrm + ((rrm * 33) / 50)) as i16;
            self.th_i1 >>= 1;
            self.th_f1 >>= 1;
            self.hr_state = IRREGULAR_HR;
        }
    }

    /// Outlined cold event handler (called only when `peaki != 0 || count_since_rr > rr_missed_l || count_since_rr > 800`).
    #[inline(never)]
    pub(crate) fn cold_event(&mut self, peaki: u16) -> (i16, bool) {
        let mut beat_delay: i16 = 0;

        if self.pt_state == START_UP || self.pt_state == LEARN_PH_1 {
            if peaki > 0 {
                let bp = self.best_peak_bp;
                self.learning_phase_1(peaki, bp);
            }
        } else if peaki > self.th_i1 && self.best_peak_bp > self.th_f1 {
            if self.pt_state == LEARN_PH_2 {
                self.update_th_i(peaki, false);
                let bp = self.best_peak_bp;
                self.update_th_f(bp, false);

                beat_delay = GENERAL_DELAY + PT200MS;
                self.count_since_rr = 0;
                self.old_peak_dr = self.best_peak_dr;
                self.best_peak_dr = 0;
                self.best_peak_bp = 0;
                self.pt_state = DETECTING;
            } else if self.count_since_rr < PT360MS && self.best_peak_dr < (self.old_peak_dr >> 2) {
                self.update_th_i(peaki, true);
                let bp = self.best_peak_bp;
                self.update_th_f(bp, true);
            } else {
                self.update_th_i(peaki, false);
                let bp = self.best_peak_bp;
                self.update_th_f(bp, false);
                let qrs = self.count_since_rr;
                self.update_rr(qrs);

                beat_delay = GENERAL_DELAY + PT200MS;
                self.count_since_rr = 0;
                self.old_peak_dr = self.best_peak_dr;
                self.best_peak_dr = 0;
                self.best_peak_bp = 0;

                self.sb_cnt_i = 0;
                self.sb_peak_bp = 0;
                self.sb_peak_dr = 0;
                self.sb_peak_i = 0;
            }
        } else if peaki > 0 {
            self.update_th_i(peaki, true);
            let bp = self.best_peak_bp;
            self.update_th_f(bp, true);

            if peaki > self.sb_peak_i && self.count_since_rr >= PT360MS {
                self.sb_peak_i = peaki;
                self.sb_peak_bp = self.best_peak_bp;
                self.sb_peak_dr = self.best_peak_dr;
                self.sb_cnt_i = self.count_since_rr;
            }
        }

        if self.count_since_rr > self.rr_missed_l
            && self.sb_peak_i > self.th_i2
            && self.pt_state == DETECTING
        {
            if self.sb_peak_bp > self.th_f2 {
                let sb_i = self.sb_peak_i;
                let sb_bp = self.sb_peak_bp;
                let sb_cnt = self.sb_cnt_i;
                self.update_th_i(sb_i, false);
                self.update_th_f(sb_bp, false);
                self.update_rr(sb_cnt);

                self.count_since_rr = self.count_since_rr.wrapping_sub(sb_cnt);
                beat_delay = self.count_since_rr.wrapping_add(GENERAL_DELAY + PT200MS);
                self.old_peak_dr = self.sb_peak_dr;
                self.best_peak_dr = 0;
                self.best_peak_bp = 0;

                self.sb_cnt_i = 0;
                self.sb_peak_bp = 0;
                self.sb_peak_dr = 0;
                self.sb_peak_i = 0;
            }
        }

        let did_reset = self.count_since_rr > PT4000MS;
        if did_reset {
            self.reset();
        }
        (beat_delay, did_reset)
    }

    #[inline]
    pub(crate) fn tail_record(&self) -> [i32; 8] {
        [
            self.th_i1 as i32,
            self.th_f1 as i32,
            self.spki as i32,
            self.npki as i32,
            self.spkf as i32,
            self.npkf as i32,
            self.hr_state as i32,
            self.pt_state as i32,
        ]
    }

    /// Execute one sample of the detector state machine.
    #[inline]
    pub fn step(&mut self, pre: PreprocOut) -> (i16, bool) {
        self.peak_dtc_bp(pre.hpf_val);
        self.peak_dtc_dr(pre.drf_val);
        let mut peaki = self.peak_dtc_i(pre.mva_val);

        if peaki == 0 && self.blank_time_cnt != 0 {
            self.blank_time_cnt = self.blank_time_cnt.wrapping_sub(1);
            if self.blank_time_cnt == 0 {
                peaki = self.peaki_temp;
            }
        } else if peaki != 0 && self.blank_time_cnt == 0 {
            self.blank_time_cnt = PT200MS;
            self.peaki_temp = peaki;
            peaki = 0;
        } else if peaki != 0 {
            if peaki > self.peaki_temp {
                self.blank_time_cnt = PT200MS;
                self.peaki_temp = peaki;
                peaki = 0;
            } else {
                self.blank_time_cnt = self.blank_time_cnt.wrapping_sub(1);
                if self.blank_time_cnt == 0 {
                    peaki = self.peaki_temp;
                } else {
                    peaki = 0;
                }
            }
        }

        self.count_since_rr = self.count_since_rr.wrapping_add(1);
        if peaki == 0 && self.count_since_rr <= self.rr_missed_l && self.count_since_rr <= PT4000MS
        {
            (0, false)
        } else {
            self.cold_event(peaki)
        }
    }

    /// Backported Bucket A event-run SoA detector kernel over a tile `[0..m)`.
    #[inline(never)]
    pub(crate) fn process_tile_soa(
        &mut self,
        lpf: &[i16],
        hpf: &[i16],
        drf: &[i16],
        sqf: &[u16],
        mva: &[u16],
        out: &mut [[i32; 14]],
    ) -> bool {
        let m = lpf.len();
        assert_eq!(hpf.len(), m);
        assert_eq!(drf.len(), m);
        assert_eq!(sqf.len(), m);
        assert_eq!(mva.len(), m);
        assert_eq!(out.len(), m);

        let mut pos = 0;
        let mut tile_reset = false;

        while pos < m {
            let count_now = self.count_since_rr as i32;
            let bound_lim = (self.rr_missed_l as i32).min(PT4000MS as i32);
            let avail = m - pos;
            let fast_cap = if count_now < bound_lim {
                ((bound_lim - count_now) as usize).min(avail)
            } else {
                0
            };

            if fast_cap > 0 {
                let tail = self.tail_record();
                let (consumed, ev_peaki) = scan_mva_until_peak(
                    &mva[pos..pos + fast_cap],
                    &mut self.prev_val,
                    &mut self.prev_prev_val,
                    &mut self.blank_time_cnt,
                    &mut self.peaki_temp,
                );
                scan_signed_peaks(
                    &hpf[pos..pos + consumed],
                    &mut self.prev_val_bp,
                    &mut self.prev_prev_val_bp,
                    &mut self.best_peak_bp,
                );
                scan_signed_peaks(
                    &drf[pos..pos + consumed],
                    &mut self.prev_val_dr,
                    &mut self.prev_prev_val_dr,
                    &mut self.best_peak_dr,
                );
                self.count_since_rr = self.count_since_rr.wrapping_add(consumed as i16);

                let fast_len = if ev_peaki == 0 {
                    consumed
                } else {
                    consumed - 1
                };
                if fast_len > 0 {
                    pack_fast_segment(
                        &lpf[pos..pos + fast_len],
                        &hpf[pos..pos + fast_len],
                        &drf[pos..pos + fast_len],
                        &sqf[pos..pos + fast_len],
                        &mva[pos..pos + fast_len],
                        &tail,
                        &mut out[pos..pos + fast_len],
                    );
                }

                if ev_peaki != 0 {
                    let ev = pos + fast_len;
                    let (beat_delay, did_reset) = self.cold_event(ev_peaki);
                    if did_reset {
                        tile_reset = true;
                        out[ev] = [beat_delay as i32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
                    } else {
                        let nt = self.tail_record();
                        out[ev] = [
                            beat_delay as i32,
                            lpf[ev] as i32,
                            hpf[ev] as i32,
                            drf[ev] as i32,
                            sqf[ev] as i32,
                            mva[ev] as i32,
                            nt[0],
                            nt[1],
                            nt[2],
                            nt[3],
                            nt[4],
                            nt[5],
                            nt[6],
                            nt[7],
                        ];
                    }
                }
                pos += consumed;
            } else {
                let pre = PreprocOut {
                    lpf_val: lpf[pos],
                    hpf_val: hpf[pos],
                    drf_val: drf[pos],
                    sqf_val: sqf[pos],
                    mva_val: mva[pos],
                };
                let (beat_delay, did_reset) = self.step(pre);
                if did_reset {
                    tile_reset = true;
                    out[pos] = [beat_delay as i32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
                } else {
                    let nt = self.tail_record();
                    out[pos] = [
                        beat_delay as i32,
                        pre.lpf_val as i32,
                        pre.hpf_val as i32,
                        pre.drf_val as i32,
                        pre.sqf_val as i32,
                        pre.mva_val as i32,
                        nt[0],
                        nt[1],
                        nt[2],
                        nt[3],
                        nt[4],
                        nt[5],
                        nt[6],
                        nt[7],
                    ];
                }
                pos += 1;
            }
        }

        tile_reset
    }

    /// Backported Bucket A SoA block detector entry point.
    pub fn process_block_soa(
        &mut self,
        lpf: &[i16],
        hpf: &[i16],
        drf: &[i16],
        sqf: &[u16],
        mva: &[u16],
        out: &mut [[i32; 14]],
    ) -> bool {
        let n_total = lpf.len();
        assert_eq!(hpf.len(), n_total);
        assert_eq!(drf.len(), n_total);
        assert_eq!(sqf.len(), n_total);
        assert_eq!(mva.len(), n_total);
        assert_eq!(out.len(), n_total);
        let mut any_reset = false;
        let mut base = 0;
        while base < n_total {
            let m = (n_total - base).min(OPT_TILE);
            let end = base + m;
            if self.process_tile_soa(
                &lpf[base..end],
                &hpf[base..end],
                &drf[base..end],
                &sqf[base..end],
                &mva[base..end],
                &mut out[base..end],
            ) {
                any_reset = true;
            }
            base = end;
        }
        any_reset
    }

    /// Coarse-grained AoS block detector entry point.
    pub fn process_chunk(&mut self, pre: &[PreprocOut], out: &mut [[i32; 14]]) -> bool {
        let n_total = pre.len();
        assert_eq!(out.len(), n_total);
        let mut lpf_tile = [0i16; OPT_TILE];
        let mut hpf_tile = [0i16; OPT_TILE];
        let mut drf_tile = [0i16; OPT_TILE];
        let mut sqf_tile = [0u16; OPT_TILE];
        let mut mva_tile = [0u16; OPT_TILE];

        let mut any_reset = false;
        let mut base = 0;
        while base < n_total {
            let m = (n_total - base).min(OPT_TILE);
            for i in 0..m {
                let p = pre[base + i];
                lpf_tile[i] = p.lpf_val;
                hpf_tile[i] = p.hpf_val;
                drf_tile[i] = p.drf_val;
                sqf_tile[i] = p.sqf_val;
                mva_tile[i] = p.mva_val;
            }
            if self.process_tile_soa(
                &lpf_tile[..m],
                &hpf_tile[..m],
                &drf_tile[..m],
                &sqf_tile[..m],
                &mva_tile[..m],
                &mut out[base..base + m],
            ) {
                any_reset = true;
            }
            base += m;
        }
        any_reset
    }
}

/// Zero-spill fast-path MVA peak + blank-time scanner stopping on the first triggered `peaki`.
#[inline(never)]
fn scan_mva_until_peak(
    mva: &[u16],
    prev_val: &mut u16,
    prev_prev_val: &mut u16,
    blank_cnt: &mut i16,
    peaki_temp: &mut u16,
) -> (usize, u16) {
    let mut pv = *prev_val;
    let mut ppv = *prev_prev_val;
    let mut bc = *blank_cnt;
    let mut pt = *peaki_temp;

    for (i, &cur) in mva.iter().enumerate() {
        let raw_peaki = if cur <= pv && pv > ppv { pv } else { 0 };
        ppv = pv;
        pv = cur;

        if raw_peaki == 0 {
            if bc != 0 {
                bc = bc.wrapping_sub(1);
                if bc == 0 {
                    *prev_val = pv;
                    *prev_prev_val = ppv;
                    *blank_cnt = 0;
                    *peaki_temp = pt;
                    return (i + 1, pt);
                }
            }
        } else if bc == 0 {
            bc = PT200MS;
            pt = raw_peaki;
        } else if raw_peaki > pt {
            bc = PT200MS;
            pt = raw_peaki;
        } else {
            bc = bc.wrapping_sub(1);
            if bc == 0 {
                *prev_val = pv;
                *prev_prev_val = ppv;
                *blank_cnt = 0;
                *peaki_temp = pt;
                return (i + 1, pt);
            }
        }
    }

    *prev_val = pv;
    *prev_prev_val = ppv;
    *blank_cnt = bc;
    *peaki_temp = pt;
    (mva.len(), 0)
}

/// Auto-vectorizable signed peak scanner (`PeakDtcBP` / `PeakDtcDR`).
#[inline(never)]
fn scan_signed_peaks(data: &[i16], prev: &mut i16, prev_prev: &mut i16, best: &mut i16) {
    let n = data.len();
    let mut pv = *prev;
    let mut ppv = *prev_prev;
    let mut bst = *best;

    let pro = n.min(2);
    for &s in &data[..pro] {
        let mag = s.wrapping_abs();
        if mag <= pv && pv > ppv && pv > bst {
            bst = pv;
        }
        ppv = pv;
        pv = mag;
    }

    if n > 2 {
        let cur_s = &data[2..n];
        let prev_s = &data[1..n - 1];
        let pp_s = &data[0..n - 2];
        for i in 0..cur_s.len() {
            let c = cur_s[i].wrapping_abs();
            let p = prev_s[i].wrapping_abs();
            let pp = pp_s[i].wrapping_abs();
            let cand = if c <= p && p > pp { p } else { i16::MIN };
            if cand > bst {
                bst = cand;
            }
        }
        pv = data[n - 1].wrapping_abs();
        ppv = data[n - 2].wrapping_abs();
    }

    *prev = pv;
    *prev_prev = ppv;
    *best = bst;
}

/// Compact constant-tail output packer for event-free ECG segments.
#[inline(never)]
fn pack_fast_segment(
    lpf: &[i16],
    hpf: &[i16],
    drf: &[i16],
    sqf: &[u16],
    mva: &[u16],
    tail: &[i32; 8],
    out: &mut [[i32; 14]],
) {
    let n = lpf.len();
    assert_eq!(hpf.len(), n);
    assert_eq!(drf.len(), n);
    assert_eq!(sqf.len(), n);
    assert_eq!(mva.len(), n);
    assert_eq!(out.len(), n);
    let t = *tail;
    for i in 0..n {
        let dst = &mut out[i];
        dst[0] = 0;
        dst[1] = lpf[i] as i32;
        dst[2] = hpf[i] as i32;
        dst[3] = drf[i] as i32;
        dst[4] = sqf[i] as i32;
        dst[5] = mva[i] as i32;
        dst[6..14].copy_from_slice(&t);
    }
}
