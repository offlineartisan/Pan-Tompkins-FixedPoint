//! Fixed-point Pan-Tompkins preprocessing cascade (Direct Form II, `FILTER_FORM = 2`).
//!
//! Includes all Bucket A pure-Rust backported optimizations discovered during Rattle verification:
//! - L1-tiled (`TILE = 512`) stage kernels with direct slice lookback in bulk loops
//! - Power-of-2 bitmask ring buffers on tile boundaries (`LP=16 & 15`, `HP=32 & 31`, `MVA=32 & 31`)
//! - LP difference-recurrence (`diff += fir; y_old += diff`) + auto-vectorizable FIR/delta pre-passes
//! - Fused auto-vectorizable 5-point derivative + saturating squaring pass
//! - Exact division-free reciprocal multiply-shift (`((x * 34953) >> 20) == x / 30`)
//! - Proved non-saturating MVA fast path (`tile_max_sq <= 2114 && sum30 == mv_sum`)
//!
//! 100% safe Rust, zero `unsafe`, zero Rattle coupling, 0 LSB exact parity with upstream.

pub const LP_BUFFER_SIZE: usize = 12;
pub const HP_BUFFER_SIZE: usize = 32;
pub const DR_BUFFER_SIZE: usize = 4;
pub const MVA_BUFFER_SIZE: usize = 30;
pub const OPT_TILE: usize = 512;

pub const SQR_LIM_VAL: i16 = 256;
pub const SQR_LIM_OUT: u16 = 30000;
pub const MVA_LIM_VAL: u16 = 32000;

/// Exact division-free `/ 30` for all `u16` values (`0..=65535`).
#[inline(always)]
pub fn div30_fast(x: u16) -> u16 {
    (((x as u32) * 34953) >> 20) as u16
}

/// Single-branch HP gain-down preserving exact upstream `| 0xF800` negative quirk.
#[inline(always)]
pub fn hp_gain_fast(y_h: i16) -> i16 {
    let s = y_h >> 1;
    if s < -2048 {
        s.rem_euclid(2048) - 2048
    } else {
        s
    }
}

/// Branch-minimized saturating SQR filter (`|drf| <= 173` fast path, exact `±256 -> 0` wrap).
#[inline(always)]
pub fn sqr_fast(drf_val: i16) -> u16 {
    let mag = (drf_val as i32).abs();
    if mag <= 173 {
        (mag * mag) as u16
    } else if mag == 256 {
        0
    } else {
        SQR_LIM_OUT
    }
}

/// Per-sample outputs of the 5-stage preprocessing cascade.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PreprocOut {
    pub lpf_val: i16,
    pub hpf_val: i16,
    pub drf_val: i16,
    pub sqf_val: u16,
    pub mva_val: u16,
}

/// Complete state of the Pan-Tompkins preprocessing filters.
#[repr(C)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreprocState {
    pub lp_pointer: usize,
    pub hp_pointer: usize,
    pub mva_pointer: usize,

    pub lp_y_new: i16,
    pub lp_y_old: i16,
    pub y_h: i16,
    pub mv_sum: u16,

    pub lpf_val: i16,
    pub hpf_val: i16,
    pub drf_val: i16,
    pub sqf_val: u16,
    pub mva_val: u16,

    pub lp_buf: [i16; LP_BUFFER_SIZE],
    pub hp_buf: [i16; HP_BUFFER_SIZE],
    pub dr_buf: [i16; DR_BUFFER_SIZE],
    pub mva_buf: [u16; MVA_BUFFER_SIZE],
}

impl Default for PreprocState {
    fn default() -> Self {
        Self::new()
    }
}

impl PreprocState {
    pub fn new() -> Self {
        Self {
            lp_pointer: 0,
            hp_pointer: 0,
            mva_pointer: 0,
            lp_y_new: 0,
            lp_y_old: 0,
            y_h: 0,
            mv_sum: 0,
            lpf_val: 0,
            hpf_val: 0,
            drf_val: 0,
            sqf_val: 0,
            mva_val: 0,
            lp_buf: [0; LP_BUFFER_SIZE],
            hp_buf: [0; HP_BUFFER_SIZE],
            dr_buf: [0; DR_BUFFER_SIZE],
            mva_buf: [0; MVA_BUFFER_SIZE],
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Recompute the exact mathematical sum of `mva_buf` for drift verification.
    pub fn recompute_mva_sum(&self) -> u32 {
        let mut sum: u32 = 0;
        for &v in &self.mva_buf {
            sum += v as u32;
        }
        sum
    }

    /// Pack LP (`12 -> 16`) and MVA (`30 -> 32`) circular buffers into power-of-2 rings.
    #[inline]
    pub fn pack_rings(&self) -> ([i16; 16], usize, [u16; 32], usize) {
        let mut lp_ring = [0i16; 16];
        for (k, slot) in lp_ring.iter_mut().take(12).enumerate() {
            *slot = self.lp_buf[(self.lp_pointer + k) % 12];
        }
        let mut mva_ring = [0u16; 32];
        for (k, slot) in mva_ring.iter_mut().take(30).enumerate() {
            *slot = self.mva_buf[(self.mva_pointer + k) % 30];
        }
        (lp_ring, 12, mva_ring, 30)
    }

    /// Unpack power-of-2 rings back into `PreprocState`.
    #[inline]
    pub fn unpack_rings(
        &mut self,
        lp_ring: &[i16; 16],
        lp_w: usize,
        mva_ring: &[u16; 32],
        mva_w: usize,
    ) {
        for (k, slot) in self.lp_buf.iter_mut().enumerate() {
            *slot = lp_ring[(lp_w + 4 + k) & 15];
        }
        self.lp_pointer = 0;
        for (k, slot) in self.mva_buf.iter_mut().enumerate() {
            *slot = mva_ring[(mva_w + 2 + k) & 31];
        }
        self.mva_pointer = 0;
    }

    /// Run one full preprocessing sample step.
    #[inline]
    pub fn step(&mut self, datum: i16) -> PreprocOut {
        let hp_lp = if self.lp_pointer < 6 {
            self.lp_pointer + 6
        } else {
            self.lp_pointer - 6
        };
        let w_lp = self
            .lp_y_old
            .wrapping_shl(1)
            .wrapping_sub(self.lp_y_new)
            .wrapping_add(datum)
            .wrapping_sub(self.lp_buf[hp_lp].wrapping_shl(1))
            .wrapping_add(self.lp_buf[self.lp_pointer]);
        self.lp_y_new = self.lp_y_old;
        self.lp_y_old = w_lp;
        self.lp_buf[self.lp_pointer] = datum;
        self.lpf_val = w_lp >> 5;
        self.lp_pointer += 1;
        if self.lp_pointer == LP_BUFFER_SIZE {
            self.lp_pointer = 0;
        }

        let hp_h = (self.hp_pointer + 16) & 31;
        let hp_prev = (self.hp_pointer + 15) & 31;
        let delta_hp = (self.hp_buf[self.hp_pointer] >> 5)
            .wrapping_sub(self.lpf_val >> 5)
            .wrapping_add(self.hp_buf[hp_h])
            .wrapping_sub(self.hp_buf[hp_prev]);
        self.y_h = self.y_h.wrapping_add(delta_hp);
        self.hp_buf[self.hp_pointer] = self.lpf_val;
        self.hpf_val = hp_gain_fast(self.y_h);
        self.hp_pointer = (self.hp_pointer + 1) & 31;

        let w_dr = self.dr_buf[0]
            .wrapping_sub(self.dr_buf[2])
            .wrapping_add(self.hpf_val.wrapping_sub(self.dr_buf[3]).wrapping_shl(1))
            >> 3;
        self.dr_buf[3] = self.dr_buf[2];
        self.dr_buf[2] = self.dr_buf[1];
        self.dr_buf[1] = self.dr_buf[0];
        self.dr_buf[0] = self.hpf_val;
        self.drf_val = w_dr;

        self.sqf_val = sqr_fast(self.drf_val);

        let s = self.mv_sum.saturating_add(self.sqf_val);
        self.mv_sum = s.saturating_sub(self.mva_buf[self.mva_pointer]);
        self.mva_buf[self.mva_pointer] = self.sqf_val;
        self.mva_val = div30_fast(self.mv_sum);
        self.mva_pointer += 1;
        if self.mva_pointer == MVA_BUFFER_SIZE {
            self.mva_pointer = 0;
        }

        PreprocOut {
            lpf_val: self.lpf_val,
            hpf_val: self.hpf_val,
            drf_val: self.drf_val,
            sqf_val: self.sqf_val,
            mva_val: self.mva_val,
        }
    }

    /// Optimized SoA block preprocessing over L1-resident tiles (backported Bucket A kernels).
    pub fn process_block_soa(
        &mut self,
        samples: &[i16],
        lpf_out: &mut [i16],
        hpf_out: &mut [i16],
        drf_out: &mut [i16],
        sqf_out: &mut [u16],
        mva_out: &mut [u16],
    ) {
        let n_total = samples.len();
        assert_eq!(lpf_out.len(), n_total);
        assert_eq!(hpf_out.len(), n_total);
        assert_eq!(drf_out.len(), n_total);
        assert_eq!(sqf_out.len(), n_total);
        assert_eq!(mva_out.len(), n_total);
        if n_total == 0 {
            return;
        }

        let (mut lp_ring, mut lp_w, mut mva_ring, mut mva_w) = self.pack_rings();
        let mut hp_w = self.hp_pointer;
        let mut lp_y_new = self.lp_y_new;
        let mut lp_y_old = self.lp_y_old;
        let mut y_h = self.y_h;
        let mut mv_sum = self.mv_sum;
        let mut dr_buf = self.dr_buf;

        let mut base = 0;
        while base < n_total {
            let m = (n_total - base).min(OPT_TILE);
            let end = base + m;
            (lp_w, lp_y_new, lp_y_old) = lp_tile_opt(
                &samples[base..end],
                &mut lpf_out[base..end],
                &mut lp_ring,
                lp_w,
                lp_y_new,
                lp_y_old,
            );
            (hp_w, y_h) = hp_tile_opt(
                &lpf_out[base..end],
                &mut hpf_out[base..end],
                &mut self.hp_buf,
                hp_w,
                y_h,
            );
            let tile_max_sq = deriv_sqr_tile_opt(
                &hpf_out[base..end],
                &mut drf_out[base..end],
                &mut sqf_out[base..end],
                &mut dr_buf,
            );
            (mva_w, mv_sum) = mva_tile_opt(
                &sqf_out[base..end],
                &mut mva_out[base..end],
                &mut mva_ring,
                mva_w,
                mv_sum,
                tile_max_sq,
            );
            base = end;
        }

        self.unpack_rings(&lp_ring, lp_w, &mva_ring, mva_w);
        self.hp_pointer = hp_w;
        self.lp_y_new = lp_y_new;
        self.lp_y_old = lp_y_old;
        self.y_h = y_h;
        self.mv_sum = mv_sum;
        self.dr_buf = dr_buf;
        self.lpf_val = lpf_out[n_total - 1];
        self.hpf_val = hpf_out[n_total - 1];
        self.drf_val = drf_out[n_total - 1];
        self.sqf_val = sqf_out[n_total - 1];
        self.mva_val = mva_out[n_total - 1];
    }

    /// Coarse-grained AoS block preprocessing entry point (uses L1-tiled Bucket A kernels).
    pub fn process_chunk(&mut self, samples: &[i16], out: &mut [PreprocOut]) {
        let n_total = samples.len();
        assert_eq!(out.len(), n_total);
        if n_total == 0 {
            return;
        }
        let mut lpf_tile = [0i16; OPT_TILE];
        let mut hpf_tile = [0i16; OPT_TILE];
        let mut drf_tile = [0i16; OPT_TILE];
        let mut sqf_tile = [0u16; OPT_TILE];
        let mut mva_tile = [0u16; OPT_TILE];

        let (mut lp_ring, mut lp_w, mut mva_ring, mut mva_w) = self.pack_rings();
        let mut hp_w = self.hp_pointer;
        let mut lp_y_new = self.lp_y_new;
        let mut lp_y_old = self.lp_y_old;
        let mut y_h = self.y_h;
        let mut mv_sum = self.mv_sum;
        let mut dr_buf = self.dr_buf;

        let mut base = 0;
        while base < n_total {
            let m = (n_total - base).min(OPT_TILE);
            (lp_w, lp_y_new, lp_y_old) = lp_tile_opt(
                &samples[base..base + m],
                &mut lpf_tile[..m],
                &mut lp_ring,
                lp_w,
                lp_y_new,
                lp_y_old,
            );
            (hp_w, y_h) = hp_tile_opt(
                &lpf_tile[..m],
                &mut hpf_tile[..m],
                &mut self.hp_buf,
                hp_w,
                y_h,
            );
            let tile_max_sq = deriv_sqr_tile_opt(
                &hpf_tile[..m],
                &mut drf_tile[..m],
                &mut sqf_tile[..m],
                &mut dr_buf,
            );
            (mva_w, mv_sum) = mva_tile_opt(
                &sqf_tile[..m],
                &mut mva_tile[..m],
                &mut mva_ring,
                mva_w,
                mv_sum,
                tile_max_sq,
            );
            for i in 0..m {
                out[base + i] = PreprocOut {
                    lpf_val: lpf_tile[i],
                    hpf_val: hpf_tile[i],
                    drf_val: drf_tile[i],
                    sqf_val: sqf_tile[i],
                    mva_val: mva_tile[i],
                };
            }
            base += m;
        }

        self.unpack_rings(&lp_ring, lp_w, &mva_ring, mva_w);
        self.hp_pointer = hp_w;
        self.lp_y_new = lp_y_new;
        self.lp_y_old = lp_y_old;
        self.y_h = y_h;
        self.mv_sum = mv_sum;
        self.dr_buf = dr_buf;
        let last = out[n_total - 1];
        self.lpf_val = last.lpf_val;
        self.hpf_val = last.hpf_val;
        self.drf_val = last.drf_val;
        self.sqf_val = last.sqf_val;
        self.mva_val = last.mva_val;
    }
}

/// Zero-spill LP tile kernel with auto-vectorizable FIR pre-pass + 1-cycle difference recurrence.
#[inline(never)]
pub(crate) fn lp_tile_opt(
    samples: &[i16],
    lpf_out: &mut [i16],
    lp_ring: &mut [i16; 16],
    mut lp_w: usize,
    mut y_new: i16,
    mut y_old: i16,
) -> (usize, i16, i16) {
    let n = samples.len();
    assert_eq!(lpf_out.len(), n);
    let pro = n.min(12);
    for i in 0..pro {
        let val = samples[i];
        let w = y_old
            .wrapping_shl(1)
            .wrapping_sub(y_new)
            .wrapping_add(val)
            .wrapping_sub(lp_ring[(lp_w + 10) & 15].wrapping_shl(1))
            .wrapping_add(lp_ring[(lp_w + 4) & 15]);
        y_new = y_old;
        y_old = w;
        lp_ring[lp_w] = val;
        lp_w = (lp_w + 1) & 15;
        lpf_out[i] = w >> 5;
    }
    if n > 12 {
        let s0 = &samples[12..n];
        let s6 = &samples[6..n - 6];
        let s12 = &samples[0..n - 12];
        let dst = &mut lpf_out[12..n];
        for i in 0..dst.len() {
            dst[i] = s0[i]
                .wrapping_sub(s6[i].wrapping_shl(1))
                .wrapping_add(s12[i]);
        }
        let mut diff = y_old.wrapping_sub(y_new);
        for slot in dst.iter_mut() {
            diff = diff.wrapping_add(*slot);
            y_old = y_old.wrapping_add(diff);
            *slot = y_old >> 5;
        }
        y_new = y_old.wrapping_sub(diff);

        lp_w = 0;
        for &s in &samples[n - 12..n] {
            lp_ring[lp_w] = s;
            lp_w = (lp_w + 1) & 15;
        }
    }
    (lp_w, y_new, y_old)
}

/// Zero-spill HP tile kernel with auto-vectorizable delta pre-pass + 1-cycle accumulator.
#[inline(never)]
pub(crate) fn hp_tile_opt(
    lpf: &[i16],
    hpf_out: &mut [i16],
    hp_ring: &mut [i16; 32],
    mut hp_w: usize,
    mut y_h: i16,
) -> (usize, i16) {
    let n = lpf.len();
    assert_eq!(hpf_out.len(), n);
    let pro = n.min(32);
    for i in 0..pro {
        let x = lpf[i];
        let delta = (hp_ring[hp_w] >> 5)
            .wrapping_sub(x >> 5)
            .wrapping_add(hp_ring[(hp_w + 16) & 31])
            .wrapping_sub(hp_ring[(hp_w + 15) & 31]);
        y_h = y_h.wrapping_add(delta);
        hp_ring[hp_w] = x;
        hp_w = (hp_w + 1) & 31;
        hpf_out[i] = hp_gain_fast(y_h);
    }
    if n > 32 {
        let x0 = &lpf[32..n];
        let x16 = &lpf[16..n - 16];
        let x17 = &lpf[15..n - 17];
        let x32 = &lpf[0..n - 32];
        let dst = &mut hpf_out[32..n];
        for i in 0..dst.len() {
            dst[i] =
                ((x32[i] >> 5).wrapping_sub(x0[i] >> 5)).wrapping_add(x16[i].wrapping_sub(x17[i]));
        }
        for slot in dst.iter_mut() {
            y_h = y_h.wrapping_add(*slot);
            *slot = hp_gain_fast(y_h);
        }
        hp_w = 0;
        for &x in &lpf[n - 32..n] {
            hp_ring[hp_w] = x;
            hp_w = (hp_w + 1) & 31;
        }
    }
    (hp_w, y_h)
}

/// Fused auto-vectorizable 5-point `DerivFilter` + saturating `SQRFilter` tile kernel.
#[inline(never)]
pub(crate) fn deriv_sqr_tile_opt(
    hpf: &[i16],
    drf_out: &mut [i16],
    sqf_out: &mut [u16],
    dr_buf: &mut [i16; 4],
) -> u16 {
    let n = hpf.len();
    assert_eq!(drf_out.len(), n);
    assert_eq!(sqf_out.len(), n);
    let mut dr0 = dr_buf[0];
    let mut dr1 = dr_buf[1];
    let mut dr2 = dr_buf[2];
    let mut dr3 = dr_buf[3];
    let mut max_sq: u16 = 0;

    let pro = n.min(4);
    for i in 0..pro {
        let x = hpf[i];
        let w = dr0
            .wrapping_sub(dr2)
            .wrapping_add(x.wrapping_sub(dr3).wrapping_shl(1))
            >> 3;
        dr3 = dr2;
        dr2 = dr1;
        dr1 = dr0;
        dr0 = x;
        drf_out[i] = w;
        let sq = sqr_fast(w);
        if sq > max_sq {
            max_sq = sq;
        }
        sqf_out[i] = sq;
    }

    if n > 4 {
        let x0 = &hpf[4..n];
        let x1 = &hpf[3..n - 1];
        let x3 = &hpf[1..n - 3];
        let x4 = &hpf[0..n - 4];
        let dst_dr = &mut drf_out[4..n];
        let dst_sq = &mut sqf_out[4..n];
        let mut max_i16: i16 = 0;
        for i in 0..dst_dr.len() {
            let w = x1[i]
                .wrapping_sub(x3[i])
                .wrapping_add(x0[i].wrapping_sub(x4[i]).wrapping_shl(1))
                >> 3;
            dst_dr[i] = w;
            let mag = w.wrapping_abs();
            let mc = mag.min(174);
            let sq_raw = mc.wrapping_mul(mc).min(30000);
            let sq_i16 = if mag == 256 { 0 } else { sq_raw };
            if sq_i16 > max_i16 {
                max_i16 = sq_i16;
            }
            dst_sq[i] = sq_i16 as u16;
        }
        if (max_i16 as u16) > max_sq {
            max_sq = max_i16 as u16;
        }
        *dr_buf = [hpf[n - 1], hpf[n - 2], hpf[n - 3], hpf[n - 4]];
    } else {
        *dr_buf = [dr0, dr1, dr2, dr3];
    }
    max_sq
}

/// Zero-spill MVA tile kernel with bitmask ring prologue, proved non-saturating fast path
/// (`tile_max_sq <= 2114 && sum30 == mv_sum`), and exact reciprocal-shift `/ 30`.
#[inline(never)]
pub(crate) fn mva_tile_opt(
    sqf: &[u16],
    mva_out: &mut [u16],
    mva_ring: &mut [u16; 32],
    mut mva_w: usize,
    mut mv_sum: u16,
    tile_max_sq: u16,
) -> (usize, u16) {
    let n = sqf.len();
    assert_eq!(mva_out.len(), n);
    let pro = n.min(30);
    for i in 0..pro {
        let cur = sqf[i];
        let old = mva_ring[(mva_w + 2) & 31];
        mv_sum = mv_sum.saturating_add(cur).saturating_sub(old);
        mva_ring[mva_w] = cur;
        mva_w = (mva_w + 1) & 31;
        mva_out[i] = div30_fast(mv_sum);
    }
    if n > 30 {
        let exact_fast = if tile_max_sq <= 2114 {
            let mut sum30: u32 = 0;
            for &v in &sqf[..30] {
                sum30 += v as u32;
            }
            sum30 == mv_sum as u32
        } else {
            false
        };

        let cur_s = &sqf[30..n];
        let old_s = &sqf[0..n - 30];
        let dst = &mut mva_out[30..n];
        if exact_fast {
            for i in 0..dst.len() {
                mv_sum = mv_sum.wrapping_add(cur_s[i]).wrapping_sub(old_s[i]);
                dst[i] = div30_fast(mv_sum);
            }
        } else {
            for i in 0..dst.len() {
                mv_sum = mv_sum.saturating_add(cur_s[i]).saturating_sub(old_s[i]);
                dst[i] = div30_fast(mv_sum);
            }
        }

        mva_w = 0;
        for &s in &sqf[n - 30..n] {
            mva_ring[mva_w] = s;
            mva_w = (mva_w + 1) & 31;
        }
    }
    (mva_w, mv_sum)
}
