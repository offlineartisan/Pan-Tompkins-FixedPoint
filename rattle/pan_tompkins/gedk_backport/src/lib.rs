//! Pure-Rust GEDK Pan-Tompkins Fixed-Point QRS Detector Engine.
//!
//! Matches upstream `hooman650/Pan-Tompkins-FixedPoint` (`FILTER_FORM = 2`)
//! under Regime A (`0 LSB` exact integer parity across all 14 output fields per sample).

pub use gedk as gedk_runtime;

pub mod detector;
pub mod preproc;
#[cfg(feature = "rattle")]
pub mod rattle;

use detector::DetectorState;
#[cfg(feature = "rattle")]
use preproc::PreprocOut;
use preproc::PreprocState;

/// Top-level Pan-Tompkins engine combining decoupled preprocessing and detector stages.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PanTompkins {
    pub preproc: PreprocState,
    pub detector: DetectorState,
    #[cfg(feature = "rattle")]
    scratch: Vec<PreprocOut>,
    #[cfg(feature = "rattle")]
    scratch_i16: Vec<[i16; 3]>,
    #[cfg(feature = "rattle")]
    scratch_u16: Vec<[u16; 2]>,
}

impl Default for PanTompkins {
    fn default() -> Self {
        Self::new()
    }
}

impl PanTompkins {
    pub fn new() -> Self {
        Self {
            preproc: PreprocState::new(),
            detector: DetectorState::new(),
            #[cfg(feature = "rattle")]
            scratch: Vec::new(),
            #[cfg(feature = "rattle")]
            scratch_i16: Vec::new(),
            #[cfg(feature = "rattle")]
            scratch_u16: Vec::new(),
        }
    }

    pub fn reset(&mut self) {
        self.preproc.reset();
        self.detector.reset();
    }

    /// Coarse-grained block entry point producing the exact 14 `i32` oracle fields per sample.
    ///
    /// Chunks at `detector.samples_until_possible_reset()` (up to 801 samples) so that
    /// `preproc` and `detector` execute over coarse-grained slices while preserving exact
    /// synchronized `PT_init()` reset semantics whenever `Count_SinceRR > PT4000MS`.
    pub fn process_block(&mut self, samples: &[i16], out: &mut [[i32; 14]]) {
        assert_eq!(samples.len(), out.len());

        #[cfg(feature = "rattle")]
        {
            let kernel = rattle::Kernel::selected();
            if kernel.use_opt() {
                rattle::opt_process_block(&mut self.preproc, &mut self.detector, samples, out);
                return;
            }
            if kernel != rattle::Kernel::Rust {
                let use_pre = kernel.use_preproc();
                let use_det = kernel.use_detector();
                let mut offset = 0;
                while offset < samples.len() {
                    let max_chunk = self.detector.samples_until_possible_reset();
                    let chunk_len = (samples.len() - offset).min(max_chunk);
                    let s_slice = &samples[offset..offset + chunk_len];
                    let o_slice = &mut out[offset..offset + chunk_len];
                    let did_reset = match (use_pre, use_det) {
                        (true, true) => {
                            self.scratch_i16.resize(chunk_len, [0; 3]);
                            self.scratch_u16.resize(chunk_len, [0; 2]);
                            rattle::preproc_chunk(
                                &mut self.preproc,
                                s_slice,
                                &mut self.scratch_i16[..chunk_len],
                                &mut self.scratch_u16[..chunk_len],
                            );
                            rattle::detector_chunk(
                                &mut self.detector,
                                &self.scratch_i16[..chunk_len],
                                &self.scratch_u16[..chunk_len],
                                o_slice,
                            )
                        }
                        (true, false) => {
                            self.scratch_i16.resize(chunk_len, [0; 3]);
                            self.scratch_u16.resize(chunk_len, [0; 2]);
                            self.scratch.resize(chunk_len, PreprocOut::default());
                            rattle::preproc_chunk(
                                &mut self.preproc,
                                s_slice,
                                &mut self.scratch_i16[..chunk_len],
                                &mut self.scratch_u16[..chunk_len],
                            );
                            rattle::unpack_preproc_out(
                                &self.scratch_i16[..chunk_len],
                                &self.scratch_u16[..chunk_len],
                                &mut self.scratch[..chunk_len],
                            );
                            self.detector
                                .process_chunk(&self.scratch[..chunk_len], o_slice)
                        }
                        (false, true) => {
                            self.scratch.resize(chunk_len, PreprocOut::default());
                            self.scratch_i16.resize(chunk_len, [0; 3]);
                            self.scratch_u16.resize(chunk_len, [0; 2]);
                            self.preproc
                                .process_chunk(s_slice, &mut self.scratch[..chunk_len]);
                            rattle::pack_preproc_out(
                                &self.scratch[..chunk_len],
                                &mut self.scratch_i16[..chunk_len],
                                &mut self.scratch_u16[..chunk_len],
                            );
                            rattle::detector_chunk(
                                &mut self.detector,
                                &self.scratch_i16[..chunk_len],
                                &self.scratch_u16[..chunk_len],
                                o_slice,
                            )
                        }
                        (false, false) => unreachable!(),
                    };
                    if did_reset {
                        self.preproc.reset();
                    }
                    offset += chunk_len;
                }
                return;
            }
        }

        // Default pure-Rust path: L1-tiled zero-allocation fused Bucket A pipeline.
        let n_total = samples.len();
        if n_total == 0 {
            return;
        }
        let mut lpf_tile = [0i16; preproc::OPT_TILE];
        let mut hpf_tile = [0i16; preproc::OPT_TILE];
        let mut drf_tile = [0i16; preproc::OPT_TILE];
        let mut sqf_tile = [0u16; preproc::OPT_TILE];
        let mut mva_tile = [0u16; preproc::OPT_TILE];

        let (mut lp_ring, mut lp_w, mut mva_ring, mut mva_w) = self.preproc.pack_rings();
        let mut hp_w = self.preproc.hp_pointer;
        let mut lp_y_new = self.preproc.lp_y_new;
        let mut lp_y_old = self.preproc.lp_y_old;
        let mut y_h = self.preproc.y_h;
        let mut mv_sum = self.preproc.mv_sum;
        let mut dr_buf = self.preproc.dr_buf;
        let mut lpf_last = self.preproc.lpf_val;
        let mut hpf_last = self.preproc.hpf_val;
        let mut drf_last = self.preproc.drf_val;
        let mut sqf_last = self.preproc.sqf_val;
        let mut mva_last = self.preproc.mva_val;

        let mut base = 0;
        while base < n_total {
            let max_before_reset = self.detector.samples_until_possible_reset();
            let m = (n_total - base)
                .min(preproc::OPT_TILE)
                .min(max_before_reset);

            (lp_w, lp_y_new, lp_y_old) = preproc::lp_tile_opt(
                &samples[base..base + m],
                &mut lpf_tile[..m],
                &mut lp_ring,
                lp_w,
                lp_y_new,
                lp_y_old,
            );
            (hp_w, y_h) = preproc::hp_tile_opt(
                &lpf_tile[..m],
                &mut hpf_tile[..m],
                &mut self.preproc.hp_buf,
                hp_w,
                y_h,
            );
            let tile_max_sq = preproc::deriv_sqr_tile_opt(
                &hpf_tile[..m],
                &mut drf_tile[..m],
                &mut sqf_tile[..m],
                &mut dr_buf,
            );
            (mva_w, mv_sum) = preproc::mva_tile_opt(
                &sqf_tile[..m],
                &mut mva_tile[..m],
                &mut mva_ring,
                mva_w,
                mv_sum,
                tile_max_sq,
            );

            lpf_last = lpf_tile[m - 1];
            hpf_last = hpf_tile[m - 1];
            drf_last = drf_tile[m - 1];
            sqf_last = sqf_tile[m - 1];
            mva_last = mva_tile[m - 1];

            let tile_reset = self.detector.process_tile_soa(
                &lpf_tile[..m],
                &hpf_tile[..m],
                &drf_tile[..m],
                &sqf_tile[..m],
                &mva_tile[..m],
                &mut out[base..base + m],
            );
            if tile_reset {
                lp_ring = [0; 16];
                self.preproc.hp_buf = [0; preproc::HP_BUFFER_SIZE];
                mva_ring = [0; 32];
                lp_w = 0;
                hp_w = 0;
                mva_w = 0;
                lp_y_new = 0;
                lp_y_old = 0;
                y_h = 0;
                mv_sum = 0;
                dr_buf = [0; preproc::DR_BUFFER_SIZE];
                lpf_last = 0;
                hpf_last = 0;
                drf_last = 0;
                sqf_last = 0;
                mva_last = 0;
            }
            base += m;
        }

        self.preproc.unpack_rings(&lp_ring, lp_w, &mva_ring, mva_w);
        self.preproc.hp_pointer = hp_w;
        self.preproc.lp_y_new = lp_y_new;
        self.preproc.lp_y_old = lp_y_old;
        self.preproc.y_h = y_h;
        self.preproc.mv_sum = mv_sum;
        self.preproc.dr_buf = dr_buf;
        self.preproc.lpf_val = lpf_last;
        self.preproc.hpf_val = hpf_last;
        self.preproc.drf_val = drf_last;
        self.preproc.sqf_val = sqf_last;
        self.preproc.mva_val = mva_last;
    }
}
