# Experiment index

Every table and figure of the paper, the script that produces its raw results, the released result files and the command
that turns them into the printed numbers. All analysis commands run from the repository root on the files in `results/`
and need no GPU.

| Paper | Run (GPU) | Released results | Numbers / figure |
|---|---|---|---|
| Table 1: TUM RS-VI twin GS/RS cameras | `scripts/reproduce/01_tum_rsvi.sh` (`src/rs_eval.py`) | `rsvi_{vggt,pi3,pi3x,da3,cut3r}.jsonl`, `dfr_rsvi_*.jsonl` | `python tools/reproduce_tables.py`, `python analysis/summ_rsvi.py results/rsvi_pi3.jsonl` |
| Fig. 1: teaser | `13_runtime_qualitative_teaser.sh` (`src/dump_teaser.py`) | `teaser/teaser_seq10_870.npz` | `python figures/make_figs.py` |
| Fig. 2: method overview | none | none | `python figures/fig_method.py` |
| Fig. 3: dose-response (1-8x synthetic RS) | `02_dose_response.sh` (`src/rs_synth.py`) | `rs_synth_seq1_*.jsonl`, `rs_synth_dfr_seq1_*.jsonl`, `rs_synthR_seq1_*.jsonl` (border-replication control) | `python figures/make_figs.py`, `python analysis/summ_synth.py results/rs_synth_seq1_pi3.jsonl` |
| Table 2: standard pose protocol (TUM fr1 / TUM-dynamics) | `03_standard_protocol.sh` (`src/std_eval.py --dense 1`) | `stdD_{fr1,dyn}_*.jsonl`, `c3_{fr1,dyn}.jsonl` (CUT3R) | `python tools/reproduce_tables.py`, `python analysis/summ_std.py results/stdD_fr1_pi3.jsonl` |
| Table 3: BS-RSC real RS/GS video | `04_bsrsc.sh` (`src/bsrsc_eval.py`) | `bsrsc/bsrsc_*_{test,val}.jsonl` | `python src/ana_bsrsc.py results/bsrsc` |
| Fig. 4: qualitative BS-RSC frame | `13_runtime_qualitative_teaser.sh` (`src/qual_runtime.py`) | `qualitative/qual*_Scene*.{png,json}` | `python figures/fig_qual.py` |
| Table 4 / appendix G: DFRSC and cascade | `05_cascade.sh`, `01_tum_rsvi.sh` | `dfr_{fr1,dyn}_*.jsonl`, `casc_tum_*.jsonl`, `casc_bsrsc_*.jsonl`, `casc_rsvi_*.jsonl` | `python tools/reproduce_tables.py` |
| Fig. 5: line delay is a camera constant | `06_line_delay_sweep.sh` (`src/tum_eval.py`) | `sweeps/sw_*_{pi3,vggt}.jsonl` | `python figures/make_figs.py`, `python analysis/summ_sweep.py results/sweeps/*.jsonl` |
| Fig. 6 / appendix B: bias gain b | `07_bias_gain.sh` (`src/rs_gain.py`) | `gain_*.jsonl` | `python src/ana_gain.py results/gain_*.jsonl`, `python figures/fig_gain.py` |
| Table 5: ablations (sparse/dense velocity, 6-DoF, RAFT) | `03_standard_protocol.sh` | `std_fr1_pi3.jsonl` (sparse), `stdD_fr1_pi3.jsonl` (dense), `std6_fr1_pi3.jsonl` (6-DoF), `flow_fr1_pi3.jsonl` (RAFT) | `python analysis/summ_std.py results/{std,stdD,std6,flow}_fr1_pi3.jsonl` |
| Table 6: runtime | `13_runtime_qualitative_teaser.sh` (`src/qual_runtime.py`, `src/runtime2.py`) | `runtime/runtime_a100pcie.json`, `runtime/runtime2_a100sxm4.json` | `python tools/reproduce_tables.py` |
| Leave-one-sequence-out calibration | none (analysis only) | `stdD_*`, `bsrsc/` | `python src/ana_loso.py` |
| Appendix C: self-distillation (TUM RGB-D student) | `08_self_distillation.sh` (`src/make_targets.py`, `src/distill.py`) | `stu_tum_{fr1,dyn}.jsonl`, `stuD_tum_*.jsonl`, `stu_sintel*.jsonl` | `python analysis/summ_std.py results/stuD_tum_fr1.jsonl` |
| Appendix D: per-camera student on TUM RS-VI | `08_self_distillation.sh` (`src/make_targets_rsvi.py`) | `stu_rsvi.jsonl`, `stu2_rsvi.jsonl` | `python src/cmp_rsvi.py` |
| Appendix E: consensus motion across models | `09_consensus_motion.sh` (`--omega modelsf:...`, `src/omega_agree.py`) | `cmf_*.jsonl`, `cm_bsrsc_da3_test.jsonl` | `python analysis/summ_std.py results/cmf_fr1_pi3.jsonl` |
| Appendix F: line-delay-randomised distillation (negative) | `10_randomized_distillation.sh` (`src/make_targets_gs.py`, `src/distill_rs.py`) | `drs_*.jsonl` | `python analysis/summ_std.py results/drs_fr1.jsonl` |
| Appendix H: Sintel (negative control, synthetic-RS geometry) | `11_sintel.sh` (`src/std_eval.py --dataset sintel`, `src/sintel_rs.py`) | `sintel_*.jsonl`, `sintelrs_*.jsonl` | `python analysis/summ_sintelrs.py results/sintelrs_*.jsonl` |
| Appendix I: where self-unrolling helps little | `12_where_it_helps_little.sh` (`src/std_eval.py`, `src/mvrecon_eval.py`, `src/advio_eval.py`) | `vd_dyn_*.jsonl`, `mv7_*.jsonl`, `advtest*.jsonl` | `python analysis/summ_mv.py results/mv7_*.jsonl` |

Result keys (JSON lines, one record per clip or sequence):
- `rs_eval.py`: `cam0` GS camera, `cam1` RS camera, `cam1c` gyroscope unwarping, `cam1s1`/`cam1s2` self-unrolling after 1/2
  iterations, `cam1d` DFRSC, `cam1dr10/20/30` DFRSC followed by self-unrolling with a residual delay of 10/20/30 us.
- `std_eval.py`: `d<delay>_it<k>` = line delay (s/row) and iteration (`d0_it0` = base model); metrics `ate`, `rpe_trans`,
  `rpe_rot`, and the label-free calibration scores `conf`, `smooth_pos`, `smooth_rot`, `depth_cons`.
- `bsrsc_eval.py`: `d<delay>` and `dfrsc`; metrics are relative to the same model on the GS twin (`ate_rel`, `rpe_rot`,
  `absrel`, `d1`) plus the calibration scores.
- `rs_synth.py`: `GS`, `RSx<k>`, `RSx<k>_self2`, `RSx<k>_oracle`, `RSx<k>_dfrsc` for readout multipliers k = 1, 2, 4, 8.

`docs/original_job_commands.txt` lists every command found in the cluster job logs, including superseded and
exploratory runs; the `scripts/reproduce/*.sh` files contain only the runs behind the released results.
