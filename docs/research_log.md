# CVPR 2027 — session 2 (cvpr2) research log

Deadline: registration Nov 10, paper Nov 16 AoE (supp Nov 23). Area claim: 3D/4D geometric vision from video.
Session 1 (cvpr/, lenovo-88): generative-model foundations / VFM feature analysis — stay out.

## Candidates checked (2026-10-07) — TAKEN / crowded
- Feed-forward 4D recon itself: VGGT-Ω (10B, CVPR26 finalist), D4RT, DynamicVGGT, 4D-VGGT, PAGE-4D, UniQuery4R, Point4D, Lift4D
- Calibration of 3D FM confidence: 2608.29705 (calibration audit)
- Mirrors: Reflect3r (3DV26); doppelgangers: MVDG (2610.01098), Doppelgangers++
- Observed vs hallucinated geometry: ReconSplat, UniQueR, AnyCity; wide-view stress test 2609.24839
- Priors vs geometry probing: 2512.11508
- Unsynced multi-video 4D: VisualSync (NeurIPS25), SyncTrack4D, AAAI26 unsync GS
- AI-video detection via geometry: Grab-3D (2512.13665), TRACE, MotionPhys, VidGuard-R1
- Gravity in generated video: 2512.02016 (sub-earth gravity, Wan 1.81 m/s^2), NewtonRewards 2512.00425
- Metric scale from physics: Bieler ICCV19 (gravity->human height), GraviCap ICCV21, Spencer&Shah TIP06 (water-wave dispersion), MonoPhysics 2605.30320, kinetodynamic priors 2511.20496
- Playback speed: SpeedNet, Seeing Fast&Slow 2604.21931, Visual Chronometer 2603.14375 (no physics, no spatial scale)
- Metric 4D people-scene: WildHSR 2609.29106

## Current lead (not locked): Space-time gauge of video
Claim: a monocular video's 4D reconstruction has a 2-D gauge (spatial scale s, temporal scale tau).
Gravity-driven dynamics fix only s/tau^2 (Froude similarity: slow-mo looks huge; miniatures look fast).
Appearance priors fix s (fail on miniatures); metadata / mains flicker fix tau (fail on slow-mo / retimed).
Nobody jointly disentangles; learned speed estimators and metric-depth models each confound.
Pieces: theory of identifiability; joint estimator on top of 4D FMs; benchmark (sim w/ independent s,tau; real slow-mo, miniatures, Physics101);
apps: physical retiming of generated video (sqrt(g/g_eff) speed-up), metric 4D in the wild.
Risk: prior art on each half -> "combination" critique; real-world accuracy of g-fitting from 4D FMs (CRUX TEST FIRST).

## Other open ideas to probe
- Equivariance audit of 3D FMs (roll, crop-zoom/focal, flip, temporal stride) -> self-supervised equivariance fine-tune
- Multibody per-object scale gauge in monocular 4D (metrics hide per-object errors)
- Telephoto/affine regime failure of 3D FMs

## Infra
- Torch: h.py (127 hop, no writes on 127); env /scratch/<user>/conda/envs/geo4d; work /scratch/<user>/Eve/cvpr2
- GPU: -A torch_pr_1087_tandon_priority -p l40s_public (immediate) / h200_public
- Jubail fallback: `ssh jubail`, inodes 482.8k/500k soft

## 2026-10-07 results
- Equivariance probe (pi3/pi3x/vggt, 7 Pi3 example videos, runs_zoom1.jsonl): zoom k=4 -> predicted focal ratio ~2.3-3.4 (systematic
  under-estimation, grows with k; pi3x ignores zoom on skating); roll90 depth inconsistency 21%, hflip 10%, subset 2.8% (noise floor).
  Caveat: near-affine regime makes focal weakly observable -> regression to FOV prior may be "rational". Not a paper alone.
- Physics crux on Physics101 fall (real, 30fps, tripod): sliding-window parabola + RANSAC on pi3x/pi3 lifted CoTracker tracks
  -> |a| 0.3..4.5 m/s^2 (pi3x "metric"), direction mostly wrong. Fast small blurred object ~10 frames -> unusable. DROPPED physics-gauge.
- MOVi-E: depth = ray length (not z); 12 fps; objects settle fast -> poor for ballistic tests.

## Lead #2 (testing): Test-time scaling for feed-forward 3D reconstruction
Proposals = model under transforms with known geometric action (flip/crop/resolution/order/subset); verifier = GT-free multi-view
geometric consistency ("3D has a near-exact verifier, unlike LLMs"); search = best-of-N / fusion / verifier-guided conditional refinement
(Pi3X accepts pose/intrinsics conditioning). Gate: ORACLE headroom on MegaDepth-1500 (runs tts_md_{pi3,vggt}_300.npz).
Not found in lit (VGG-T^3 = test-time *training* for efficiency, different).

## Lead #3 (POSITIVE): Rolling shutter breaks 3D FMs; training-free self-unrolling fixes it
TUM RS-VI seq1 (25 clips x16 frames, stride 2 @20Hz, cam0 GS / cam1 RS, line delay 29.47us, exposure 2ms):
 ATE_rel  GS / RS / RS+gyro-unwarp / RS+self-unroll(it1,2,3)
 pi3   0.99 / 1.93 / 1.16 / 1.17,1.12,1.12 %     (wrong gyro sign -> 2.96%: causal confirmation)
 vggt  1.07 / 2.22 / 1.43 / 1.46,1.42,1.40 %
Self-unroll = angular velocity from model's own neighbouring-frame rotations -> rotation-only per-row unwarp -> rerun. No IMU, no training.
TODO: all 10 seqs (space! download->extract->run->delete); synthetic RS amplification (x2..x16 line delay, rotation-only from GS+gyro);
6-DoF unroll with predicted depth; unknown line-delay self-calibration; more models (pi3x, MapAnything, DA3); learned RS-correction baselines
(DeepUnrollNet/RSSR/JAMNet etc.) -> model; contraction/convergence theory; depth quality; phone datasets (ADVIO?).
Umbrella option: "equivariance as calibration" (zoom ladder for focal + self-unrolling for RS).
TUM RGB-D fr1/desk (Kinect v1 RGB = RS, 10 clips x24 frames stride 3): self-unroll (rotation-only, 2 iters), delay sweep:
 pi3  ATE mean 12.3mm -> 8.5mm @60-90us/row (-31%); RPErot .510 -> .416/.389
 vggt ATE mean 12.8mm -> 8.6mm @60us/row (-33%); RPErot .542 -> .445
 best delay ~60us/row x480 rows = 29ms readout (physically plausible). Wrong-sign control + desk2 running.
SWEEP (5 TUM fr1 seqs, clips 24f stride3): ATE U-curve min at 60-75us/row for ALL seqs & both models (camera constant ~30ms readout).
 mean ATE ratio vs base: pi3 oracle .719 fixed60 .727 depth_cons-selected .737 | vggt oracle .669 fixed60 .669 depth_cons .683
 conf/smooth_rot criteria unreliable; depth_cons (neighbour reprojection consistency) = GT-free line-delay calibration.
DECISION 10/7: COMMIT to RS self-unrolling paper. Next: standard protocols (pi3 eval branch: TUM-dyn/ScanNet/Sintel/Bonn), more models.
STD protocol TUM fr1 (90f stride3, evo), base -> self-unroll (GT-free selected delay):
 pi3   ATE .0340->.0300 RPE-t .0137->.0115 RPE-r .587->.490 | dense-omega: ATE .0338->.0290 RPE-t ->.0104 RPE-r .586->.429 (.382@75us)
 vggt  ATE .0270->.0241 RPE-t .0174->.0157 RPE-r .703->.551 | dense: ATE .0283->.0243 RPE-t ->.0144 RPE-r .687->.468
 pi3x  ATE .0331->.0301 RPE-t .0130->.0109 RPE-r .594->.483
 da3   ATE .0291->.0226 RPE-t .0163->.0124 RPE-r .659->.553
TUM-dynamics (8 fr3 seqs, std protocol): vggt ATE .0115->.0095 (-17%) RPE-r .309->.298 (sel 45us); pi3 ~flat (.0147->.0145; slow motion).
6DoF vs rot-only (fr1 std): pi3 .0294 vs .0300; vggt .0226 vs .0241 -> translation term minor (ablation).
BIAS GAIN (TUM RS-VI synth x4): scalar b = +0.026 (pi3), +0.046 (vggt) => model's omega estimate is ~unbiased by RS ->
 fixed point converges in ONE step; residual limited by omega-estimation noise (15% rel error, same as on GS). Insight: 3D FMs
 estimate inter-frame motion robustly but intra-frame geometry/pose is RS-corrupted. Dense omega reduces noise -> bigger gains.
MapAnything wrapper suspicious (base ATE .063, 2x others; unroll no effect) -> investigate preprocessing.
Bonn pose GT unreliable (marker frame, non-orthonormal T_m; base pi3 RPE-r 2-3 deg/frame under all conventions) -> drop Bonn pose eval.
DENSE omega (each frame + its +1 neighbour for velocity):
 TUM-dyn vggt ATE .0115->.0083 (-28%) RPE-t .0098->.0065 (-34%) RPE-r .309->.272 ; pi3 ATE .0148->.0143 RPE-t -24% RPE-r -11%
 TUM fr1 da3 ATE .0290->.0222@75us (-23%) BUT depth_cons picked 0 for DA3 -> use per-CAMERA calibration with a reference model (pi3/vggt),
 delay is a sensor constant. Pi3X dense OOM at 180 frames on L40S -> H200. Consider pairwise (k,k+1) omega runs (memory-light).
TUM RS-VI ALL 10 seqs (303 clips), ATE_rel GS / RS / gyro / self-unroll(it2):
 pi3  1.38 / 2.25 / 1.30 / 1.32 %   vggt 1.51 / 2.61 / 1.77 / 1.80 %   pi3x 1.13 / 2.11 / 1.25 / 1.27 %
 self == gyro on EVERY seq; fastest seqs (9,10 @120-146 deg/s) RS ~2x -> recovered. RRE stays ~2x on cam1 even with gyro -> cam1-specific, not RS.
FLOW BASELINE (RAFT rotation-homography omega, dense, fr1): pi3 ATE .0293 RPE-r .444 vs model-omega .0290/.429; vggt .0242/.488 vs .0243/.468
 -> model's own motion == dedicated flow pipeline; contribution = diagnosis + insight (bias gain) + free fix + calibration, not omega estimator.
7-Scenes chess seq-03: unroll slightly WORSE acc (pi3 8.45->8.59mm, vggt 15.0->15.5mm); slow motion, GT from KinectFusion on RS depth. wait full.
BIB TODO: verify all cite keys in paper/sec/*.tex against real papers (no fabrication)
7-SCENES mv_recon (18 seqs): no gain. pi3 Acc .0131 = .0131, pi3x .0127 = .0127, vggt .0230 -> .0241 (slightly worse). DA3 OOM on V100.
 7-Scenes median ang speed 16.9 deg/s (TUM fr1 31-48, RS-VI 40-146) + GT from KinectFusion -> can't resolve; report honestly.
 -> add speed gating (skip if predicted skew < ~1px); controlled geometry study: synthetic RS on Sintel (GS, exact depth+poses, fast motion).
VERIFIED: fr1 median rot speed 17-53 deg/s (360 52, desk 36, desk2 44, room 46, xyz 17); TUM-dyn 6-26; iter2 changes ATE <0.7% everywhere.
Paper draft: paper/main.tex compiles (6p); bib verified (31 entries).
DA3 TUM-dyn dense: ATE .0144->.0113 (-22%) RPE-t .0110->.0078 (-29%) RPE-r .324->.295, self-cal 60us OK.
 Observation: DA3 mean confidence rises ~1.58 -> ~2.35 after unrolling (model "knows" RS frames are off) -> conf as calibration signal?
Jubail: account-wide GPU cap (AssocGrpGRES) -> ~2 concurrent; no preempt QOS access.
ADVIO (iPhone 6s): DROPPED. GT orientation convention unclear (RRE ~3 deg/step); gyro-referenced RRE ~0.94 ~= rotation itself (axis/time offset?),
 and motion slow (3-11 deg/s) -> RS negligible. Carla-RS: Google Drive blocks gdown (could ask Eve to download manually).
NEXT IDEA: online/streaming 3DFMs (CUT3R / StreamVGGT) with causal self-unrolling (omega from past frames only).
CUT3R: dropped (device-side assert in RoPE under torch 2.14; official demo also broken in env).
SINTEL negative control (GS): calib picks 0 for pi3, but 30us vggt / 60us pi3x (ATE +5.5%) -> calibration NOT robust on GS; need conservative rule.
SINTEL synthetic RS (pi3): depth AbsRel GS .237 / RSx1 .262 / self .250 / oracle .239 ; RSx2 .307 / .278 / .237 ; ATE .074/.096/.085/.079 -> RS corrupts depth 11-30%, oracle restores, self ~40-50%.
DA3 RS-VI: RS +58% but gyro unwarp barely helps & RRE doubles -> suspect black borders (rs_eval remap BORDER_CONSTANT) -> fixed to REPLICATE, rerun.
CALIBRATION FIX: multi-model consensus (camera constant): argmax_delta mean_models rel. depth_cons gain.
 Sintel -> 0 (correct, GS); TUM fr1 -> 45us; TUM-dyn -> 60us. Single-model false positives on GS up to +4.9% (vggt).
RS-VI per-seq: RS/GS ratio 1.1-2.7x; recovery overall pi3 107% vggt 74% pi3x 86%. Real-data ratio ~flat vs speed (two cameras confound);
 "grows with speed" only from synthetic dose-response. Speed figure (fig/speed.pdf) not used in main paper.
TEASER done (paper/fig/teaser.pdf): RS-VI seq10 clip 870, pi3: ATE GS 1.43 / RS 3.65 / ours 1.52 cm; geometry median dist to GS cloud RS 9.6cm -> ours 2.7cm.
 (dump_teaser bug: npz gt_cam = cam1 GT; GS ATE taken from log.) Paper 7 pages.
Video depth TUM-dyn: first attempt no depth (getdepth skip bug) -> rerun pending.
Self-distillation extension: src/make_targets.py + src/distill.py + fm_models 'pi3_rsd'; training data TUM fr1/fr2/fr3 non-eval seqs downloading to data/tumtrain.

## 2026-10-08: USER ASKED TO SWITCH TOPIC (RS paper archived, not deleted: cvpr2/paper, src, runs). Same requirements as originally.
10/8: Explored zoom (mid-video zoom: pi3 ATE x4.5, vggt x2.4; oracle unzoom w/ black pad restores, reflect pad catastrophic) and FOV-vs-error on MegaDepth (weak).
 USER DECISION: BACK TO ROLLING SHUTTER (no ScanNet). Resume: border-consistent RS-VI reruns, Sintel remaining models, video depth, self-distillation.
SELF-DISTILLATION (LoRA r16 on pi3, 7.4M params, 844 unlabeled clips from 12 TUM seqs, 3k steps, ~1.9h A100):
 held-out TUM fr1: base .0338/.0138/.586 -> student 1-pass .0294/.0116/.496 ; teacher .0290/.0104/.429 ; student+unroll .0269/.0092/.379
 TUM-dyn: base .0148/.0089/.308 -> student .0134/.0073/.284 (beats teacher ATE .0141) ; student+unroll .0137/.0066/.271
 unseen sensor RS-VI cam1: base 2.25 -> student 2.08 (only ~20% of gap; teacher 1.45) => camera-specific (line delay differs 29.5 vs ~60us)
 no harm GS: Sintel ATE .0772 -> .0735 ; RS-VI GS cam 1.38 -> 1.44. Framing: per-camera self-distillation.
RS-VI final (replicate borders): pi3 1.38/2.25/1.41/1.45, vggt 1.51/2.61/1.80/1.83, pi3x 1.13/2.11/1.29/1.30, da3 1.51/2.42/1.65/1.66 (GS/RS/gyro/ours).
Sintel 4-model consensus picks 0us. Video depth TUM-dyn: AbsRel -0.5..-4.3% (small).
Paper complete draft, 7 pages, 0 TODOs (10/8).

## 10/8 per-camera RS-VI distillation (fixed)
- v1 (lr 1e-4, 2k steps) diverged at step ~550 -> student 12% ATE. v2: lr 3e-5, 1k steps, spike guard (0 skips -> lr was the fix), best-ckpt (step 900). ckpt Jubail ckpt/pi3_rsd_rsvi2_best.
- held-out seq6-10 (149 clips), ATE % path: base GS 1.63 RS 2.71 gyro 1.67 self 1.71 | Kinect student RS 2.49 | own student RS 2.24 (5/5 seqs better than RS, 44% of penalty), GS 1.74.
- per seq own RS / base RS / base GS: s6 1.55/2.06/1.05, s7 1.39/1.85/1.60, s8 1.26/1.57/1.43, s9 3.28/3.60/2.00, s10 3.50/4.23/1.98. GS cam: improves s6-8 (domain adapt), worse s9/s10.
- Paper updated (4_experiments distillation para). cmp script: Jubail cmp_rsvi.py.
10/9 BIAS GAIN all 4 (ana_gain.py, runs_local/): pi3x .015 pi3 .026 vggt .046 da3 .054, CIs within [.005,.070]. DFRSC (CVPR24) learned-RSC baseline wired (dfrsc_wrap.py; rs_eval --streams cam1d; std_eval --pre dfrsc); sanity PSNR 1x: rs 31.2 -> bsrsc 37.2; 16 eval jobs on Jubail 18720491-506.

## 10/14 DFRSC (learned RSC, CVPR24, BS-RSC weights) baseline -- STRONG, threatens method novelty
RS-VI ATE%: pi3 GS1.38 RS2.25 gyro1.41 DFRSC1.45 ours1.46 | vggt 1.51/2.61/1.80/1.91/1.82 | pi3x 1.13/2.11/1.29/1.38/1.30 | da3 1.51/2.42/1.65/1.52/1.64 (DFRSC>RS 10/10 seqs all models)
TUM (non-dense DFRSC vs our dense+consensus): fr1 ATE DFRSC better for all 4; RPE-rot ours better 3/4. dyn: ours better vggt/pi3x, mixed pi3/da3.
Sanity synth: DFRSC 1x PSNR 31.2->37.2 but 4x 24.8->25.5 (out of training distribution).
NEXT: dose-response w/ DFRSC (jobs 18791945-48; pi3x/da3 full dose too), BS-RSC eval 4 models test+val (18791955-62).
Reframe if needed: contribution = diagnosis (causal, all 4 models) + bias-gain insight + training-free/calibration-free fix that scales to any readout; DFRSC tied to training distribution.

## 10/17 BS-RSC (real beam-splitter RS/GS, 31 test+val seqs, ref = same model on GS twin; K from model, delta by 4-model consensus)
consensus picks 20us (single-model: vggt 20, pi3 10, pi3x 30, da3 20). ATE% raw/ours/DFRSC(in-domain trained): vggt 4.23/3.45/3.17, pi3 4.07/2.48/2.10, pi3x 4.62/2.38/2.22, da3 5.52/5.40/5.17.
AbsRel: vggt .067/.071/.059, pi3 .062/.038/.030, pi3x .044/.027/.021, da3 .079/.077/.067. ours beats raw ATE on 61/87/84/68% seqs.
=> strong for pi3/pi3x, weak vggt (depth slightly worse), ~none da3. DFRSC (trained on BS-RSC train) best in-domain.
Dose-response w/ DFRSC (pi3/vggt, 25 clips) done; self beats DFRSC at all strengths (synthetic uses our rot model -> caveat). pi3x/da3 dose running.

## 10/17 dose-response w/ DFRSC, 4 models (25 clips seq1); replicate-border control (pi3/vggt) same conclusion
RS-penalty recovery self2 / DFRSC: x1 86-95% / 29-70% ; x2 85-91 / 21-44 ; x4 80-84 / 10-19 ; x8 44-63 / -9..6.
Paper updated: abstract/intro/related/conclusion + RS-VI DFRSC column + BS-RSC table + 4-panel dose fig w/ DFRSC; Sintel table & helps-little -> suppl. Main 7pp + refs, suppl 2pp.
Caveat in paper: synthetic RS uses our rot model (favours us); real-sensor comparison: tab causal + bsrsc.

## 10/18-19 CASCADE DFRSC -> self-unrolling (residual delta by 4-model consensus) -- COMPLEMENTARY
TUM (dense): consensus residual fr1 15us (of 45), dyn 45us (of 60). mean-of-4 ATE/RPEt/RPEr:
 fr1 base .0309/.0149/.631 ours .0275/.0124/.498 DFRSC .0246/.0122/.516 casc .0239/.0114/.479 ; dyn base .0129/.0094/.312 ours .0107/.0068/.279 DFRSC .0110/.0078/.294 casc .0102/.0066/.276
 casc best-of-three 17/24, <=DFRSC 22/24, <=self 19/24.
RS-VI: consensus picks residual 0 (casc10 would give 1-7% over DFRSC: vggt 1.89/1.91 pi3 1.39/1.45 pi3x 1.29/1.38 da3 1.50/1.52).
BS-RSC (DFRSC training domain): consensus residual 0; any residual hurts.
Paper: new subsec 4.x "complements learned correction" + tab:complement (+ per-model suppl table); abstract/intro/conclusion updated. Main text ends p8.
BUG FOUND: BS-RSC DFRSC column used single resize vs double for others -> rerun bsrsc2_* (18826387-94) pending; must replace tab:bsrsc numbers.

## 10/19 BS-RSC RERUN (consistent resize for all streams incl. GS ref) -> paper tab:bsrsc replaced
ATE% raw/ours@20us/DFRSC; AbsRel: vggt 3.88/2.89/2.89 .054/.047/.053 ; pi3 3.97/2.32/2.06 .062/.037/.030 ; pi3x 4.50/2.23/2.22 .044/.027/.021 ; da3 5.06/4.36/4.04 .070/.067/.052
ours improves ALL 4 in pose+depth now (old VGGT depth regression was the resize artifact). DFRSC ties vggt/pi3x ATE, worse vggt depth, better pi3/da3.
Consensus 20us unchanged; ATE-best 20us for vggt/pi3/pi3x. Abstract 'up to 50%', intro '42--50%', conclusion limitation reworded.

## 10/19 STEP 2 NEGATIVE: line-delay-randomised synthetic distillation (distill_rs.py, ckpt Jubail ckpt/pi3_rsd_rand_best)
GS-only sources (RS-VI cam0 seq1-5 450 clips + BS-RSC train GS 200), Tr~U(5,40ms), 20% GS. Single-pass student:
 RS-VI seq6-10 RS 2.38 (base 2.71, per-camera 2.24, Kinect 2.49) GS 1.70; +self 1.69 (~gyro 1.67)
 TUM fr1 .0377/.0127/.586 (WORSE than base .0338) ; dyn .0153/.0079/.298 ; BS-RSC ATE 3.71 AbsRel .072 (worse depth) ; Sintel GS .0742
=> does not transfer. Reported as negative result in suppl (sec:supp_rand). Paper keeps per-camera framing.

## 10/19 POLISH pass
- Number audit of 4_experiments: fixed dose claims for 4 models (8x: 7-12x GS; oracle within 1.5x GS, Pi3X 1.51); intro '8--12x' -> '7--12x'; tab:complement caption notes one iteration.
- Teaser redone (make_figs.fig_teaser): (a) RS recon, (b) +self-unrolling, (c) grouped bars 4 models GS/RS/ours on RS-VI with RS penalty labels from tab:causal. Caption updated.
- New method overview figure fig/method.pdf (fig_method.py) in Sec 3.2 (fig:method).
- Main text still ends p8 (refs from p8); 11 pages total incl. suppl.

## 10/20 CONSENSUS MOTION (pool omega across 4 models) -> suppl only
- omega agree across models (corr .89-.998); plain averaging hurts DA3 on BS-RSC (4.53->5.17): rotation tied to each model's own focal.
- modelsf: average f_m*omega_m / f_unwarp. BS-RSC 31 seqs ATE/AbsRel own->cons: vggt 2.89/.047->2.86/.046, pi3 2.32/.037->2.28/.037, pi3x 2.23/.027->2.27/.027, da3 4.36/.067->3.92/.061 (DFRSC 4.04/.052).
- TUM (calibrated): cons better than own on only 7/24; DA3 fr1 big gain (.0265/.0147/.617 -> .0250/.0123/.538), DA3 dyn worse (.0113/.0078/.295 -> .0132/.0086/.305), others within ~2%.
- Decision: not general -> suppl section sec:supp_consmotion; not in main.

## 10/20 reviewer-style fixes (pasted suggestions)
- Contributions repositioned: Measurement / Explanation (bias gain) / Correction (classical unwarp acknowledged, inputs from 3DFM) / Evaluation. Related work: "we do not claim the unwarp itself as new". RAFT ablation reframed as advantage.
- LOSO calibration (src/ana_loso.py): BS-RSC all 31 held-out seqs -> 20us (identical); TUM dyn 7/8 -> 60us (walking_rpy 75); fr1 varies 45-75. All 24 tab:bench entries still improve over base; LOSO vs all-seq within -12%..+17%. BS-RSC calib on val only -> 10us, still improves test for all models (pi3 4.18->2.90 vs 2.14 at 20us). Added paragraph "Calibration on held-out sequences".
- CORRECTION: "2nd iteration < 0.7% in every setting" was false. RS-VI max 1.3%; TUM at consensus -2.7..+4.8% (no consistent sign); 1 iteration already improves 24/24 tab:bench. Text fixed.
- CORRECTION: consensus-motion TUM comparison was 1-it cons vs 2-it own. Matched (1 it): cons better 11/24, ~equal; DA3 fr1 'gain' was an iteration artefact; DA3 dyn worse. Suppl text fixed.
- Limitation added: no smartphone video with GT (EIS warps frames). ScanNet dropped per user.
- CUT3R being added as 5th model on Jubail (torch 2.5.1 env; repo + ckpt at /scratch/.../repos/CUT3R, ckpt/cut3r_512_dpt_4_64.pth; fm_models _C3 fallback). Smoke: c3_fr1 18849607.

## 10/30 reviewer-simulation pass
- CUT3R added as 5th (streaming) model: RS-VI GS 4.42 RS 5.71 (+29%) gyro 4.62 self 4.59 (86%, 10/10 seqs); TUM fr1 .1810/.0487/1.439->.1861/.0471/1.448 (no gain, drift-dominated), dyn .0545/.0141/.462->.0563/.0120/.411; BS-RSC 31 seqs 4.36/.105->3.42/.065 (DFRSC 2.85/.065). Paper: 29-86% RS penalty, 24/24 restricted to 4 multi-view models. RS-VI DFRSC for CUT3R pending (placeholder DFRSCCUT3R in tab:causal!).
- Added related work: Seiskari ECCV24 (GS on the move), 3DGUT CVPR25.
- New core-insight figure fig/gain.pdf (fig_gain.py): residual RS vs change of model velocity, slope=bias gain.
- Self-distillation condensed to one paragraph in main; table+details moved to suppl (sec:supp_distill). Main text <= 8 pages.
- Limitation: consensus calibration requires several models once per camera.
- 10/31 CUT3R RS-VI DFRSC = 4.69 (ours 4.59, RS 5.71); placeholder replaced; PDF rebuilt.
