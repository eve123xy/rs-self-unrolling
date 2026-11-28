# Datasets

All datasets are public and are not redistributed here. Download them from the official sources and arrange them
under `data/` (or under `$RSU_ROOT/data/`) as follows. Paths are the ones hard-coded in `src/` and used by
`scripts/reproduce/*.sh`.

```
data/
  tumrs/                                   TUM RS-VI (rolling-shutter visual-inertial), all 10 sequences
    dataset-seq1/ ... dataset-seq10/       each with mav0/{cam0,cam1,imu0}/ and dso/gt_imu.csv
                                           cam0 = global shutter, cam1 = rolling shutter (line delay 29.47 us)
    camchain-calibration-equidistant4_camimu_dataset-calib-imu1.yaml   (used by src/rs_gain.py)
  tumrgbd/                                 TUM RGB-D evaluation sequences (standard 4D-reconstruction pose protocol)
    rgbd_dataset_freiburg1_{desk,desk2,room,360,xyz}/                         TUM fr1 (Microsoft Kinect)
    rgbd_dataset_freiburg3_{sitting,walking}_{static,xyz,halfsphere,rpy}/     TUM-dynamics (Asus Xtion)
  tumtrain/                                TUM RGB-D sequences used only as unlabeled video for self-distillation
    rgbd_dataset_freiburg1_{floor,plant,rpy,teddy}/
    rgbd_dataset_freiburg2_{360_hemisphere,desk,pioneer_360,rpy,xyz}/
    rgbd_dataset_freiburg3_{long_office_household,structure_texture_near,nostructure_texture_near_withloop}/
  bsrsc/BS-RSC/{train,val,test}/<Scene>/{RS,GS}/   BS-RSC real beam-splitter RS/GS twin video (1024x768, 25 fps)
  sintel/training/{final,camdata_left,depth}/      MPI Sintel (GS renders, depth and cameras)
  7scenes_zip/                             7-Scenes zip files; convert with
                                           python src/prep_7scenes.py --zipdir data/7scenes_zip --seqmap configs/7scenes_kf40.json --out data/7scenes_npz
  advio/advio-01.zip, advio-05.zip         ADVIO (optional; phone video, attempted only, no numbers reported)
```

Sources:
- TUM RS-VI: https://cvg.cit.tum.de/data/datasets/rolling-shutter-dataset
- TUM RGB-D: https://cvg.cit.tum.de/data/datasets/rgbd-dataset
- BS-RSC: https://github.com/ljzycmd/BSRSC
- MPI Sintel (final pass + depth/camera data): http://sintel.is.tue.mpg.de/
- 7-Scenes: https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/
- ADVIO: https://github.com/AaltoVision/ADVIO

The TUM fr1 / TUM-dynamics protocol is the one of MonST3R, CUT3R and pi3: the first 270 associated frames at stride 3
(90 frames), ATE / RPE-trans / RPE-rot after Sim(3) alignment with `evo` (see `src/std_eval.py`).
