#!/usr/bin/env bash
# Clone the third-party model code at the exact commits used for the paper and fetch the checkpoints that are not
# downloaded automatically. Run from the repository root:  bash scripts/setup_models.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p repos ckpt

clone () {  # name url commit
  if [ ! -d "repos/$1/.git" ]; then git clone "$2" "repos/$1"; fi
  git -C "repos/$1" fetch --quiet origin "$3" 2>/dev/null || true
  git -C "repos/$1" checkout --quiet "$3"
  echo "repos/$1 @ $(git -C "repos/$1" rev-parse --short HEAD)"
}
clone Pi3               https://github.com/yyfz/Pi3.git                          9fa3ddb3f8d53041f8b2738df404f62223bbaa7b   # pi3, Pi3X
clone vggt              https://github.com/facebookresearch/vggt.git             a288dd0f14786c93483e45524328726ab7b1b4ce   # VGGT-1B
clone Depth-Anything-3  https://github.com/ByteDance-Seed/Depth-Anything-3.git   3d835ec1a5802d64a8b8b15f817a1ab54809bfe4   # DA3-LARGE-1.1
clone CUT3R             https://github.com/CUT3R/CUT3R.git                       8bc15dc92a6d7fd92920b4ec81540d3dec7d3ecf   # streaming baseline
clone DFRSC             https://github.com/ljzycmd/DFRSC                         adde28a1e7e9b287d451dba7402fff2005d94315   # learned RS correction
clone map-anything      https://github.com/facebookresearch/map-anything.git     3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9   # optional (not in the paper tables)

# Hugging Face checkpoints are fetched on first use by src/fm_models.py:
#   yyfz233/Pi3, yyfz233/Pi3X, facebook/VGGT-1B, depth-anything/DA3-LARGE-1.1 (and facebook/map-anything)
# Checkpoints that must be placed manually (see the official repositories for the download links):
#   ckpt/cut3r_512_dpt_4_64.pth          CUT3R 512 DPT checkpoint            (or set CUT3R_CKPT)
#   repos/DFRSC/ckpt/dfrsc_3f_bsrsc.pth  DFRSC-3F trained on BS-RSC          (or set DFRSC_CKPT)
for f in ckpt/cut3r_512_dpt_4_64.pth repos/DFRSC/ckpt/dfrsc_3f_bsrsc.pth; do
  [ -f "$f" ] && echo "found $f" || echo "MISSING $f  (needed for CUT3R / DFRSC experiments only)"
done
