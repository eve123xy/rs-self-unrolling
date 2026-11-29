"""Figure 4: qualitative BS-RSC frame (raw RS / self-unrolled / GS twin) with a common straight guide line.
Inputs: results/qualitative/qual1_Scene65_f35_{rs,ours,gs}.png (written by src/qual_runtime.py). Output: figures/out/qual_bsrsc.jpg"""
import os, cv2, numpy as np
os.makedirs('figures/out', exist_ok=True)
top = {'rs': 502, 'ours': 531, 'gs': 533}   # pole column at row 20 (darkest column in the sky region, see paper)
s = -15 / 120                               # pole slope in the GS twin (px per row)
out = []
for t in ['rs', 'ours', 'gs']:
    im = cv2.imread(f'results/qualitative/qual1_Scene65_f35_{t}.png')
    x0 = top[t] - 20 * s
    cv2.line(im, (int(x0), 0), (int(x0 + s * 620), 620), (0, 0, 255), 2, cv2.LINE_AA)
    out += [im[0:620, top[t] - 180:top[t] + 300], 255 * np.ones((620, 8, 3), 'uint8')]
img = cv2.hconcat(out[:-1])
img = cv2.resize(img, (2 * img.shape[1], 2 * img.shape[0]), interpolation=cv2.INTER_CUBIC)  # 2x for print, as in the paper
cv2.imwrite('figures/out/qual_bsrsc.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 92])
