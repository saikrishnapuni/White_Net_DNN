import os

import nibabel as nib
import numpy as np
import torch
from scipy.ndimage import zoom
from skimage import measure

from WHITENet import utils as U

U.measure = measure                      # fix: utils.py does not import it

INPUT = "output/flair.nii.gz"      # skull-stripped image
MODEL = "WHITENet/white_net_FLAIR.pt"    # your saved model
OUTPUT = "results/wmh_mask.nii.gz"
SIZE = (192, 176, 160)

# 1. Load the model
net = U.UNet(n_in=1, n_class=1)
net.load_state_dict(torch.load(MODEL, map_location="cpu", weights_only=True))
net.eval()                               # turn off dropout

# 2. Load the image and change its orientation
nii = nib.load(INPUT)
start = nib.orientations.io_orientation(nii.affine)
target = nib.orientations.axcodes2ornt(("P", "S", "R"))
im = nib.orientations.apply_orientation(
    nii.get_fdata(), nib.orientations.ornt_transform(start, target))

# 3. Normalize, crop, resize, and pad
im = (im - im.min()) / (im.max() - im.min())
crop, index = U.crop_image(im)
inverse = None
if any(s > m for s, m in zip(crop.shape, SIZE)):
    crop, inverse = U.resize_volume(crop, SIZE)
x = torch.tensor(U.zero_pad(crop, SIZE)).float()[None, None]

# 4. Run the model
with torch.no_grad():
    prob = torch.sigmoid(net(x)).squeeze().numpy()

# 5. Make the mask and return it to the original size
mask = U.adaptive_threshold_lesion_load(prob, thresh=0.5)
mask = U.unpad(mask, crop.shape)
if inverse is not None:
    mask = zoom(mask.astype(float), inverse, order=1) > 0.5
full = U.uncrop_image(mask, index, im.shape)
full = nib.orientations.apply_orientation(
    full, nib.orientations.ornt_transform(target, start))

# 6. Save the result
os.makedirs("results", exist_ok=True)
nib.save(nib.Nifti1Image(full.astype(np.uint8), nii.affine), OUTPUT)

volume = full.sum() * np.prod(nii.header.get_zooms()[:3]) / 1000
print("Saved:", OUTPUT)
print("Lesion volume (mL):", round(float(volume), 2))