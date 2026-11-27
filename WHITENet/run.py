"""Run WHITE-Net on the FLAIR in 'dnn model data' and report the Dice score.

Usage (from anywhere):
    py WHITENet/run.py
    py WHITENet/run.py --flair path/to/FLAIR.nii --gt path/to/wmh.nii --out results_dir

Steps:
  1. Skull-strip the FLAIR (WHITE-Net requires a skull-stripped input).
  2. Run WHITE-Net -> WMH mask.
  3. Compute Dice of the predicted mask against the ground-truth mask (label 1).

Outputs (in --out, default 'dnn model data/results'):
  FLAIR_skullstripped.nii, brainmask.nii.gz,
  whitenet_FLAIR_WMH_FLAIR_skullstripped.nii (predicted mask), dice.txt
"""
import argparse
import os
import sys

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
# Make 'import WHITENet' resolve to this package (not to WHITENet.py next to this file)
sys.path.insert(0, os.path.dirname(HERE))
from WHITENet.WHITENet import test  # noqa: E402

DATA = os.path.join(HERE, 'dnn model data')


def skull_strip(flair, erosion=4):
    """Simple skull stripping: Otsu threshold, in-plane erosion to detach the scalp,
    keep the largest connected component, dilate back and fill holes."""
    x = flair.get_fdata()
    h, e = np.histogram(x[x > 0], 256)
    c = (e[:-1] + e[1:]) / 2
    w = np.cumsum(h)
    mu = np.cumsum(h * c)
    otsu = c[np.nanargmax((mu[-1] * w / w[-1] - mu) ** 2 / (w * (w[-1] - w) + 1e-9))]

    st2d = np.zeros((3, 3, 3), bool)  # in-plane structuring element (thick slices)
    st2d[:, :, 1] = ndi.generate_binary_structure(2, 1)
    fg = ndi.binary_fill_holes(x > otsu * 0.5)
    er = ndi.binary_erosion(fg, st2d, iterations=erosion)
    lab, n = ndi.label(er, ndi.generate_binary_structure(3, 1))
    if n == 0:
        raise RuntimeError("Skull stripping failed: no brain component found.")
    big = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    m = ndi.binary_dilation(big, st2d, iterations=erosion) & fg
    m = np.stack([ndi.binary_fill_holes(m[:, :, z]) for z in range(m.shape[2])], axis=2)
    return x * m, m


def dice(pred, gt):
    s = pred.sum() + gt.sum()
    return 1.0 if s == 0 else 2.0 * np.logical_and(pred, gt).sum() / s


def show_mask(flair_img, pred, gt, out_png, n_slices=4, show=True):
    """Plot FLAIR, predicted mask overlay and ground-truth overlay for the axial
    slices containing the most predicted + ground-truth WMH."""
    import matplotlib
    if not show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    x = flair_img.get_fdata()
    lo, hi = np.percentile(x[x > 0], [1, 99.5]) if np.any(x > 0) else (0, 1)
    load = pred.sum(axis=(0, 1)) + gt.sum(axis=(0, 1))
    zs = np.argsort(load)[::-1][:n_slices]
    zs = np.sort(zs[load[zs] > 0]) if np.any(load[zs] > 0) else np.array([x.shape[2] // 2])

    red = ListedColormap(['none', 'red'])
    green = ListedColormap(['none', 'lime'])
    fig, axes = plt.subplots(len(zs), 3, figsize=(10, 3.4 * len(zs)), squeeze=False)
    for r, z in enumerate(zs):
        sl = np.rot90(x[:, :, z])
        p = np.rot90(pred[:, :, z]).astype(int)
        g = np.rot90(gt[:, :, z]).astype(int)
        for c, (title, overlay, cmap) in enumerate([("FLAIR", None, None),
                                                     ("Predicted WMH", p, red),
                                                     ("Ground truth", g, green)]):
            ax = axes[r, c]
            ax.imshow(sl, cmap='gray', vmin=lo, vmax=hi)
            if overlay is not None:
                ax.imshow(overlay, cmap=cmap, alpha=0.6, vmin=0, vmax=1, interpolation='nearest')
            ax.set_title(f"{title} (slice {z})" if c == 0 else title)
            ax.axis('off')
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    print(f"Figure saved: {out_png}")
    if show:
        plt.show()
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--flair', default=os.path.join(DATA, 'pre', 'FLAIR.nii'))
    p.add_argument('--gt', default=os.path.join(DATA, 'wmh.nii'), help="Ground-truth WMH mask (label 1)")
    p.add_argument('--out', default=os.path.join(DATA, 'results'))
    p.add_argument('--erosion', type=int, default=4, help="Skull-strip erosion iterations")
    p.add_argument('--no-skullstrip', action='store_true', help="Input FLAIR is already skull-stripped")
    p.add_argument('--slices', type=int, default=4, help="Number of slices to plot")
    p.add_argument('--no-show', action='store_true', help="Only save the figure, don't open a window")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    flair = nib.load(a.flair)
    if a.no_skullstrip:
        inp = a.flair
    else:
        print("Skull stripping FLAIR ...")
        stripped, brain = skull_strip(flair, a.erosion)
        vol_ml = brain.sum() * np.prod(flair.header.get_zooms()[:3]) / 1000
        print(f"Brain volume: {vol_ml:.0f} mL")
        inp = os.path.join(a.out, 'FLAIR_skullstripped.nii')
        nib.save(nib.Nifti1Image(stripped.astype(np.float32), flair.affine, flair.header), inp)
        nib.save(nib.Nifti1Image(brain.astype(np.uint8), flair.affine), os.path.join(a.out, 'brainmask.nii.gz'))

    pred_path = test(inp, a.out)[0]

    pred = nib.load(pred_path).get_fdata() > 0.5
    gt = np.asarray(nib.load(a.gt).get_fdata()) == 1
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: prediction {pred.shape} vs ground truth {gt.shape}")
    d = dice(pred, gt)
    vv = np.prod(flair.header.get_zooms()[:3]) / 1000
    report = (f"Predicted WMH : {int(pred.sum())} voxels ({pred.sum() * vv:.2f} mL)\n"
              f"Ground truth  : {int(gt.sum())} voxels ({gt.sum() * vv:.2f} mL)\n"
              f"Overlap       : {int(np.logical_and(pred, gt).sum())} voxels\n"
              f"Dice score    : {d:.4f}\n")
    print("\n" + report)
    with open(os.path.join(a.out, 'dice.txt'), 'w') as f:
        f.write(f"FLAIR: {a.flair}\nGT: {a.gt}\nMask: {pred_path}\n" + report)
    print(f"Output mask : {pred_path}")
    print(f"Dice saved  : {os.path.join(a.out, 'dice.txt')}")

    show_mask(flair, pred, gt, os.path.join(a.out, 'mask_overlay.png'), a.slices, show=not a.no_show)


if __name__ == '__main__':
    main()
