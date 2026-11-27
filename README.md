# WHITE-Net: White matter HyperIntensities Tissue Extraction using a deep learning Network
 
WMH segmentation tool. It uses a 3D ResUNet that reads one skull-stripped FLAIR scan and writes a binary WMH mask.
 
## Installation
 
### Install with pip
 
```
pip install git+https://github.com/cathalacamille/WHITE-Net.git
```
 
### Manual installation
 
```
git clone https://github.com/cathalacamille/WHITE-Net.git
cd WHITE-Net
pip install -r requirements.txt
pip install .
```
 
The trained weights (`white_net_FLAIR.pt`) are part of the package. The tool runs on the CPU.
 
## Data preparation
 
- Use **FLAIR** scans in NIfTI format (`.nii` or `.nii.gz`).
- The scans must be **skull-stripped**. The tool does not remove the skull. You can use FSL BET or SPM unified segmentation (keep the tissue probability maps c1, c2 and c3 of GM, WM and CSF).
- Bias field correction is recommended, but not required.
- You do not need to normalise the intensities or change the orientation. The tool does both.
## Usage
 
### Command line
 
```
apply_whitenet /path/to/flair
```
 
`/path/to/flair` can be **one file** or **a folder**. A folder is searched for `*.nii` and `*.nii.gz` files (not in sub-folders).
 
### Python
 
`apply_whitenet` is only the name of the command-line tool. In Python, import the function `test` from the module:
 
```python
from WHITENet.WHITENet import test
 
test("/path/to/flair")   # a folder or one .nii / .nii.gz file
```
 
### Output
 
For each input file, the tool writes a binary WMH mask (1 = lesion, 0 = other) in the **same folder** as the input:
 
```
whitenet_FLAIR_WMH_[flair_name]
```
 
The mask has the same size and the same affine as the input scan.
 
## How it works
 
1. **Pre-processing:** reorient the scan, min–max normalise it to 0–1, crop the empty border around the brain, shrink it if a side is larger than 192 × 176 × 160, and zero-pad it to 192 × 176 × 160.
2. **Network:** a 3D ResUNet with one input channel (FLAIR) and one output channel. It has 5 levels (16, 32, 64, 128 and 256 channels), residual blocks, skip connections and dropout (p = 0.5) in the two deepest levels. It gives one raw value per voxel.
3. **Adaptive threshold:** the number of voxels above 0.5 is the lesion load. A load below 300 uses a threshold of 0.8, a load below 5000 uses 0.7, and a higher load uses 0.5. The tool finds connected blobs and keeps a blob only if it has at least 5 voxels and its mean value is at least the threshold.
4. **Post-processing:** the steps of pre-processing are undone in the opposite order, so the mask fits the original scan.
## Dependencies
 
The code in `WHITENet.py` and `utils.py` uses:
 
* nibabel
* numpy
* scipy
* scikit-image
* torch
* setuptools (for `pkg_resources`, which finds the weights file)
`requirements.txt` also lists `glob2`, `argparse` and `python-math`. The code does not use them. `glob` and `argparse` are part of the Python standard library.
 
## Known issues
 
These points come from reading the code. They can stop the tool or change its results.
 
| Issue | Effect |
|---|---|
| `desired_orientation` is used in `test()` but is not defined | `NameError` when the first scan is read |
| `utils.py` calls `measure.label` but does not import `measure` (from `skimage`) | `NameError` in the adaptive threshold |
| `main()` calls `test(flair_directory, t1w_directory)`, but `test` takes one argument | `TypeError` for the `apply_whitenet` command |
| A lesion load of exactly 300 matches no branch of the threshold rule | `UnboundLocalError` |
| `unet.eval()` is not called | Dropout stays active, so the output can change from run to run |
| No `torch.no_grad()` around the forward pass | More memory use |
| No sigmoid after the last layer | The thresholds 0.5, 0.7 and 0.8 act on raw network values, not on probabilities |
| The optional `t1w_directory` argument is not used | None. The model uses FLAIR only |
 