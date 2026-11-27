import glob
import os

import dcm2niix
import nibabel as nib

files = glob.glob("dicom_folder/*.dcm")
print("DCM files found:", len(files))          # expected: 22

os.makedirs("output_folder", exist_ok=True)

dcm2niix.main(
    ["-z", "y", "-b", "n", "-f", "flair",
     "-o", "output_folder", "dicom_folder"],
    check=True,
)

img = nib.load("output_folder/flair.nii.gz")
print("Shape:", img.shape)                     # expected: (288, 288, 22)
print("Voxel size:", img.header.get_zooms())