import os
import urllib.request

import truststore
truststore.inject_into_ssl()   # use the Windows certificate check

base = ("https://orthanc.uclouvain.be/hg/orthanc-tests/"
        "raw-file/tip/Database/Brainix/Flair/")
os.makedirs("dicom_folder", exist_ok=True)

for i in range(1, 23):                      # slices 1 to 22
    name = f"IM-0001-{i:04d}.dcm"
    urllib.request.urlretrieve(base + name, os.path.join("dicom_folder", name))
    print("Downloaded", name)