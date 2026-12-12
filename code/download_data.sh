#!/bin/bash
# Downloads the public datasets into data/. Run from the repository root.
set -e
mkdir -p data/raw data/ext
# NCT-CRC-HE-100K and CRC-VAL-HE-7K (Kather et al., Zenodo record 1214456)
curl -L -o data/raw/NCT-CRC-HE-100K.zip "https://zenodo.org/records/1214456/files/NCT-CRC-HE-100K.zip?download=1"
curl -L -o data/raw/CRC-VAL-HE-7K.zip   "https://zenodo.org/records/1214456/files/CRC-VAL-HE-7K.zip?download=1"
unzip -q data/raw/NCT-CRC-HE-100K.zip -d data/ && unzip -q data/raw/CRC-VAL-HE-7K.zip -d data/
# LC25000 (Borkowski et al. 2019), Kaggle mirror of the original release; needs the Kaggle CLI
kaggle datasets download -d andrewmvd/lung-and-colon-cancer-histopathological-images -p data/raw
unzip -q data/raw/lung-and-colon-cancer-histopathological-images.zip -d data/raw/lc25000
ln -sfn "$PWD/data/raw/lc25000/lung_colon_image_set/colon_image_sets" data/lc_colon
# LC25000-clean prototype groups (Batchkala et al. 2024)
git clone --depth 1 https://github.com/GeorgeBatch/LC25000-clean data/ext/LC25000-clean
