# afgwnet-image-watermarking

Code and results of the article *AFG-WNet: Adaptive Frequency-Guided Deep Image Watermarking with Learned Multi-Scale Payload Allocation for Lower Visibility at Matched Fidelity*.

AFG-WNet embeds 256 bits in 256 x 256 images and learns how to divide the payload between wavelet scales at a fixed 40 dB.

## Contents

| Path | Content |
|---|---|
| `src/afgwnet/` | data, transforms, attacks, models, training and evaluation; `splits/` holds the image lists with SHA-256 digests |
| `scripts/analysis.py` | tables and paired tests |
| `results/` | per-run evaluation files, including per-image values, and `grid/summary.json` |
| `manuscript/tables/` | generated LaTeX tables |

## Installation

```
pip install -r requirements.txt
pip install -e .
```

## Data

No dataset is redistributed here. Obtain the data from the owners, under their own terms:

- MS-COCO 2017 (https://cocodataset.org)
- DIV2K (https://data.vision.ee.ethz.ch/cvl/DIV2K/)

## Use

```
python -m afgwnet.run data  --work work
python -m afgwnet.run train --work work --mode afg --seed 0
python -m afgwnet.run eval  --work work --run afg_s0

# tables from the released results
python scripts/analysis.py
```

## Archive

Trained weights will be placed on Zenodo under the reserved DOI 10.5281/zenodo.23534237. The record is restricted until the article is published.

## Notes on provenance

This is a cleaned release of the development repository. Commit and branch identifiers in the documents and result files (for example `r/<run>`) refer to that repository, and the dates of any pre-registered plan rest on its history. Working notes, job-control scripts and upload scripts were removed, and result uploads were replaced by local storage. The methods and the reported results were not changed.

## Licence

The code is released under the MIT licence (see `LICENSE`). Datasets and third-party pretrained models keep their own licences.
