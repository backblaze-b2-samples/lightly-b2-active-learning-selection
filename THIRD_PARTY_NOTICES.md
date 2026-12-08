# Third-party notices

This sample is MIT licensed (see [LICENSE](LICENSE)). It uses the third-party data and software
below. It ships no third-party data, images, model weights or checkpoints.

## Models and weights

No pretrained weights are downloaded or used. The embedding model is trained locally from
scratch on your own pool every time `embed` runs (or reloaded from the checkpoint a previous
`embed` wrote to your bucket).

- **ResNet-18 architecture** from [torchvision](https://github.com/pytorch/vision) 0.29.2,
  BSD-3-Clause. Built with `torchvision.models.resnet18(weights=None)`: random initialization,
  no torchvision weights are fetched.
- **SimCLR components** from [Lightly](https://github.com/lightly-ai/lightly) 1.6.1, MIT:
  `lightly.transforms.SimCLRTransform`, `lightly.models.modules.SimCLRProjectionHead` and
  `lightly.loss.NTXentLoss`. Only this code is used. Lightly's model-zoo checkpoints
  (`lightly.models.zoo`, SimCLR ResNet checkpoints hosted on a bucket with no stated license)
  are not used, and neither are the LightlyOne platform, its Worker or LightlyTrain.

## Dataset

- **EuroSAT RGB**, MIT. Source: [Zenodo record 7711810](https://zenodo.org/records/7711810)
  (`EuroSAT_RGB.zip`, SHA-256
  `b4f5b234ecb7d7ff9c6cddb046543b4717c53fd6e9815be6c0e80cc614f51b90`) and
  [github.com/phelber/EuroSAT](https://github.com/phelber/EuroSAT). Used only as demo and test
  data: `make demo`, `make test` and `examples/fetch.sh` download it at run time and check its
  SHA-256. This repository does not redistribute any EuroSAT image.
  - Citation: Helber, P., Bischke, B., Dengel, A., Borth, D. "EuroSAT: A Novel Dataset and
    Deep Learning Benchmark for Land Use and Land Cover Classification." IEEE Journal of
    Selected Topics in Applied Earth Observations and Remote Sensing, 2019.
  - Copernicus notice: EuroSAT is derived from Copernicus Sentinel-2 data. Contains modified
    Copernicus Sentinel data (2015-2018).
  - Derived data: the MIT license permits copying, modifying and redistributing the data and
    works derived from it, provided the copyright and license notice are kept. The embeddings,
    selections and reports this sample writes from EuroSAT tiles can therefore be stored and
    shared, with the attribution above.

## Software dependencies

Direct dependencies (pinned in `pyproject.toml`, resolved in `uv.lock`):

| Package | Version | License | Source |
|---|---|---|---|
| lightly | 1.6.1 | MIT | https://github.com/lightly-ai/lightly |
| torch (PyTorch) | 2.15.0 | BSD-3-Clause; its package metadata lists `Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib` for the code it bundles | https://github.com/pytorch/pytorch |
| torchvision | 0.29.2 | BSD-3-Clause | https://github.com/pytorch/vision |
| pyarrow | 26.0.1 | Apache-2.0 | https://github.com/apache/arrow |
| boto3 | 1.44.12 | Apache-2.0 | https://github.com/boto/boto3 |
| numpy | 2.5.5 | BSD-3-Clause (bundled components under 0BSD, MIT, Zlib, CC0-1.0) | https://github.com/numpy/numpy |
| Pillow | 13.0.0 | MIT-CMU (HPND) | https://github.com/python-pillow/Pillow |
| python-dotenv | 1.2.4 | BSD-3-Clause | https://github.com/theskumar/python-dotenv |
| pytest (development only) | 9.2.0 | MIT | https://github.com/pytest-dev/pytest |

Transitive dependencies resolved in `uv.lock` are under permissive licenses (MIT, BSD, Apache-2.0,
PSF-2.0, ISC; colorama, BSD-3-Clause, is installed on Windows only), except tqdm, which is MPL-2.0 and MIT (a file-level copyleft license, not GPL).

**GPL, LGPL and AGPL:** none. Every package resolved in `uv.lock` was checked against its
installed package metadata (colorama, not installed on macOS or Linux, against its published
license); no dependency is licensed under the GPL, LGPL or AGPL.
