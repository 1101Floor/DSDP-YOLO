# DSDP-YOLO 4.3.0

**DSDP-YOLO for UAV-Based Marine Oil Spill Monitoring Using Dynamic Snake Convolution and Dual-Path Multiscale Attention**  
*Environmental Monitoring and Assessment*

Yun Qi<sup>1</sup>, Yi Zuo<sup>1,2,3</sup> and Pengbo Sun<sup>1</sup>  
Correspondence to [Yi Zuo](mailto:zuo@dlmu.edu.cn)

1. Navigation College, Dalian Maritime University, No. 1 Linghai Rd., Dalian 116026, Liaoning, China
2. Collaborative Innovation Center of Maritime Big Data and Artificial General Intelligence, Dalian Maritime University, No. 1 Linghai Rd., Dalian 116026, Liaoning, China
3. The Research Institute for Socionetwork Strategies, Kansai University, 3-3-35 Yamate-cho, Suita-shi, Osaka 564-8680, Japan

Source code for independent training and evaluation. The distribution contains no trained checkpoints. It does not establish numerical agreement with the article.

## Installation

Run the commands from this directory in a fresh Python 3.9 or 3.10 environment. The full study uses a CUDA device with mixed precision.

```sh
python verify_package.py
python -m pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m pip check
python -m dsdp doctor --device 0
```

## Public data

The downloader checks the [LADOS v2](https://m4d.iti.gr/lados-dataset/) and [Oil Spill Drone v1](https://doi.org/10.5281/zenodo.10555314) archives. The port test images are reserved for external evaluation.

```sh
python -m dsdp fetch --out data/raw
python -m dsdp prepare --lados data/raw/lados.zip --port data/raw/port.zip --out data/ready
python -m dsdp audit --data data/ready --out runs/audit
```

## Experiments

The [model definitions](configs/models.yaml), [split manifest](configs/public_splits.json) and [protocol](configs/protocol.yaml) specify the detectors, data splits, training schedule and evaluation rules. The first command lists the jobs. The second runs the study. Use a fresh output folder or add `--resume` to continue an interrupted run with the same inputs and software.

```sh
python reproduce.py --mode plan --out runs/plan
python reproduce.py --mode full --data data/ready --lados data/raw/lados.zip --device 0 --out runs/full
```

Each model starts from random initialization. Checkpoint selection uses the LADOS validation split. A nonfinite half-precision CIoU calculation with finite box coordinates is retried in float32 and counted in the epoch history.

For a single model, use `F` for DSDP-YOLO or `A` for YOLOv8m. Replace `image.jpg` with the input image path.

```sh
python train.py --model F --seed 0 --data data/ready --device 0 --out runs/F
python evaluate.py --weights runs/F/best.safetensors --data data/ready --split test --device 0 --out runs/F-test
python predict.py --weights runs/F/best.safetensors --source image.jpg --device 0 --out runs/image
```

## Verification

The study generates its tables from evaluated checkpoints. The commands below check predictions against the public annotations and repeat the paired validation analysis. The display filter and Grad-CAM layer are independent visualization settings.

```sh
python -m dsdp replay --data data/ready --runs runs/full/study --out runs/replay
python -m dsdp stats --data data/ready --runs runs/full/study --out runs/paired
python -m dsdp --help
```

[License](LICENSE) · [Attribution](NOTICE.md) · [Citation](CITATION.cff)
