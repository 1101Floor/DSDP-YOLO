# Software and attribution

See the [GNU Affero General Public License, version 3](LICENSE). Third-party software, datasets and publications retain their own terms.

## Software and methods

- [Ultralytics YOLO 8.2.0](https://pypi.org/project/ultralytics/8.2.0/) provides model graphs, detector losses and metric utilities. See the [Ultralytics AGPL terms](https://www.ultralytics.com/legal/agpl-3-0-software-license).
- The anchor-based comparison follows the [YOLOv5 v7.0 model definition](https://github.com/ultralytics/yolov5/blob/v7.0/models/yolov5s.yaml). The local head uses three anchors per scale with CIoU and binary cross-entropy.
- [PyTorch and torchvision](https://pytorch.org/get-started/previous-versions/) provide tensor operations, deformable convolution and suppression operators. THOP supplies the base operation count. [requirements.txt](requirements.txt) specifies the direct dependencies.
- The HDSB directional paths draw on Qi et al. (2023), Dynamic Snake Convolution. The attention path uses the associative kernel product discussed by [Katharopoulos et al. (2020)](https://proceedings.mlr.press/v119/katharopoulos20a.html). DPMA uses the unnormalized kernel product.
- The regression term follows [Tong et al. (2023)](https://doi.org/10.48550/arXiv.2301.10051). CBAM is attributed to Woo et al. (2018) and Grad-CAM to Selvaraju et al. (2017). The other architectural comparators are YOLOv9 by Wang and colleagues and RT-DETR by Zhao and colleagues.

## Public data

Gkountakos and colleagues released [LADOS](https://m4d.iti.gr/lados-dataset/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Sels, Vanlanduit and De Kerf released the [Oil Spill Drone dataset](https://doi.org/10.5281/zenodo.10555314). See the [dataset paper](https://doi.org/10.1038/s41597-024-03993-8). The [data loader](dsdp/data.py) converts LADOS polygons and eight-connected oil mask regions into horizontal bounding boxes.
