# SRINO

Official PyTorch implementation of **Spatial-Spectral Residuals Informed Diffusion Neural Operator for Pan-sharpening (CVPR 2026)**.

## Installation

```bash
conda create -n srino python=3.9.24 -y
conda activate srino
pip install -r requirements.txt
```

## Training

Train the spectral kernel estimator:

```bash
CUDA_VISIBLE_DEVICES=1 python main.py --config configs/wv3.yaml --mode train --stage kenet
```

Train the multispectral-to-PAN mapper:

```bash
CUDA_VISIBLE_DEVICES=1 python main.py --config configs/wv3.yaml --mode train --stage m2p
```

Train Stage I:

```bash
CUDA_VISIBLE_DEVICES=1 python main.py --config configs/wv3.yaml --mode train --stage stage1
```

Train Stage II:

```bash
CUDA_VISIBLE_DEVICES=1 python main.py --config configs/wv3.yaml --mode train --stage stage2
```

## Testing

Reduced-resolution evaluation:

```bash
CUDA_VISIBLE_DEVICES=1 python main.py --config configs/wv3.yaml --mode test --test-type reduce
```

Full-resolution inference:

```bash
CUDA_VISIBLE_DEVICES=1 python main.py --config configs/wv3.yaml --mode test --test-type full
```

## Citation

```bibtex
@inproceedings{huang2026spatial,
  title={Spatial-Spectral Residuals Informed Diffusion Neural Operator for Pan-sharpening},
  author={Huang, Jiahan and Ran, Ran and Hou, Junming and Chen, Zihao and Cong, Xiaofeng and Li, Junling and Deng, Liang-Jian},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={23642--23651},
  year={2026}
}
```
