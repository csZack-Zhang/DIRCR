<h1 align="center">DIRCR: Dual-Inference Rule-Contrastive Reasoning for Solving RAVENs</h1>

<p align="center">
  Jiachen Zhang, Chengtai Li, Jianfeng Ren, Linlin Shen, Zheng Lu, Ruibin Bai
</p>

<p align="center">
  <a href="https://cmsworkshops.com/ICASSP2026/view_paper.php?PaperNum=2809"><strong>ICASSP 2026</strong></a>
  &nbsp;·&nbsp;
  <a href="https://arxiv.org/abs/2604.17584">Paper on arXiv</a>
</p>

## Environments

- OS: Ubuntu 24.04
- CUDA: 12.8
- Python: 3.12.10
- PyTorch: 2.7.0+cu128
- thop

## Datasets

Prepare the dataset you want to train on. Use the exact directory name shown in the first column for `--dataset-name`.

| Directory | Data source |
| --- | --- |
| `RAVEN` | [RAVEN project page](https://wellyzhang.github.io/project/raven.html) |
| `I-RAVEN` | [I-RAVEN generation instructions](https://github.com/husheng12345/SRAN#dataset-generation) |
| `RAVEN-FAIR` | [RAVEN-FAIR generator](https://github.com/yanivbenny/RAVEN_FAIR#generating-the-dataset) · Rename the generated `RAVEN-F` directory to `RAVEN-FAIR`. |

All three datasets use the same seven configurations. For example, the command below expects I-RAVEN under `./datasets/`.

```text
datasets/
└── I-RAVEN/
    ├── center_single/
    │   ├── *_train.npz
    │   ├── *_val.npz
    │   └── *_test.npz
    ├── distribute_four/
    ├── distribute_nine/
    ├── in_center_single_out_center_single/
    ├── in_distribute_four_out_center_single/
    ├── left_center_single_right_center_single/
    └── up_center_single_down_center_single/
```

Each configuration directory contains all three splits. The [data loader](data/raven.py) reads `image`, `target`, `meta_target`, and `meta_matrix` from each `.npz` file. Keep the original 16 grayscale panels at 160 × 160 pixels. The loader resizes them to 80 × 80 during training.

## Training

```bash
python main.py \
  --dataset-dir ./datasets --dataset-name I-RAVEN \
  -a predrnet_raven --num-extra-stages 3 \
  --image-size 80 --batch-size 128 \
  --lr 0.001 --wd 1e-5 --block-drop 0.1 --classifier-drop 0.1 \
  --use-pcl --pcl-dim 128 --pcl-tau 0.2 \
  --pcl-conf-th 0.60 --pcl-weight 0.1 \
  --gpu 0 --fp16 --seed 10000 --ckpt ./ckpts/
```

## Citation

If you use DIRCR in your research, please cite our [ICASSP 2026 paper](https://doi.org/10.1109/ICASSP55912.2026.11461283).

```bibtex
@inproceedings{zhang2026dircr,
  author    = {Zhang, Jiachen and Li, Chengtai and Ren, Jianfeng and Shen, Linlin and Lu, Zheng and Bai, Ruibin},
  title     = {{DIRCR}: Dual-Inference Rule-Contrastive Reasoning for Solving {RAVENs}},
  booktitle = {ICASSP 2026 - 2026 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  year      = {2026},
  pages     = {9062--9066},
  publisher = {IEEE},
  doi       = {10.1109/ICASSP55912.2026.11461283}
}
```
