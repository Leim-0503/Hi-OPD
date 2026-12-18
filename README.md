<div align="center">

<h1>Hi-OPD: Hierarchy-Aware Open-Prompt Detection for Remote Sensing Images</h1>

<p>
  <a href="https://aaai.org/"><img src="https://img.shields.io/badge/AAAI-2027-4b44ce.svg" alt="AAAI 2027"></a>
  <a href="https://arxiv.org/abs/2609.25584"><img src="https://img.shields.io/badge/arXiv-2609.25584-b31b1b.svg" alt="arXiv"></a>
  <a href="https://pan.baidu.com/s/1Ctgts8f0Zwo9rR6Wydv5Lg?pwd=hi27"><img src="https://img.shields.io/badge/Weights-Text%20%26%20Visual-blue.svg" alt="Weights"></a>
  <a href="https://pan.baidu.com/s/16S8VPlTJSwRB8oaI5L6YNA?pwd=rs53"><img src="https://img.shields.io/badge/Benchmark-RS153--HierOPD-green.svg" alt="Download RS153-HierOPD from Baidu Netdisk"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License"></a>
</p>

<p>
  <strong>Jinlong Hu</strong><sup>1</sup>,
  <strong>Yi Zhang</strong><sup>2</sup>,
  <strong>Zhiqi Xia</strong><sup>1</sup>,
  <strong>Yikang Zhou</strong><sup>1</sup>,
  <strong>Shunping Ji</strong><sup>1*</sup>
</p>

<p>
  <sup>1</sup>Wuhan University &nbsp;&nbsp;
  <sup>2</sup>Institute of Seismology, China Earthquake Administration<br>
  <sup>*</sup>Corresponding author: <a href="mailto:jishunping@whu.edu.cn">jishunping@whu.edu.cn</a>
</p>

</div>

---

## 🔥 News

- **[2026.12.18]** [Training and evaluation code](REPRODUCTION.md) is available. [Baidu Netdisk source mirror](https://pan.baidu.com/s/1JPMljtqs2pA2Ohmd_zfT4A?pwd=op27) (code `op27`).
- **[2026.12]** 🎉 **Hi-OPD** has been accepted to **AAAI 2027** (Main Technical Track)!
- **[2026.12.18]** [Text and visual checkpoints](#model-checkpoints) are available for Stage 1, Stage 2, and ConvVPE, along with the class embeddings and visual support features.
- **[2026.12.18]** [Download RS153-HierOPD](https://pan.baidu.com/s/16S8VPlTJSwRB8oaI5L6YNA?pwd=rs53) (Baidu Netdisk, code `rs53`). The release includes the images and annotations used for the main results, the four Track C datasets, benchmark metadata, and preparation scripts. [Download instructions](#dataset-download)
- **[2026.12]** 📄 Camera-ready paper and [arXiv preprint](https://arxiv.org/abs/2609.25584) ([PDF](https://arxiv.org/pdf/2609.25584)) are now available!

---

## 💡 Motivation & Overview

In remote sensing open-prompt detection, aggregating multi-source datasets with inconsistent label granularity and missing annotations leads to **cross-level detection failures**: objects localized under fine-grained atomic prompts (e.g., *car*, *van*, *small-vehicle*) can be completely missed under their coarser ancestor prompt (e.g., *vehicle*).

<div align="center">
  <img src="assets/fig_trackb_qualitative.png" width="98%" alt="Track-B Qualitative Comparison">
  <p><em>Direct parent-query comparison on DOTA-v2.0 (prompt: <b>vehicle</b>) and FAIR1M (prompt: <b>vehicles</b>) without child-prompt expansion. Hi-OPD recalls 24/26 and 37/47 instances, whereas LAE-DINO misses all targets (0/26, 0/47) and OpenRSD recalls only 6/26 and 19/47.</em></p>
</div>

To address this issue, we introduce:
1. **RS153-HierOPD**: A unified remote sensing benchmark integrating **12 heterogeneous sources** (175,644 training images, 3.48M boxes) into **153 atomic categories** with explicit parent/grandparent hierarchy, alias links, and per-source risk sets, jointly evaluated with **AP** and **Conditional Ancestor Recall (CAR50)**.
2. **Hi-OPD**: A hierarchy-aware open-prompt detector combining **hierarchy-safe negative sampling** (with per-source risk exclusion), **path multi-positive supervision (PathMP)**, and **one-way upward consistency** to enable direct coarse-to-fine retrieval without degrading atomic detection.
3. **ConvVPE**: A lightweight detector-native visual prompt encoder that maps K-shot support boxes from multi-scale detector features into the shared text-prompt space **without requiring an external visual encoder**.

<div align="center">
  <img src="assets/fig_overview.png" width="98%" alt="Hi-OPD Overview">
  <p><em>Overview of the Hi-OPD framework and frozen-body ConvVPE visual prompt branch.</em></p>
</div>

---

## 📊 Main Results

<div align="center">
  <img src="assets/fig_speed_positioning.png" width="60%" alt="Accuracy-Efficiency-Size Trade-off">
  <p><em>Accuracy–efficiency–size trade-off on DIOR/DOTA-v2.0 (RTX 3090, FP32, batch size 1).</em></p>
</div>

### Track A (Atomic), Track B (Hierarchy), and Efficiency

| Method | Prompt | DIOR AP50 | DOTA mAP | DOTA AP50 | Parent AP50 (Common / All) | Grandparent AP50 | CAR50 (Common / GP) | FPS | Params (M) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| WeDetect-tiny (zero-shot) | text | 6.2 | 2.3 | 4.9 | 9.3 / 11.5 | 13.0 | 40.1 / 26.7 | 37.1 | 38.1 |
| WeDetect-tiny (per-source ft) | text | 76.5 | 42.6 | 65.6 | 50.5 / 50.2 | 30.5 | 62.4 / 2.0 | 37.1 | 38.1 |
| YOLO-World-L | text | 73.2 | -- | 58.0 | 35.5 / 36.5 | 22.5 | 41.4 / 1.6 | **48.5** | 110.3 |
| Grounding DINO-T | text | 78.7 | -- | 71.8 | 35.6 / 38.3 | 53.2 | 88.8 / 97.4 | 9.7 | 173.0 |
| OpenRSD | text | 76.7 | -- | 71.8 | 57.0 / 50.5 | 60.8 | 98.0 / 99.6 | 29.6 | 67.2 |
| LAE-DINO | text | **85.5** | 46.8 | -- | 33.6 / 27.5 | 20.9 | 75.3 / 7.1 | 7.9 | 181.6 |
| **Hi-OPD (text)** | hier. text | 79.7 | **48.2** | **72.3** | **81.1 / 76.0** | **71.4** | **99.7 / 99.9** | 37.9 | **38.1** |
| **Hi-OPD (visual, M=5)** | visual 5-shot | 75.2 | 46.1 | 69.5 | 61.9 / 59.7 | 57.2 | 97.9 / 99.0 | 36.4 | 41.5 |

### Cumulative Hierarchy-Component Ablation

| Setting | DOTA Atomic (mAP / AP50) | DOTA Parent (mAP / AP50) | FAIR1M Grandparent (mAP / AP50) |
| :--- | :---: | :---: | :---: |
| C0 Flat | 47.6 / 71.4 | 3.8 / 7.2 | 15.1 / 31.6 |
| C1 + Safe negatives | 47.6 / 71.6 | 17.3 / 35.7 | 16.8 / 34.9 |
| C2 + PathMP | 47.6 / 71.4 | **33.1** / 71.3 | 38.6 / 66.6 |
| C3 + Upward consistency | **48.2 / 72.3** | **33.1 / 71.5** | **45.1 / 71.4** |

### Track C (Zero-Target-Data Cross-Dataset Transfer, AP50)

| Dataset | Hi-OPD (text) | Hi-OPD (visual) | LAE-DINO | OpenRSD |
| :--- | :---: | :---: | :---: | :---: |
| HRRSD | **44.2** | 42.9 | 43.9 | -- |
| RSOD | 63.4 | **64.7** | -- | -- |
| UCAS-AOD | 69.3 | 72.8 | **83.3** | -- |
| VEDAI | **75.9** | 75.1 | 62.0 | 69.7 |
| **3-Source Macro** | 63.1 | **63.6** | 63.1 | -- |

### Qualitative Comparison on Track A (Atomic Detection)

<div align="center">
  <img src="assets/fig_tracka_qualitative.png" width="98%" alt="Track-A Atomic Detection Qualitative Comparison">
  <p><em>Track-A atomic-category detection on DIOR and DOTA-v2.0 (green: detections, red: missed ground-truth objects). Hi-OPD recalls 26/26 (1 FP) on DIOR and 35/37 (4 FP) on DOTA-v2.0, outperforming OpenRSD (19/26, 34/37) and LAE-DINO (24/26, 32/37).</em></p>
</div>

---

## Model checkpoints

**[Download from Baidu Netdisk / 百度网盘](https://pan.baidu.com/s/1Ctgts8f0Zwo9rR6Wydv5Lg?pwd=hi27)** · Extraction code / 提取码 **`hi27`**

| Model | Checkpoint | Role or companion file |
| --- | --- | --- |
| Hi-OPD text (Stage 1) | `epoch_25.pth` | Selected at epoch 25 of 36 to initialize Stage 2 |
| Hi-OPD text (Stage 2, main result) | `epoch_15.pth` | Class embeddings · `rs153_global_alltracks_wedetect_tiny.pth` |
| Hi-OPD visual (ConvVPE) | `epoch_8.pth` | Visual support features · `support_feats_selected.pth` |

The dataset and evaluation protocols have a [separate download](#dataset-download).

---

## 📦 RS153-HierOPD Benchmark

<div align="center">
  <img src="assets/fig_tasks.png" width="95%" alt="RS153-HierOPD Evaluation Tasks">
  <p><em>Three open-prompt evaluation tasks in RS153-HierOPD: Track A (atomic), Track B (direct hierarchy queries), and Track C (zero-target-data transfer).</em></p>
</div>

| Statistic | Count |
| :--- | ---: |
| Atomic / hierarchy-enabled atomic classes | 153 / 108 |
| Parent / grandparent nodes | 11 / 2 |
| Direct / grandparent relations | 108 / 70 |
| Alias groups / protected links | 3 / 11 |
| Training records / boxes (12 sources) | 175,644 / 3,477,064 |
| Validation records / boxes | 56,695 / 1,297,548 |
| Track-B relations (common / standalone GP) | 36 / 9 |
| Track-B GT instances (common / standalone GP) | 782,132 / 290,906 |

### Dataset download

**[Baidu Netdisk / 百度网盘](https://pan.baidu.com/s/16S8VPlTJSwRB8oaI5L6YNA?pwd=rs53)** · Extraction code / 提取码 **`rs53`** · Main dataset: 8 parts (140.2 GiB) · Track C: 4 archives (7.10 GiB)

For the main results, use the original annotations (`clean_20260529`). Download all eight parts (`part-00` through `part-07`) and the three text files in the shared folder. Keep their filenames unchanged. Follow `README_RESTORE.txt` or run the following from that folder on Linux with Zstandard installed:

```bash
sha256sum -c SHA256SUMS.txt &&
  cat RS153-HierOPD_headline_clean_original_annotations_20260718.tar.zst.part-0[0-7] | zstd -dc | tar -xf -
```

Download `dataset_protocol/` and `hierarchy/` from the same link for the benchmark files.

| Folder | Contents |
| --- | --- |
| `dataset_protocol/metadata/` | 153 classes, hierarchy edges, aliases, per-source risk sets, and label mappings for all 12 sources |
| `dataset_protocol/splits/` | Train, validation, and test lists, tile provenance, and Track C support-bank definitions |
| `dataset_protocol/evaluation/` | Track A categories, Track B relations, Track C protocol, and metric definitions |
| `dataset_protocol/scripts/` | Dataset preparation, merging, and validation scripts |
| `hierarchy/` | Hierarchy, alias conflicts, hard negatives, and source metadata used in training |

**Track C (7.10 GiB).** Download `track_c_heldout/` from the same link. It contains four independent archives for HRRSD, RSOD, UCAS-AOD, and VEDAI. Run `sha256sum -c SHA256SUMS.txt` inside that folder and extract each archive separately. Keep these datasets out of training. See `dataset_protocol/evaluation/track_c_protocol.json` and `dataset_protocol/splits/trackc_support_banks.json`.

**Data licenses.** The source datasets retain their original licenses. See `dataset_protocol/licenses/source_licenses.csv` and check each provider’s terms before reuse.

---

## 🗓️ Release Roadmap

- [x] Paper & [arXiv preprint (2609.25584)](https://arxiv.org/abs/2609.25584)
- [x] Training and evaluation codebase (`Hi-OPD` text path & `ConvVPE` visual branch)
- [x] [RS153-HierOPD images and annotations](#dataset-download), taxonomy, 246 source-label mappings, Risk sets, and COCO merge/validation scripts
- [x] [Main checkpoints](#model-checkpoints) (Stage-2 text and ConvVPE visual)
- [x] [Stage-1 text checkpoint](#model-checkpoints) (epoch 25 of 36)

---

## 🚀 Training and Evaluation Setup

```bash
# 1. Clone the repository
git clone https://github.com/Leim-0503/Hi-OPD.git
cd Hi-OPD

# 2. Install PyTorch and the compiled MMCV ops as described in REPRODUCTION.md.
# 3. Place the extracted data and checkpoints in the documented paths.
bash scripts/evaluate.sh text TrackA/DIOR
bash scripts/evaluate.sh visual TrackA/DIOR
```

See the [reproduction guide](REPRODUCTION.md) for installation, training, all three evaluation tracks, and CAR50. The guide explains how five-shot evaluation scores the cached supports and how ConvVPE uses its gate during training.

---

## 📝 Citation

If you find **Hi-OPD** or **RS153-HierOPD** useful in your research, please consider citing our paper:

```bibtex
@inproceedings{hu2027hiopd,
  title     = {Hi-OPD: Hierarchy-Aware Open-Prompt Detection for Remote Sensing Images},
  author    = {Hu, Jinlong and Zhang, Yi and Xia, Zhiqi and Zhou, Yikang and Ji, Shunping},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027},
  url       = {https://arxiv.org/abs/2609.25584}
}
```

---

## 🙏 Acknowledgements

This project builds upon [WeDetect](https://github.com/Tencent/WeDetect) and [MMDetection](https://github.com/open-mmlab/mmdetection). We also thank the authors of OpenRSD, [LAE-DINO](https://github.com/jaychempan/LAE-DINO), and the remote sensing benchmarks (DIOR, DOTA-v2.0, FAIR1M, SODA-A, HRSC2016, ShipRSImageNet, SIMD, WHU Buildings, GLH Bridge, LEVIR, NWPU-VHR-10, xView, HRRSD, RSOD, UCAS-AOD, VEDAI) for making their datasets and tools publicly available.
