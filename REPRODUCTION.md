# Hi-OPD training and evaluation

Run commands from the repository root. This implementation uses Tencent WeDetect and MMDetection. Preserve their copyright notices and observe upstream licensing terms.

## Setup

The reference environment uses Python 3.10, PyTorch 2.5.1 and torchvision 0.20.1 with CUDA 12.4. Install MMCV with compiled ops for the matching PyTorch build. A source build may be needed.

~~~bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
~~~

Use the dataset and checkpoint links in the project README. Place the eight-part archive's extracted dataset at data/rs153/ with images/, texts/ and annotations/ directly below it. Put the four extracted Track C datasets under data/track_c/ as HRRSD, RSOD, UCAS-AOD and VEDAI. Keep the repository's data/hierarchy/ and data/texts/ files. Put the three epoch checkpoints, rs153_global_alltracks_wedetect_tiny.pth and support_feats_selected.pth in checkpoints/.

## Evaluate the main models

~~~bash
bash scripts/evaluate.sh text TrackA/DIOR
bash scripts/evaluate.sh visual TrackA/DOTA_v2_0
bash scripts/evaluate.sh visual TrackB_Direct/DOTA_v2_0_hier
bash scripts/evaluate.sh text TrackB_Grandparent/FAIR1M_grandparent
bash scripts/evaluate.sh visual TrackC/HRRSD_zs
~~~

Each branch has 19 tasks. Use the path below configs/text/ or configs/visual/ without the .py extension as the task name. Each call creates a separate directory under work_dirs and saves predictions.pkl. For CAR50, pair atomic and ancestor predictions from the same branch and source. Use tools/compute_car50.py with --atomic-ann, --ancestor-ann, --atomic-pred and --ancestor-pred. Defaults are IoU 0.50, score 0.05 and 600 detections per image. Track B uses strict descendants and excludes overlapping atomic queries. Use tools/build_track_b.py --dry-run to inspect the hierarchy conversion.

## Train

| Stage | Initialization | Resolution | Epochs | Per GPU | Learning rate |
| --- | --- | --- | --- | --- | --- |
| stage1 | WeDetect Tiny | 832 | 36, select 25 | 4 | 2e-5 |
| stage2 | Stage 1 epoch 25 | 896 | 15 | 3 | 5e-6 |
| convvpe | Stage 2 epoch 15 | 896 | 8 | 2 | 2.5e-5 |

The reference runs use eight GPUs. Obtain the upstream WeDetect Tiny initialization separately as checkpoints/wedetect_tiny.pth. Each command starts a fresh stage. Stage 2 and ConvVPE default to the published parent checkpoints. Supply the path to a newly trained parent as the second argument to continue your own run.

~~~bash
bash scripts/train.sh stage1
bash scripts/train.sh stage2
bash scripts/train.sh convvpe
~~~

HierarchyAwareLoadText excludes unsafe negatives by source. PathMPAssigner adds parent and grandparent targets with weights 0.8 and 0.8. The upward consistency term uses detached child logits, zero margin and weight 0.05.

## How the visual results were computed

During training, ConvVPEDetector freezes the detector and fits ConvVPE. The encoder learns within-class gate weights with support counts drawn from 1, 2, 3 and 5 and dropout 0.1. Text alignment combines InfoNCE (temperature 0.1, weight 1) and Smooth L1 (weight 0.1). The original log key loss_vpe_text_mse refers to Smooth L1.

The paper describes a gated class embedding. For the reported five-shot evaluation, MultiSupportPromptBackbone selects five evenly spaced entries per class from the ordered source feature bank. The detection head scores each support separately and takes the highest similarity at each location for each class. This differs from first pooling five embeddings into one gated prototype. The cached evaluation model consumes precomputed features, so the 41 visual_prompt_encoder parameters in epoch_8.pth are only needed when encoding supports or training.

To rebuild the bank, run python tools/build_visual_bank.py --max-per-class 200 --device cuda:0. The supplied data/support_selection.json preserves the training-box ordering from the source-balanced selection. Use work_dirs/support/support_feats_selected.pth for evaluation. Keep the original bank and point the evaluation config to the new file via --cfg-options model.backbone.text_model.support_bank_path=work_dirs/support/support_feats_selected.pth when invoking test.py directly. Track C uses the same source bank.
