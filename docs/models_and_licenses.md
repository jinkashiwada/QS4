# Optional models and licenses

The QS4 package and original scripts are distributed under MIT. The following components run as separate dependencies. Model weights are obtained by the user and have their own terms. Install the base package for AKAZE without weights.

| Component | Version used for the paper workflow | License or terms |
| --- | --- | --- |
| RoMa v2 | 2.0.1, base | MIT code. The DINOv3 backbone is governed by the DINOv3 custom license. Check the terms for the RoMa release checkpoint and its backbone before use or redistribution. |
| SAM 2.1 | Hiera Tiny | The installed SAM 2 code metadata lists Apache 2.0. Confirm the checkpoint's license and accompanying notices on the official release before use or redistribution. |
| Depth Anything V2 | Small / ViT-S | Apache-2.0 for Small. The larger checkpoints have separate terms and are outside this interface. |

## RoMa v2

Install with `python -m pip install '.[roma]'`. Obtain `romav2.0.1.pt` from the [official RoMa v2.0.1 release](https://github.com/Parskatt/RoMaV2/releases/tag/v2.0.1) and place it in the `checkpoints` subdirectory of the path printed by `python -c "import torch; print(torch.hub.get_dir())"`. Review the [DINOv3 license](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) and follow the pinned backbone setup in the [RoMa v2 instructions](https://github.com/Parskatt/RoMaV2). Run with `--matcher roma`. CPU is the default and uses FP32 matching. Torch Hub also needs the DINOv3 repository code used by the installed RoMa version. For an offline run, prepopulate the matching Hub repository cache through the upstream setup before disconnecting.

```bash
PYTHONPATH=. python tests/check_street.py --image synthetic_street.png --output roma_check --matcher roma
```

## SAM 2.1

Install the optional PyTorch dependencies with `python -m pip install '.[sam]'`, then install SAM 2 from the official source using the [SAM 2 installation instructions](https://github.com/facebookresearch/sam2#installation). Obtain the **SAM 2.1 Hiera Tiny** checkpoint `sam2.1_hiera_tiny.pt` from the [official checkpoint list](https://github.com/facebookresearch/sam2#model-description). Supply it via `--sam-checkpoint FILE` along with `--config` containing hand-band anchors. The SAM adapter accepts clips up to 240 frames.

## Depth Anything V2 Small

Install with `python -m pip install '.[depth]'`. From the [official Depth Anything V2 project](https://github.com/DepthAnything/Depth-Anything-V2), obtain the source and **Small** checkpoint `depth_anything_v2_vits.pth`. Pass the checkout directory via `--depth-source DIR`, the checkpoint via `--depth-checkpoint FILE`, and a reviewed threshold via `--max-inverse-depth VALUE`. Larger inverse-depth values are treated as nearer. The threshold is in relative model units, and the gate applies only on the reference side.
