# Negative Context Expert

This expert is a hard-negative / false-positive suppression branch for the lesion MoE.

It uses the existing cached patches and `normal_seg.seg` labels only. It does not require rebuilding cache files.

Outputs:

- `lesion_logits`: conservative lesion segmentation logits for standalone monitoring.
- `suppress_logits`: voxel-level negative-context evidence. In fusion this should subtract or gate down suspicious foreground predictions.
- `presence_logit`: patch-level lesion presence score, useful for suppressing all-background patches.

The intended role is not to replace the normal or edge segmentation experts. It answers a different question: where does the CT context look like informative non-lesion tissue that should reduce false positives?

Versions:

- `train_negative_context.py`: stable nnU-Net-plan 3D U-Net version.
- `train_negative_context_transformer.py`: nnU-Net-plan 3D U-Net plus a low-resolution Transformer context refiner. The transformer sees bounded pooled 3D tokens, so it adds global context without full-resolution attention memory cost.
