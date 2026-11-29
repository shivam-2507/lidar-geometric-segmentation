# Download and run C16-100

The optional private model bundle contains the trained C16-100 neural road classifier, its fixed-shape ONNX export, preprocessing and evaluation metadata, the model card and license. A prepared Waymo TOP return is the input to the example below. [Model repository](https://huggingface.co/sh1vam10/waymo-road-c16-100) · [Input preparation and ML environment](ML_QUICKSTART.md)

## Download

Run these commands from the repository root on Linux with Bash, GNU coreutils and the Hugging Face `hf` CLI. Sign in with an account that has read access to the model, or provide its access token through the `HF_TOKEN` environment variable. [CLI installation](https://huggingface.co/docs/huggingface_hub/guides/cli)

```bash
hf auth login
bash scripts/download_c16_100.sh sh1vam10/waymo-road-c16-100 .cache/models/c16-100 \
  586ed4ecebdfa9ad6881d657fdd389c70d6fadd3
```

The commit above identifies this C16-100 bundle. Omitting the third argument selects the current `main` revision. The downloader fetches all files in one snapshot and checks the bundle manifest against the SHA-256 pinned in this repository. It then verifies each model and metadata file before publishing the new local directory. Choose a fresh destination for each download. [Model revision](https://huggingface.co/sh1vam10/waymo-road-c16-100/tree/586ed4ecebdfa9ad6881d657fdd389c70d6fadd3) · [Downloader](../scripts/download_c16_100.sh)

## Run inference

Set `SAMPLE` to an existing prepared return. It must supply calibrated `points`, aligned `pixel_indices` in row-major order, and the original `shape` of 64 × 2650. Run the existing predictor from the ML environment. [Input validation](../src/ml/preprocessing.py) · [Predictor](../src/ml/predict.py)

```bash
SAMPLE=/absolute/path/to/prepared-return.npz
.venv-ml/bin/python -m src.ml.predict \
  --checkpoint .cache/models/c16-100/best.pt \
  --sample "$SAMPLE" --device cpu --output .cache/models/prediction.npz
```

The output contains the binary `prediction` aligned to the input `pixel_indices`, the `road-v1` policy name and the decision threshold. Use `--device cuda` in a compatible PyTorch environment. For ONNX inference, the bundle pairs `road-c16.onnx` with `road-c16.onnx.json`, which records the checkpoint and graph digests, preprocessing configuration, export versions and numerical checks.
