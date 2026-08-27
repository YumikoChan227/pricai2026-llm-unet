# LLM-UNet

This repository contains the implementation of LLM-UNet for continuous biomedical signal denoising.

## Download the Qwen3-0.6B backbone

The Qwen3-0.6B model is not included in this repository because the model files are large. Users must download it separately from Hugging Face:

- [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)

Place the downloaded snapshot under the repository root so that the path used by `mainllm.py` is valid:

```text
pricai2026llmunet/
`-- Qwen3-0.6B/
    `-- models--Qwen--Qwen3-0.6B/
        `-- snapshots/<snapshot-id>/
```

The snapshot directory should contain the Hugging Face configuration and model files, including `config.json` and the model weights. Update `MODEL_PATH` in `mainllm.py` if the local directory name differs.

The default script uses the frozen pretrained Qwen weights reported in the paper with `llm_mode="pretrained"`. For the randomly initialized control experiment, change it to:

```python
model = UNet1D_QwenBottleneck(model_path=MODEL_PATH, llm_mode="random")
```

## Data

The ECG data used by this project can be downloaded as a prepared dataset from the [MECG-E repository](https://github.com/khhungg/MECG-E), using its [ECG data download link](https://drive.google.com/file/d/19qOwywAoxreEv4xONTk-smQdo-ZdoPBc/view?usp=sharing). The data are based on clean QT Database recordings corrupted with noise profiles from the MIT-BIH Noise Stress Test Database, following the DeepFilter preparation protocol.

After downloading and extracting the prepared data, place or convert the required files into the `dataset/` directory using the names expected by `mainllm.py`:

```text
dataset/dataset_bw_nv1.pkl
dataset/dataset_bw_nv2.pkl
```

See [`dataset/README.md`](dataset/README.md) for the directory layout, preprocessing notes, and required `.pkl` format. The prepared ECG data may also be requested from the project authors.

The TMR-noise MCG data used in the paper come from the [MCG Signal Denoising project](https://github.com/YorkXingZeyu/MCG-denoising-project). These data are private to the project group and are not publicly distributed. Researchers who need the TMR dataset should contact the project authors by email and request access. Please follow any data-use conditions specified by the data owners.

## Data and code references

Please cite MECG-E when using its prepared ECG data or code:

```bibtex
@article{hung2024mecg,
  title={MECG-E: Mamba-based ECG Enhancer for Baseline Wander Removal},
  author={Hung, Kuo-Hsuan and Wang, Kuan-Chen and Liu, Kai-Chun and Chen, Wei-Lun and Lu, Xugang and Tsao, Yu and Lin, Chii-Wann},
  journal={arXiv preprint arXiv:2409.18828},
  year={2024}
}
```
