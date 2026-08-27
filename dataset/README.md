# Dataset

This directory stores the processed ECG/MCG datasets required by LLM-UNet. The data-processing protocol follows the organization and DeepFilter-based preparation used in [Mamba-BiSAMNet](https://github.com/YumikoChan227/Mamba-BiSAMNet), with one intentional difference: this project does not include the mixed-noise preparation stage (`mixed_data_making.py`).

## Repository data layout

The recommended layout is:

```text
data/
|-- qt-database-1.0.0/
|-- mit-bih-noise-stress-test-database-1.0.0/
|-- QTDatabase.pkl
`-- NoiseBWL.pkl

dataset/
|-- dataset_bw_nv1.pkl
|-- dataset_bw_nv2.pkl
|-- flag_train.npy
`-- train_record_names.npy
```

The `data/` directory contains the original PhysioNet databases and intermediate preprocessing files. The `dataset/` directory contains the final noisy-clean pairs and record-boundary files used by the training script.

## Obtaining the original data

The original databases are not included in this repository. Download them from their official PhysioNet pages:

- [QT Database](https://www.physionet.org/content/qtdb/1.0.0/)
- [MIT-BIH Noise Stress Test Database](https://www.physionet.org/content/nstdb/1.0.0/)

After extraction, keep the directory names shown above so that the preparation scripts can locate them. Do not commit raw data that cannot be redistributed or that contains personally identifiable information.

## Prepared ECG data from MECG-E

The ECG data used in this project can also be obtained as a prepared download from [MECG-E](https://github.com/khhungg/MECG-E):

- [Prepared ECG data](https://drive.google.com/file/d/19qOwywAoxreEv4xONTk-smQdo-ZdoPBc/view?usp=sharing)

MECG-E states that these data are based on clean QT Database recordings corrupted with noise profiles from the MIT-BIH Noise Stress Test Database, using a DeepFilter-based preparation procedure. After downloading, adapt or convert the files to the `.pkl` format and names expected by `mainllm.py`. If needed, the project authors can provide the processed files directly.

## Data preparation

The preparation process follows the DeepFilter-based ECG protocol used by Mamba-BiSAMNet:

1. Prepare QTDB clean ECG records and NSTDB noise records.
2. Resample the clean ECG to the required sampling rate and extract fixed-length segments.
3. Scale and combine baseline-wander (BW) noise with the clean segments.
4. Generate the two non-overlapping noise versions, NV1 and NV2.
5. Save the resulting arrays as `.pkl` files together with the record-boundary metadata.

This repository uses the single-noise preparation path only. Mixed-noise generation is intentionally omitted.

If you already have the source data, you may reproduce the preparation with the corresponding scripts from the Mamba-BiSAMNet repository, adapting the output names and paths to this project. Alternatively, you can request the prepared files from the project authors.

## Files expected by `mainllm.py`

The current default configuration uses BW noise and expects:

```text
dataset/dataset_bw_nv1.pkl
dataset/dataset_bw_nv2.pkl
```

Each `.pkl` file must contain the following four objects in this order:

```python
X_train, y_train, X_test, y_test
```

The input and target arrays must have the same number of samples. `mainllm.py` converts them to the PyTorch shape `[N, C, L]` automatically.

The record-boundary files used by record-independent splitting, when applicable, are:

```text
dataset/flag_train.npy
dataset/train_record_names.npy
```

If you use another noise type or dataset version, update `noise_types` and `versions` in `mainllm.py` accordingly.

## TMR-noise MCG data

The TMR-noise MCG dataset used in the paper originates from the [MCG Signal Denoising project](https://github.com/YorkXingZeyu/MCG-denoising-project). It is a private dataset maintained by that project group and is not included in this repository or available as a public download.

If you need the TMR data, please email the project authors to request access. Use the data only after receiving permission and comply with the conditions specified by the data owners. The exact processed files and directory layout should be confirmed with the authors when access is granted.

## Data citations

Please cite the original datasets and the DeepFilter preprocessing protocol when applicable:

- Xing, Z. (project repository). *MCG Signal Denoising with UNet1D*. GitHub repository: [YorkXingZeyu/MCG-denoising-project](https://github.com/YorkXingZeyu/MCG-denoising-project). Cite the associated project-group publication as requested by the data owners when obtaining the private TMR dataset.

- Hung, K.-H., Wang, K.-C., Liu, K.-C., Chen, W.-L., Lu, X., Tsao, Y., & Lin, C.-W. (2024). MECG-E: Mamba-based ECG enhancer for baseline wander removal. *arXiv preprint arXiv:2409.18828*. [Repository](https://github.com/khhungg/MECG-E).

- Romero, F. P., Pinol, D. C., & Vazquez-Seisdedos, C. R. (2021). DeepFilter: An ECG baseline wander removal filter using deep learning techniques. *Biomedical Signal Processing and Control*, 70, 102992.
- Laguna, P., Mark, R. G., Goldberg, A., et al. (1997). A database for evaluation of algorithms for measurement of QT and other waveform intervals in the ECG. *Computers in Cardiology 1997*, 673–676.
- Moody, G. B., Muldrow, W. E., & Mark, R. G. (1984). A noise stress test for arrhythmia detectors. *Computers in Cardiology*, 11, 381–384.

Follow the PhysioNet terms of use and the citation requirements of each dataset.
