import os
import yaml
import torch
import argparse
import _pickle as pickle
import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from model.llmbt import UNet1D_QwenBottleneck
from trainandtest.trainandtestllm import train_unet, evaluate_model_across_datasets
from utils.helpers import seed_everything


parser = argparse.ArgumentParser()
parser.add_argument("--config", type=str, default="config/base.yaml")
args, _ = parser.parse_known_args()
with open(args.config, "r") as f:
    config = yaml.safe_load(f)

seed_everything(123)
device = config["device"]

noise_types = ["bw"]
versions = ["nv1","nv2"]

for noise in noise_types:
    test_loaders = {}
    for nv in versions:
        dataset_name = f"{noise}_{nv}"
        print(f"\n🚀 Training dataset: {dataset_name}")

        dataset_path = f'dataset/dataset_{dataset_name}.pkl'
        with open(dataset_path, 'rb') as f:
            X_train, y_train, X_test, y_test = pickle.load(f)
        X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.3, random_state=123)
        def to_tensor(x): return torch.FloatTensor(x).permute(0, 2, 1)
        X_train, y_train = to_tensor(X_train), to_tensor(y_train)
        X_val, y_val = to_tensor(X_val), to_tensor(y_val)
        X_test, y_test = to_tensor(X_test), to_tensor(y_test)

        train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=config["train"]["batch_size"], shuffle=True, drop_last=True)
        val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=config["train"]["batch_size"], drop_last=True)
        test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=config["test"]["batch_size"])
        test_loaders[dataset_name] = test_loader

        MODEL_PATH = r"Qwen3-0.6B/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca"
        model = UNet1D_QwenBottleneck(model_path=MODEL_PATH, llm_mode="pretrained")
        model = model.to(device)

        config["output_folder"] = os.path.join("results", 'llmrandom',noise)
        os.makedirs(config["output_folder"], exist_ok=True)

        train_unet(model, train_loader, val_loader, test_loader, config, dataset_name)

        print(f"✅ Completed: {dataset_name}\n")

    evaluate_model_across_datasets(model, test_loaders, config)
