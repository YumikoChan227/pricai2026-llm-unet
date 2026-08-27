import os
import torch
import torch.nn.functional as F
from tqdm import tqdm
import numpy as np
import pandas as pd
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from utils.metrics import SSD, MAD, PRD, COS_SIM, SNR, SNR_improvement
from utils.plot import plot_signals
from torch.cuda.amp import GradScaler
from torch.amp import autocast

scaler = GradScaler()


def ssd_loss(y_true, y_pred):
    return torch.sum((y_pred - y_true) ** 2, dim=-2).mean()



def combined_ssd_mad_loss(y_true, y_pred):
    """
    y_true, y_pred: shape [B, T] or [B, T, C]
    """
    diff = y_true - y_pred
    mad = torch.max(torch.abs(diff), dim=-2).values
    ssd = torch.sum(diff ** 2, dim=-2)
    loss = 50 * mad + ssd
    return torch.mean(loss)


def total_variation_loss(x):
    return torch.mean(torch.abs(x[:, :, 1:] - x[:, :, :-1]))

def cosine_similarity_loss(pred, target):
    pred = pred.squeeze(1) if pred.dim() == 3 else pred
    target = target.squeeze(1) if target.dim() == 3 else target
    cosine_sim = F.cosine_similarity(pred, target, dim=1)
    return 1 - cosine_sim.mean()

def BMSUloss(output, target, alpha=1, beta=0, gamma=0):
    loss_mse = F.mse_loss(output, target)
    loss_cos = cosine_similarity_loss(output, target)
    loss_tv = total_variation_loss(output)
    return alpha * loss_mse + beta * loss_cos + gamma * loss_tv

def train_unet(unet, train_loader, val_loader, test_loader, config, dataset_name):
    model_dtype = next(unet.parameters()).dtype
    foldername = config["output_folder"]
    model_folder = os.path.join(foldername, "model_params")
    os.makedirs(model_folder, exist_ok=True)
    best_model_path = os.path.join(model_folder, f"Unet1D_best_{dataset_name}.pth")
    final_model_path = os.path.join(model_folder, f"Unet1D_final_{dataset_name}.pth")
    device = config["device"]
    unet.to(device)

    optimizer = AdamW(unet.parameters(), lr=config["train"]["lr"], weight_decay=config["train"]["weight_decay"])
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=config["train"]["step_size"],
        gamma=config["train"]["gamma"]
    )


    best_loss = float("inf")
    counter = 0

    for epoch in range(config["train"]["epochs"]):
        unet.train()
        avg_loss = 0

        for noise1, noise2 in tqdm(train_loader, desc=f"Training Epoch {epoch}"):
            noise1 = noise1.to(device=device, dtype=model_dtype)
            noise2 = noise2.to(device=device, dtype=model_dtype)
            
    
            optimizer.zero_grad(set_to_none=True)

            
            with autocast("cuda", dtype=model_dtype):
                output = unet(noise1)
                loss = BMSUloss(output, noise2, alpha=1, beta=0, gamma=0)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            avg_loss += loss.item()

        
        val_loss = validate_unet(unet, val_loader, device)
        scheduler.step()

        if val_loss < best_loss :
            best_loss = val_loss
            counter = 0
            torch.save(unet.state_dict(), best_model_path)
            print(f"\u2705 [Epoch {epoch}] Best model saved: val_loss={val_loss:.4f}")
        else:
            counter += 1
            print(f"Val loss did not improve for {counter} epochs.")
            if counter >= config["train"]["early_stopping"]:
                print("Early stopping triggered.")
                break

    torch.save(unet.state_dict(), final_model_path)
    print(f"\u2705 Final model saved to {final_model_path}")

def validate_unet(unet, val_loader, device):
    unet.eval()
    total_loss = 0
    model_dtype = next(unet.parameters()).dtype
    with torch.no_grad():
        for noise1, noise2 in val_loader:
            noise1 = noise1.to(device=device, dtype=model_dtype)
            noise2 = noise2.to(device=device, dtype=model_dtype)

            with autocast("cuda", dtype=model_dtype):
                output = unet(noise1)
                loss = BMSUloss(output, noise2, alpha=1, beta=0, gamma=0)

            total_loss += loss.item()
    return total_loss / len(val_loader)

import glob

def evaluate_model_across_datasets(unet, test_loaders: dict, config):
    

    device = config["device"]
    folder_root = config["output_folder"]
    metric_names = ["SSD", "MAD", "PRD", "Cosine Similarity","SNR Input" ,"SNR Output"]

    for dataset_name, test_loader in test_loaders.items():
        print(f"\n=== Evaluating on {dataset_name} ...")
        model_path = os.path.join(folder_root, "model_params", f"Unet1D_best_{dataset_name}.pth")
        print(f"📦 Loading model weights from: {model_path}")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"❌ Model not found: {model_path}")
        unet.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        unet.to(device)
        unet.eval()
        model_dtype = next(unet.parameters()).dtype

        noise_list, denoise_list, clean_list = [], [], []
        with torch.no_grad():
            for i, (noise, clean) in enumerate(tqdm(test_loader, desc=f"Testing {dataset_name}")):
                noise = noise.to(device=device, non_blocking=True)
                clean = clean.to(device=device, non_blocking=True).float()
                with autocast("cuda", dtype=torch.float16):
                    output = unet(noise)

                output_f = output.float()
                plot_signals(clean, noise, output_f, i, foldername=os.path.join(folder_root, dataset_name), filename="images_results")

                noise_np  = noise.float().permute(0, 2, 1).cpu().numpy()
                clean_np  = clean.permute(0, 2, 1).cpu().numpy()
                output_np = output_f.permute(0, 2, 1).cpu().numpy()

                noise_list.append(noise_np)
                denoise_list.append(output_np)
                clean_list.append(clean_np)

        noise_all = np.concatenate(noise_list, axis=0)
        denoise_all = np.concatenate(denoise_list, axis=0)
        clean_all = np.concatenate(clean_list, axis=0)

        print(folder_root)
        print(dataset_name)
        np.save(os.path.join(folder_root, dataset_name, f"test_outputs_{dataset_name}.npy"),
                {"noise": noise_all, "denoised": denoise_all, "label": clean_all})
        print(f"✅ {dataset_name} output saved.")

        metrics = {
            "SSD": SSD(clean_all, denoise_all),
            "MAD": MAD(clean_all, denoise_all),
            "PRD": PRD(clean_all, denoise_all),
            "Cosine Similarity": COS_SIM(clean_all, denoise_all),
            "SNR Input": SNR(clean_all, noise_all),
            "SNR Output": SNR(clean_all, denoise_all),
            "SNR Improvement": SNR_improvement(noise_all, denoise_all, clean_all),
        }

        df = pd.DataFrame({k: [v.mean()] for k, v in metrics.items()})
        df.to_excel(os.path.join(folder_root, dataset_name, f"evaluation_results_{dataset_name}.xlsx"), index=False)

    print("\n=== Cross-Dataset Combined Evaluation ===")
    npy_files = glob.glob(os.path.join(folder_root, "*", "test_outputs_*.npy"))
    all_noise, all_denoised, all_label = [], [], []

    for file in npy_files:
        print(f"📂 Loading {file}")
        data = np.load(file, allow_pickle=True).item()
        all_noise.append(data["noise"])
        all_denoised.append(data["denoised"])
        all_label.append(data["label"])

    noise_concat = np.concatenate(all_noise, axis=0)
    denoise_concat = np.concatenate(all_denoised, axis=0)
    clean_concat = np.concatenate(all_label, axis=0)

    all_metrics = {
        "SSD": SSD(clean_concat, denoise_concat),
        "MAD": MAD(clean_concat, denoise_concat),
        "PRD": PRD(clean_concat, denoise_concat),
        "Cosine Similarity": COS_SIM(clean_concat, denoise_concat),
        "SNR Input": SNR(clean_concat, noise_concat),
        "SNR Improvement": SNR_improvement(noise_concat, denoise_concat, clean_concat),
        "SNR Output": SNR(clean_concat, denoise_concat),
    }

    final_table = {}
    for k in metric_names:
        mean = all_metrics[k].mean()
        std = all_metrics[k].std()
        final_table[k] = [f"{mean:.4f} ± {std:.4f}"]
        print(f"{k}: {mean:.4f} ± {std:.4f}")

    df_final = pd.DataFrame(final_table)
    noise_type = os.path.basename(folder_root.rstrip("/"))
    save_path = os.path.join(folder_root, f"evaluation_results_all_{noise_type}.xlsx")
    df_final.to_excel(save_path, index=False)
    print(f"\n✅ Final combined results saved to {save_path}")



















