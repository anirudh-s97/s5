# inference.py
import os
import torch
import numpy as np
import torchvision
from torch.utils.data import DataLoader
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm

# import your model architecture (adjust class name if different)
from model import CNN

# -------------------------
# Helper: Albumentations wrapper (same as in training)
# -------------------------
class AlbumentationsTransform:
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, image):
        # torchvision.datasets.MNIST gives PIL.Image; convert to numpy
        if isinstance(image, Image.Image):
            image = np.array(image)
        augmented = self.transform(image=image)
        return augmented["image"]

# -------------------------
# Recreate training augmentation pipeline (same config used in train.py)
# -------------------------
def create_augmentation_pipeline(use_augmentation=True, include_normalization=False, mean=0.1307, std=0.3081):
    transforms_list = []
    if use_augmentation:
        transforms_list.extend([
            A.PadIfNeeded(min_height=32, min_width=32, border_mode=0, value=0, p=1.0),
            A.RandomCrop(height=28, width=28, p=1.0),
            A.CoarseDropout(
                max_holes=1, max_height=2, max_width=2,
                min_holes=1, min_height=2, min_width=2,
                fill_value=0, p=0.25
            ),
        ])
    if include_normalization:
        transforms_list.append(A.Normalize(mean=[mean], std=[std]))
    transforms_list.append(ToTensorV2())
    return A.Compose(transforms_list)

# -------------------------
# Compute normalization stats (same routine as training)
# -------------------------
def compute_normalization_stats(dataset, batch_size=256, num_workers=2, device='cpu'):
    """
    dataset: torchvision.datasets with AlbumentationsTransform (no ToTensorV2 / no Normalize)
    Returns mean, std computed over dataset (same scale as training code).
    """
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    mean = torch.zeros(1)
    std = torch.zeros(1)
    total_samples = 0

    for data, _ in tqdm(loader, desc="Computing normalization stats"):
        # data probably torch.uint8 (default_collate converts numpy uint8 -> torch.uint8)
        if data.dtype == torch.uint8:
            # convert to float in [0,1]
            data = data.float() / 255.0
        batch_samples = data.size(0)
        channels = data.size(1)
        data = data.view(batch_samples, channels, -1)  # [B, C, H*W]
        mean += data.mean(dim=(0, 2)).sum()
        std  += data.std(dim=(0, 2)).sum()
        total_samples += batch_samples

    mean /= total_samples
    std  /= total_samples
    return mean.item(), std.item()

# -------------------------
# Denormalize & save images helper
# -------------------------
def denormalize_and_save(tensor, mean, std, save_path):
    """
    tensor: torch.Tensor (C,H,W) already normalized by Albumentations Normalize
            i.e. normalized = (img_uint8/255 - mean)/std
    mean,std: floats (range [0,1]) as computed in compute_normalization_stats
    """
    arr = tensor.cpu().numpy()
    # arr shape: (C, H, W) ; grayscale C=1
    # Recover original uint8: (arr * std + mean) * 255
    arr = (arr * std + mean) * 255.0
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.shape[0] == 1:
        img = arr.squeeze(0)  # H, W
        pil = Image.fromarray(img, mode='L')
    else:
        # For completeness (not needed for MNIST)
        img = np.transpose(arr, (1, 2, 0))
        pil = Image.fromarray(img)
    pil.save(save_path)

# -------------------------
# Save misclassified images
# -------------------------
def save_misclassified_images(model, test_loader, device, mean, std, save_dir="misclassified", max_save=None):
    model.eval()
    os.makedirs(save_dir, exist_ok=True)
    misclassified_count = 0
    total = 0

    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(tqdm(test_loader, desc="Inference")):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)

            for i in range(images.size(0)):
                total += 1
                if preds[i] != labels[i]:
                    misclassified_count += 1
                    t = labels[i].item()
                    p = preds[i].item()
                    subdir = os.path.join(save_dir, f"true_{t}_pred_{p}")
                    os.makedirs(subdir, exist_ok=True)
                    fname = f"img_{batch_idx:04d}_{i:02d}.png"
                    path = os.path.join(subdir, fname)
                    denormalize_and_save(images[i].cpu(), mean, std, path)

                    if max_save and misclassified_count >= max_save:
                        print(f"Stopped after saving {max_save} misclassified images.")
                        print(f"Saved {misclassified_count} misclassified / {total} processed. Accuracy ~ {(1 - misclassified_count/total) * 100:.2f}%")
                        return misclassified_count, total

    print(f"Done. Total processed: {total}, Misclassified: {misclassified_count}, Accuracy: {(1 - misclassified_count/total) * 100:.4f}%")
    return misclassified_count, total

# -------------------------
# Main
# -------------------------
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1) load checkpoint and try to read mean/std if present
    ckpt_path = "best_model.pth"
    assert os.path.exists(ckpt_path), f"Checkpoint not found at {ckpt_path}"
    ckpt = torch.load(ckpt_path, map_location="cpu")

    # If training saved normalization in checkpoint (optional), use it.
    if isinstance(ckpt, dict) and ("train_mean" in ckpt and "train_std" in ckpt):
        train_mean, train_std = float(ckpt["train_mean"]), float(ckpt["train_std"])
        print(f"Loaded normalization from checkpoint: mean={train_mean:.6f}, std={train_std:.6f}")
    else:
        # 2) Recompute normalization stats from augmented training data (same pipeline as training)
        use_augmentation = True           # match training config
        num_workers_stats = 2
        print("Recomputing normalization stats from training data (this may take a little while)...")
        train_aug = create_augmentation_pipeline(use_augmentation=use_augmentation, include_normalization=False)
        train_dataset_for_stats = torchvision.datasets.MNIST(
            root="./data", train=True, download=True, transform=AlbumentationsTransform(train_aug)
        )
        train_mean, train_std = compute_normalization_stats(train_dataset_for_stats, batch_size=256, num_workers=num_workers_stats, device='cpu')
        print(f"Recomputed train mean={train_mean:.6f}, std={train_std:.6f}")

    # 3) Build test pipeline using Albumentations Normalize + ToTensorV2 (same as training)
    test_aug = A.Compose([
        A.Normalize(mean=[train_mean], std=[train_std]),
        ToTensorV2()
    ])
    test_dataset = torchvision.datasets.MNIST(root="./data", train=False, download=True, transform=AlbumentationsTransform(test_aug))
    test_loader  = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=4, pin_memory=(device!="cpu"))

    # 4) Load model weights (robust to both dict checkpoints and raw state_dict)
    model = CNN().to(device)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
    elif isinstance(ckpt, dict) and set(ckpt.keys()) & set(model.state_dict().keys()):
        # checkpoint directly saved state dict under key names matching model
        state = ckpt
    else:
        state = ckpt
    model.load_state_dict(state)
    model.eval()
    print("Model loaded and ready. Running inference on test set...")

    # 5) Save misclassified examples (and return counts)
    save_dir = "misclassified"
    max_save = None   # set to an int to cap saved images
    save_misclassified_images(model, test_loader, device, train_mean, train_std, save_dir=save_dir, max_save=max_save)
