import os
import glob
import json
import urllib.request
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader

# ==========================================
# Standard Benchmark Datasets Registry
# ==========================================
DATASET_URLS = {
    "ETTh1": [
        "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv",
        "https://raw.githubusercontent.com/thuml/Time-Series-Library/main/dataset/ETT-small/ETTh1.csv"
    ],
    "ETTh2": [
        "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh2.csv",
        "https://raw.githubusercontent.com/thuml/Time-Series-Library/main/dataset/ETT-small/ETTh2.csv"
    ],
    "ETTm1": [
        "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTm1.csv",
        "https://raw.githubusercontent.com/thuml/Time-Series-Library/main/dataset/ETT-small/ETTm1.csv"
    ],
    "ETTm2": [
        "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTm2.csv",
        "https://raw.githubusercontent.com/thuml/Time-Series-Library/main/dataset/ETT-small/ETTm2.csv"
    ],
}

def download_dataset_if_needed(dataset_name_or_path: str, save_dir: str = "data") -> str:
    """
    Check if the input matches a standard dataset name (e.g., 'ETTh1').
    If so, download it to save_dir if not already cached locally, and return the local path.
    Otherwise, return dataset_name_or_path unchanged.
    """
    name_lower = dataset_name_or_path.strip().lower()
    matched_key = None
    for k in DATASET_URLS:
        if k.lower() == name_lower:
            matched_key = k
            break

    if matched_key is None:
        return dataset_name_or_path  # User provided a custom file/folder path

    os.makedirs(save_dir, exist_ok=True)
    target_path = os.path.join(save_dir, f"{matched_key}.csv")

    if not os.path.exists(target_path):
        urls = DATASET_URLS[matched_key]
        if isinstance(urls, str):
            urls = [urls]

        download_success = False
        for url in urls:
            print(f"📥 Downloading standard benchmark dataset '{matched_key}' from {url}...")
            try:
                req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
                with urllib.request.urlopen(req) as response, open(target_path, 'wb') as out_file:
                    out_file.write(response.read())
                print(f"✅ Successfully downloaded '{matched_key}' to {target_path}")
                download_success = True
                break
            except Exception as e:
                print(f"⚠️ Mirror failed ({url}): {e}. Trying next fallback mirror...")

        if not download_success:
            raise RuntimeError(f"Failed to download benchmark dataset '{matched_key}' from all available mirrors.")
    else:
        print(f"📂 Found cached benchmark dataset '{matched_key}' at: {target_path}")

    return target_path

# ==========================================
# 1. Data standardizer
# ==========================================
class StandardScaler:
    """
    A scaler that fits only on training data to avoid leakage from future information,
    then uses the training mean and standard deviation to standardize and inverse-standardize all data.
    """
    def __init__(self):
        self.mean = 0.0
        self.std = 1.0

    def fit(self, data_list):
        stacked_data = np.vstack(data_list)
        self.mean = stacked_data.mean(axis=0)
        self.std = stacked_data.std(axis=0) + 1e-5

    def transform(self, data_list):
        # Standardize all data.
        return [(d - self.mean) / self.std for d in data_list]

    def for_series(self, indices):
        return self

    def inverse_transform(self, data_tensor):
        """
        Inverse-standardization function used when the attacker or observer needs to compute MSE
        on the original scale, such as true temperature or traffic values.
        """
        device = data_tensor.device
        dtype = data_tensor.dtype
        mean_t = torch.tensor(self.mean, device=device, dtype=dtype)
        std_t = torch.tensor(self.std, device=device, dtype=dtype)
        return (data_tensor * std_t) + mean_t

class SeriesStandardScaler(StandardScaler):
    """Fit one train-only channel scaler per source series."""

    def fit(self, data_list):
        self.mean = np.stack([data.mean(axis=0) for data in data_list])
        self.std = np.stack([data.std(axis=0) + 1e-5 for data in data_list])

    def transform(self, data_list):
        return [(data - self.mean[i]) / self.std[i] for i, data in enumerate(data_list)]

    def for_series(self, indices):
        batch = StandardScaler()
        batch.mean = self.mean[indices, None, :]
        batch.std = self.std[indices, None, :]
        return batch

    def inverse_transform(self, data_tensor):
        raise ValueError("Series-wise inverse scaling requires for_series(sample_series_ids).")


# ==========================================
# 2. PyTorch Dataset (sliding-window factory)
# ==========================================
class TSDataset(Dataset):
    def __init__(self, data_list, seq_len, pred_len, flag='test', train_ratio=0.7, val_ratio=0.1):
        """
        Args:
            data_list: A list of time-series arrays such as [array(L, F), array(L, F), ...].
            flag: One of 'train', 'val', or 'test'.
        """
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.data_list = data_list
        self.valid_indices = []  # Store [(file index, start position), ...]

        type_map = {'train': 0, 'val': 1, 'test': 2}
        set_type = type_map[flag]

        if not 0 < train_ratio < 1 or not 0 <= val_ratio < 1 or train_ratio + val_ratio >= 1:
            raise ValueError("Split ratios must satisfy 0 < train_ratio and train_ratio + val_ratio < 1.")

        for i, data in enumerate(data_list):
            length = len(data)
            num_train = int(length * train_ratio)
            num_vali = int(length * val_ratio)
            num_test = length - num_train - num_vali

            border1s = [0, num_train - seq_len, length - num_test - seq_len]
            border2s = [num_train, num_train + num_vali, length]

            border1 = border1s[set_type]
            border2 = border2s[set_type]

            # Skip files that are too short
            if border2 - border1 < seq_len + pred_len:
                continue

            valid_len = (border2 - border1) - seq_len - pred_len + 1
            for j in range(valid_len):
                self.valid_indices.append((i, border1 + j))

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        file_idx, start_pos = self.valid_indices[idx]
        data = self.data_list[file_idx]

        s_begin = start_pos
        s_end = s_begin + self.seq_len
        r_end = s_end + self.pred_len

        seq_x = data[s_begin:s_end]
        seq_y = data[s_end:r_end]

        return torch.tensor(seq_x, dtype=torch.float32), torch.tensor(seq_y, dtype=torch.float32)

# ==========================================
# 3. Unified API for obtaining the DataLoader
# ==========================================
def get_dataloader_and_scaler(
    data_path, seq_len=96, pred_len=48, batch_size=32, flag='test',
    train_ratio=0.7, val_ratio=0.1, scaling="shared", scaler_fit_path=None,
):
    """
    Read file, folder, or standard benchmark dataset name (e.g. 'ETTh1'), standardize it,
    and return a DataLoader for the selected split (train/val/test).
    """
    # Resolve standard dataset name to local path if applicable
    resolved_path = download_dataset_if_needed(data_path)

    def load_series(path):
        path = download_dataset_if_needed(path)
        series = []
        if os.path.isfile(path) and path.endswith('.csv'):
            numeric_df = pd.read_csv(path).select_dtypes(include=[np.number])
            series.append(numeric_df.values)
        elif os.path.isfile(path) and path.endswith('.json'):
            with open(path, "r", encoding="utf-8") as manifest_file:
                manifest = json.load(manifest_file)
            if (
                not isinstance(manifest, dict)
                or not isinstance(manifest.get("root"), str)
                or os.path.isabs(manifest["root"])
                or not isinstance(manifest.get("series"), list)
                or not manifest["series"]
            ):
                raise ValueError("Series manifest requires a relative root and non-empty series list")
            root = os.path.realpath(os.path.join(os.path.dirname(path), manifest["root"]))
            if not os.path.isdir(root):
                raise FileNotFoundError(f"Series manifest root does not exist: {root}")
            for item in manifest["series"]:
                if not isinstance(item, dict) or not isinstance(item.get("path"), str):
                    raise ValueError(f"Invalid series manifest entry: {item}")
                relative_path = item["path"]
                if os.path.isabs(relative_path):
                    raise ValueError("Series manifest paths must be relative to root")
                file_path = os.path.realpath(os.path.join(root, relative_path))
                if os.path.commonpath([root, file_path]) != root:
                    raise ValueError("Series manifest path escapes its root")
                start, stop = item.get("start"), item.get("stop")
                if (
                    not os.path.isfile(file_path)
                    or not file_path.endswith(".npy")
                    or type(start) is not int
                    or type(stop) is not int
                    or start < 0
                    or stop <= start
                ):
                    raise ValueError(f"Invalid series manifest entry: {item}")
                data = np.load(file_path, mmap_mode="r", allow_pickle=False)
                if data.ndim not in (1, 2) or stop > len(data):
                    raise ValueError(f"Invalid series shape or crop in manifest entry: {item}")
                data = np.asarray(data[start:stop])
                if data.ndim == 1:
                    data = data.reshape(-1, 1)
                if not np.isfinite(data).all():
                    raise ValueError(f"Non-finite values in series manifest entry: {item}")
                series.append(data)
        elif os.path.isdir(path):
            files = glob.glob(os.path.join(path, "**/*.npy"), recursive=True)

            def sort_key(file_path):
                name = os.path.basename(file_path).split('.')[0]
                return int(name) if name.isdigit() else name

            for file_path in sorted(files, key=sort_key):
                data = np.load(file_path)
                if data.ndim == 1:
                    data = data.reshape(-1, 1)
                series.append(data)
        return series

    raw_data_list = load_series(resolved_path)
    
    if not raw_data_list:
        raise ValueError(f"No valid time series data found at: {data_path} (resolved: {resolved_path})")

    if scaling not in {"shared", "series"}:
        raise ValueError("scaling must be shared or series")
    if scaler_fit_path and scaling != "shared":
        raise ValueError("scaler_fit_path is supported only with shared scaling")
    scaler = SeriesStandardScaler() if scaling == "series" else StandardScaler()
    scaler_data = load_series(scaler_fit_path) if scaler_fit_path else raw_data_list
    if not scaler_data:
        raise ValueError(f"No valid scaler-fit time series found at: {scaler_fit_path}")
    train_chunks = []
    for data in scaler_data:
        train_len = int(len(data) * train_ratio)
        train_chunks.append(data[:train_len])
        
    scaler.fit(train_chunks)
    scaled_data_list = scaler.transform(raw_data_list)

    dataset = TSDataset(
        scaled_data_list, seq_len, pred_len, flag=flag,
        train_ratio=train_ratio, val_ratio=val_ratio,
    )
    
    shuffle = (flag == 'train')
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False)

    return dataloader, scaler
