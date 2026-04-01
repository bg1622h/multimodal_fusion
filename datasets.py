import os
import pickle
from typing import List, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import BertTokenizer


def emotion_to_interval(emotion):
    min_val = -1
    max_val = 1
    num_classes = 7

    step = (max_val - min_val) / num_classes

    if emotion <= min_val:
        return 0
    if emotion >= max_val:
        return num_classes - 1

    interval = int((emotion - min_val) / step)
    return interval


def _is_pickle_valid(file_path: str) -> bool:
    if not os.path.exists(file_path):
        return False
    try:
        with open(file_path, "rb") as f:
            pickle.load(f)
            return True
    except (
        pickle.UnpicklingError,
        EOFError,
        ImportError,
        AttributeError,
        KeyError,
        IndexError,
    ):
        return False
    except Exception:
        return False


def pad_and_stack(
    sequences: List[torch.Tensor], padding_value: float = 0.0
) -> torch.Tensor:
    max_len = max(s.shape[0] for s in sequences)
    dim = sequences[0].shape[-1]
    batch_size = len(sequences)
    padded = torch.full((batch_size, max_len, dim), padding_value, dtype=torch.float32)
    for i, seq in enumerate(sequences):
        padded[i, : seq.shape[0]] = seq
    return padded


def multitask_collate_fn(batch: List[dict]) -> dict:
    text_input_ids = torch.stack([item["text_input_ids"] for item in batch])
    text_attention_mask = torch.stack([item["text_attention_mask"] for item in batch])

    face_seqs = [item["face"] for item in batch]
    audio_seqs = [item["audio_embeddings"] for item in batch]

    face = pad_and_stack(face_seqs)
    audio_embeddings = pad_and_stack(audio_seqs)

    face_lengths = torch.tensor([s.shape[0] for s in face_seqs])
    audio_lengths = torch.tensor([s.shape[0] for s in audio_seqs])

    face_mask = torch.arange(face.shape[1]).unsqueeze(0) < face_lengths.unsqueeze(1)
    audio_mask = torch.arange(audio_embeddings.shape[1]).unsqueeze(
        0
    ) < audio_lengths.unsqueeze(1)

    labels_real = torch.tensor(
        [item["labels_real"] for item in batch], dtype=torch.float32
    ).unsqueeze(
        1
    )  # [B, 1]

    emotions = torch.stack([item["labels"] for item in batch])  # [B]
    emotions_onehot = torch.stack([item["labels_onehot"] for item in batch])  # [B, 7]

    utterances = [item["utterance"] for item in batch]
    dataset_id = torch.tensor([item["dataset_id"] for item in batch], dtype=torch.long)

    if any("labels_personality" in item for item in batch):
        n = next(
            item["labels_personality"].shape[0]
            for item in batch
            if "labels_personality" in item
        )
        pers = torch.stack(
            [item.get("labels_personality", torch.zeros(n)) for item in batch]
        )  # [B, n_personality]
    else:
        pers = None

    return {
        "text_input_ids": text_input_ids,
        "text_attention_mask": text_attention_mask,
        "face": face,
        "audio_embeddings": audio_embeddings,
        "face_padding_mask": face_mask,
        "audio_padding_mask": audio_mask,
        "labels": emotions,
        "labels_real": labels_real,
        "labels_onehot": emotions_onehot,
        "utterance": utterances,
        "num_classes": batch[0]["num_classes"],
        "labels_personality": pers,
        "dataset_id": dataset_id,
    }


MOSEI_ID = 0
MOSI_ID = 1
FIV2_ID = 2


class MoseiMultimodalDataset(Dataset):
    def __init__(self, config, dataset_id: int = MOSEI_ID):
        self.dataset_id = dataset_id
        self.max_text_len = 512
        self.num_classes = 7
        self.label_path = config.get("labels")
        self.split = config.get("split")
        df = pd.read_csv(self.label_path, encoding="utf-8")
        self.features_dir = config.get("features_dir")
        self.text_tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
        self.file_paths = []
        self.targets = []
        self.texts = []
        for index, row in tqdm(df.iterrows(), f"Testing {self.split} dataset"):
            row_info = row.to_dict()
            if row_info["mode"] == self.split:
                features_path = (
                    row_info["video_id"] + "/" + str(row_info["clip_id"]) + ".pkl"
                )
                check_path = os.path.join(self.features_dir, features_path)
                if _is_pickle_valid(check_path):
                    self.file_paths.append(check_path)
                    self.targets.append(row_info["label"])
                    self.texts.append(row_info["text"])
        self.targets = torch.tensor(self.targets, dtype=torch.float32)

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        sample_path = self.file_paths[idx]
        with open(sample_path, "rb") as file:
            data = pickle.load(file)
        text = data["text"]
        text_encodings = self.text_tokenizer(
            text,
            truncation=True,
            max_length=self.max_text_len,
            padding="max_length",
            return_tensors="pt",
        )
        input_ids = text_encodings["input_ids"].squeeze()
        attention_mask = text_encodings["attention_mask"].squeeze()
        audio_embeddings = data["audio_embeddings"]
        face_tensor = data["video_embeddings"]
        real_target = self.targets[idx] / 3.0
        emotion = emotion_to_interval(real_target)
        emotion_tensor = torch.tensor(emotion, dtype=torch.long)
        emotion_tensor_onehot = torch.zeros(self.num_classes, dtype=torch.float32)
        emotion_tensor_onehot[emotion] = 1.0
        return {
            "text_input_ids": input_ids,
            "text_attention_mask": attention_mask,
            "face": face_tensor,
            "labels": emotion_tensor,
            "labels_onehot": emotion_tensor_onehot,
            "utterance": text,
            "num_classes": self.num_classes,
            "labels_real": real_target,
            "audio_embeddings": torch.from_numpy(audio_embeddings).float(),
            "dataset_id": self.dataset_id,
        }


class MosiDataset(Dataset):
    def __init__(self, config: dict, dataset_id: int = MOSI_ID):
        self.max_text_len = 512
        self.num_classes = 7
        self.dataset_id = dataset_id

        label_path = config["labels"]
        split = config["split"]
        features_dir = config["features_dir"]

        self.text_tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

        df = pd.read_csv(label_path, encoding="utf-8")

        self.file_paths = []
        self.targets = []
        self.texts = []

        for _, row in tqdm(df.iterrows(), desc=f"Loading MOSI {split}"):
            row_info = row.to_dict()
            if row_info["mode"] != split:
                continue
            path = os.path.join(
                features_dir,
                str(row_info["video_id"]) + "/" + str(row_info["clip_id"]) + ".pkl",
            )
            if _is_pickle_valid(path):
                self.file_paths.append(path)
                self.targets.append(row_info["label"])
                self.texts.append(row_info["text"])

        self.targets = torch.tensor(self.targets, dtype=torch.float32)

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        with open(self.file_paths[idx], "rb") as f:
            data = pickle.load(f)
        text = data["text"]
        enc = self.text_tokenizer(
            text,
            truncation=True,
            max_length=self.max_text_len,
            padding="max_length",
            return_tensors="pt",
        )

        real_target = self.targets[idx] / 3.0
        emotion = emotion_to_interval(real_target.item())

        emotion_onehot = torch.zeros(self.num_classes, dtype=torch.float32)
        emotion_onehot[emotion] = 1.0

        return {
            "text_input_ids": enc["input_ids"].squeeze(),
            "text_attention_mask": enc["attention_mask"].squeeze(),
            "face": data["video_embeddings"],
            "audio_embeddings": torch.from_numpy(data["audio_embeddings"]).float(),
            "labels": torch.tensor(emotion, dtype=torch.long),
            "labels_onehot": emotion_onehot,
            "labels_real": real_target.item(),
            "utterance": text,
            "num_classes": self.num_classes,
            "dataset_id": self.dataset_id,
        }


class FIV2Dataset(Dataset):
    DEFAULT_PERSONALITY_COLS: List[str] = [
        "extraversion",
        "neuroticism",
        "agreeableness",
        "conscientiousness",
        "openness",
        "interview",
    ]

    def __init__(
        self,
        config: dict,
        personality_cols: Optional[List[str]] = None,
    ):
        self.max_text_len = 512
        self.num_classes = 7
        self.personality_cols = personality_cols or self.DEFAULT_PERSONALITY_COLS

        label_path = config["labels"]
        split = config["split"]
        features_dir = config["features_dir"]

        self.text_tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

        df = pd.read_csv(label_path, encoding="utf-8")

        self.file_paths = []
        self.personality = []
        self.texts = []

        for _, row in tqdm(df.iterrows(), desc=f"Loading FIV2 {split}"):
            row_info = row.to_dict()
            if row_info["mode"] != split:
                continue
            original_path = row_info["original_path"]
            parts = original_path.split(".")
            path = os.path.join(
                features_dir, str(row_info["video_id"]) + "/" + str(parts[1]) + ".pkl"
            )
            if _is_pickle_valid(path):
                self.file_paths.append(path)
                self.personality.append(
                    [float(row_info[c]) for c in self.personality_cols]
                )
                self.texts.append(str(row_info.get("text", "")))

        self.personality = torch.tensor(
            self.personality, dtype=torch.float32
        )  # [N, n_pers]

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        with open(self.file_paths[idx], "rb") as f:
            data = pickle.load(f)

        text = data["text"]
        enc = self.text_tokenizer(
            text,
            truncation=True,
            max_length=self.max_text_len,
            padding="max_length",
            return_tensors="pt",
        )

        personality = self.personality[idx]  # [n_personality]

        return {
            "text_input_ids": enc["input_ids"].squeeze(),
            "text_attention_mask": enc["attention_mask"].squeeze(),
            "face": data["video_embeddings"],
            "audio_embeddings": torch.from_numpy(data["audio_embeddings"]).float(),
            "labels": torch.tensor(0, dtype=torch.long),
            "labels_onehot": torch.zeros(self.num_classes, dtype=torch.float32),
            "labels_real": personality.mean().item(),
            "utterance": text,
            "num_classes": self.num_classes,
            "labels_personality": personality,  # [n_personality]
            "dataset_id": FIV2_ID,
        }


class MixedDataset(Dataset):
    def __init__(self, datasets: List[Dataset], seed: int = 42):
        self.datasets = datasets

        sizes = np.array([len(d) for d in datasets], dtype=float)
        probs = np.sqrt(sizes)
        probs /= probs.sum()

        total = int(sizes.sum())
        rng = np.random.default_rng(seed)

        self.index_map: List[tuple] = []
        for ds_idx, (ds, p) in enumerate(zip(datasets, probs)):
            n_samples = int(round(p * total))
            local_ids = rng.choice(
                len(ds),
                size=n_samples,
                replace=len(ds) < n_samples,
            )
            self.index_map.extend((ds_idx, int(li)) for li in local_ids)

        rng.shuffle(self.index_map)

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx):
        ds_idx, local_idx = self.index_map[idx]
        return self.datasets[ds_idx][local_idx]

    def rebuild(self, seed: Optional[int] = None):
        np.random.default_rng(seed).shuffle(self.index_map)
