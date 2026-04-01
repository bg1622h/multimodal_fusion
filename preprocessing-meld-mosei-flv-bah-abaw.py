import warnings
import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from transformers import BertTokenizer, BertForSequenceClassification, pipeline
import torch.nn.functional as F
import cv2
from torch.utils.data import TensorDataset, DataLoader
from emotiefflib.facial_analysis import EmotiEffLibRecognizer, get_model_list
from transformers import Wav2Vec2Processor, Wav2Vec2Model, AutoProcessor, HubertModel
from torch.utils.data import TensorDataset, DataLoader
import subprocess
from huggingface_hub import hf_hub_download
from ultralytics import YOLO
from supervision import Detections
from PIL import Image
import whisper
import io
from pathlib import Path
import pickle
import torchaudio
from pathlib import Path
import gc
from typing import List
import librosa
import soundfile as sf

warnings.filterwarnings("ignore")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_path = hf_hub_download(
    repo_id="arnabdhar/YOLOv8-Face-Detection", filename="model.pt"
)
SAVE_DIR_POST_PROCESS = {
    "Raw": "/home/HDD6TB/hse_student/v.roshchin/datasets/FIV-2/precalculated",
}

DATA_PATHS_RAW = {
    "Raw": "/home/HDD6TB/hse_student/v.roshchin/datasets/FIV-2/Raw",
}

yolo_faces = YOLO(model_path)
if torch.cuda.is_available():
    speech2text_model = whisper.load_model("small.en").cuda()
else:
    speech2text_model = whisper.load_model("small.en")


def speech2text(audio_path):
    result = speech2text_model.transcribe(audio_path)
    return result["text"]


def detect_face(frame, conf=0.9):
    results = yolo_faces(frame, verbose=False)[0]
    detections = Detections.from_ultralytics(results)
    if len(detections) == 0:
        return []
    mask = detections.confidence >= conf
    filtered_boxes = detections.xyxy[mask]
    boxes = []
    for box in filtered_boxes:
        boxes.append([int(box[0]), int(box[1]), int(box[2]), int(box[3])])
    return boxes


def recognize_faces(frame):
    bounding_boxes = detect_face(frame)
    facial_images = []
    h, w, _ = frame.shape
    for bbox in bounding_boxes:
        x1, y1, x2, y2 = bbox
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)
        if x2 > x1 and y2 > y1:
            facial_images.append(frame[y1:y2, x1:x2])
    return facial_images


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_name = get_model_list()[0]
fer = EmotiEffLibRecognizer(engine="onnx", model_name=model_name, device=device)
audio_processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
audio_model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base-960h")
audio_model.eval()
model_path = "SamLowe/roberta-base-go_emotions"
classifier = pipeline(
    task="feature-extraction",
    model=model_path,
    tokenizer=model_path,
    max_length=512,
    truncation=True,
)


def extract_audio(video_path, dir_name):
    audio_array, sample_rate = librosa.load(video_path, sr=16000, mono=True)
    sf.write(dir_name, audio_array, sample_rate)
    waveform = torch.from_numpy(audio_array).unsqueeze(0).float()
    return waveform, sample_rate, None


def process_video(video_path, max_seconds=20, skip_rate=2):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    max_frames = int(fps * max_seconds)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames >= fps * max_seconds * skip_rate:
        return None, None, None, None, None
    frames = []
    count = 0
    while 1:
        ret, frame_bgr = cap.read()
        if not ret:
            break
        if count % skip_rate == 0:
            frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        count += 1
        del frame_bgr
    cap.release()
    if len(frames) == 0:
        return None, None, None, None, None
    features = []
    for frame in frames:
        faces = recognize_faces(frame)
        if len(faces) > 0:
            face = faces[0]
            features.append(face)
        del frame, faces
    del frames
    if len(features) == 0:
        return None, None, None, None, None
    temp_file = "/home/HDD6TB/hse_student/v.roshchin/temp_dir/temp.wav"
    features = fer.extract_features(features)
    waveform, sr, audio_path = extract_audio(video_path, dir_name=temp_file)
    check = audio_processor(waveform.squeeze(), sampling_rate=sr, return_tensors="pt")
    text = speech2text(temp_file)
    with torch.no_grad():
        audio_output = audio_model(**check)
        audio_embeddings = audio_output.last_hidden_state.numpy()[0]
        del audio_output, check
    return features, waveform, sr, text, audio_embeddings


def adding_text_embedding(data_dir):
    data_path = Path(data_dir)
    data_files = sorted(data_path.rglob("*.pkl"))

    file_text_map = {}
    sentences = []
    batch_files = []

    for file in tqdm(data_files, desc="Texts processing"):
        with open(file, "rb") as f:
            sample = pickle.load(f)
        text = sample.get("text")
        if text is not None:
            sentences.append(text)
            batch_files.append(file)
        del sample

        if len(sentences) >= 32:
            outputs = classifier(sentences, return_tensors="pt")
            for file_path, output in zip(batch_files, outputs):
                file_text_map[file_path] = output[0].numpy()
            del outputs
            sentences = []
            batch_files = []

            torch.cuda.empty_cache()
            gc.collect()

    if len(sentences) > 0:
        outputs = classifier(sentences, return_tensors="pt")
        for file_path, output in zip(batch_files, outputs):
            file_text_map[file_path] = output[0].numpy()
        del outputs
        sentences = []
        batch_files = []

    for file in tqdm(data_files, desc="Texts embeddings saving"):
        if file in file_text_map:
            with open(file, "rb") as f:
                sample = pickle.load(f)
            sample["text_embeddings"] = file_text_map[file]
            with open(file, "wb") as f:
                pickle.dump(sample, f)
            del sample

    del file_text_map
    torch.cuda.empty_cache()
    gc.collect()


def Videos_processing(mode, max_length=30000):
    data_dir = DATA_PATHS_RAW[mode]
    data_path = Path(data_dir)
    mp4_files = sorted(data_path.rglob("*.mp4"))

    pbar = tqdm(mp4_files, desc=f"{mode}")
    processed_count = 0
    error_count = 0

    for f in pbar:
        if processed_count >= max_length:
            break

        torch.cuda.empty_cache()
        gc.collect()

        try:
            file_path = f
            features, waveform, sr, text, audio_embeddings = process_video(file_path)

            if features is not None:
                features_tensor = torch.from_numpy(features).float()
                output_path = f"{SAVE_DIR_POST_PROCESS[mode]}/{file_path.parent.name}/{file_path.stem}.pkl"
                output_dir = os.path.dirname(output_path)
                os.makedirs(output_dir, exist_ok=True)

                sample = {
                    "video_embeddings": features_tensor,
                    "text": text,
                    "audio_embeddings": audio_embeddings,
                    #'audio': waveform,
                }

                with open(output_path, "wb") as f:
                    pickle.dump(sample, f)

                shape_features = features.shape
                del features, features_tensor, waveform, audio_embeddings, sample

                processed_count += 1
                pbar.set_postfix(
                    {
                        "file": file_path,
                        "shape": str(shape_features),
                        "success": f"{processed_count}/{len(mp4_files)}",
                        "errors": error_count,
                    },
                    refresh=False,
                )
            else:
                error_count += 1
                pbar.set_postfix(
                    {
                        "file": file_path,
                        "shape": "None",
                        "success": f"{processed_count}/{len(mp4_files)}",
                        "errors": error_count,
                    },
                    refresh=False,
                )
        except Exception as e:
            error_count += 1
            pbar.set_postfix(
                {
                    "file": file_path if "file_path" in locals() else f,
                    "shape": "Error",
                    "success": f"{processed_count}/{len(mp4_files)}",
                    "errors": error_count,
                    "last_error": str(e),
                },
                refresh=False,
            )


Videos_processing("Raw")
adding_text_embedding(SAVE_DIR_POST_PROCESS["Raw"])
