import cv2
import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np


class LanePresenceDataset(Dataset):
    def __init__(
        self,
        csv_path,
        input_width=224,
        input_height=128,
        roi_y_start_frac=0.40,
        augment=False,
    ):
        self.df = pd.read_csv(csv_path)
        self.input_width = input_width
        self.input_height = input_height
        self.roi_y_start_frac = roi_y_start_frac
        self.augment = augment

        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __len__(self):
        return len(self.df)

    def crop_road_roi(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        y0 = int(h * self.roi_y_start_frac)
        return frame_bgr[y0:h, :]

    def simple_augment(self, image):
        # Random horizontal flip is usually okay for lane presence classification
        if np.random.rand() < 0.5:
            image = cv2.flip(image, 1)

        # Random brightness
        if np.random.rand() < 0.5:
            factor = np.random.uniform(0.7, 1.3)
            image = np.clip(image.astype(np.float32) * factor, 0, 255).astype(np.uint8)

        return image

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        image_path = row["filepath"]
        label = float(row["label"])

        frame_bgr = cv2.imread(image_path)

        if frame_bgr is None:
            raise RuntimeError(f"Could not read image: {image_path}")

        roi = self.crop_road_roi(frame_bgr)

        if self.augment:
            roi = self.simple_augment(roi)

        resized = cv2.resize(
            roi,
            (self.input_width, self.input_height),
            interpolation=cv2.INTER_AREA,
        )

        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        x = rgb.astype(np.float32) / 255.0
        x = (x - self.mean) / self.std

        # HWC to CHW
        x = np.transpose(x, (2, 0, 1))

        image_tensor = torch.from_numpy(x).float()

        # Shape [1] because the model outputs [batch_size, 1]
        label_tensor = torch.tensor([label], dtype=torch.float32)

        return image_tensor, label_tensor