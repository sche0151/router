from dataclasses import dataclass
from typing import Callable, Optional, Dict, Any, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class LaneRouterConfig:
    input_width: int = 224
    input_height: int = 128

    # Crop lower road region. 0.40 means use bottom 60% of image.
    roi_y_start_frac: float = 0.40

    # Hysteresis thresholds
    lane_on_threshold: float = 0.70
    lane_off_threshold: float = 0.35

    # Temporal smoothing
    ema_alpha: float = 0.25
    initial_ema: float = 0.50

    # How many uncertain frames to keep using the previous route
    hold_previous_for_frames: int = 5

    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class TemporalLaneRouterState:
    def __init__(self, cfg: LaneRouterConfig):
        self.cfg = cfg
        self.ema_lane_prob = cfg.initial_ema
        self.last_decisive_route: Optional[str] = None
        self.uncertain_count = 0

    def update(self, p_lane: float) -> Dict[str, Any]:
        """
        Returns:
            {
                "route": "lane" | "no_lane" | "uncertain",
                "state": "lane" | "no_lane" | "held_lane" | "held_no_lane" | "uncertain",
                "ema_lane_prob": float,
                "p_lane": float,
            }
        """

        self.ema_lane_prob = (
            self.cfg.ema_alpha * p_lane
            + (1.0 - self.cfg.ema_alpha) * self.ema_lane_prob
        )

        if self.ema_lane_prob >= self.cfg.lane_on_threshold:
            self.last_decisive_route = "lane"
            self.uncertain_count = 0
            return {
                "route": "lane",
                "state": "lane",
                "p_lane": p_lane,
                "ema_lane_prob": self.ema_lane_prob,
            }

        if self.ema_lane_prob <= self.cfg.lane_off_threshold:
            self.last_decisive_route = "no_lane"
            self.uncertain_count = 0
            return {
                "route": "no_lane",
                "state": "no_lane",
                "p_lane": p_lane,
                "ema_lane_prob": self.ema_lane_prob,
            }

        # Between thresholds: uncertain zone.
        self.uncertain_count += 1

        if (
            self.last_decisive_route is not None
            and self.uncertain_count <= self.cfg.hold_previous_for_frames
        ):
            return {
                "route": self.last_decisive_route,
                "state": f"held_{self.last_decisive_route}",
                "p_lane": p_lane,
                "ema_lane_prob": self.ema_lane_prob,
            }

        return {
            "route": "uncertain",
            "state": "uncertain",
            "p_lane": p_lane,
            "ema_lane_prob": self.ema_lane_prob,
        }


class LanePresenceRouter:
    """
    PyTorch model-based lane presence router.

    Expected model output can be either:
        - shape [B, 1] or [B], raw logits for binary classification
        - shape [B, 2], logits for [no_lane, lane]
        - shape [B, 1] already sigmoid-like probability, if model_outputs_probability=True
    """

    def __init__(
        self,
        model: torch.nn.Module,
        cfg: Optional[LaneRouterConfig] = None,
        model_outputs_probability: bool = False,
    ):
        self.cfg = cfg or LaneRouterConfig()
        self.model = model.to(self.cfg.device).eval()
        self.model_outputs_probability = model_outputs_probability
        self.state = TemporalLaneRouterState(self.cfg)

    def crop_road_roi(self, frame_bgr: np.ndarray) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        y0 = int(h * self.cfg.roi_y_start_frac)
        return frame_bgr[y0:h, 0:w]

    def preprocess(self, frame_bgr: np.ndarray) -> torch.Tensor:
        roi = self.crop_road_roi(frame_bgr)

        resized = cv2.resize(
            roi,
            (self.cfg.input_width, self.cfg.input_height),
            interpolation=cv2.INTER_AREA,
        )

        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        # Convert to float [0, 1]
        x = rgb.astype(np.float32) / 255.0

        # Optional simple normalization. Keep this consistent with training.
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        x = (x - mean) / std

        # HWC -> CHW -> BCHW
        x = np.transpose(x, (2, 0, 1))
        x = np.expand_dims(x, axis=0)

        return torch.from_numpy(x).to(self.cfg.device)

    def output_to_lane_probability(self, output: torch.Tensor) -> float:
        if isinstance(output, (tuple, list)):
            output = output[0]

        output = output.detach()

        # Shape [B, 2]: class logits for [no_lane, lane]
        if output.ndim == 2 and output.shape[1] == 2:
            prob = F.softmax(output, dim=1)[0, 1]
            return float(prob.item())

        # Shape [B, 1] or [B]: binary logit or probability
        output = output.reshape(-1)[0]

        if self.model_outputs_probability:
            prob = torch.clamp(output, 0.0, 1.0)
        else:
            prob = torch.sigmoid(output)

        return float(prob.item())

    def predict_probability(self, frame_bgr: np.ndarray) -> float:
        x = self.preprocess(frame_bgr)

        with torch.inference_mode():
            output = self.model(x)

        return self.output_to_lane_probability(output)

    def route(self, frame_bgr: np.ndarray) -> Dict[str, Any]:
        p_lane = self.predict_probability(frame_bgr)
        decision = self.state.update(p_lane)
        return decision


class HeuristicLanePresenceRouter:
    """
    Temporary laptop/testing router.

    This is not a replacement for a trained model.
    It uses edges + Hough lines in the road ROI to produce a rough lane probability.

    Use this to test your pipeline before your PyTorch router model is trained.
    """

    def __init__(self, cfg: Optional[LaneRouterConfig] = None):
        self.cfg = cfg or LaneRouterConfig()
        self.state = TemporalLaneRouterState(self.cfg)

    def crop_road_roi(self, frame_bgr: np.ndarray) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        y0 = int(h * self.cfg.roi_y_start_frac)
        return frame_bgr[y0:h, 0:w]

    def predict_probability(self, frame_bgr: np.ndarray) -> float:
        roi = self.crop_road_roi(frame_bgr)

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 60, 150)

        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=45,
            minLineLength=35,
            maxLineGap=80,
        )

        if lines is None:
            return 0.05

        h, w = roi.shape[:2]
        useful_lines = 0

        for line in lines.reshape(-1, 4):
            x1, y1, x2, y2 = line
            dx = x2 - x1
            dy = y2 - y1

            if dx == 0:
                continue

            slope = dy / dx

            # Lane lines are usually diagonal in the camera view.
            # Filter near-horizontal noise.
            if 0.35 <= abs(slope) <= 3.5:
                useful_lines += 1

        # Convert number of useful lines to pseudo-probability.
        # Tune this on your videos.
        p_lane = min(1.0, useful_lines / 12.0)

        return float(p_lane)

    def route(self, frame_bgr: np.ndarray) -> Dict[str, Any]:
        p_lane = self.predict_probability(frame_bgr)
        decision = self.state.update(p_lane)
        return decision


class RoutedLanePipeline:
    def __init__(
        self,
        router,
        lane_expert: Callable[[np.ndarray], Any],
        no_lane_expert: Callable[[np.ndarray], Any],
    ):
        self.router = router
        self.lane_expert = lane_expert
        self.no_lane_expert = no_lane_expert

    def process_frame(self, frame_bgr: np.ndarray) -> Dict[str, Any]:
        decision = self.router.route(frame_bgr)
        route = decision["route"]

        if route == "lane":
            expert_output = self.lane_expert(frame_bgr)
        elif route == "no_lane":
            expert_output = self.no_lane_expert(frame_bgr)
        else:
            expert_output = None

        return {
            "decision": decision,
            "expert_output": expert_output,
        }


def draw_router_overlay(frame_bgr: np.ndarray, result: Dict[str, Any]) -> np.ndarray:
    out = frame_bgr.copy()

    decision = result["decision"]
    route = decision["route"]
    state = decision["state"]
    p_lane = decision["p_lane"]
    ema = decision["ema_lane_prob"]

    text_1 = f"route: {route} | state: {state}"
    text_2 = f"p_lane: {p_lane:.3f} | ema: {ema:.3f}"

    if route == "lane":
        colour = (0, 255, 0)
    elif route == "no_lane":
        colour = (0, 0, 255)
    else:
        colour = (0, 255, 255)

    cv2.rectangle(out, (10, 10), (620, 85), (0, 0, 0), -1)
    cv2.putText(out, text_1, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)
    cv2.putText(out, text_2, (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)

    return out