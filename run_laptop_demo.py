'''
Run test:
python run_laptop_demo.py

Make sure that the video source / webcam is correctly selected
'''

import cv2
import numpy as np

from lane_router import (
    LaneRouterConfig,
    HeuristicLanePresenceRouter,
    RoutedLanePipeline,
    draw_router_overlay,
)


def lane_expert(frame_bgr: np.ndarray):
    """
    Placeholder for your real lane expert.
    Replace this with your lane segmentation / lane geometry model.
    """
    return {
        "expert": "lane_expert",
        "message": "Lane expert ran",
    }


def no_lane_expert(frame_bgr: np.ndarray):
    """
    Placeholder for your no-lane expert.
    Replace this with your no-lane model or fallback logic.
    """
    return {
        "expert": "no_lane_expert",
        "message": "No-lane expert ran",
    }


def main():
    cfg = LaneRouterConfig(
        roi_y_start_frac=0.40,
        lane_on_threshold=0.70,
        lane_off_threshold=0.35,
        ema_alpha=0.25,
        hold_previous_for_frames=5,
    )

    router = HeuristicLanePresenceRouter(cfg)

    pipeline = RoutedLanePipeline(
        router=router,
        lane_expert=lane_expert,
        no_lane_expert=no_lane_expert,
    )

    # Use 0 for webcam, or replace with a video path. 
    # cap = cv2.VideoCapture(0)

    cap = cv2.VideoCapture("demo.mp4")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or fps > 120:
        fps = 30  # fallback if OpenCV reads bad metadata
    frame_delay_ms = int(1000 / fps)

    if not cap.isOpened():
        raise RuntimeError("Could not open camera or video source.")

    while True:
        ok, frame = cap.read()

        if not ok:
            break

        result = pipeline.process_frame(frame)

        visual = draw_router_overlay(frame, result)

        # Optional: show road ROI line
        h, w = visual.shape[:2]
        y0 = int(h * cfg.roi_y_start_frac)
        cv2.line(visual, (0, y0), (w, y0), (255, 255, 0), 2)

        cv2.imshow("Lane Router Demo", visual)

        # key = cv2.waitKey(1) & 0xFF                       ## Need to activate this for webcam
        key = cv2.waitKey(frame_delay_ms) & 0xFF            ## Need to activate this for video input

        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()