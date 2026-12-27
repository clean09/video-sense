"""OpenCV helpers for recordings without a frame count, such as streamed WebM."""
import cv2


def oeffne_video(video, bis=None):
    """Return a fresh capture, fps and frame count. Only count to EOF for unbounded reads."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n <= 0 and bis is None:
        n = 0
        try:
            while cap.grab():
                n += 1
        finally:
            cap.release()
        cap = cv2.VideoCapture(str(video))
    return cap, fps, n


def zum_bild(cap, nr):
    """Position a newly opened capture. With no frame count a seek can silently land at frame 0."""
    if cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, nr)
    else:
        for _ in range(nr):
            if not cap.grab():
                break
