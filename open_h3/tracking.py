"""Track mouth landmarks on the original frames. No face recognition or audio analysis."""

import logging
from pathlib import Path

import numpy as np

from .weights import resolve

MAX_GAP = 3


def load_detector(download_missing):
    import folder_paths

    try:
        import cv2

        create = cv2.FaceDetectorYN.create
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            "Automatic lip tracking needs OpenCV with FaceDetectorYN. Install opencv-python-headless>=4.8 "
            "in ComfyUI's Python environment or connect a manual mask."
        ) from exc
    roots = [Path(p) for p in folder_paths.get_folder_paths("detection")]
    path = resolve(["yunet"], {"detection": roots}, download_missing)["yunet"]
    return create(str(path), "", (800, 800), 0.64)


def detections(detector, frames, indices, report):
    """Yield mouth center and face height in source pixels, resetting tracks at hard cuts."""
    import cv2

    h, w = frames.shape[1:3]
    ratio = min(1.0, 800 / max(h, w))
    size = max(1, round(w * ratio)), max(1, round(h * ratio))
    detector.setInputSize(size)
    before = None
    last_index = None
    last_found = None
    for i, index in enumerate(indices):
        if report:
            report(i)
        if index == last_index:
            yield False, list(last_found)
            continue
        frame = frames[index, ..., :3].detach().float().cpu().numpy()
        small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        bgr = (small[..., ::-1].clip(0, 1) * 255).round().astype(np.uint8)
        thumb = cv2.resize(bgr, (32, 18), interpolation=cv2.INTER_AREA)
        cut = before is not None and cv2.absdiff(thumb, before).mean() > 48
        before = thumb
        _, faces = detector.detect(bgr)
        found = []
        if faces is not None:
            for face in faces:
                # YuNet gives two mouth corners, including for profile faces.
                x, y = (face[10:12] + face[12:14]) * 0.5
                if 0 <= x < size[0] and 0 <= y < size[1] and face[3] >= 16:
                    found.append((x * w / size[0], y * h / size[1], face[3] * h / size[1], face[-1]))
        last_index = index
        last_found = found
        yield cut, found


def _finish(track, output):
    # Reject isolated weak detections. Interpolate only between observations,
    # never across a cut or beyond the last sighting.
    if max(p[1][3] for p in track) < 0.70 or (len(track) == 1 and len(output) > 1 and track[0][1][3] < 0.85):
        return
    times, observations = zip(*track, strict=True)
    ids = np.arange(times[0], times[-1] + 1)
    path = np.stack([np.interp(ids, times, v) for v in np.asarray(observations).T[:3]], axis=1)
    # Centered filtering removes detector jitter without delaying the mouth.
    padded = np.pad(path, ((2, 2), (0, 0)), mode="edge")
    smooth = sum(weight * padded[i : i + len(path)] for i, weight in enumerate((1, 2, 3, 2, 1))) / 9
    for i, point in zip(ids, smooth, strict=True):
        output[i].append(point)


def track_mouths(sequence, count):
    """Associate nearby, similarly sized detections one to one across short gaps."""
    output = [[] for _ in range(count)]
    active = []
    for i, (cut, faces) in enumerate(sequence):
        current = []
        for track in active:
            if cut or i - track[-1][0] > MAX_GAP + 1:
                _finish(track, output)
            else:
                current.append(track)
        active = current
        pairs = []
        for j, track in enumerate(active):
            last, (x, y, height, _) = track[-1]
            for k, (mx, my, size, _) in enumerate(faces):
                distance = np.hypot(x - mx, y - my) / height
                if 0.6 < size / height < 1.65 and distance < 0.55 + 0.1 * (i - last - 1):
                    pairs.append((distance + abs(1 - size / height), j, k))
        used = set()
        for _, j, k in sorted(pairs):
            if k not in used and active[j][-1][0] != i:
                active[j].append((i, faces[k]))
                used.add(k)
        active.extend([(i, face)] for k, face in enumerate(faces) if k not in used)
    for track in active:
        _finish(track, output)
    covered = sum(bool(row) for row in output)
    if covered:
        logging.info("Open H3 tracked mouths in %d of %d frames", covered, count)
    else:
        logging.warning("Open H3 found no mouths. Returning the refinement unchanged. Try a manual mask.")
    return output
