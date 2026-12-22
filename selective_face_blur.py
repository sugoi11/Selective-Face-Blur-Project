"""
=====================================================================
 Selective Face Blur for Privacy  (Computer Vision - Final Project)
=====================================================================
Author      : Christian Marcos
Course      : Computer Vision

Description
-----------
A live webcam program that blurs ONLY the faces you choose.
Example: three people are in front of the camera and you want to hide
just one (or two) of them - everybody else stays clear.

How it works (big picture)
--------------------------
1. DETECT  : OpenCV's YuNet model finds every face in the frame.
2. RECOGNIZE: OpenCV's SFace model turns each face into a list of 128
              numbers (an "embedding"). Faces of the same person give
              similar numbers, so we can tell people apart.
3. TRACK   : Every face gets a "track" that remembers who it is and
              how fast it is moving. If the detector misses the face
              for a moment (fast movement, motion blur, head turn),
              the track PREDICTS where the face went and keeps the
              blur there, which helps keep the face covered.
4. DECIDE  : Each person you "enroll" has a blur ON/OFF switch.
              A face is blurred only if its owner's switch is ON.
5. BLUR    : The chosen face regions are blurred (or pixelated) and
              the result is shown live.

Requirements
------------
    pip install opencv-python numpy
The two small ONNX model files are downloaded automatically the first
time you run the program (internet needed once). They are saved in a
folder called "models" next to this script.

How to run
----------
    python selective_face_blur.py

Controls
--------
    e  : ENROLL the biggest face in view as a new person (P1, P2, ...)
         -> look at the camera, keep still for about 1 second
    1-4: toggle blur ON/OFF for person P1..P4
    a  : toggle "blur ALL faces" (emergency privacy mode)
    u  : toggle "blur UNKNOWN faces" (people who are not enrolled)
    m  : switch blur style (Gaussian blur <-> pixelate)
    x  : delete all enrolled people (start over)
    s  : save a screenshot (PNG)
    q  : quit
"""

# ---------------------------------------------------------------
# Imports
# ---------------------------------------------------------------
import os                 # file/folder handling for the model files
import time               # timestamps for screenshots and the FPS counter
import urllib.request     # downloads the model files the first time
import cv2                # OpenCV: camera, detection, recognition, drawing
import numpy as np        # array math for embeddings

# ---------------------------------------------------------------
# Settings (constants you can tweak)
# ---------------------------------------------------------------
MODEL_DIR = "models"

# Face DETECTOR model (finds where the faces are)
DET_FILE = "face_detection_yunet_2023mar.onnx"
DET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
           "face_detection_yunet/" + DET_FILE)

# Face RECOGNIZER model (tells whose face it is)
REC_FILE = "face_recognition_sface_2021dec.onnx"
REC_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
           "face_recognition_sface/" + REC_FILE)

# Cosine-similarity threshold recommended by the SFace authors:
# score >= 0.363 means "same person". Raise it for stricter matching.
MATCH_THRESHOLD = 0.363

SAMPLES_NEEDED = 8   # how many face samples we save when enrolling a person
MAX_PEOPLE = 4       # keys 1..4 control up to 4 enrolled people
PAD = 0.30           # blur box is 30% bigger than the detected face
SPEED_PAD = 2.0      # extra padding = 2 x speed (pixels/frame), so a
                     # fast-moving face is covered by a bigger box
MISS_GROW = 0.03     # box grows 3% of face size for every missed frame
MAX_MISSED = 45      # keep predicting a lost face for 45 frames (~1.5 s)
UNID_LIMIT = 30      # a track keeps its identity for 30 frames even if the
                     # recognizer fails (motion blur, head turn)
MATCH_DIST = 1.5     # a detection belongs to a track if its center is
                     # within 1.5 x face size of the predicted center
DET_SCORE = 0.6      # detector confidence (lower = catches more faces
                     # in motion, at the price of some false alarms)

# BGR colors (OpenCV uses Blue-Green-Red, not RGB)
GREEN = (0, 200, 0)
RED = (0, 0, 255)
GRAY = (160, 160, 160)
YELLOW = (0, 220, 255)
WHITE = (255, 255, 255)


# ---------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------
def ensure_model(filename, url):
    """Make sure a model file exists locally; download it if missing."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    path = os.path.join(MODEL_DIR, filename)
    if not os.path.exists(path):
        print(f"Downloading {filename} ... (one time only)")
        urllib.request.urlretrieve(url, path)
    return path


def load_models():
    """Create the face detector and the face recognizer."""
    det_path = ensure_model(DET_FILE, DET_URL)
    rec_path = ensure_model(REC_FILE, REC_URL)

    # YuNet detector. The (320, 320) input size is a placeholder; we
    # set the real camera size later with detector.setInputSize().
    detector = cv2.FaceDetectorYN.create(det_path, "", (320, 320),
                                         score_threshold=DET_SCORE,
                                         nms_threshold=0.3,
                                         top_k=5000)
    # SFace recognizer.
    recognizer = cv2.FaceRecognizerSF.create(rec_path, "")
    return detector, recognizer


# ---------------------------------------------------------------
# Detection and recognition helpers
# ---------------------------------------------------------------
def detect_faces(detector, frame):
    """Return a list of faces. Each face is a row of 15 numbers:
    x, y, w, h, 10 landmark coordinates (eyes, nose, mouth), score."""
    _, faces = detector.detect(frame)
    # detect() returns None when no face is found -> use an empty list.
    return [] if faces is None else list(faces)


def get_embedding(recognizer, frame, face):
    """Turn one detected face into a 128-number 'fingerprint'."""
    # alignCrop rotates/crops the face so the eyes are level and the
    # face fills a fixed 112x112 image. This makes matching reliable.
    aligned = recognizer.alignCrop(frame, face)
    # feature() runs the neural network and returns shape (1, 128).
    # .copy() is needed because OpenCV re-uses its internal buffer.
    return recognizer.feature(aligned).copy()


def identify(recognizer, embedding, people):
    """Compare an embedding with every enrolled person.
    Returns (person_index, score) or (None, best_score) if unknown."""
    best_idx, best_score = None, -1.0
    for idx, person in enumerate(people):
        # Each person has several stored samples; use their best match.
        for sample in person["samples"]:
            score = recognizer.match(sample, embedding,
                                     cv2.FaceRecognizerSF_FR_COSINE)
            if score > best_score:
                best_score, best_idx = score, idx
    if best_score >= MATCH_THRESHOLD:
        return best_idx, best_score
    return None, best_score


# ---------------------------------------------------------------
# Blurring helpers
# ---------------------------------------------------------------
def expand_box(box, speed, missed, frame_w, frame_h):
    """Turn a tight face box (x1,y1,x2,y2) into the box we will blur.
    It grows with padding, with the face's speed and with the number of
    frames the face has been lost. Clipped to the image edges."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    grow = min(missed * MISS_GROW, 0.6)              # cap the growth
    px = w * (PAD + grow) + SPEED_PAD * speed
    py = h * (PAD + grow) + SPEED_PAD * speed
    return (int(max(0, x1 - px)), int(max(0, y1 - py)),
            int(min(frame_w, x2 + px)), int(min(frame_h, y2 + py)))


# ---------------------------------------------------------------
# Face tracking (remembers identity and predicts movement)
# ---------------------------------------------------------------
def face_to_box(face):
    """Convert a detector row (x, y, w, h, ...) to a box (x1,y1,x2,y2)."""
    x, y, w, h = face[:4]
    return np.array([x, y, x + w, y + h], dtype=np.float32)


def box_center(box):
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2],
                    dtype=np.float32)


def new_track(box):
    """Create a track: position, velocity, identity and miss counter."""
    return {"box": box, "vel": np.zeros(2, np.float32), "prev_c": None,
            "person": None, "score": 0.0, "unid": 0, "missed": 0}


def predict_tracks(tracks):
    """Move every track by its velocity = guess where the face is NOW,
    before we even look at the new frame."""
    for t in tracks:
        t["prev_c"] = box_center(t["box"])
        shift = np.array([t["vel"][0], t["vel"][1],
                          t["vel"][0], t["vel"][1]], dtype=np.float32)
        t["box"] = t["box"] + shift


def associate(tracks, det_boxes):
    """Match each detection to the nearest predicted track (greedy).
    Returns {track_index: detection_index}."""
    pairs = []
    for ti, t in enumerate(tracks):
        tc = box_center(t["box"])
        size = max(t["box"][2] - t["box"][0], t["box"][3] - t["box"][1])
        # A lost track searches a wider area the longer it was lost.
        reach = (MATCH_DIST + 0.15 * t["missed"]) * size
        for di, db in enumerate(det_boxes):
            dist = float(np.linalg.norm(tc - box_center(db)))
            if dist < reach:
                pairs.append((dist, ti, di))
    pairs.sort()                       # closest pairs first
    used_t, used_d, matches = set(), set(), {}
    for dist, ti, di in pairs:
        if ti not in used_t and di not in used_d:
            matches[ti] = di
            used_t.add(ti)
            used_d.add(di)
    return matches


def update_track(t, det_box):
    """A detection was found for this track: snap to it, learn speed."""
    new_c = box_center(det_box)
    inst_vel = new_c - t["prev_c"]               # movement this frame
    t["vel"] = 0.5 * t["vel"] + 0.5 * inst_vel   # smoothed velocity
    t["box"] = det_box
    t["missed"] = 0


def update_identity(t, idx, score):
    """Remember who the track is. A failed recognition does NOT erase
    the identity right away (that is what caused the blur to vanish)."""
    if idx is not None:
        t["person"], t["score"], t["unid"] = idx, score, 0
    else:
        t["unid"] += 1
        if t["unid"] > UNID_LIMIT:               # lost for too long
            t["person"] = None


def blur_region(img, box, style):
    """Blur or pixelate one rectangle of the image, in place."""
    x1, y1, x2, y2 = box
    roi = img[y1:y2, x1:x2]          # region of interest (a view)
    if roi.size == 0:                # box outside the image -> skip
        return
    if style == "gaussian":
        # Kernel size must be odd; scale it with the face size so a
        # big face gets a strong blur and a small face too.
        k = max(31, (roi.shape[1] // 2) | 1)
        img[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)
    else:
        # Pixelate: shrink the region to ~12 pixels wide, then enlarge
        # it back with NEAREST so the big square blocks remain.
        h, w = roi.shape[:2]
        small = cv2.resize(roi, (12, max(1, int(12 * h / w))),
                           interpolation=cv2.INTER_LINEAR)
        img[y1:y2, x1:x2] = cv2.resize(small, (w, h),
                                       interpolation=cv2.INTER_NEAREST)


# ---------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------
def draw_label(img, box, text, color):
    """Draw a rectangle around a face and a text label above it."""
    x1, y1, x2, y2 = box
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    # Filled strip behind the text so it is readable on any background.
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    top = max(0, y1 - th - 10)
    cv2.rectangle(img, (x1, top), (x1 + tw + 8, top + th + 10), color, -1)
    cv2.putText(img, text, (x1 + 4, top + th + 3),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2, cv2.LINE_AA)


def draw_hud(img, people, blur_all, blur_unknown, style, enrolling, fps):
    """Draw the semi-transparent status panel at the top-left."""
    lines = []
    for i, p in enumerate(people):
        state = "BLUR" if p["blur"] else "clear"
        lines.append((f"[{i + 1}] {p['name']}: {state}",
                      RED if p["blur"] else GREEN))
    if not people:
        lines.append(("No one enrolled - press 'e'", YELLOW))
    lines.append((f"Blur ALL: {'ON' if blur_all else 'off'}  (a)",
                  RED if blur_all else GRAY))
    lines.append((f"Blur UNKNOWN: {'ON' if blur_unknown else 'off'}  (u)",
                  RED if blur_unknown else GRAY))
    lines.append((f"Style: {style}  (m)   FPS: {fps:.0f}", WHITE))
    if enrolling is not None:
        lines.append((f"ENROLLING... {len(enrolling)}/{SAMPLES_NEEDED}",
                      YELLOW))

    panel_h = 12 + 24 * len(lines)
    # Semi-transparent dark panel: copy -> draw -> blend with original.
    overlay = img.copy()
    cv2.rectangle(overlay, (8, 8), (330, 8 + panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)
    for i, (text, color) in enumerate(lines):
        cv2.putText(img, text, (16, 32 + 24 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    # Key reminder at the bottom of the window.
    cv2.putText(img, "e:enroll  1-4:toggle  a:all  u:unknown  m:style  "
                     "x:reset  s:save  q:quit",
                (10, img.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, WHITE, 1, cv2.LINE_AA)


# ---------------------------------------------------------------
# Main program
# ---------------------------------------------------------------
def open_camera():
    """Open the laptop webcam. CAP_DSHOW starts much faster on Windows."""
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():               # fall back to the default backend
        cap = cv2.VideoCapture(0)
    return cap


def main():
    detector, recognizer = load_models()
    cap = open_camera()
    if not cap.isOpened():
        print("ERROR: cannot open the camera.")
        return

    # ---- program state -------------------------------------------
    people = []            # each: {"name", "samples": [emb...], "blur"}
    tracks = []            # one track per face being followed
    enrolling = None       # None, or a list collecting samples
    blur_all = False       # master switch: blur every face
    blur_unknown = False   # blur faces that are not enrolled
    style = "gaussian"     # "gaussian" or "pixelate"
    last_time = time.time()
    fps = 0.0

    print("Running. Press 'e' to enroll yourself, 'q' to quit.")

    while True:
        ok, frame = cap.read()                    # 1) grab a frame
        if not ok:
            break
        frame = cv2.flip(frame, 1)                # mirror view (natural)
        h, w = frame.shape[:2]
        detector.setInputSize((w, h))             # tell YuNet the size

        # 2) Detect faces on the CLEAN frame, then draw on a copy.
        faces = detect_faces(detector, frame)
        output = frame.copy()

        # 3) Enrollment: collect samples from the biggest face.
        if enrolling is not None and faces:
            biggest = max(faces, key=lambda f: f[2] * f[3])
            enrolling.append(get_embedding(recognizer, frame, biggest))
            if len(enrolling) >= SAMPLES_NEEDED:
                n = len(people) + 1
                people.append({"name": f"P{n}", "samples": enrolling,
                               "blur": True})   # new person: blur ON
                print(f"Enrolled P{n}")
                enrolling = None

        # 4) TRACKING. First predict, then match, then update.
        predict_tracks(tracks)
        det_boxes = [face_to_box(f) for f in faces]
        matches = associate(tracks, det_boxes)

        for ti, t in enumerate(tracks):
            if ti in matches:                      # face was detected
                di = matches[ti]
                update_track(t, det_boxes[di])
                emb = get_embedding(recognizer, frame, faces[di])
                idx, score = identify(recognizer, emb, people)
                update_identity(t, idx, score)
            else:                                  # face NOT detected
                t["missed"] += 1                   # keep the prediction
                t["vel"] *= 0.97                   # slowly stop moving

        # Detections with no track = new faces -> start new tracks.
        matched_dets = set(matches.values())
        for di, face in enumerate(faces):
            if di not in matched_dets:
                t = new_track(det_boxes[di])
                t["prev_c"] = box_center(t["box"])
                emb = get_embedding(recognizer, frame, face)
                idx, score = identify(recognizer, emb, people)
                update_identity(t, idx, score)
                tracks.append(t)

        # Forget tracks that were lost for too long.
        tracks = [t for t in tracks if t["missed"] <= MAX_MISSED]

        # 5) DECIDE + BLUR for every track (seen OR predicted).
        labels = []
        for t in tracks:
            p = t["person"]
            if p is not None and p < len(people):
                do_blur = blur_all or people[p]["blur"]
                label = f"{people[p]['name']} {t['score']:.2f}"
            else:
                do_blur = blur_all or blur_unknown
                label = "Unknown"
            speed = float(np.linalg.norm(t["vel"]))
            box = expand_box(t["box"], speed, t["missed"], w, h)
            if t["missed"] > 0:
                label += " (tracking)"             # predicted position
            if do_blur:
                blur_region(output, box, style)
            color = RED if do_blur else (GREEN if p is not None else GRAY)
            labels.append((box, label + (" [BLUR]" if do_blur else ""),
                           color))

        # 6) Draw labels and the HUD on top of the blurred image.
        for box, label, color in labels:
            draw_label(output, box, label, color)
        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - last_time, 1e-6))
        last_time = now
        draw_hud(output, people, blur_all, blur_unknown, style,
                 enrolling, fps)

        cv2.imshow("Selective Face Blur", output)  # 7) show the result

        # 8) Keyboard controls.
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('e') and len(people) < MAX_PEOPLE:
            enrolling = []                         # start collecting
        elif key in (ord('1'), ord('2'), ord('3'), ord('4')):
            i = key - ord('1')
            if i < len(people):
                people[i]["blur"] = not people[i]["blur"]
        elif key == ord('a'):
            blur_all = not blur_all
        elif key == ord('u'):
            blur_unknown = not blur_unknown
        elif key == ord('m'):
            style = "pixelate" if style == "gaussian" else "gaussian"
        elif key == ord('x'):
            people.clear()
            tracks.clear()
            enrolling = None
        elif key == ord('s'):
            name = time.strftime("screenshot_%Y%m%d_%H%M%S.png")
            cv2.imwrite(name, output)
            print("Saved", name)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()