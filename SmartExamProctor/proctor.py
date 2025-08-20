
import argparse, time
from pathlib import Path
import cv2
import numpy as np
from database import init_db, ensure_session, insert_event

USE_MP = True
try:
    import mediapipe as mp
    mp_face_det = mp.solutions.face_detection
    mp_face_mesh = mp.solutions.face_mesh
except Exception:
    USE_MP = False

USE_YOLO = False
YOLO = None

def try_load_yolo(model_path):
    global USE_YOLO, YOLO
    if not model_path:
        return
    try:
        from ultralytics import YOLO as UY
        YOLO = UY(model_path)
        USE_YOLO = True
        print("[YOLO] model loaded:", model_path)
    except Exception as e:
        print("[YOLO] not available:", e)

def save_snapshot(frame, out_dir: Path, prefix: str) -> str:
    out_dir.mkdir(exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    p = out_dir / f"{prefix}_{ts}.jpg"
    cv2.imwrite(str(p), frame)
    return str(p)

def norm_angle(a: float) -> float:
    return max(-1.0, min(1.0, a))

def estimate_head_pose_from_landmarks(landmarks, size):
    h, w = size
    idx = { "nose":1, "leye":33, "reye":263, "chin":152, "fore":10 }
    def get(i):
        lm = landmarks[i]
        return np.array([lm.x*w, lm.y*h], dtype=np.float32)
    try:
        nose = get(idx["nose"])
        leye = get(idx["leye"])
        reye = get(idx["reye"])
        chin = get(idx["chin"])
        fore = get(idx["fore"])
    except Exception:
        return 0.0, 0.0
    face_w = np.linalg.norm(leye - reye) + 1e-6
    yaw = norm_angle(((nose - (leye+reye)/2.0)[0] / face_w) * 2.0)
    pitch = norm_angle(((nose - (fore+chin)/2.0)[1] / face_w) * 2.0)
    return yaw, pitch

def detect_faces_cv(gray, min_size: int):
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces = face_cascade.detectMultiScale(gray, 1.2, 5, minSize=(min_size, min_size))
    return [{"bbox": (x,y,w,h)} for (x,y,w,h) in faces]

def run_proctor(args):
    init_db()
    session_id = ensure_session(args.session)
    out_snap = Path(__file__).with_name("snapshots")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot access webcam")
        return

    last_face_time = time.time()
    last_event = None
    last_event_time = 0.0

    def log_event(kind: str, detail: str, snapshot=False):
        nonlocal last_event, last_event_time
        now = time.time()
        if last_event == kind and (now - last_event_time) < 3.0:
            return
        last_event, last_event_time = kind, now
        snap_path = None
        if snapshot:
            ret, frame = cap.read()
            if ret:
                snap_path = save_snapshot(frame, out_snap, kind)
        insert_event(session_id, kind, detail, snap_path)
        print(f"[EVENT] {kind} :: {detail} :: snap={bool(snap_path)}")

    try_load_yolo(args.yolo_model)

    if USE_MP:
        fd = mp_face_det.FaceDetection(model_selection=0, min_detection_confidence=0.6)
        fm = mp_face_mesh.FaceMesh(static_image_mode=False, refine_landmarks=True, max_num_faces=5,
                                   min_detection_confidence=0.6, min_tracking_confidence=0.6)
    else:
        fd = None; fm = None

    print("Proctor running. Press 'q' to stop.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = []
        if USE_MP and fd is not None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = fd.process(rgb)
            if res.detections:
                for d in res.detections:
                    bbox = d.location_data.relative_bounding_box
                    x = max(0, int(bbox.xmin * w))
                    y = max(0, int(bbox.ymin * h))
                    bw = max(0, int(bbox.width * w))
                    bh = max(0, int(bbox.height * h))
                    if bw >= args.min_face_size and bh >= args.min_face_size:
                        faces.append({"bbox": (x,y,bw,bh)})
        else:
            faces = detect_faces_cv(gray, args.min_face_size)

        num_faces = len(faces)
        for f in faces:
            x,y,bw,bh = f["bbox"]
            cv2.rectangle(frame, (x,y), (x+bw, y+bh), (0,255,0), 2)

        if num_faces == 0:
            cv2.putText(frame, "NO FACE", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
            if time.time() - last_face_time > args.max_absence_sec:
                log_event("ABSENCE", f"No face > {args.max_absence_sec}s", snapshot=True)
            else:
                log_event("NO_FACE", "No face detected", snapshot=False)
        else:
            last_face_time = time.time()
            if num_faces > 1:
                cv2.putText(frame, f"MULTIPLE FACES: {num_faces}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
                log_event("MULTI_FACE", f"{num_faces} faces detected", snapshot=True)

        if num_faces >= 1:
            if USE_MP and fm is not None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                resm = fm.process(rgb)
                if resm.multi_face_landmarks:
                    lms = resm.multi_face_landmarks[0].landmark
                    yaw, pitch = estimate_head_pose_from_landmarks(lms, (h,w))
                    cv2.putText(frame, f"yaw={yaw:+.2f} pitch={pitch:+.2f}", (10,60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
                    if abs(yaw) > args.away_yaw or abs(pitch) > args.away_pitch:
                        log_event("LOOKING_AWAY", f"yaw={yaw:.2f}, pitch={pitch:.2f}", snapshot=True)

        if args.yolo_model:
            try:
                from ultralytics import YOLO as UY
                global YOLO, USE_YOLO
                if YOLO is None:
                    YOLO = UY(args.yolo_model)
                    USE_YOLO = True
                if USE_YOLO and YOLO is not None:
                    results = YOLO(frame, verbose=False)[0]
                    for b in results.boxes:
                        cls = int(b.cls[0].item())
                        conf = float(b.conf[0].item())
                        if cls == 67 and conf >= args.yolo_conf:
                            x1,y1,x2,y2 = map(int, b.xyxy[0].tolist())
                            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,0,255), 2)
                            cv2.putText(frame, f"PHONE {conf:.2f}", (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
                            log_event("PHONE_DETECTED", f"conf={conf:.2f}", snapshot=True)
            except Exception as e:
                print("[YOLO] disabled:", e)
                USE_YOLO = False

        cv2.putText(frame, f"Session: {args.session}", (10, h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,255,200), 2)

        cv2.imshow("Smart Proctor - Press q to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

def main():
    p = argparse.ArgumentParser(description="Smart Exam Proctor (webcam)")
    p.add_argument("--session", required=True, help="Unique session name (e.g., StudentID-Exam)")
    p.add_argument("--min_face_size", type=int, default=100)
    p.add_argument("--away_yaw", type=float, default=0.25)
    p.add_argument("--away_pitch", type=float, default=0.35)
    p.add_argument("--max_absence_sec", type=int, default=6)
    p.add_argument("--yolo_model", type=str, default=None, help="Path to YOLO model (optional)")
    p.add_argument("--yolo_conf", type=float, default=0.45)
    args = p.parse_args()
    run_proctor(args)

if __name__ == "__main__":
    main()
