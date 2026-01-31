import os
import uuid

import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles


app = FastAPI(title="Freeko Image Service (MVP)")

# CORS: allow calls from your frontend (React/Next on localhost:3000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
OUT_DIR = "processed"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

# serve saved images so you can open them in the browser
app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")
app.mount("/processed", StaticFiles(directory=OUT_DIR), name="processed")


def blur_score(img_bgr: np.ndarray) -> float:
    """Higher = sharper, Lower = blurrier."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def brightness_score(img_bgr: np.ndarray) -> float:
    """0-255, higher = brighter."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    return float(np.mean(v))


def center_crop_square(img_bgr: np.ndarray) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    side = min(h, w)
    x1 = (w - side) // 2
    y1 = (h - side) // 2
    return img_bgr[y1:y1 + side, x1:x1 + side]


def apply_clahe(img_bgr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    merged = cv2.merge([l2, a, b])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def sharpen_soft(img_bgr: np.ndarray) -> np.ndarray:
    """Softer sharpen to reduce blocky artifacts."""
    kernel = np.array([[0, -0.5, 0],
                       [-0.5, 3.0, -0.5],
                       [0, -0.5, 0]], dtype=np.float32)
    return cv2.filter2D(img_bgr, -1, kernel)


def process_profile_photo(img_bgr: np.ndarray) -> np.ndarray:
    # MVP pipeline
    img = center_crop_square(img_bgr)
    img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA)
    img = apply_clahe(img)
    img = sharpen_soft(img)  # softer than previous sharpen
    return img


def build_warnings(blur: float, bright: float) -> list[str]:
    warnings = []
    if blur < 80:
        warnings.append("Image looks blurry (low blur_score). Consider uploading a sharper photo.")
    if bright < 70:
        warnings.append("Image looks dark (low brightness). Consider uploading a brighter photo.")
    return warnings


def has_face(img_bgr: np.ndarray) -> bool:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60),
    )
    return len(faces) > 0



@app.get("/")
def health():
    return {"ok": True, "service": "freeko_image_service"}


@app.post("/cv/profile-photo")
async def cv_profile_photo(file: UploadFile = File(...)):
    # 1) Validate content type
    if not file.content_type or not file.content_type.startswith("image/"):
        return JSONResponse(status_code=400, content={"error": "Only image files are allowed."})

    # 2) Validate extension
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in [".jpg", ".jpeg", ".png", ".webp"]:
        return JSONResponse(status_code=400, content={"error": "Supported formats: jpg, jpeg, png, webp"})

    # 3) Read bytes
    data = await file.read()

    # 4) Decode
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return JSONResponse(status_code=400, content={"error": "Failed to decode image."})

    # 5) Face check (HARD RULE)
    if not has_face(img):
        return JSONResponse(
            status_code=400,
            content={"error": "Please upload a photo that clearly shows a human face."},
        )

    # 6) Save raw
    raw_name = f"{uuid.uuid4().hex}{ext}"
    raw_path = os.path.join(UPLOAD_DIR, raw_name)
    with open(raw_path, "wb") as f:
        f.write(data)

    # 7) Metrics
    blur = blur_score(img)
    bright = brightness_score(img)

    # 8) Process + save processed
    out = process_profile_photo(img)
    out_name = f"profile_{uuid.uuid4().hex}.jpg"
    out_path = os.path.join(OUT_DIR, out_name)
    cv2.imwrite(out_path, out, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    # 9) Response (these URLs are relative; frontend should prefix host)
    return {
        "ok": True,
        "raw_url": f"/uploads/{raw_name}",
        "processed_url": f"/processed/{out_name}",
        "blur_score": blur,
        "brightness": bright,
        "warnings": build_warnings(blur, bright),
        "pipeline": ["center_crop_square", "resize_512", "clahe", "sharpen_soft", "face_check"],
    }