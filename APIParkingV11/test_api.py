import requests
import cv2
import base64
import os
import time

HOST = "http://127.0.0.1:3636"
os.makedirs("output", exist_ok=True)


# ===================== Utils =====================

def image_to_base64(img):
    _, buffer = cv2.imencode(".jpg", img)
    return base64.b64encode(buffer).decode()


def call_api(endpoint, image_b64):
    url = f"{HOST}{endpoint}"
    try:
        r = requests.post(url, json={"image": image_b64}, timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        print(f"[ERROR] {endpoint}: {e}")
        return None


# ===================== Main Logic =====================

def test_image(path):
    img = cv2.imread(path)
    if img is None:
        print("❌ Không đọc được ảnh!")
        return

    img_draw = img.copy()
    b64 = image_to_base64(img)

    # ---------- 1. Detect CAR ----------
    car_res = call_api("/detect/car", b64)
    car_boxes = car_res.get("boxes", []) if car_res else []

    print("\n[CAR DETECT]")
    print(car_res)

    for i, car in enumerate(car_boxes):
        x1, y1, x2, y2 = map(int, car["bbox"])
        if x2 <= x1 or y2 <= y1:
            continue

        # Crop xe
        car_crop = img[y1:y2, x1:x2]
        if car_crop.size == 0:
            continue

        # ---------- 2. Recognize BRAND from car crop ----------
        car_b64 = image_to_base64(car_crop)
        brand_res = call_api("/recognize/brand", car_b64)

        brand = "unknown"
        brand_conf = 0.0

        if brand_res:
            print(f"\n[BRAND - CAR {i}]")
            print(brand_res)
            brand = brand_res.get("brand", "unknown")
            brand_conf = brand_res.get("confidence", 0)

        # ---------- 3. Draw CAR box + brand ----------
        cv2.rectangle(img_draw, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            img_draw,
            f"{brand} {brand_conf:.2f}",
            (x1, max(25, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

    # ---------- 4. Detect PLATE ----------
    plate_res = call_api("/detect/plate", b64)
    plate_boxes = plate_res.get("plates", []) if plate_res else []

    print("\n[PLATE DETECT]")
    print(plate_res)

    for i, p in enumerate(plate_boxes):
        x1, y1, x2, y2 = map(int, p["bbox"])
        if x2 <= x1 or y2 <= y1:
            continue

        cv2.rectangle(img_draw, (x1, y1), (x2, y2), (0, 0, 255), 2)

        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        crop_b64 = image_to_base64(crop)
        ocr_res = call_api("/ocr/plate", crop_b64)

        if ocr_res:
            print(f"\n[OCR PLATE {i}]")
            print(ocr_res)

            text = ocr_res.get("text", "")
            conf = ocr_res.get("confidence", 0)
            plate_type = ocr_res.get("typePlate", -1)

            cv2.putText(
                img_draw,
                f"{text} | {conf:.2f} | T:{plate_type}",
                (x1, y2 + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
            )

    # ---------- 5. Save result ----------
    out_path = r"D:\FPT\vehicle\API_APP\result.jpg"

    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    cv2.imwrite(out_path, img_draw)


def main():
    while True:
        p = input("Nhập đường dẫn ảnh (enter để thoát): ").strip()
        if not p:
            break
        test_image(p)


if __name__ == "__main__":
    main()
