import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
import cv2
import numpy as np
import torch
import argparse
import pathlib
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

try:
    from sources.yolov5.models.yolo import Detect, Model
    from sources.yolov5.models.common import Conv
except ImportError as e:
    print(f"[WARNING] Không thể import YOLOv5 modules: {e}")

PLATE_WEIGHT = "resources/weight/last_plate_hama_sz640.pt"
DIGIT_WEIGHT = "resources/weight/last_digit_s_10012025_sz256.pt"

PLATE_CONF = 0.4
PLATE_IMGSZ = 640
PLATE_CLASSES = [0]

DIGIT_CONF = 0.5
DIGIT_IMGSZ = 256
DIGIT_CLASSES = None

CONF_PLATE_SQUARE = 0.75

PLATE_STYLE = [
    "NNCNNNNN", "NNCNNNNNN", "CCNNNN", "NNCNNNN",
    "NNCCNNNN", "NNNNNCC", "NNNNNCN", "NNNNNCCNN",
    "NNCCNNNNN", "NNCCNNNNNN"
]

PLATE_STYLE_CAR = [
    "NNCNNNN", "NNCNNNNN", "NNCCNNNNN",
    "CCNNNN", "CCNNN", "NNNNNCCNN", "NNCCNNNN"
]

PLATE_STYLE_MOTO = [
    "NNCNNNNN", "NNCNNNNNN", "NNNNNCC",
    "NNCCNNNN", "NNCCNNNNN", "NNCCNNNNNN", "NNNNNCN"
]

DIGIT_CAR = [
    "00", "01", "02", "03", "04", "05", "06", "07",
    "08", "09", "10", "44", "45", "46", "87", "91", "96"
]

STYLE_ALPHA_CAR = ["NNNNN", "NNC", "CNN", "NNCC"]

ALPHA_ARMY = [
    "AA", "AB", "AC", "AD", "AM", "AN", "AT", "AV",
    "BB", "BC", "BH", "BK", "BL", "BP", "BT",
    "CA", "CB", "CC", "CD", "CH", "CM", "CN", "CP", "CT", "CV",
    "HA", "HB", "HC", "HD", "HE", "HH", "HN", "HQ", "HT",
    "KA", "KB", "KC", "KD", "KK", "KP", "KT", "KV",
    "PA", "PG", "PK", "PM", "PQ", "PX", "PP-10", "PP-40", "PP-60",
    "QA", "QB", "QC", "QH", "QM",
    "TA", "TC", "TH", "TK", "TM", "TN", "TT", "VT"
]


def relu(x):
    return max(0, int(x))


def letterbox(im, new_shape=(640, 640), color=(114, 114, 114), auto=True, scaleFill=False, scaleup=True, stride=32):
    shape = im.shape[:2]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scaleup:
        r = min(r, 1.0)
    ratio = r, r
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    if auto:
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)
    elif scaleFill:
        dw, dh = 0.0, 0.0
        new_unpad = (new_shape[1], new_shape[0])
        ratio = new_shape[1] / shape[1], new_shape[0] / shape[0]
    dw /= 2
    dh /= 2
    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return im, ratio, (dw, dh)


def clip_boxes(boxes, shape):
    if isinstance(boxes, torch.Tensor):
        boxes[..., 0].clamp_(0, shape[1])
        boxes[..., 1].clamp_(0, shape[0])
        boxes[..., 2].clamp_(0, shape[1])
        boxes[..., 3].clamp_(0, shape[0])
    else:
        boxes[..., [0, 2]] = boxes[..., [0, 2]].clip(0, shape[1])
        boxes[..., [1, 3]] = boxes[..., [1, 3]].clip(0, shape[0])


def scale_boxes(img1_shape, boxes, img0_shape, ratio_pad=None):
    if ratio_pad is None:
        gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])
        pad = (img1_shape[1] - img0_shape[1] * gain) / 2, (img1_shape[0] - img0_shape[0] * gain) / 2
    else:
        gain = ratio_pad[0][0]
        pad = ratio_pad[1]
    boxes[..., [0, 2]] -= pad[0]
    boxes[..., [1, 3]] -= pad[1]
    boxes[..., :4] /= gain
    clip_boxes(boxes, img0_shape)
    return boxes


def make_divisible(x, divisor):
    if isinstance(divisor, torch.Tensor):
        divisor = int(divisor.max())
    return int(np.ceil(x / divisor) * divisor)


def check_img_size(imgsz, s=32, floor=0):
    if isinstance(imgsz, int):
        new_size = max(make_divisible(imgsz, int(s)), floor)
    else:
        imgsz = list(imgsz)
        new_size = [max(make_divisible(x, int(s)), floor) for x in imgsz]
    if new_size != imgsz:
        print(f'WARNING: --img-size {imgsz} must be multiple of max stride {s}, updating to {new_size}')
    return new_size


def select_device(device=''):
    device = str(device).strip().lower().replace('cuda:', '').replace('none', '')

    if device == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
        print("[INFO] Sử dụng CPU")
        return torch.device('cpu')

    if not torch.cuda.is_available():
        print("[WARNING] Không tìm thấy GPU, tự động chuyển sang CPU")
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
        return torch.device('cpu')

    gpu_id = device if device else '0'
    try:
        assert torch.cuda.device_count() >= len(gpu_id.replace(',', ''))
        selected = torch.device(f'cuda:{gpu_id}')
        print(f"[INFO] Sử dụng GPU: cuda:{gpu_id} ({torch.cuda.get_device_name(int(gpu_id))})")
        return selected
    except Exception as e:
        print(f"[WARNING] Lỗi khi chọn GPU {gpu_id}: {e}, tự động chuyển sang CPU")
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
        return torch.device('cpu')


def non_max_suppression(prediction, conf_thres=0.25, iou_thres=0.45, classes=None, agnostic=False, max_det=300):
    if isinstance(prediction, (list, tuple)):
        prediction = prediction[0]
    device = prediction.device
    bs = prediction.shape[0]
    nc = prediction.shape[2] - 5
    xc = prediction[..., 4] > conf_thres
    max_wh = 7680
    max_nms = 30000
    output = [torch.zeros((0, 6), device=device)] * bs
    for xi, x in enumerate(prediction):
        x = x[xc[xi]]
        if not x.shape[0]:
            continue
        x[:, 5:] *= x[:, 4:5]
        box = xywh2xyxy(x[:, :4])
        conf, j = x[:, 5:].max(1, keepdim=True)
        x = torch.cat((box, conf, j.float()), 1)[conf.view(-1) > conf_thres]
        if classes is not None:
            x = x[(x[:, 5:6] == torch.tensor(classes, device=x.device)).any(1)]
        n = x.shape[0]
        if not n:
            continue
        elif n > max_nms:
            x = x[x[:, 4].argsort(descending=True)[:max_nms]]
        c = x[:, 5:6] * (0 if agnostic else max_wh)
        boxes, scores = x[:, :4] + c, x[:, 4]
        i = torch.ops.torchvision.nms(boxes, scores, iou_thres)
        if i.shape[0] > max_det:
            i = i[:max_det]
        output[xi] = x[i]
    return output


def xywh2xyxy(x):
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[..., 0] = x[..., 0] - x[..., 2] / 2
    y[..., 1] = x[..., 1] - x[..., 3] / 2
    y[..., 2] = x[..., 0] + x[..., 2] / 2
    y[..., 3] = x[..., 1] + x[..., 3] / 2
    return y


def max_size_boundingbox(list_bbox):
    if not len(list_bbox):
        return []
    max_bbox = 0
    id_key = 0
    for i, bbox in enumerate(list_bbox):
        x1, y1, x2, y2 = bbox[:4]
        s = abs((x1 - x2) * (y1 - y2))
        if s > max_bbox:
            max_bbox = s
            id_key = i
    return list_bbox[id_key]


def check_plate(style, plate):
    if len(plate) != len(style):
        return False
    for i in range(len(style)):
        if style[i] == "N":
            if not plate[i].isdigit():
                return False
        elif style[i] == "C":
            if not plate[i].isalpha():
                return False
    return True


def filter_text_digit(plate, list_style):
    for style in list_style:
        if check_plate(style, plate):
            return True
    return False


def check_alpha_digit(plate, list_style_digit, list_style_alpha):
    if len(plate) < 2:
        return True
    ss = plate[:2]
    if ss.isdigit():
        if ss in list_style_digit:
            return False
    if ss.isalpha():
        if ss in list_style_alpha:
            return True
        else:
            return False
    return True


def get_angle(image, bbox):
    cy = image.shape[0] // 2
    l1 = []
    l2 = []
    for e in bbox:
        x1, y1, x2, y2 = e[:4]
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        cby = (y1 + y2) // 2
        if cby < cy:
            l1.append(e)
        else:
            l2.append(e)
    chosen_line = l2 if (len(l1) > 0 and len(l2) > 0) else (l1 if l1 else l2)
    two_point = sorted(chosen_line, key=lambda x: x[0], reverse=True)[:2]
    center_two_point = sorted(
        list(map(lambda x: ((x[0] + x[2]) // 2, (x[1] + x[3]) // 2), two_point)),
        key=lambda x: x[0]
    )
    if len(center_two_point) < 2:
        return 0.0
    vector_1 = [center_two_point[1][0] - center_two_point[0][0], center_two_point[1][1] - center_two_point[0][1]]
    vector_2 = [0, image.shape[1]]
    unit_vector_1 = vector_1 / np.linalg.norm(vector_1)
    unit_vector_2 = vector_2 / np.linalg.norm(vector_2)
    dot_product = np.dot(unit_vector_1, unit_vector_2)
    angle = np.degrees(np.arccos(np.clip(dot_product, -1.0, 1.0)))
    return -abs(angle - 90) if angle > 90 else abs(angle - 90)


def rotate(image, angle):
    (h, w) = image.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(image, M, (w, h))


def check_type_plate(line_1):
    line = ''.join([str(c[4]) for c in line_1]).upper()

    if len(line) < 2:
        return -1

    if "LB" in line or "LD" in line:
        return 1

    if filter_text_digit(line, STYLE_ALPHA_CAR):
        return 1

    ss = line[:2]
    if ss.isdigit() and ss not in DIGIT_CAR:
        return 0

    return 1


def is_square_lp(id_list):
    if not id_list:
        return False
    list_x = []
    length_digit = 0
    for result in id_list:
        x1, _, x2, _, _, _ = result
        list_x.append(x1)
        list_x.append(x2)
        length_digit += (x2 - x1)
    list_x.sort()
    length_plate = list_x[-1] - list_x[0]
    if length_digit == 0:
        return False
    ratio = length_plate / length_digit
    print(f"[DEBUG] is_square_lp ratio: {ratio:.3f} (threshold: {CONF_PLATE_SQUARE})")
    return ratio < CONF_PLATE_SQUARE


def process_square_lp(bboxes):
    if not bboxes:
        return [], -1
    all_y = [box[1] for box in bboxes]
    average_y = sum(all_y) / len(all_y)
    line_1 = sorted([b for b in bboxes if b[1] < average_y], key=lambda x: x[0])
    line_2 = sorted([b for b in bboxes if b[1] >= average_y], key=lambda x: x[0])
    return line_1 + line_2, check_type_plate(line_1)


def infer_type_from_text(plate_text):
    plate_text = plate_text.upper()
    if filter_text_digit(plate_text, PLATE_STYLE_CAR):
        return 1
    if filter_text_digit(plate_text, PLATE_STYLE_MOTO):
        return 0
    return -1


class PlateDetector:
    def __init__(self, weight_path=PLATE_WEIGHT, device=''):
        self.weight_path = weight_path
        self.device = select_device(device)
        self.model = None
        self.names = None
        self.stride = 32
        self.imgsz = PLATE_IMGSZ
        self.conf_thres = PLATE_CONF
        self.iou_thres = 0.45
        self.classes = PLATE_CLASSES
        self.half = False
        self.load_model()

    def load_model(self):
        print(f"[PlateDetector] Loading model from: {self.weight_path}")
        temp = pathlib.PosixPath
        pathlib.PosixPath = pathlib.WindowsPath
        try:
            ckpt = torch.load(self.weight_path, map_location='cpu', weights_only=False)
            self.model = (ckpt.get('ema') or ckpt['model']).to(self.device).float()
            if not hasattr(self.model, 'stride'):
                self.model.stride = torch.tensor([32.])
            if hasattr(self.model, 'names') and isinstance(self.model.names, (list, tuple)):
                self.model.names = dict(enumerate(self.model.names))
            self.model = self.model.fuse().eval() if hasattr(self.model, 'fuse') else self.model.eval()
            self.stride = int(self.model.stride.max())
            self.imgsz = check_img_size(self.imgsz, s=self.stride)
            self.names = self.model.names
            if self.half:
                self.model.half()
            print(f"[PlateDetector] Model loaded. Classes: {self.names}")
        except Exception as e:
            print(f"[PlateDetector] Error: {e}")
            raise
        finally:
            pathlib.PosixPath = temp

    def detect(self, img):
        with torch.no_grad():
            detect_list = []
            img_copy = img.copy()
            img_processed = letterbox(img, new_shape=self.imgsz, stride=self.stride, auto=False)[0]
            img_processed = img_processed[:, :, ::-1].transpose(2, 0, 1)
            img_processed = np.ascontiguousarray(img_processed)
            img_processed = torch.from_numpy(img_processed).to(self.device)
            img_processed = img_processed.half() if self.half else img_processed.float()
            img_processed /= 255.0
            if img_processed.ndimension() == 3:
                img_processed = img_processed[None]
            pred = self.model(img_processed, augment=False)
            pred = non_max_suppression(pred, self.conf_thres, self.iou_thres, self.classes, agnostic=True, max_det=1000)
            for i, det in enumerate(pred):
                if det is not None and len(det):
                    det[:, :4] = scale_boxes(img_processed.shape[2:], det[:, :4], img_copy.shape).round()
                    for *xyxy, conf, cls in reversed(det):
                        x1, y1, x2, y2 = list(map(relu, xyxy))
                        detect_list.append([x1, y1, x2, y2, self.names[int(cls)], float(conf)])
            return detect_list


class DigitRecognizer:
    def __init__(self, weight_path=DIGIT_WEIGHT, device=''):
        self.weight_path = weight_path
        self.device = select_device(device)
        self.model = None
        self.names = None
        self.stride = 32
        self.imgsz = DIGIT_IMGSZ
        self.conf_thres = DIGIT_CONF
        self.iou_thres = 0.45
        self.classes = DIGIT_CLASSES
        self.half = False
        self.load_model()

    def load_model(self):
        print(f"[DigitRecognizer] Loading model from: {self.weight_path}")
        temp = pathlib.PosixPath
        pathlib.PosixPath = pathlib.WindowsPath
        try:
            ckpt = torch.load(self.weight_path, map_location='cpu', weights_only=False)
            self.model = (ckpt.get('ema') or ckpt['model']).to(self.device).float()
            if not hasattr(self.model, 'stride'):
                self.model.stride = torch.tensor([32.])
            if hasattr(self.model, 'names') and isinstance(self.model.names, (list, tuple)):
                self.model.names = dict(enumerate(self.model.names))
            self.model = self.model.fuse().eval() if hasattr(self.model, 'fuse') else self.model.eval()
            self.stride = int(self.model.stride.max())
            self.imgsz = check_img_size(self.imgsz, s=self.stride)
            self.names = self.model.names
            if self.half:
                self.model.half()
            print(f"[DigitRecognizer] Model loaded.")
        except Exception as e:
            print(f"[DigitRecognizer] Error: {e}")
            raise
        finally:
            pathlib.PosixPath = temp

    def detect(self, img):
        with torch.no_grad():
            detect_list = []
            img_copy = img.copy()
            img_processed = letterbox(img, new_shape=self.imgsz, stride=self.stride, auto=False)[0]
            img_processed = img_processed[:, :, ::-1].transpose(2, 0, 1)
            img_processed = np.ascontiguousarray(img_processed)
            img_processed = torch.from_numpy(img_processed).to(self.device)
            img_processed = img_processed.half() if self.half else img_processed.float()
            img_processed /= 255.0
            if img_processed.ndimension() == 3:
                img_processed = img_processed[None]
            pred = self.model(img_processed, augment=False)
            pred = non_max_suppression(pred, self.conf_thres, self.iou_thres, self.classes, agnostic=True, max_det=1000)
            for i, det in enumerate(pred):
                if det is not None and len(det):
                    det[:, :4] = scale_boxes(img_processed.shape[2:], det[:, :4], img_copy.shape).round()
                    for *xyxy, conf, cls in reversed(det):
                        x1, y1, x2, y2 = list(map(relu, xyxy))
                        detect_list.append([x1, y1, x2, y2, self.names[int(cls)], float(conf)])
            return detect_list

    def recognize_digit(self, img_plate):
        try:
            result_cur = self.detect(img_plate)
            angle = get_angle(img_plate, result_cur)
            rot = rotate(img_plate, angle)
            print(f"[DigitRecognizer] Rotation angle: {angle:.2f} degrees")
            result = self.detect(rot)
            if not result:
                return '', -1, 0.0

            if is_square_lp(result_cur):
                re, type_plate = process_square_lp(result)
            else:
                re = sorted(result, key=lambda x: x[0])
                plate_str = ''.join([str(r[4]) for r in re]).upper()
                type_plate = infer_type_from_text(plate_str)

            dig = ''.join([str(r[4]) for r in re]).upper()
            confs = [r[5] for r in re if isinstance(r[5], (int, float))]
            conf_score = float(min(confs)) if confs else 0.0
            return dig, type_plate, conf_score
        except Exception as e:
            print(f"[DigitRecognizer] Error in recognize_digit: {e}")
            return '_unk', -1, 0.0

    def recognize(self, img_plate):
        try:
            dig, type_plate, conf_score = self.recognize_digit(img_plate)
            print(f"[DigitRecognizer] Detected: {dig}, Type: {type_plate}, Confidence: {conf_score:.2f}")

            if filter_text_digit(dig, PLATE_STYLE):
                if check_alpha_digit(dig, DIGIT_CAR, ALPHA_ARMY):
                    if type_plate == -1:
                        type_plate = infer_type_from_text(dig)
                    return dig, type_plate, conf_score, True

            if type_plate == -1:
                type_plate = infer_type_from_text(dig)
            return dig + '_unk', type_plate, conf_score, False
        except Exception as e:
            print(f"[DigitRecognizer] Error in recognize: {e}")
            return '_unk', -1, 0.0, False


class LicensePlateReader:
    def __init__(self, plate_weight=PLATE_WEIGHT, digit_weight=DIGIT_WEIGHT, device=''):
        print("=" * 60)
        print("KHỞI TẠO LICENSE PLATE READER")
        print("=" * 60)
        self.plate_detector = PlateDetector(plate_weight, device)
        self.digit_recognizer = DigitRecognizer(digit_weight, device)
        print("=" * 60)
        print("SẴN SÀNG XỬ LÝ")
        print("=" * 60)

    def process(self, image_path):
        print(f"\n{'='*60}\nXỬ LÝ ẢNH: {image_path}\n{'='*60}")

        if not os.path.exists(image_path):
            print(f"[ERROR] File không tồn tại: {image_path}")
            return {'success': False, 'error': 'File không tồn tại', 'plate_text': '', 'confidence': 0.0, 'plate_type': -1, 'valid': False}

        image = cv2.imread(image_path)
        if image is None:
            print(f"[ERROR] Không thể đọc ảnh: {image_path}")
            return {'success': False, 'error': 'Không thể đọc ảnh', 'plate_text': '', 'confidence': 0.0, 'plate_type': -1, 'valid': False}

        print(f"[INFO] Kích thước: {image.shape}")
        print("\n[STEP 1] Detecting license plate...")
        detections = self.plate_detector.detect(image)
        print(f"[INFO] Tìm thấy {len(detections)} biển số")

        if not detections:
            print("[WARNING] Không tìm thấy biển số!")
            return {'success': False, 'error': 'Không tìm thấy biển số', 'plate_text': '', 'confidence': 0.0, 'plate_type': -1, 'valid': False}

        best = max_size_boundingbox(detections)
        x1, y1, x2, y2 = best[:4]
        plate_conf = best[-1]
        print(f"[INFO] Bbox: [{x1}, {y1}, {x2}, {y2}], conf: {plate_conf:.2f}")

        plate_img = image[y1:y2, x1:x2]

        print("\n[STEP 2] Recognizing characters...")
        plate_text, plate_type, char_conf, valid = self.digit_recognizer.recognize(plate_img)

        type_name = 'Ô tô' if plate_type == 1 else 'Xe máy' if plate_type == 0 else 'Không xác định'

        result = {
            'success': True,
            'plate_text': plate_text,
            'confidence': char_conf,
            'plate_type': plate_type,
            'plate_type_name': type_name,
            'valid': valid,
            'plate_bbox': [x1, y1, x2, y2],
            'plate_image': plate_img
        }

        print(f"\n{'='*60}\nKẾT QUẢ\n{'='*60}")
        print(f"Biển số: {plate_text}")
        print(f"Loại xe: {type_name}")
        print(f"Độ tin cậy: {char_conf:.2f}")
        print(f"Hợp lệ: {'Có' if valid else 'Không'}")
        print(f"{'='*60}\n")
        return result


def interactive_mode():
    print("\n" + "="*60)
    print("CHẾ ĐỘ TƯƠNG TÁC - ĐỌC BIỂN SỐ XE")
    print("="*60)

    reader = LicensePlateReader()

    while True:
        print("\n" + "="*60)
        image_path = input("Đường dẫn ảnh (hoặc 'q' để thoát): ").strip().strip('"').strip("'")
        if image_path.lower() in ['q', 'quit', 'exit']:
            print("\n👋 Tạm biệt!")
            break
        if not image_path:
            continue

        result = reader.process(image_path)
        if result['success']:
            print(f"\n📋 BIỂN SỐ: {result['plate_text']}")
            print(f"🚗 LOẠI XE: {result['plate_type_name']}")
            print(f"📊 ĐỘ TIN CẬY: {result['confidence']:.2%}")
            print(f"✅ HỢP LỆ: {'Có' if result['valid'] else 'Không'}")

            show = input("\nXem ảnh kết quả? (y/n): ").strip().lower()
            if show in ['y', 'yes']:
                image = cv2.imread(image_path)
                if image is not None:
                    x1, y1, x2, y2 = result['plate_bbox']
                    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 3)
                    cv2.putText(image, result['plate_text'], (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                    h, w = image.shape[:2]
                    if h > 800:
                        scale = 800 / h
                        image = cv2.resize(image, (int(w * scale), int(h * scale)))
                    cv2.imshow("Ket qua", image)
                    cv2.imshow("Bien so", result['plate_image'])
                    print("Nhấn phím bất kỳ để đóng...")
                    cv2.waitKey(0)
                    cv2.destroyAllWindows()
        else:
            print(f"\n❌ LỖI: {result.get('error', 'Không xác định')}")


def main():
    parser = argparse.ArgumentParser(description='Đọc biển số xe từ ảnh')
    parser.add_argument('--image', type=str, help='Đường dẫn đến ảnh')
    parser.add_argument('--device', type=str, default='', help='Device: cpu hoặc 0,1,2,3... (default: tự động dùng GPU)')
    parser.add_argument('--output', type=str, default=None, help='Đường dẫn lưu ảnh kết quả')
    parser.add_argument('--show', action='store_true', help='Hiển thị ảnh kết quả')
    parser.add_argument('--interactive', '-i', action='store_true', help='Chế độ tương tác')
    args = parser.parse_args()

    if args.interactive or not args.image:
        interactive_mode()
        return

    reader = LicensePlateReader(device=args.device)
    result = reader.process(args.image)

    if result['success']:
        print(f"\n📋 Biển số: {result['plate_text']}")
        print(f"🚗 Loại xe: {result['plate_type_name']}")
        print(f"📊 Độ tin cậy: {result['confidence']:.2%}")
        print(f"✅ Hợp lệ: {'Có' if result['valid'] else 'Không'}")

    if result['success'] and (args.output or args.show):
        image = cv2.imread(args.image)
        x1, y1, x2, y2 = result['plate_bbox']
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(image, f"{result['plate_text']} ({result['confidence']:.2f})", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        if args.output:
            cv2.imwrite(args.output, image)
            print(f"[INFO] Đã lưu tại: {args.output}")
        if args.show:
            cv2.imshow("Result", image)
            cv2.imshow("Plate", result['plate_image'])
            cv2.waitKey(0)
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()