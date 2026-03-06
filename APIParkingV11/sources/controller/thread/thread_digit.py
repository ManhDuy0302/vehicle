from ...yolov5.detect import Detection
from ...util.function import filter_text_digit, get_angle, rotate, process_square_lp, is_square_lp, check_alpha_digit
from ...util.common import img_2_base64
from ...config import ROOT
from sources.models.digit_config import digit_config


class ThreadDigit():
    def __init__(self):
        super().__init__()

        self.detect_digit = Detection(dnn=False)
        self.digit_config = digit_config

        self.plate_style = self.digit_config.PLATE_STYLE
        self.plate_style_car = self.digit_config.PLATE_STYLE_CAR
        self.plate_style_moto = self.digit_config.PLATE_STYLE_MOTO
        self.digit_car = self.digit_config.DIGIT_CAR
        self.alpha_car = self.digit_config.ALPHA_ARMY

        self.conf_plate_square = self.digit_config.CONF_PLATE_SQUARE

        self.setup_digit()

    def setup_digit(self):
        weight = f"{ROOT}/{self.digit_config.WEIGHT}"
        print(f"[Digit] weight file: {weight}")
        classes = self.digit_config.CLASSES
        conf = self.digit_config.CONF
        imgsz = self.digit_config.IMGSZ
        device = self.digit_config.DEVICE

        self.detect_digit.setup_model(weight, classes, conf, imgsz, device)
        print('*** Done setup Detect Digit Model ***')
    
    def digit(self, img_plate):
        result_cur = self.detect_digit.detect(img=img_plate)
        angle = get_angle(img_plate, result_cur)
        rot = rotate(img_plate, angle)
        print(angle)
        result = self.detect_digit.detect(img=rot)
        if not len(result):
            return '', -1, img_plate, 0.0
        type_plate = -1
        if is_square_lp(result_cur):
            re, type_plate = process_square_lp(result)
        else:
            re = sorted(result, key=lambda x: x[0])
            type_plate = 1
        dig = ''
        confs = []
        for r in re:
            c = r[4]
            conf_val = r[-1] if len(r) else 0.0
            if not isinstance(conf_val, (int, float)):
                conf_val = 0.0
            confs.append(conf_val)
            dig = dig + str(c)
        conf_score = float(min(confs)) if len(confs) else 0.0
        return dig.upper(), type_plate, img_plate, conf_score

    def reg_digit(self, img_plate):
        try:
            dig, type_plate, img, conf_score = self.digit(img_plate)
            print(dig, "***")
            if filter_text_digit(dig, self.plate_style):
                if check_alpha_digit(dig, self.digit_car, self.alpha_car):
                    return dig, type_plate, img_2_base64(img), conf_score
            return dig+'_unk', type_plate, img_2_base64(img), conf_score
        except Exception as e:
            print("Error code at function: reg_digit in ThreadDigit")
            print(f"Error code: {e}")
            return '_unk', -1, img_2_base64(img_plate), 0.0

