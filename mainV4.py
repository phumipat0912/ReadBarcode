import os
import warnings
import threading
import sys
import re
import gc
from concurrent.futures import ThreadPoolExecutor, as_completed

# ==========================================
# 🛑 SYSTEM SETUP & GPU CHECK
# ==========================================
warnings.filterwarnings("ignore")
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import pandas as pd
import requests
import cv2
import numpy as np
from ultralytics import YOLO
from pyzbar.pyzbar import decode
from tqdm import tqdm

# เช็ค GPU
print("🔍 Checking GPU Status...")
if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    print(f"✅ GPU Detected: {gpu_name}")
    print(f"🚀 Activating RTX 3070Ti Optimizations (FP16 Mode)...")
    DEVICE = 0 
    HALF_PRECISION = True 
else:
    print("⚠️ GPU Not detected! Running on CPU (Will be slow).")
    DEVICE = 'cpu'
    HALF_PRECISION = False

# เช็ค EasyOCR
try:
    import easyocr
except ImportError:
    print("❌ กรุณาติดตั้ง EasyOCR: pip install easyocr")
    sys.exit()

# ===========================
# ⚙️ CONFIG
# ===========================
INPUT_FILE = 'AI_Read.xlsx'          
OUTPUT_FILE = 'AI_Read_Result.xlsx'  
SHEET_NAME = 'Sheet1'
URL_COLUMN = 'รูปมิเตอร์รื้อถอน'
RESULT_COLUMN = 'PEA_NO_รูปมิเตอร์รื้อถอน'
MODEL_PATH = 'best.pt'
MAX_WORKERS = 31   
SAVE_INTERVAL = 1000

session = requests.Session()
adapter = requests.adapters.HTTPAdapter(pool_connections=MAX_WORKERS, pool_maxsize=MAX_WORKERS)
session.mount('http://', adapter)
session.mount('https://', adapter)
session.headers.update({'User-Agent': 'Mozilla/5.0'})

model_lock = threading.Lock()

# ===========================
# 🧠 LOAD MODELS
# ===========================
print("⏳ Loading Models...")
reader = easyocr.Reader(['en'], gpu=(DEVICE==0), verbose=False)

try:
    yolo_model = YOLO(MODEL_PATH)
    if DEVICE == 0:
        print("🔥 Warming up GPU...")
        dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
        yolo_model(dummy_img, device=DEVICE, half=HALF_PRECISION, verbose=False)
except Exception as e:
    print(f"❌ Error loading YOLO: {e}")
    sys.exit()

print("✅ Ready! Universal ID Mode (No '68' prefix required).")

# ===========================
# 🛠️ HELPER FUNCTIONS
# ===========================

def download_image(url):
    try:
        if pd.isna(url) or str(url).strip() == "": return None
        resp = session.get(url, timeout=5) 
        if resp.status_code == 200:
            arr = np.frombuffer(resp.content, np.uint8)
            return cv2.imdecode(arr, -1)
    except: pass
    return None

def check_valid_id(text):
    """
    เช็คว่าเป็น ID ที่ถูกต้องหรือไม่?
    เงื่อนไขใหม่: แค่เป็นตัวเลข 9-10 หลักขึ้นไป (เผื่อเลขรุ่นเก่า/ใหม่)
    """
    clean = re.sub(r'\D', '', text)
    # ปรับตรงนี้: ยอมรับความยาว 9 ถึง 12 หลัก (เผื่อบางรุ่นสั้นยาวไม่เท่ากัน)
    if len(clean) >= 9 and len(clean) <= 12:
        return True, clean
    return False, text

def scan_barcode_fast(img):
    try:
        barcodes = decode(img)
        for code in barcodes:
            data = code.data.decode('utf-8')
            is_valid, val = check_valid_id(data)
            if is_valid: return f"{val} (Barcode)"
    except: pass
    return None

def scan_ocr_fast(img, allowlist='0123456789'):
    with model_lock: 
        try:
            result = reader.readtext(img, detail=0, allowlist=allowlist)
        except: return None

    full_text = "".join(result)
    
    # 1. Regex Match: หาตัวเลข 9-12 หลักติดกัน
    match = re.search(r'\d{9,12}', full_text)
    if match: 
        return f"{match.group(0)} (OCR)"

    # 2. Strict Check: ถ้า OCR มาแบบแยกบรรทัด แล้วเอามาต่อกัน
    is_valid, clean = check_valid_id(full_text)
    if is_valid:
        return f"{clean} (OCR)"
        
    return None

def get_ultimate_result_fast(image):
    if image is None: return "Image Error"
    
    res = scan_barcode_fast(image)
    if res: return res

    crops = []
    with model_lock:
        try:
            results = yolo_model(image, conf=0.20, device=DEVICE, half=HALF_PRECISION, verbose=False)
            if results and len(results[0].boxes) > 0:
                for box in results[0].boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    crops.append(image[y1:y2, x1:x2])
        except: pass

    if not crops:
        res = scan_ocr_fast(image)
        return res if res else "Read Failed"

    for crop in crops:
        try:
            padded = cv2.copyMakeBorder(crop, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=[255,255,255])
            res = scan_barcode_fast(padded)
            if res: return res 
        except: pass

        if crop.shape[0] < 50:
            crop = cv2.resize(crop, None, fx=2.0, fy=2.0)
            
        res = scan_ocr_fast(crop)
        if res: return res 

    return "Read Failed"

def process_row(index, url, current_val):
    try:
        # Resume Logic: ถ้ามีเลข 9-12 หลักอยู่แล้ว ถือว่าจบ ข้ามได้เลย
        if isinstance(current_val, str):
            clean_curr = re.sub(r'\D', '', current_val)
            if len(clean_curr) >= 9 and len(clean_curr) <= 12:
                return index, current_val

        img = download_image(url)
        if img is None: return index, "No Image"

        res = get_ultimate_result_fast(img)
        return index, res
    except:
        return index, "Error"

# ===========================
# 🚀 MAIN LOOP
# ===========================
def main():
    if os.path.exists(OUTPUT_FILE):
        print(f"📂 Found existing result file: {OUTPUT_FILE}")
        print("🔄 Resuming from previous session...")
        df = pd.read_excel(OUTPUT_FILE)
    elif os.path.exists(INPUT_FILE):
        print(f"📂 Starting fresh from: {INPUT_FILE}")
        df = pd.read_excel(INPUT_FILE, sheet_name=SHEET_NAME)
    else:
        print(f"❌ File not found! กรุณาตรวจสอบว่ามีไฟล์ {INPUT_FILE} อยู่หรือไม่")
        return

    if RESULT_COLUMN not in df.columns: 
        df[RESULT_COLUMN] = ""
    
    print(f"🚀 Processing {len(df)} images -> Saving to '{OUTPUT_FILE}'")
    
    futures = []
    try:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            for index, row in df.iterrows():
                url = row[URL_COLUMN]
                curr = row[RESULT_COLUMN]
                futures.append(executor.submit(process_row, index, url, curr))
            
            pbar = tqdm(as_completed(futures), total=len(futures), unit="img")
            save_counter = 0
            
            for future in pbar:
                idx, res = future.result()
                df.at[idx, RESULT_COLUMN] = res
                
                # Update Description (ไม่ต้องเช็ค 68 แล้ว)
                if "Read Failed" not in str(res) and "Error" not in str(res):
                    pbar.set_description(f"✅ {res}")
                else:
                    pbar.set_description(f"⚠️ {res}")

                save_counter += 1
                if save_counter >= SAVE_INTERVAL:
                    df.to_excel(OUTPUT_FILE, index=False)
                    save_counter = 0
                    gc.collect() 

    except KeyboardInterrupt:
        print("\n🛑 หยุดการทำงาน! กำลังบันทึกข้อมูล...")
    
    df.to_excel(OUTPUT_FILE, index=False)
    print(f"\n✅ เสร็จสิ้น! ข้อมูลทั้งหมดถูกบันทึกลง: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()