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
# ⚙️ CONFIG (RTX 3070Ti Edition)
# ===========================
EXCEL_FILE = 'AI_Read.xlsx'
SHEET_NAME = 'Sheet1'
URL_COLUMN = 'รูปมิเตอร์ติดตั้ง'
RESULT_COLUMN = 'PEA_NO_รูปมิเตอร์ติดตั้ง'
MODEL_PATH = 'best.pt'
MAX_WORKERS = 32   # 🚀 32 Threads สำหรับ 32GB RAM
SAVE_INTERVAL = 500 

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
# EasyOCR ลง GPU
reader = easyocr.Reader(['en'], gpu=(DEVICE==0), verbose=False)

try:
    # โหลด YOLO
    yolo_model = YOLO(MODEL_PATH)
    # Warmup GPU
    if DEVICE == 0:
        print("🔥 Warming up GPU...")
        dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
        yolo_model(dummy_img, device=DEVICE, half=HALF_PRECISION, verbose=False)
except Exception as e:
    print(f"❌ Error loading YOLO: {e}")
    sys.exit()

print("✅ Ready! High Performance + Tagging Mode.")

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

def check_pea_pattern(text):
    """เช็ค Pattern 68... 10 หลัก"""
    clean = re.sub(r'\D', '', text)
    if clean.startswith("68") and len(clean) == 10:
        return True, clean
    return False, text

def scan_barcode_fast(img):
    """อ่าน Barcode (พร้อมใส่ Tag)"""
    try:
        barcodes = decode(img)
        for code in barcodes:
            data = code.data.decode('utf-8')
            is_valid, val = check_pea_pattern(data)
            # ✅ คืนค่าพร้อม Tag (Barcode)
            if is_valid: return f"{val} (Barcode)"
    except: pass
    return None

def scan_ocr_fast(img, allowlist='0123456789'):
    """อ่าน OCR (พร้อมใส่ Tag)"""
    with model_lock: 
        try:
            result = reader.readtext(img, detail=0, allowlist=allowlist)
        except: return None

    full_text = "".join(result)
    
    # 1. Regex Match
    match = re.search(r'68\d{8}', full_text)
    if match: 
        # ✅ คืนค่าพร้อม Tag (OCR)
        return f"{match.group(0)} (OCR)"

    # 2. Strict Check
    clean = re.sub(r'\D', '', full_text)
    if clean.startswith("68") and len(clean) == 10:
        return f"{clean} (OCR)"
        
    return None

def get_ultimate_result_fast(image):
    if image is None: return "Image Error"
    
    # ⚡ STEP 1: Barcode ภาพเต็ม
    res = scan_barcode_fast(image)
    if res: return res

    # ⚡ STEP 2: YOLO Detection (GPU)
    crops = []
    with model_lock:
        try:
            # ใช้ FP16 เพื่อความเร็ว
            results = yolo_model(image, conf=0.20, device=DEVICE, half=HALF_PRECISION, verbose=False)
            if results and len(results[0].boxes) > 0:
                for box in results[0].boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    crops.append(image[y1:y2, x1:x2])
        except: pass

    if not crops:
        res = scan_ocr_fast(image)
        return res if res else "Read Failed"

    # ⚡ STEP 3: Process Crops
    for crop in crops:
        # 3.1 Barcode with Padding
        try:
            padded = cv2.copyMakeBorder(crop, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=[255,255,255])
            res = scan_barcode_fast(padded)
            if res: return res 
        except: pass

        # 3.2 OCR with Resize
        if crop.shape[0] < 50:
            crop = cv2.resize(crop, None, fx=2.0, fy=2.0)
            
        res = scan_ocr_fast(crop)
        if res: return res 

    return "Read Failed"

def process_row(index, url, current_val):
    try:
        # ถ้ามีข้อมูลที่ถูกต้องอยู่แล้ว (ขึ้นต้นด้วย 68) ข้ามไปเลย
        if isinstance(current_val, str) and str(current_val).strip().startswith("68"):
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
    if not os.path.exists(EXCEL_FILE):
        print(f"❌ ไม่เจอไฟล์ {EXCEL_FILE}")
        return

    print(f"📂 Reading Excel... ({EXCEL_FILE})")
    df = pd.read_excel(EXCEL_FILE, sheet_name=SHEET_NAME)
    
    if RESULT_COLUMN not in df.columns: 
        df[RESULT_COLUMN] = ""
    
    print(f"🚀 Processing {len(df)} images with {MAX_WORKERS} workers on {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}...")
    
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
                
                # Update Description
                desc = f"✅ {res}" if str(res).startswith("68") else f"⚠️ {res}"
                pbar.set_description(desc)

                save_counter += 1
                if save_counter >= SAVE_INTERVAL:
                    df.to_excel(EXCEL_FILE, index=False)
                    save_counter = 0
                    gc.collect() 

    except KeyboardInterrupt:
        print("\n🛑 หยุดการทำงาน! กำลังบันทึกข้อมูล...")
    
    df.to_excel(EXCEL_FILE, index=False)
    print("\n✅ เสร็จสิ้น! บันทึกข้อมูลเรียบร้อย")

if __name__ == "__main__":
    main()