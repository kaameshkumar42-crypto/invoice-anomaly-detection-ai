import cv2
import pytesseract
import os
import re
import pandas as pd
import glob
import numpy as np

# 1. SETUP TESSERACT
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

def parse_text(raw_text):
    # Match dates like 06/10/2021 or 27 December 2011
    date_pattern = r'(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|[A-Z][a-z]+\s\d{1,2},\s\d{4}|\d{1,2}\s[A-Z][a-z]+\s\d{4})'
    date_match = re.search(date_pattern, raw_text)
    date = date_match.group(0) if date_match else "Unknown"

    # Search for Total or Amount keywords
    amount = 0.0
    # Clean the text to make it easier to search
    clean_text = raw_text.replace('$', '').replace('S$', '').replace('CHF', '')
    
    # Looking for a decimal number after a keyword
    match = re.search(r'(?:TOTAL|AMOUNT|BALANCE)\D*(\d+[\.,]\d{2})', clean_text, re.IGNORECASE)
    if match:
        amount = float(match.group(1).replace(',', ''))
        
    return date, amount

def run_day_2():
    script_dir = os.path.dirname(__file__)
    
    # Identify images in the folder
    invoice_files = glob.glob(os.path.join(script_dir, "*.[jJ][pP]*[gG]")) + \
                    glob.glob(os.path.join(script_dir, "*.png"))

    all_results = []
    print(f"Found {len(invoice_files)} invoices to process.")

    for file_path in invoice_files:
        filename = os.path.basename(file_path)
        image = cv2.imread(file_path)
        
        if image is not None:
            # --- ADVANCED PRE-PROCESSING FOR SMALL IMAGES ---
            # 1. Scale up significantly
            image = cv2.resize(image, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
            
            # 2. Convert to Grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # 3. Increase Contrast (Sharpen)
            kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
            sharpened = cv2.filter2D(gray, -1, kernel)
            
            # 4. Thresholding (Binarization)
            _, binary = cv2.threshold(sharpened, 150, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            # --- OCR ---
            # Using PSM 11 (Sparse text) helps find numbers scattered on a page
            text = pytesseract.image_to_string(binary, config='--psm 11')
            
            inv_date, inv_total = parse_text(text)
            
            # Fallback: If Regex fails, let's just look for the largest number in the text
            if inv_total == 0.0:
                all_nums = re.findall(r'\d+[\.,]\d{2}', text)
                if all_nums:
                    # Take the highest number found, assuming it's the Total
                    inv_total = max([float(x.replace(',', '')) for x in all_nums])

            status = "Valid" if inv_total > 0 else "Manual Check Needed"
            
            all_results.append({
                "File_Name": filename,
                "Date": inv_date,
                "Amount": inv_total,
                "Status": status
            })
            print(f"✅ Processed: {filename} | Amount: {inv_total}")

    df = pd.DataFrame(all_results)
    df.to_csv("invoice_data.csv", index=False)
    print("\n--- DAY 2 COMPLETE ---")
    print(df)

    all_results = []

    print(f"Found {len(invoice_files)} invoices to process.")

    for file_path in invoice_files:
        filename = os.path.basename(file_path)
        image = cv2.imread(file_path)
        
        if image is not None:
            # Step 1: Image Processing
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Step 2: OCR
            text = pytesseract.image_to_string(gray)
            
            # Step 3: Information Extraction (Day 2 Logic)
            inv_date, inv_total = parse_text(text)
            
            # Step 4: Rule-Based Validation (Check for zero amounts)
            status = "Valid" if inv_total > 0 else "Review Required (Zero Amount)"
            
            all_results.append({
                "File_Name": filename,
                "Date": inv_date,
                "Amount": inv_total,
                "Status": status
            })
            print(f"Processed: {filename} | Amount: {inv_total}")

    # Step 5: Save to CSV
    df = pd.DataFrame(all_results)
    df.to_csv("invoice_data.csv", index=False)
    print("\n--- DAY 2 COMPLETE ---")
    print("Results saved to 'invoice_data.csv'")
    print(df)

if __name__ == "__main__":
    run_day_2()