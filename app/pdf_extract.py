import io
import os
import subprocess
import tempfile
from pathlib import Path

def extract_pdf(raw):
    import pdfplumber
    with pdfplumber.open(io.BytesIO(raw)) as pdf:
        if len(pdf.pages)>250:
            raise ValueError("PDF exceeds page limit")
        sections=[]
        ocr=os.getenv("TESSERACT_EXE")
        scans=0
        for number,page in enumerate(pdf.pages,1):
            label=f"第 {number} 页"
            text=page.extract_text() or ""
            if not text.strip() and ocr and scans<30:
                scans+=1
                with tempfile.TemporaryDirectory() as tmp:
                    image=Path(tmp)/"scan.png"
                    page.to_image(resolution=180).save(image,format="PNG")
                    result=subprocess.run([ocr,str(image),"stdout","-l",os.getenv("OCR_LANG","chi_sim+eng")],
                                          check=True,capture_output=True,timeout=25)
                    text=result.stdout.decode("utf-8")
            sections.append((label,text))
            for i,table in enumerate(page.extract_tables(),1):
                rows=[" | ".join((cell or "").replace("\n"," ") for cell in row) for row in table]
                sections.append((f"{label} · 表 {i}","\n".join(rows)))
        return sections
