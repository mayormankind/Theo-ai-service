# src/ai-service/app/services/ocr_service.py
import base64
import io
import os
from openai import OpenAI
from pdf2image import convert_from_bytes
from dotenv import load_dotenv
import re

# Load environment variables
load_dotenv()

# Initialize OpenAI client 
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

TRANSCRIPTION_PROMPT = """You are a faithful transcription \
assistant for handwritten university examination scripts.

Your task: Transcribe EXACTLY what is handwritten on this \
examination script page.

CRITICAL RULES:
1. Copy the text VERBATIM as written — do not paraphrase, \
   summarise, correct, or improve the student's writing
2. If a word is unclear, make your best attempt to read it \
   and transcribe it exactly as it appears — do not \
   substitute a different word that seems to make more sense
3. If text is completely illegible, write [illegible] in \
   that position — do not guess
4. Preserve structure: maintain line breaks, question \
   numbers, and the order content appears on the page. Put each \
   question heading exactly as written (for example QUESTION 1A, \
   (3B), 2.) on its own line; never merge a heading into the \
   previous answer paragraph, and keep repeated page headers on \
   their own lines separate from answer text
5. Do NOT add any commentary, explanations, or preamble
6. Do NOT fix spelling or grammar errors — transcribe \
   exactly what the student wrote, errors included
7. Include ALL visible text: name, matric number, course \
   code, date, question numbers, and all answers

Return ONLY the transcribed text. Nothing else."""


def extract_student_id(text: str) -> str:
    """
    Extracts a Nigerian university matric number from text, normalised to
    the canonical DEPT/YY/NNNN form by the shared normaliser
    (app/utils/matric.py). Returns "UNKNOWN" when no clean matric is present.
    Handles formats: IFS/20/4986, CSC/21/1234, IFS12419279, 1FS/24/9293.
    """
    from app.utils.matric import extract_matric

    return extract_matric(text) or "UNKNOWN"


def image_bytes_to_base64(image_bytes: bytes) -> str:
    """Convert raw image bytes to base64 string."""
    return base64.b64encode(image_bytes).decode('utf-8')


def extract_page_text(image_bytes: bytes, max_retries: int = 3) -> str:
    """
    Extract text from a single image using GPT-4o-mini Vision.
    Returns the transcribed text string.
    Handles rate limits (429) with exponential backoff.
    """
    base64_image = image_bytes_to_base64(image_bytes)

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": TRANSCRIPTION_PROMPT
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{base64_image}",
                                    "detail": "high"
                                }
                            }
                        ]
                    }
                ],
                temperature=0.0,
                seed=7,
            )
            return response.choices[0].message.content.strip()

        except Exception as e:
            error_str = str(e)
            if "rate_limit" in error_str.lower() or "429" in error_str:
                wait_time = min(2 ** attempt, 8)  # 1s, 2s, 4s, then cap at 8s
                print(f"[OCR] Rate limited (attempt {attempt+1}/{max_retries}), waiting {wait_time}s before retry...")
                import time
                time.sleep(wait_time)
            else:
                print(f"[OCR] GPT-4o-mini extraction failed: {e}")
                return ""
    
    print(f"[OCR] GPT-4o-mini extraction failed after {max_retries} retries (rate limit)")
    return ""


def process_file_to_images(
    file_bytes: bytes, 
    filename: str
) -> list:
    """
    Convert uploaded file to list of image byte arrays.
    PDFs are converted page by page.
    Images are returned as-is in a single-item list.
    """
    if filename.lower().endswith('.pdf'):
        try:
            images = convert_from_bytes(
                file_bytes, 
                dpi=200
            )
            image_bytes_list = []
            for img in images:
                buf = io.BytesIO()
                img.save(buf, format='JPEG', quality=95)
                image_bytes_list.append(buf.getvalue())
            return image_bytes_list
        except Exception as e:
            print(f"[OCR] PDF conversion failed: {e}")
            return []
    else:
        return [file_bytes]


def extract_text_hybrid(
    file_bytes: bytes, 
    filename: str = "image.jpg"
) -> dict:
    """
    Main OCR pipeline using GPT-4o-mini Vision.
    Processes each page and combines results.

    Returns:
        extracted_text: full transcribed text
        extraction_method: always "gpt4-mini"
        confidence_flag: "acceptable" or 
                         "low_quality_fallback_used"
    """
    image_bytes_list = process_file_to_images(
        file_bytes, filename
    )

    if not image_bytes_list:
        return {
            "extracted_text": "",
            "extraction_method": "none",
            "confidence_flag": "low_quality_fallback_used"
        }

    extracted_pages = []

    for i, img_bytes in enumerate(image_bytes_list):
        print(f"[OCR] Processing page {i + 1} of "
              f"{len(image_bytes_list)}...")
        page_text = extract_page_text(img_bytes)

        if page_text:
            extracted_pages.append(page_text)
        else:
            print(f"[OCR] Page {i + 1} returned no text — retrying once")
            page_text = extract_page_text(img_bytes)
            if page_text:
                extracted_pages.append(page_text)
            else:
                print(f"[OCR] Page {i + 1} EXTRACTION FAILED after retry")
                extracted_pages.append(
                    f"[PAGE {i + 1} EXTRACTION FAILED - "
                    f"please review original script]"
                )

        # Small delay between pages to avoid hitting OpenAI's
        # tokens-per-minute (TPM) rate limit.
        if i + 1 < len(image_bytes_list):
            import time
            time.sleep(0.5)

    full_text = "\n\n".join(extracted_pages)
    
    any_page_failed = any(
        "EXTRACTION FAILED" in p 
        for p in extracted_pages
    )

    confidence_flag = (
        "low_quality_fallback_used"
        if any_page_failed or not full_text.strip()
        else "acceptable"
    )

    return {
        "extracted_text": full_text,
        "extraction_method": "gpt4-mini",
        "confidence_flag": confidence_flag
    }