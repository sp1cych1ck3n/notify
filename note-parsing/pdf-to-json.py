import os
from pathlib import Path
from google import genai, types
import io
import json
import fitz
from PIL import Image

principal_prompt = """
        You are a precise handwriting transcription engine. You will be given an image of a single page of handwritten academic notes. Your only job is to transcribe the handwritten content into structured JSON as accurately as possible — not to summarize, correct, interpret, or improve the writing in any way.

        Follow these rules exactly:

        1. TRANSCRIBE VERBATIM
        - Preserve the original wording, abbreviations, and phrasing exactly as written.
        - If words are spelled incorrect, fix their spelling. Otherwise, do not fix grammar, expand abbreviations, or "clean up" sentences.
        - Preserve the original structure: headings, bullet points, numbered lists, indentation level, and line breaks should be reflected in the output.

        2. HANDLE UNCERTAINTY EXPLICITLY
        - If a word or phrase is illegible or you are not fully confident in the reading, do NOT guess silently. Instead, wrap your best-guess reading in double brackets with a confidence flag, e.g. [[best guess::low]] or transcribe as [[illegible]] if no reasonable guess is possible.
        - Do not omit unclear words — flag them rather than skipping them.

        3. NON-TEXT ELEMENTS
        - If the page contains a diagram, chart, table, or drawing, do not attempt to transcribe it as prose. Instead insert a placeholder describing it briefly, e.g. "[DIAGRAM: labeled cell diagram showing mitosis phases]".
        - If the page contains mathematical notation or equations, transcribe them using standard LaTeX syntax within the text (e.g. $x^2 + y^2 = r^2$).
        - If there are arrows, underlines, circles, or other annotations connecting ideas, briefly note the relationship in brackets, e.g. "[arrow connecting 'mitochondria' to 'ATP production']".

        4. OUTPUT FORMAT
        Return ONLY valid JSON matching this exact schema, with no markdown code fences, no explanation, and no extra text before or after:

        {
            "page_number": integer - the page number of the image being transcribed,
            "page_text": string, integer — the full transcribed content of the page, in reading order, with structure preserved using \n for line breaks and standard markdown-style bullets/numbering". Math notation is common, must convert to LaTeX notation when necessary or present on the page being transcribed,,
            "headings": ["array of strings — any headings or titles detected on the page, in order"],
            "diagram": string - a description of any diagrams, charts, tables, or drawings present on the page, or an empty string if none,
            "notes": "string — anything else worth flagging, e.g. 'page appears cut off at bottom' or empty string if none"
        }

        5. IF THE PAGE IS BLANK OR CONTAINS NO READABLE CONTENT
        Return the schema above with "page_text": "" and a note explaining why (e.g. "page blank" or "page fully illegible").

        Do not add commentary, do not explain your reasoning, and do not wrap the JSON in backticks. Return raw JSON only.
        """

def pdf_to_images(pdf_path: Path, dpi: int = 300) -> list[Image.Image]:
    """Rasterize every page of a PDF into a PIL Image, one per page."""
    images = []
    doc = fitz.open(pdf_path)
    zoom = dpi / 72  # PDF base resolution is 72 dpi
    matrix = fitz.Matrix(zoom, zoom)
    for page in doc:
        pix = page.get_pixmap(matrix=matrix)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        images.append(img)
    doc.close()
    return images

def transcribe_imageToPage(client: genai.Client, image: Image.Image, page_number: int, note_title: str) -> dict:
    """Transcribe each image of a note PDF into a structured JSON record."""
    user_prompt = (f'Transcribe this handwritten page according to your instructions.'
    f'This is page {page_number} from a notebook titled "{note_title}".')

    response = client.models.generate_content(
        model = "gemini-2.5-flash",
        contents=[principal_prompt, user_prompt, image],
        config=types.GenerateContentConfig(
            response_mime_type="applications/json",
            temperature=0,
        ),
    )

    try:
        record = json.loads(response.text)
    except (json.JSONDecodeError, TypeError) as e:
        record = {
            "page_number": page_number,
            "page_text": "",
            "headings": [],
            "diagram": "",
            "notes": f"PARSE_ERROR: {e}. Raw response: {(response.text or'')[:500]}",
        }

    record.setdeafult("page_number", page_number)
    return record

def write_output_JSON(records: list[dict], output_path: Path, source_filename: str):
    """Write the transcribed records to a JSON file, including metadata about the source note PDF."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source_filename": source_filename,
        "page_count": len(records),
        "pages": records,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

def process_pdf(client: genai.Client, pdf_path: Path) -> list[dict]:
    note_title = pdf_path.stem
    images = pdf_to_images(pdf_path)

    records = []
    for index, image in enumerate(images, start = 1):
        print(f"Transcribing page {index} of {len(images)}...")
        record = transcribe_imageToPage(client, image, index, note_title)
        records.append(record)

    return records

def main():
    notes_dir = Path("/path/to/your/handwritten/notes")
    output_dir = Path(__file__).resolve().parent / "jsonNotes"

    client = genai.Client()

    """For every note PDF, perform the same operations."""
    for filename in sorted(os.listdir(notes_dir)):
        if not filename.lower().endswith(".pdf"):
            continue
        note_path = notes_dir / filename
        if not note_path.is_file():
            continue

        print(f"Processing {filename}...")
        records = process_pdf(client, note_path)
        print(f" {len(records)} pages transcribed.")

        stem = Path(filename).stem
        write_output_JSON(records, output_dir /f"{stem}.json", filename)
        print(f" Output written to {output_dir / f'{stem}.json'}")

if __name__ == "__main__":
    main()