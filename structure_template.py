"""
structure_template.py
Converts an affidavit / form / certificate PDF into the structured
"template tier" schema from the content-tiering architecture:

    {title, type, applicable_to, required_fields, instructions[], attached_tables[]}

This is a one-time, offline preprocessing step per document, NOT called
per query at runtime - your 100 requests/day Gemini quota is fine as long
as you don't reprocess the same file repeatedly. Results are cached to
disk by file hash, so re-running this script costs zero extra API calls.

Setup:
    uv add pymupdf google-generativeai python-dotenv
    # put GEMINI_API_KEY=your-key-here in a .env file at project root

Usage:
    python structure_template.py affidavit_1.pdf --out affidavit_1.json
"""
import argparse
import json
import os
import hashlib
from pathlib import Path
from typing import cast
import fitz
from dotenv import load_dotenv

load_dotenv()

SCHEMA_PROMPT = """You are structuring one document from the AICTE \
Approval Process Handbook (an affidavit, form, or certificate template) \
into JSON. Read the raw extracted text below and return ONLY valid JSON \
(no markdown fences, no commentary) matching exactly this schema:

{{
  "title": "the document's title as written",
  "type": "affidavit | form | certificate",
  "applicable_to": "who must file/use this, e.g. which institution category",
  "required_fields": ["blank fields the filer must fill in"],
  "instructions": ["pointwise instructions, in original order, as strings"],
  "attached_tables": ["short description of each embedded table, if any"]
}}

Raw extracted text:
---
{text}
---

Return ONLY the JSON object, nothing else.
"""


def extract_raw_text(pdf_path):
    doc = fitz.open(pdf_path)
    text = "\n".join(cast(str, page.get_text()) for page in doc)
    doc.close()
    return text


def _cache_path(pdf_path):
    file_hash = hashlib.md5(Path(pdf_path).read_bytes()).hexdigest()[:10]
    return Path(".gemini_cache") / f"{file_hash}.json"


def structure_document(pdf_path, model_name="gemini-2.0-flash"):
    cache_file = _cache_path(pdf_path)
    cache_file.parent.mkdir(exist_ok=True)
    if cache_file.exists():
        print(f"  (cache hit - no API call spent on {Path(pdf_path).name})")
        return json.loads(cache_file.read_text(encoding="utf-8"))

    import google.generativeai as genai
    genai.configure(api_key=os.environ["GEMINI_API_KEY"])  # type: ignore[reportPrivateImportUsage]
    model = genai.GenerativeModel(model_name)  # type: ignore[reportPrivateImportUsage]

    raw_text = extract_raw_text(pdf_path)
    prompt = SCHEMA_PROMPT.format(text=raw_text)
    response = model.generate_content(prompt)

    raw_output = response.text.strip()
    if raw_output.startswith("```"):
        raw_output = raw_output.strip("`")
        if raw_output.lower().startswith("json"):
            raw_output = raw_output[4:]

    try:
        parsed = json.loads(raw_output)
    except json.JSONDecodeError:
        print("  WARNING: model did not return valid JSON - saving raw output instead.")
        parsed = {"raw_output": raw_output}

    cache_file.write_text(json.dumps(parsed, indent=2, ensure_ascii=False), encoding="utf-8")
    return parsed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf_path")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    result = structure_document(args.pdf_path)
    out_path = args.out or (Path(args.pdf_path).stem + "_structured.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"Wrote structured template to {out_path}")


if __name__ == "__main__":
    main()