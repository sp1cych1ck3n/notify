from langchain import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import os
import re
import json
from typing import Any
from sympy import latex

YEAR_KEYWORDS: set[str] = {
    "2024",
    "2025",
    "2026",
}

SEMESTER_KEYWORDS: set[str] = {
    "1A",
    "1B",
    "2A",
    "2B",
}

TOPIC_KEYWORDS: dict[str, tuple[str, ...]] = {
    "calculus":(
        "derivatives",
        "integrals",
        "limits",
        "trig",
        "trignometric",
        "series",
        "oridinary differential equations",
        "partial differential equations",
        "differential equations",
        "linear algebra",
        "matrix",
        "matrices"
    ),
    "materials":(
        "crystallography",
        "phase diagrams",
        "mechanical properties",
        "thermal properties",
        "electrical properties",
        "magnetic properties",
        "FCC",
        "BCC",
        "HCP",
        "polymers",
        "ceramics",
        "composites",
        "metals",
        "alloys"
    ),
    "mechanics":(
        "MODs",
        "statics",
        "moment",
        "torque",
        "force",
        "stress",
        "strain",
        "elasticity",
        "plasticity"
    ),
    "dynamics":(
        "kinematics",
        "velocity",
        "acceleration",
        "momentum",
        "energy",
        "work",
        "power",
        "conservation of energy",
        "conservation of momentum",
        "angular momentum",
        "angular"
    ),
    "circuits":(
        "resistors",
        "capacitors",
        "inductors",
        "diodes",
        "transistors",
        "op-amps",
        "Kirchhoff's laws",
        "Ohm's law",
        "AC circuits",
        "DC circuits"
    ),
    "logic":(
        "Boolean algebra",
        "logic gates",
        "combinational logic",
        "sequential logic",
        "flip-flops",
        "multiplexers",
        "demultiplexers"
    ),
    "electromagnetism":(
        "Coulomb's law",
        "electric field",
        "magnetic field",
        "Faraday's law",
        "Maxwell's equations",
        "electromagnetic waves"
    ),
    "programming":(
        "C++",
        "Python",
        "data structures",
        "algorithms",
        "object-oriented programming",
        "functional programming",
        "recursion", "pointers",
        "memory management",
        "complexity",
        "efficiency"
    ),
}

def semanticChunking(note, chunkSize=800, chunkOverLap=200, fixedPageNumber: str | None = None, startIndex: int = 0) -> list[Document]:
    # create the text splitter object with semantic means
    textSplitter = RecursiveCharacterTextSplitter(separators=["\n\n", "\n", " ", ""], chunk_size=chunkSize, chunk_overlap=chunkOverLap)

    # split the note into semantic chunks using the text splitter object
    semanticChunks = textSplitter.split_text(note)
    print(f"Document split into {len(semanticChunks)} semantic chunks.")

    # convert the semantic chunks into a list of Document obejcts with metadata
    reports = []
    currentPage = str(fixedPageNumber) if fixedPageNumber is not None else "unknown"

    for index, chunk in enumerate(semanticChunks):
        noteDoc = Document(
            page_content = chunk,
            metadata = {
                "page_number": currentPage,
            },
        )
        reports.append(noteDoc)

    return reports

def extract_text_from_json(data: Any) -> str:
    """Extract text from the note's JSON file, ensuring that all forms of data are accounted for."""
    
    # recursively
    if isinstance(data, str):
        stripped = data.strip()
        if stripped.startswith("{") or stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
                return extract_text_from_json(parsed)
            except json.JSONDecodeError:
                pass
        return data

    # account for math and formulas
    if hasattr(data, "__module__") and "sympy" in data.__module__:
        return latex(data)
    
    if isinstance(data, list):
        return "\n".join(extract_text_from_json(item) for item in data)
    
    if isinstance(data, dict):
        text = ""
        for key, value in data.items():
            text += f"{key}: {extract_text_from_json(value)}\n"
        return text.strip()
    
    return ""

def main():
    base_dir = "#insert the JSON notes path here"
    output_dir = "#insert the output path here"
    os.makedirs(output_dir, exist_ok=True)

    processed_json_files = 0

    for filepath in os.listdir(base_dir):
        try:
            if not filepath.lower().endswith(".json"):
                continue
            
            input_path = os.path.join(base_dir, filepath)
            if not os.path.isfile(input_path):
                continue

            with open(input_path, "r", encoding="utf-8") as f:
                structured_json = json.load

            source_meta = {
                "note_filename": filepath,
                "note_title": "insert note title",
                "year": "",
                "semester": "",
                "topics": [],
            }

            chunks: list[Document] = []
            source_name_for_metadata = filepath

            pages = structured_json.get("pages") if isinstance(structured_json, dict) else None

            if isinstance(pages, list):
                for page in pages:
                    if isinstance(page, dict):
                        page_num = page.get("page_number", "unknown")
                        page_text = extract_text_from_json(page.get("page_text", ""))
                        if page_text.strip():
                            chunks.extend(semanticChunking(page_text, fixedPageNumber=str(page_num)))
            else:
                full_text = extract_text_from_json(structured_json)
                if full_text.strip():
                    chunks.extend(semanticChunking(full_text))

            output_content = os.path.splittext(filepath)[0]
            output_path = os.path.join(output_dir, f"{output_content}_chunks.json")
            print(f"Finished procsessing {filepath}. created {len(chunks)} chunks.")
            processed_files += 1

            json_data = []
            for i, chunk in enumerate(chunks):
                json_data.append({
                    "chunk_text": chunk.page_content,
                    "metadata": {
                        "page_number": chunk.metadata.get("page_number", ""),
                        "chunk_index": i,
                        "source_filename": source_name_for_metadata,
                        "year": source_meta.get("year", ""),
                        "semester": source_meta.get("semester", ""),
                        "topics": source_meta.get("topics", []),
                    }
                })
            with open(output_path, "w", encoding="utf-8") as output:
                json.dump(json_data, output, ensure_ascii=False, indent=2)
        except json.JSONDecodeError as e:
            print(f"Error decoding JSON from {filepath}: {e}")
        except Exception as e:
            print(f"Unexpected error converting {filepath} to chunks: {e}")
    
    return processed_files

if __name__ == "__main__":
    processed = main()
    output_path = "#insert the output path here"
    if processed == 0:
        print("No JSON files were processed. Please check the input directory.")
    else:
        print(f"Successfully processed {processed} JSON files into semantic chunks. Output saved to {output_path}.")