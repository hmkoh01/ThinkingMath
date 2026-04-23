"""
Batch question generator using GeoUni mixing mode.
Generates 10 multiple-choice geometry questions for Y7 Selective School prep.
"""
import os
import sys
import json
import shutil
import re
from io import StringIO
from contextlib import redirect_stdout

# Add GeoUni to path
GEOURI_DIR = os.path.join(os.path.dirname(__file__), "GeoUni")
sys.path.insert(0, GEOURI_DIR)

import torch

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
IMAGE_DIR = os.path.join(OUTPUT_DIR, "images")
os.makedirs(IMAGE_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Knowledge points: (unit_name, prompt)
# ---------------------------------------------------------------------------
KNOWLEDGE_POINTS = [
    # Angle & Position (4 questions)
    (
        "Angle & Position",
        "Draw a diagram, create a question and answer based on the given knowledge point. "
        "Knowledge point: finding unknown angles using properties of parallel lines, transversals, "
        "and corresponding/alternate/co-interior angles. "
        "The question should be multiple choice with 5 options (A to E), "
        "suitable for Year 7 selective school entry exam level in Australia.",
    ),
    (
        "Angle & Position",
        "Draw a diagram, create a question and answer based on the given knowledge point. "
        "Knowledge point: angles on a straight line sum to 180 degrees, angles at a point sum to 360 degrees, "
        "vertically opposite angles are equal. "
        "The question should be multiple choice with 5 options (A to E), "
        "suitable for Year 7 selective school entry exam level in Australia.",
    ),
    (
        "Angle & Position",
        "Draw a diagram, create a question and answer based on the given knowledge point. "
        "Knowledge point: interior and exterior angles of triangles, angle sum of a triangle is 180 degrees. "
        "The question should be multiple choice with 5 options (A to E), "
        "suitable for Year 7 selective school entry exam level in Australia.",
    ),
    (
        "Angle & Position",
        "Draw a diagram, create a question and answer based on the given knowledge point. "
        "Knowledge point: angles in quadrilaterals and polygons, sum of interior angles formula (n-2)×180. "
        "The question should be multiple choice with 5 options (A to E), "
        "suitable for Year 7 selective school entry exam level in Australia.",
    ),
    # Perimeter & Area (3 questions)
    (
        "Perimeter & Area",
        "Draw a diagram, create a question and answer based on the given knowledge point. "
        "Knowledge point: calculating the area of composite shapes made of rectangles and triangles, "
        "with labeled dimensions in centimetres. "
        "The question should be multiple choice with 5 options (A to E), "
        "suitable for Year 7 selective school entry exam level in Australia.",
    ),
    (
        "Perimeter & Area",
        "Draw a diagram, create a question and answer based on the given knowledge point. "
        "Knowledge point: perimeter of composite rectilinear shapes including missing side lengths, "
        "units in metres or centimetres. "
        "The question should be multiple choice with 5 options (A to E), "
        "suitable for Year 7 selective school entry exam level in Australia.",
    ),
    (
        "Perimeter & Area",
        "Draw a diagram, create a question and answer based on the given knowledge point. "
        "Knowledge point: area and perimeter of circles and semicircles using pi, "
        "comparing areas of different shapes with equal perimeters. "
        "The question should be multiple choice with 5 options (A to E), "
        "suitable for Year 7 selective school entry exam level in Australia.",
    ),
    # 2D & 3D Shapes (3 questions)
    (
        "2D & 3D Shapes",
        "Draw a diagram, create a question and answer based on the given knowledge point. "
        "Knowledge point: identifying and counting faces, edges and vertices of 3D shapes "
        "including prisms and pyramids. "
        "The question should be multiple choice with 5 options (A to E), "
        "suitable for Year 7 selective school entry exam level in Australia.",
    ),
    (
        "2D & 3D Shapes",
        "Draw a diagram, create a question and answer based on the given knowledge point. "
        "Knowledge point: properties of similar triangles and congruent shapes, "
        "scale factors and corresponding sides. "
        "The question should be multiple choice with 5 options (A to E), "
        "suitable for Year 7 selective school entry exam level in Australia.",
    ),
    (
        "2D & 3D Shapes",
        "Draw a diagram, create a question and answer based on the given knowledge point. "
        "Knowledge point: nets of 3D shapes (cube, rectangular prism, triangular prism, square pyramid), "
        "surface area from nets. "
        "The question should be multiple choice with 5 options (A to E), "
        "suitable for Year 7 selective school entry exam level in Australia.",
    ),
]


def parse_response(text: str) -> dict:
    """
    Parse GeoUni mixing output into structured question data.

    Actual GeoUni output format:
      Question: <text>
      A: <val>
      B: <val>
      ...
      Reference Answer: <think>...</think><answer>\\boxed{X}</answer>
    """
    result = {"question": "", "options": [], "answer": "", "raw": text}

    # Strip <think> block from the raw text for cleaner display
    clean = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    # Extract answer from \boxed{X} or <answer>X</answer>
    m = re.search(r"\\boxed\{([A-E])\}", text)
    if not m:
        m = re.search(r"<answer>\s*([A-E])\s*</answer>", text, re.IGNORECASE)
    if not m:
        # Fallback: look for "Reference Answer: X" or "Answer: X"
        m = re.search(r"(?:Reference\s+)?Answer[:\s]+([A-E])\b", text, re.IGNORECASE)
    result["answer"] = m.group(1).upper() if m else ""

    # Extract question text (line starting with "Question:")
    q_match = re.search(r"Question:\s*(.+?)(?=\n[A-E][:\)]|\Z)", clean, re.DOTALL | re.IGNORECASE)
    if q_match:
        result["question"] = q_match.group(1).strip()
    else:
        # Fallback: first substantial line
        lines = [l.strip() for l in clean.splitlines() if l.strip()]
        non_option_lines = [l for l in lines if not re.match(r"^[A-E][:\)]\s", l)]
        result["question"] = non_option_lines[0] if non_option_lines else clean[:200]

    # Extract options: lines matching "A: value", "B: value", etc.
    options = []
    for m_opt in re.finditer(r"^([A-E])[:\)]\s*(.+)", clean, re.MULTILINE):
        label = m_opt.group(1).upper()
        val = m_opt.group(2).strip()
        options.append(f"{label}) {val}")
    result["options"] = options

    return result


def run_one_question(model, prompting, vq_model, prompt: str, save_image_path: str, device):
    """
    Run mixing mode for one prompt, capture text output, copy image.
    Returns (text_response, image_saved: bool)
    """
    from simple_infer import run_mixing

    tmp_dir = os.path.join(OUTPUT_DIR, "_tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    tmp_image = os.path.join(tmp_dir, "geouni_mixing_sample.png")

    # Remove stale tmp image
    if os.path.exists(tmp_image):
        os.remove(tmp_image)

    # Capture stdout
    buf = StringIO()
    try:
        with redirect_stdout(buf):
            run_mixing(model, prompting, vq_model, prompt, tmp_dir, device)
        captured = buf.getvalue()
    except Exception as e:
        captured = f"[ERROR] {e}"
        print(f"  run_mixing failed: {e}")

    # Extract response text from captured output
    response = ""
    for line in captured.splitlines():
        if line.startswith("[Mixing] Response:"):
            continue
        if line.startswith("[Mixing] Diagram:"):
            break
        response += line + "\n"
    response = response.strip()

    # Fallback: try to get response from last print block
    if not response:
        parts = captured.split("[Mixing] Response:")
        if len(parts) > 1:
            response = parts[1].split("[Mixing] Diagram:")[0].strip()

    # Copy image
    image_saved = False
    if os.path.exists(tmp_image):
        try:
            shutil.copy2(tmp_image, save_image_path)
            image_saved = True
        except Exception as e:
            print(f"  Image copy failed: {e}")

    return response, image_saved


def run_t2d_fallback(model, prompting, vq_model, prompt: str, save_image_path: str, device):
    """Fallback: generate diagram only using t2d mode."""
    from simple_infer import run_t2d

    tmp_dir = os.path.join(OUTPUT_DIR, "_tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    tmp_image = os.path.join(tmp_dir, "geouni_t2i_sample.png")

    if os.path.exists(tmp_image):
        os.remove(tmp_image)

    try:
        buf = StringIO()
        with redirect_stdout(buf):
            run_t2d(model, prompting, vq_model, prompt, tmp_dir, device)
        if os.path.exists(tmp_image):
            shutil.copy2(tmp_image, save_image_path)
            return True
    except Exception as e:
        print(f"  t2d fallback failed: {e}")

    return False


def main():
    from simple_infer import load_model, load_vq_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    llm_path = "JO-KU/GeoUni-Instruct"
    adapter_path = "JO-KU/GeoUni-Reasoning-Adapter"
    vq_path = "JO-KU/Geo-MAGVIT"

    print("Loading models (this may take a few minutes)...")
    model, tokenizer, prompting = load_model(llm_path, adapter_path, device)
    vq_model = load_vq_model(vq_path, device)
    print("Models loaded.\n")

    questions = []

    for i, (unit, prompt) in enumerate(KNOWLEDGE_POINTS, start=1):
        print(f"[{i:02d}/10] Generating question for unit: {unit}")
        img_path = os.path.join(IMAGE_DIR, f"q{i:02d}.png")

        response, image_saved = run_one_question(
            model, prompting, vq_model, prompt, img_path, device
        )

        # Fallback if mixing produced no image
        if not image_saved:
            print(f"  No image from mixing, trying t2d fallback...")
            image_saved = run_t2d_fallback(
                model, prompting, vq_model, prompt, img_path, device
            )

        parsed = parse_response(response)
        parsed["unit"] = unit
        parsed["number"] = i
        parsed["image"] = img_path if image_saved else None
        parsed["prompt"] = prompt

        questions.append(parsed)
        print(f"  Done. Image: {'saved' if image_saved else 'MISSING'}")
        if parsed["question"]:
            preview = parsed["question"][:100]
            print(f"  Q: {preview}...")
        print()

    # Save test outputs
    units_seen = set()
    for q in questions:
        u = q["unit"].replace(" & ", "_").replace(" ", "_")
        fname = f"test_{u.lower().split('_')[0]}.txt"
        fpath = os.path.join(OUTPUT_DIR, fname)
        if fpath not in units_seen:
            units_seen.add(fpath)
            with open(fpath, "w", encoding="utf-8") as f:
                for qq in questions:
                    if qq["unit"] == q["unit"]:
                        f.write(f"=== Question {qq['number']} ===\n")
                        f.write(qq.get("raw", "") + "\n\n")

    # Save JSON
    json_path = os.path.join(OUTPUT_DIR, "questions.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(questions, f, ensure_ascii=False, indent=2)

    print(f"\nAll done! {len(questions)} questions saved to {json_path}")
    n_images = sum(1 for q in questions if q["image"])
    print(f"Images generated: {n_images}/10")


if __name__ == "__main__":
    main()
