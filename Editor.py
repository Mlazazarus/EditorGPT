import os
import sys
import time
import re
import json
import hashlib
from pathlib import Path
from datetime import datetime
from openai import OpenAI

try:
    from secretsauce import secrets
except:
    print("Please put your openai API Key in a file called secretsauce.py")
    print("This Python file will contain a dict called secrets = {{""OPEN_API_KEY"": [your key]}}")
    exit()

# ------- OpenAI client (SDK v1) -------
os.chdir(os.path.dirname(os.path.abspath(sys.argv[0])))
client = OpenAI(api_key=secrets["OPENAI_API_KEY"])

system_instruction = (
    "You are an expert editor. Apply only objective Chicago Manual of Style rules:\n"
    "– Spell out months; if giving “Month Day, Year,” use commas around the year; if just month + year, omit comma.\n"
    "– Use curly quotes; place punctuation inside.\n"
    "– Use closed em dashes (no spaces); for ranges (times, dates), use en dashes.\n"
    "– Hyphenate compound modifiers before nouns; use en dash when one element is open or contains a hyphen or proper noun.\n"
    "– Always use the Oxford comma.\n"
    "– Spell out numbers <100; use figures + “million/billion” for large numbers. Use “fewer than” for countables, “less than” for mass.\n"
    "– Italicize titles of books/newspapers.\n"
    "– Use lowercase “a.m./p.m.” with periods and a space.\n"
    "– Write decades in full (e.g., 1970s); the ’80s form is allowed.\n"
    "– Use correctly formatted ellipses.\n"
    "– Use correct abbreviations (e.g., “U.S.”, “p.m.”).\n"
    "– Use “percent” not “%” (except in constrained contexts)."
)

DEFAULT_MODEL = "gpt-4o-mini"

# ===== Pricing (edit these if you want $ estimates) =====
# Prices are USD per 1K tokens. Set to None if unknown.
PRICE_TABLE = {
    "gpt-4o-mini": { "input": 0.15, "output": 0.60 },
    "gpt-4o":      { "input": 2.50, "output": 10.00 },
    "o3-mini":     { "input": 1.10, "output": 4.40 },
}

# ===== Behavior toggles =====
# Default whether to show deletions (strikethrough) in highlighted DOCX.
SHOW_DELETIONS_DEFAULT = False

# ===== tiktoken helpers =====
# Ensure PyInstaller bundles tiktoken's encodings
try:
    import tiktoken_ext.openai  # noqa: F401
except Exception:
    pass


def get_encoder(model: str):
    try:
        import tiktoken
    except ImportError as e:
        raise RuntimeError(
            "tiktoken is required for token-aware batching. Install it with: pip install tiktoken"
        ) from e

    # Try model-specific encoding first
    try:
        return tiktoken.encoding_for_model(model)
    except Exception:
        # If the model maps to an unknown encoding (e.g., o200k_base not bundled),
        # try these in order, then settle on cl100k_base.
        for name in ("o200k_base", "cl100k_base"):
            try:
                return tiktoken.get_encoding(name)
            except Exception:
                continue
        # Last resort: raise a clear error
        raise RuntimeError(
            "No suitable tiktoken encoding found (o200k_base/cl100k_base). "
            "Upgrade tiktoken and/or rebuild with PyInstaller --collect-all tiktoken."
        )


def count_tokens(text: str, enc) -> int:
    return len(enc.encode(text))

def batch_sentences(sentences, enc, max_input_tokens: int):
    """Greedy-pack sentences into chunks under max_input_tokens."""
    batches, current, cur_tokens = [], [], 0
    for s in sentences:
        s_tokens = count_tokens(s, enc)
        if s_tokens > max_input_tokens:
            if current:
                batches.append(" ".join(current))
                current, cur_tokens = [], 0
            batches.append(s)  # may exceed, but preserves content
            continue
        # Rough token for separator space
        sep_tokens = 1
        projected = cur_tokens + s_tokens + (sep_tokens if current else 0)
        if projected <= max_input_tokens:
            current.append(s)
            cur_tokens = projected
        else:
            batches.append(" ".join(current))
            current, cur_tokens = [s], s_tokens
    if current:
        batches.append(" ".join(current))
    return batches

# Limit the *prompt* size (system + user). Leave headroom for response.
CHUNK_INPUT_TOKEN_LIMIT = 1000  # adjust if you change model/max_tokens
OUTPUT_TO_INPUT_RATIO = 0.7     # for estimates only; tweak as you like

# ===== Lightweight sentence splitter (no NLTK) =====
_ABBREV = [
    "Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "Sr.", "Jr.", "vs.", "etc.", "e.g.", "i.e.",
    "U.S.", "U.K.", "No.", "Fig.", "Eq.", "Inc.", "Ltd.", "Co.", "Mt.", "St."
]
_PLACEHOLDER = "§§DOT§§"

def split_sentences(text: str):
    """
    Simple sentence splitter:
    - Protect common abbreviations so their periods don't split.
    - Split on [.?!] followed by whitespace + likely sentence start.
    """
    if not text:
        return []
    protected = text
    for ab in _ABBREV:
        protected = protected.replace(ab, ab.replace(".", _PLACEHOLDER))
    parts = re.split(r'(?<=[.!?])\s+(?=(?:[A-Z0-9"“]))', protected)
    return [p.replace(_PLACEHOLDER, ".").strip() for p in parts if p.strip()]

# ===== Paragraph splitting for plain text =====
def split_paragraphs_plain(text: str):
    """
    Split plain text into paragraphs by blank lines (2+ newlines).
    Keeps blank separators as empty items for structure recovery.
    """
    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Split on 2+ newlines
    parts = re.split(r"\n{2,}", text)
    return parts

def join_paragraphs_plain(paras):
    # Rejoin with double newline to preserve original block spacing
    return "\n\n".join(paras)

# ===== Disk cache =====
CACHE_DIR = Path(".editor_cache")
CACHE_DIR.mkdir(exist_ok=True)

def _cache_key(text: str, model: str) -> str:
    # Include model and a version tag in case you change instructions
    version = "v1-sysinst-2025-08-09"
    h = hashlib.sha256()
    h.update(model.encode("utf-8"))
    h.update(b"\x00")
    h.update(version.encode("utf-8"))
    h.update(b"\x00")
    h.update(text.encode("utf-8"))
    return h.hexdigest()

def cache_get(text: str, model: str):
    key = _cache_key(text, model)
    p = CACHE_DIR / f"{key}.txt"
    if p.exists():
        return p.read_text(encoding="utf-8")
    return None

def cache_set(text: str, model: str, edited: str):
    key = _cache_key(text, model)
    p = CACHE_DIR / f"{key}.txt"
    p.write_text(edited, encoding="utf-8")

# ===== OpenAI call (SDK v1) =====
def edit_chunk(chunk_text, model_choice):
    messages = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": chunk_text},
    ]
    resp = client.chat.completions.create(
        model=model_choice,         # e.g., "gpt-4o-mini"
        messages=messages,
        max_tokens=1000,            # headroom for output
        temperature=0,
    )
    return resp.choices[0].message.content.strip()

# ===== Estimation =====
def estimate_cost_for_paragraphs(paragraphs, model, enc):
    """
    Returns a dict with token counts and dollar estimates for the current run,
    considering cache hits (cached items cost 0 in this run).
    """
    total_input_tokens = 0
    cached_input_tokens = 0
    uncached_input_tokens = 0
    est_output_tokens_uncached = 0

    for p in paragraphs:
        if not p.strip():
            continue
        tokens = count_tokens(p, enc)
        total_input_tokens += tokens
        if cache_get(p, model) is not None:
            cached_input_tokens += tokens
        else:
            uncached_input_tokens += tokens
            est_output_tokens_uncached += int(tokens * OUTPUT_TO_INPUT_RATIO)

    price = PRICE_TABLE.get(model, {"input": None, "output": None})
    in_price = price.get("input")
    out_price = price.get("output")

    # Dollar estimate only for uncached tokens this run
    dollars = None
    if in_price is not None and out_price is not None:
        dollars = (uncached_input_tokens / 1000000.0) * in_price + (est_output_tokens_uncached / 1000000.0) * out_price

    return {
        "total_input_tokens": total_input_tokens,
        "cached_input_tokens": cached_input_tokens,
        "uncached_input_tokens": uncached_input_tokens,
        "est_output_tokens_uncached": est_output_tokens_uncached,
        "dollars": dollars,
        "in_price": in_price,
        "out_price": out_price,
    }

# ===== Diff/highlight helpers for DOCX =====
def _tokenize_words_and_spaces(s: str):
    # Preserve whitespace as separate tokens so diffs keep spacing intact
    return re.findall(r'\s+|[^\s]+', s)

def _add_diff_paragraph(doc, original: str, edited: str, highlight_deletes=False):
    """
    Build a paragraph whose runs show the diff between original and edited.
    - Inserted text: highlighted yellow
    - Replaced text: show original (struck-through, not highlighted) followed by replacement (highlighted)
    - Deleted text: shown only if highlight_deletes=True (struck-through, not highlighted)
    """
    from difflib import SequenceMatcher
    from docx.enum.text import WD_COLOR_INDEX

    p = doc.add_paragraph()

    a = _tokenize_words_and_spaces(original or "")
    b = _tokenize_words_and_spaces(edited or "")

    sm = SequenceMatcher(a=a, b=b, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            p.add_run("".join(b[j1:j2]))

        elif tag == "insert":
            ins = p.add_run("".join(b[j1:j2]))
            ins.font.highlight_color = WD_COLOR_INDEX.YELLOW

        elif tag == "replace":
            # 1) show the original as a struck-through deletion
            orig_text = "".join(a[i1:i2])
            if orig_text:
                del_run = p.add_run(orig_text)
                del_run.font.strike = True
                # (intentionally NOT highlighted)

            # 2) then show the replacement highlighted
            rep_run = p.add_run("".join(b[j1:j2]))
            rep_run.font.highlight_color = WD_COLOR_INDEX.YELLOW

        elif tag == "delete":
            if highlight_deletes:
                del_run = p.add_run("".join(a[i1:i2]))
                del_run.font.strike = True
                # (intentionally NOT highlighted)

    return p

# ===== Processors =====
def process_plain_text(full_text, model_choice):
    enc = get_encoder(model_choice)
    paras = split_paragraphs_plain(full_text)

    # Show estimate before doing any work
    est = estimate_cost_for_paragraphs(paras, model_choice, enc)
    print("\n=== Estimate (this run) ===")
    print(f"Model: {model_choice}")
    print(f"Input tokens (total):    {est['total_input_tokens']}")
    print(f"  - cached this run:     {est['cached_input_tokens']}")
    print(f"  - uncached this run:   {est['uncached_input_tokens']}")
    print(f"Est. output tokens (uncached): {est['est_output_tokens_uncached']}")
    if est["dollars"] is not None:
        print(f"Estimated cost (USD): ${est['dollars']:.4f} "
              f"(input ${est['in_price']}/1M, output ${est['out_price']}/1M)")
    else:
        print("Estimated cost (USD): N/A (set PRICE_TABLE for your model)")

    corrected_paras = []
    for idx, p in enumerate(paras, 1):
        if not p.strip():
            corrected_paras.append("")
            continue

        cached = cache_get(p, model_choice)
        if cached is not None:
            corrected_paras.append(cached)
            print(f"Para {idx}/{len(paras)}: cache hit")
            continue

        # Not cached: sentence-batch within this paragraph
        sents = split_sentences(p)
        batches = batch_sentences(sents, enc, CHUNK_INPUT_TOKEN_LIMIT)

        corrected_batches = []
        for b_idx, batch in enumerate(batches, 1):
            corrected = edit_chunk(batch, model_choice)
            corrected_batches.append(corrected)
            print(f"Para {idx}/{len(paras)} - batch {b_idx}/{len(batches)}")
            time.sleep(0.2)

        corrected_p = " ".join(corrected_batches)
        corrected_paras.append(corrected_p)
        cache_set(p, model_choice, corrected_p)  # save to cache

    return join_paragraphs_plain(corrected_paras)

def process_docx(input_file, model_choice, show_deletions=False):
    try:
        from docx import Document  # pip install python-docx
    except ImportError:
        raise RuntimeError(
            "python-docx is required to handle .docx files. Install it with: pip install python-docx"
        )

    enc = get_encoder(model_choice)
    doc_in = Document(input_file)
    input_paras = [p.text for p in doc_in.paragraphs]
    corrected_paras = []

    # Estimate before doing any work
    est = estimate_cost_for_paragraphs(input_paras, model_choice, enc)
    print("\n=== Estimate (this run) ===")
    print(f"Model: {model_choice}")
    print(f"Input tokens (total):    {est['total_input_tokens']}")
    print(f"  - cached this run:     {est['cached_input_tokens']}")
    print(f"  - uncached this run:   {est['uncached_input_tokens']}")
    print(f"Est. output tokens (uncached): {est['est_output_tokens_uncached']}")
    if est["dollars"] is not None:
        print(f"Estimated cost (USD): ${est['dollars']:.4f} "
              f"(input ${est['in_price']}/1k, output ${est['out_price']}/1k)")
    else:
        print("Estimated cost (USD): N/A (set PRICE_TABLE for your model)")

    print(f"\nProcessing {len(input_paras)} paragraphs...")

    for p_idx, p in enumerate(input_paras, 1):
        if not p.strip():
            corrected_paras.append("")  # preserve blank paragraphs
            print(f"Para {p_idx}/{len(input_paras)}: (blank)")
            continue

        cached = cache_get(p, model_choice)
        if cached is not None:
            corrected_paras.append(cached)
            print(f"Para {p_idx}/{len(input_paras)}: cache hit")
            continue

        sents = split_sentences(p)
        batches = batch_sentences(sents, enc, CHUNK_INPUT_TOKEN_LIMIT)

        corrected_batches = []
        for b_idx, batch in enumerate(batches, 1):
            corrected = edit_chunk(batch, model_choice)
            corrected_batches.append(corrected)
            print(f"Para {p_idx}/{len(input_paras)} - batch {b_idx}/{len(batches)}")
            time.sleep(0.2)

        corrected_p = " ".join(corrected_batches)
        corrected_paras.append(corrected_p)
        cache_set(p, model_choice, corrected_p)

    # Build a highlighted doc showing changes vs original
    from docx import Document
    doc_highlight = Document()
    for orig, edited in zip(input_paras, corrected_paras):
        _add_diff_paragraph(doc_highlight, original=orig, edited=edited, highlight_deletes=show_deletions)

    return doc_highlight

# ===== Output name helper =====
def make_output_name(ext: str, suffix: str = "") -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"output_{ts}{suffix}{ext}"

def main(input_file, model_choice=DEFAULT_MODEL, show_deletions=SHOW_DELETIONS_DEFAULT):
    input_ext = os.path.splitext(input_file)[1].lower()

    if input_ext == ".docx":
        out_doc = process_docx(input_file, model_choice, show_deletions=show_deletions)
        out_name = make_output_name(".docx")
        out_doc.save(out_name)
        msg = "Corrected (highlighted"
        if show_deletions:
            msg += ", deletions struck"
        msg += ") document saved to"
        print(f"\nFinished! {msg} {out_name}")
    else:
        with open(input_file, 'r', encoding='utf-8') as f:
            text = f.read()
        corrected_text = process_plain_text(text, model_choice)
        out_name = make_output_name(input_ext or ".txt")
        with open(out_name, 'w', encoding='utf-8') as f:
            f.write(corrected_text)
        print(f"\nFinished! Corrected document saved to {out_name}")

# -------- Interactive CLI helpers --------
def choose_file_interactive(start_dir=None):
    """Simple TUI to choose a file. Lets you navigate into subdirectories."""
    import pathlib
    cwd = pathlib.Path(start_dir or os.getcwd()).resolve()

    while True:
        print("\n==============================")
        print(f"Current directory: {cwd}")
        print("==============================")

        entries = list(cwd.iterdir())
        dirs = sorted([e for e in entries if e.is_dir()])
        files = sorted([e for e in entries if e.is_file()])

        files_prioritized = sorted(
            files,
            key=lambda p: (0 if p.suffix.lower() in (".txt", ".docx") else 1, p.name.lower())
        )

        menu, index_map = [], {}
        parent = cwd.parent if cwd.parent != cwd else None
        if parent:
            menu.append("[0]  ⬆  .. (go up)")
            index_map["0"] = parent

        for i, d in enumerate(dirs, start=1):
            key = str(i)
            menu.append(f"[{key}]  [D] {d.name}/")
            index_map[key] = d

        start_idx = len(dirs) + 1
        for j, f in enumerate(files_prioritized, start=start_idx):
            key = str(j)
            label = f"[F] {f.name}"
            if f.suffix.lower() in (".txt", ".docx"):
                label += "  ←"
            menu.append(f"[{key}]  {label}")
            index_map[key] = f

        if not menu:
            print("(Empty directory)")
        else:
            print("\n".join(menu))

        print("\nActions:")
        print("  • Enter a number to open (dir = enter, file = select)")
        print("  • Type a directory name to enter it")
        print("  • Type '..' to go up")
        print("  • Type 'q' to quit")

        choice = input("\nSelect: ").strip()

        if choice.lower() == "q":
            return None
        if choice == ".." and parent:
            cwd = parent
            continue
        if choice in index_map:
            target = index_map[choice]
            if target.is_dir():
                cwd = target.resolve()
                continue
            else:
                return str(target.resolve())

        typed = (cwd / choice)
        if typed.exists() and typed.is_dir():
            cwd = typed.resolve()
            continue

        print("Invalid selection. Try again.")

    

def choose_model_interactive(default_model=DEFAULT_MODEL):
    print(f"\nModel (press Enter for default): [{default_model}]")
    m = input("Model: ").strip()
    return m or default_model

def choose_show_deletions(default=SHOW_DELETIONS_DEFAULT):
    ans = input(f"Show deletions with strikethrough? [{'Y/n' if default else 'y/N'}] ").strip().lower()
    if not ans:
        return default
    return ans in ("y", "yes")

# -------- Entry point --------
if __name__ == "__main__":
    # Modes:
    #   1) Args: python Editor.py input.txt [model]
    #   2) No args: interactive file picker + optional model prompt
    start_time = time.time()
    try:
        if len(sys.argv) == 2:
            # Non-interactive: default model and default deletions setting
            main(sys.argv[1], DEFAULT_MODEL, show_deletions=SHOW_DELETIONS_DEFAULT)
        elif len(sys.argv) == 3:
            # Non-interactive: user-specified model
            main(sys.argv[1], sys.argv[2], show_deletions=SHOW_DELETIONS_DEFAULT)
        else:
            print("No input provided — launching interactive picker…")
            selected = choose_file_interactive()
            if not selected:
                print("No file selected. Exiting.")
                sys.exit(1)

            ext = os.path.splitext(selected)[1].lower()
            if ext not in (".txt", ".docx"):
                print(f"Note: '{ext}' will be treated as plain text.")

            model = choose_model_interactive(DEFAULT_MODEL)
            show_del = choose_show_deletions(SHOW_DELETIONS_DEFAULT)
            main(selected, model, show_deletions=show_del)
    except KeyboardInterrupt:
        print("\nAborted by user.")
    print(f"This took {round((time.time()-start_time)//60, 2)} minutes")
    sys.exit(1)
