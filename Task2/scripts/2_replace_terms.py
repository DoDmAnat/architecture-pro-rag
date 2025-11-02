import json
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "origin_knowledge_base"
DEST_DIR = ROOT / "knowledge_base"
DEST_DIR.mkdir(parents=True, exist_ok=True)
TERMS_FILE = ROOT / "terms_map.json"

def match_case(src: str, target: str) -> str:
    if src.isupper():
        return target.upper()
    if src.islower():
        return target.lower()
    if src.istitle() or all(w[:1].isupper() for w in src.split()):
        return " ".join(t.capitalize() for t in target.split())
    return target

def read_terms() -> Dict[str, str]:
    terms = json.loads(TERMS_FILE.read_text(encoding="utf-8"))
    return dict(sorted(terms.items(), key=lambda kv: len(kv[0]), reverse=True))

def build_matchers(terms: Dict[str, str]) -> List[Tuple[re.Pattern, str]]:
    sep = r"(?:\s|[-–—_/])+"
    compiled = []
    for old, new in terms.items():
        pieces = re.split(r"\s+", old.strip())
        escaped = sep.join(re.escape(p) for p in pieces if p)
        regex = re.compile(rf"(?<!\w)({escaped})(?:['’]s)?(?!\w)", flags=re.IGNORECASE)
        compiled.append((regex, new))
    return compiled

def rename_file_stem(stem: str, matchers: List[Tuple[re.Pattern, str]]) -> str:
    updated = stem
    for rx, repl in matchers:
        updated = rx.sub(lambda m: match_case(m.group(1), repl), updated)
    return updated

def replace_in_text(text: str, matchers: List[Tuple[re.Pattern, str]]) -> str:
    result = text
    for rx, repl in matchers:
        result = rx.sub(lambda m: match_case(m.group(1), repl), result)
    return result

def normalize_filename(name: str) -> str:
    name = unicodedata.normalize("NFKD", name)
    name = "".join(ch for ch in name if ord(ch) < 128)
    name = re.sub(r"[^A-Za-z0-9\-_.]+", "_", name)
    name = re.sub(r"_+", "_", name).strip("_")
    return name[:120]

PLURALS = [
    (re.compile(r"\bstormtroopers\b", re.IGNORECASE), "void troopers"),
    (re.compile(r"\bvoid\s+troopers\b", re.IGNORECASE), "void troopers"),
    (re.compile(r"\bjedi\b", re.IGNORECASE), "lumen order"),
]

def handle_special_cases(text: str) -> str:
    out = text
    for rx, repl in PLURALS:
        out = rx.sub(lambda m: match_case(m.group(0), repl), out)
    return out

def main():
    terms = read_terms()
    matchers = build_matchers(terms)

    processed = 0
    for file in SRC_DIR.glob("*.txt"):
        text = file.read_text(encoding="utf-8", errors="ignore")
        transformed = replace_in_text(text, matchers)
        transformed = handle_special_cases(transformed)
        new_name_base = rename_file_stem(file.stem, matchers)
        safe_name = normalize_filename(new_name_base) + ".txt"
        (DEST_DIR / safe_name).write_text(transformed, encoding="utf-8")
        processed += 1

    print(f"[OK]")

if __name__ == "__main__":
    main()
