"""Build BugNarrator paired dataset (raw_bug -> structured_report) from av9ash/gitbugs.

Reads real-world Firefox and VS Code bug reports from dataset/raw/gitbugs_repo/,
extracts issues that contain genuine structured fields (Steps to Reproduce,
Actual Result, Expected Result, Environment/OS), constructs a canonical 7-field
target report following docs/spec.md, and renders a grounded informal bug
description as the model input.
"""

import csv
import random
import re
import zipfile
from pathlib import Path

import pandas as pd

SEED = 42
TARGET_RAW_COUNT = 4400
MAX_VSCODE = 2000
MAX_FIREFOX = 2400

BASE_DIR = Path(__file__).resolve().parent
REPO_DIR = BASE_DIR / "raw" / "gitbugs_repo"
OUT_CSV = BASE_DIR / "raw_data.csv"

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
HTML_TAG_RE = re.compile(r"<[^>]+>")
CODE_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
STACK_HINT_RE = re.compile(
    r"(Traceback \(most recent|at [a-zA-Z0-9_$.]+\(|Exception in thread|0x[0-9a-fA-F]{6,}|"
    r"SIGSEGV|stack trace|Crash ID:|bp-[0-9a-f-]{10,})",
    re.IGNORECASE,
)


def clean_inline(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = CODE_FENCE_RE.sub(" ", text)
    text = MD_IMAGE_RE.sub(" ", text)
    text = HTML_TAG_RE.sub(" ", text)
    text = URL_RE.sub("the page", text)
    text = re.sub(r"[`*_>#]+", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def is_ascii_clean(text: str) -> bool:
    if not text:
        return False
    non_ascii = sum(1 for c in text if ord(c) > 126 and c != "\n")
    return (non_ascii / max(len(text), 1)) < 0.02


def parse_user_agent(ua: str) -> str:
    if not ua:
        return "Not specified"
    browser = ""
    m_ff = re.search(r"Firefox/(\d+(?:\.\d+)?)", ua)
    if m_ff:
        browser = f"Firefox {m_ff.group(1)}"
    os_name = ""
    if "Windows NT 10.0" in ua:
        os_name = "Windows 10"
    elif "Windows NT 6.1" in ua:
        os_name = "Windows 7"
    elif "Windows" in ua:
        os_name = "Windows"
    elif "Mac OS X" in ua or "Macintosh" in ua:
        os_name = "macOS"
    elif "Android" in ua:
        os_name = "Android"
    elif "Linux" in ua or "X11" in ua:
        os_name = "Linux"

    if browser and os_name:
        return f"{browser} on {os_name}"
    if browser:
        return browser
    if os_name:
        return f"Firefox on {os_name}"
    return "Not specified"


def parse_vscode_env(desc: str) -> str:
    ver_m = re.search(r"VS Code Version:\s*([^\n\r(|]+)", desc, re.IGNORECASE)
    os_m = re.search(r"OS Version:\s*([^\n\r(|]+)", desc, re.IGNORECASE)
    ver = ver_m.group(1).strip()[:24] if ver_m else ""
    os_v = os_m.group(1).strip()[:28] if os_m else ""
    parts = []
    if ver:
        parts.append(f"VS Code {ver}")
    if os_v:
        parts.append(os_v)
    if parts:
        return " on ".join(parts)
    return "VS Code"


def normalize_steps(raw_steps: str) -> list[str]:
    lines = [ln.strip() for ln in raw_steps.split("\n") if ln.strip()]
    cleaned = []
    for ln in lines:
        ln = re.sub(r"^(?:\(?\d+\)?[.):\-]\s*|[-*•]\s*)", "", ln).strip()
        ln = re.sub(r"\s+", " ", ln)
        if len(ln) < 4 or len(ln) > 140:
            continue
        if ln.lower().startswith(("does this issue occur", "please ", "note:")):
            continue
        cleaned.append(ln[0].upper() + ln[1:] if ln else ln)
        if len(cleaned) >= 5:
            break
    return cleaned


def truncate_sentence(text: str, max_len: int = 180) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_len:
        return text
    cut = text[:max_len].rsplit(" ", 1)[0].rstrip(",;:-")
    return cut + "." if not cut.endswith((".", "!", "?")) else cut


def make_informal_bug(
    rng: random.Random,
    title: str,
    steps: list[str],
    actual: str,
    expected: str,
    env: str,
    omit_env: bool,
) -> tuple[str, str]:
    """Generate a natural informal bug description grounded strictly in extracted fields."""
    effective_env = "Not specified" if omit_env else env
    steps_inline = "; then ".join(s.rstrip(".") for s in steps[:3])
    actual_clean = actual.rstrip(".")
    expected_clean = expected.rstrip(".") if expected != "Not specified" else ""
    title_clean = title.rstrip(".")

    openers = [
        "Hey, I ran into a bug:",
        "Seeing an issue here.",
        "Found a problem while testing.",
        "Quick bug report:",
        "Hi team, something is broken.",
        "Running into an annoying bug.",
        "",
    ]
    opener = rng.choice(openers)

    parts = []
    if opener:
        parts.append(opener)

    style = rng.randint(0, 3)
    if style == 0:
        parts.append(f"{title_clean}.")
        if steps_inline:
            parts.append(f"When I {steps_inline[0].lower() + steps_inline[1:]}, {actual_clean[0].lower() + actual_clean[1:]}.")
        else:
            parts.append(f"{actual_clean}.")
        if expected_clean:
            parts.append(f"I expected that {expected_clean[0].lower() + expected_clean[1:]}.")
    elif style == 1:
        if steps_inline:
            parts.append(f"If you {steps_inline[0].lower() + steps_inline[1:]}, this happens: {actual_clean}.")
        else:
            parts.append(f"{title_clean} - {actual_clean}.")
        if expected_clean:
            parts.append(f"Instead, it should be: {expected_clean}.")
    elif style == 2:
        parts.append(f"Problem: {title_clean}.")
        parts.append(f"What happened: {actual_clean}.")
        if steps_inline:
            parts.append(f"How I triggered it: {steps_inline}.")
        if expected_clean:
            parts.append(f"Expected: {expected_clean}.")
    else:
        parts.append(f"{actual_clean}.")
        if steps_inline:
            parts.append(f"I reproduced it by doing this: {steps_inline}.")
        if expected_clean:
            parts.append(f"Normally {expected_clean[0].lower() + expected_clean[1:]}.")

    if effective_env != "Not specified":
        env_templates = [
            f"This happens on {effective_env}.",
            f"Environment: {effective_env}.",
            f"Tested on {effective_env}.",
            f"I'm using {effective_env}.",
        ]
        parts.append(rng.choice(env_templates))

    raw_bug = " ".join(p.strip() for p in parts if p.strip())
    raw_bug = re.sub(r"\s+", " ", raw_bug).strip()
    return raw_bug, effective_env


def format_report(
    title: str,
    description: str,
    steps: list[str],
    expected: str,
    actual: str,
    env: str,
) -> str:
    if steps:
        steps_block = "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1))
    else:
        steps_block = "Not specified"
    return (
        f"Title: {title}\n"
        f"Description: {description}\n"
        f"Steps to Reproduce:\n{steps_block}\n"
        f"Expected Result: {expected}\n"
        f"Actual Result: {actual}\n"
        f"Environment: {env}\n"
        f"Severity: Needs Review"
    )


def extract_firefox_pairs(rng: random.Random) -> list[dict]:
    zpath = REPO_DIR / "firefox" / "Firefox_bugs.csv.zip"
    pairs = []
    with zipfile.ZipFile(zpath) as zf:
        with zf.open("Firefox_bugs.csv") as f:
            df = pd.read_csv(f, low_memory=False)

    pattern = re.compile(
        r"Steps to reproduce:\s*(.*?)\s*Actual results:\s*(.*?)\s*Expected results:\s*(.*)",
        re.IGNORECASE | re.DOTALL,
    )

    for _, row in df.iterrows():
        if len(pairs) >= MAX_FIREFOX:
            break
        desc_raw = row.get("Description", "")
        summary_raw = row.get("Summary", "")
        if not isinstance(desc_raw, str) or not isinstance(summary_raw, str):
            continue
        if STACK_HINT_RE.search(desc_raw):
            continue
        m = pattern.search(desc_raw)
        if not m:
            continue

        ua_m = re.search(r"User Agent:\s*([^\n\r]+)", desc_raw)
        env = parse_user_agent(ua_m.group(1) if ua_m else "")

        title = truncate_sentence(clean_inline(summary_raw), 100).rstrip(".")
        steps = normalize_steps(clean_inline(m.group(1)))
        actual = truncate_sentence(clean_inline(m.group(2)), 170)
        expected = truncate_sentence(clean_inline(m.group(3)), 170)

        if len(title) < 12 or len(actual) < 15 or len(expected) < 12 or len(steps) == 0:
            continue
        if not all(is_ascii_clean(x) for x in [title, actual, expected, " ".join(steps)]):
            continue

        omit_env = rng.random() < 0.20
        raw_bug, effective_env = make_informal_bug(
            rng, title, steps, actual, expected, env, omit_env
        )
        description = truncate_sentence(f"{title}. {actual}", 190)
        report = format_report(title, description, steps, expected, actual, effective_env)

        if len(raw_bug) + len(report) > 900:
            continue

        pairs.append(
            {
                "id": f"firefox_{row.get('Issue id', len(pairs))}",
                "source_project": "firefox",
                "raw_bug": raw_bug,
                "structured_report": report,
            }
        )
    return pairs


def extract_vscode_pairs(rng: random.Random) -> list[dict]:
    zpath = REPO_DIR / "ms_vscode_bugs" / "vscode_bugs.csv.zip"
    pairs = []
    with zipfile.ZipFile(zpath) as zf:
        with zf.open("vscode_bugs.csv") as f:
            df = pd.read_csv(f, low_memory=False)

    steps_re = re.compile(
        r"Steps to Reproduce:\s*(.*?)(?:\n\s*(?:Does this issue occur|Expected|Actual|$))",
        re.IGNORECASE | re.DOTALL,
    )
    exp_re = re.compile(
        r"(?:Expected(?:\s+Result|\s+Behavior|\s+Behaviour)?\s*:)\s*([^\n]+(?:\n[^\n#]+)?)",
        re.IGNORECASE,
    )
    act_re = re.compile(
        r"(?:Actual(?:\s+Result|\s+Behavior|\s+Behaviour)?\s*:)\s*([^\n]+(?:\n[^\n#]+)?)",
        re.IGNORECASE,
    )

    for _, row in df.iterrows():
        if len(pairs) >= MAX_VSCODE:
            break
        desc_raw = row.get("Description", "")
        summary_raw = row.get("Summary", "")
        if not isinstance(desc_raw, str) or not isinstance(summary_raw, str):
            continue
        if STACK_HINT_RE.search(desc_raw):
            continue

        m_steps = steps_re.search(desc_raw)
        if not m_steps:
            continue

        title = truncate_sentence(clean_inline(summary_raw), 100).rstrip(".")
        steps = normalize_steps(clean_inline(m_steps.group(1)))
        if len(title) < 12 or len(steps) < 2:
            continue

        m_exp = exp_re.search(desc_raw)
        m_act = act_re.search(desc_raw)

        actual = truncate_sentence(clean_inline(m_act.group(1)), 170) if m_act else truncate_sentence(title, 150)
        expected = truncate_sentence(clean_inline(m_exp.group(1)), 170) if m_exp else "Not specified"
        env = parse_vscode_env(desc_raw)

        if len(actual) < 12 or not all(is_ascii_clean(x) for x in [title, actual, expected, " ".join(steps)]):
            continue

        omit_env = rng.random() < 0.20
        raw_bug, effective_env = make_informal_bug(
            rng, title, steps, actual, expected, env, omit_env
        )
        description = truncate_sentence(f"{title}. {actual}" if actual.lower() != title.lower() else title, 190)
        report = format_report(title, description, steps, expected, actual, effective_env)

        if len(raw_bug) + len(report) > 900:
            continue

        pairs.append(
            {
                "id": f"vscode_{row.get('Issue id', len(pairs))}",
                "source_project": "ms_vscode_bugs",
                "raw_bug": raw_bug,
                "structured_report": report,
            }
        )
    return pairs


def main():
    rng = random.Random(SEED)
    print("Extracting Firefox pairs from GitBugs...")
    ff_pairs = extract_firefox_pairs(rng)
    print(f"  Extracted {len(ff_pairs)} Firefox pairs.")

    print("Extracting VS Code pairs from GitBugs...")
    vs_pairs = extract_vscode_pairs(rng)
    print(f"  Extracted {len(vs_pairs)} VS Code pairs.")

    all_pairs = ff_pairs + vs_pairs
    rng.shuffle(all_pairs)
    all_pairs = all_pairs[:TARGET_RAW_COUNT]

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["id", "source_project", "raw_bug", "structured_report"]
        )
        writer.writeheader()
        writer.writerows(all_pairs)

    print(f"Saved {len(all_pairs)} raw pairs to {OUT_CSV}")


if __name__ == "__main__":
    main()
