"""Streamlit web interface for BugNarratorGPT."""

import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from inference.generate import BugNarratorGenerator, DEFAULT_CHECKPOINT
from training.evaluate import check_format_validity, parse_fields, REQUIRED_HEADERS

st.set_page_config(
    page_title="BugNarrator — GPT Bug Report Generator",
    page_icon="🐞",
    layout="wide",
)

SAMPLE_BUGS = {
    "Custom input": "",
    "Firefox — URL bar suggestions missing": (
        "Hey, I ran into a bug on Firefox 73.0 on Linux. When I type something in the URL bar, "
        "no suggestions or search engines pop down at all. I expected suggestions related to my "
        "typed query to show up."
    ),
    "VS Code — Git refresh not updating history": (
        "Quick bug report: SCM refresh button does not refresh the history graph. If I open a folder "
        "with a git repo, make commits, and click Refresh in Source Control, nothing updates. "
        "Tested on VS Code 1.91 on macOS."
    ),
    "Web App — Login freeze (no environment given)": (
        "When I enter the wrong password on the login page and click Login, the whole page freezes "
        "instead of showing an invalid password message."
    ),
}


@st.cache_resource
def load_generator():
    return BugNarratorGenerator(checkpoint_path=DEFAULT_CHECKPOINT)


st.title("🐞 BugNarrator")
st.caption("Custom PyTorch Decoder-Only GPT (NanoGPT-style) that converts informal bug descriptions into standardized 7-field bug reports.")

with st.sidebar:
    st.header("Generation Settings")
    decoding_mode = st.radio("Decoding Strategy", ["Greedy (deterministic)", "Top-K Sampling"], index=0)
    greedy = decoding_mode.startswith("Greedy")
    temperature = st.slider("Temperature", 0.1, 1.5, 0.7, 0.05, disabled=greedy)
    top_k = st.slider("Top-K", 5, 100, 40, 5, disabled=greedy)
    repetition_penalty = st.slider("Repetition Penalty", 1.0, 1.5, 1.15, 0.05)

    st.subheader("Model Checkpoint")
    if DEFAULT_CHECKPOINT.exists():
        gen = load_generator()
        meta = gen.checkpoint_meta
        tok_label = meta.get("tokenizer_type", "char").upper()
        default_max_tok = 300 if tok_label == "BPE" else 550
        max_new_tokens = st.slider("Max New Tokens", 100, 650, default_max_tok, 25)
        st.success("Checkpoint loaded")
        st.write(f"**Tokenizer:** `{tok_label}` (`vocab={meta['vocab_size']}`)")
        st.write(f"**Parameters:** {meta['params']:,}")
        st.write(f"**Device:** `{gen.device}`")
        if meta.get("epoch") is not None:
            st.write(f"**Best Epoch:** {meta['epoch']}")
        if meta.get("val_loss") is not None:
            st.write(f"**Val Loss:** `{meta['val_loss']:.4f}`")
    else:
        st.error("No checkpoint found at `checkpoints/model.pth`. Run `training/train.py` first.")
        st.stop()

preset = st.selectbox("Load an example bug description:", list(SAMPLE_BUGS.keys()), index=1)
raw_bug = st.text_area(
    "Enter informal bug description:",
    value=SAMPLE_BUGS[preset],
    height=150,
    placeholder="Describe what went wrong in plain language...",
)

if st.button("Generate Structured Bug Report", type="primary"):
    if not raw_bug.strip():
        st.warning("Please enter a bug description first.")
    else:
        with st.spinner("Generating report token by token..."):
            report = gen.generate(
                raw_bug=raw_bug,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                greedy=greedy,
                repetition_penalty=repetition_penalty,
            )

        is_valid = check_format_validity(report)
        col1, col2 = st.columns([3, 2])

        with col1:
            st.subheader("Generated Bug Report")
            if is_valid:
                st.success("Valid 7-field template")
            else:
                st.warning("Partial template")
            st.code(report, language="text")

        with col2:
            st.subheader("Parsed Fields")
            parsed = parse_fields(report)
            for h in REQUIRED_HEADERS:
                label = h.rstrip(":")
                val = parsed.get(h, "—")
                st.markdown(f"**{label}:** {val}")
