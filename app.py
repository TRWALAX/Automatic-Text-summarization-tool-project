import streamlit as st
import re
from transformers import pipeline, AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("facebook/bart-large-cnn")

with st.spinner("Loading Tool..."):
    if "summarizer" not in st.session_state:
        st.session_state.summarizer = pipeline(
            "summarization",
            model="facebook/bart-large-cnn",
            tokenizer="facebook/bart-large-cnn",
        )

def abstractive(text):
    summary = st.session_state.summarizer(
        text,
        max_length=50,   # allow enough words to form a proper summary
        min_length=20,   # avoid ultra-short garbage
        do_sample=True,
        top_k=50,        # keeps diversity without chaos
        top_p=0.9,       # tight nucleus sampling
        temperature=3.0  # calm, coherent output
    )
    return summary[0]["summary_text"]

def extractive(text):
    summary = st.session_state.summarizer(
        text,
        max_length=50,
        min_length=20,
        do_sample=False, # deterministic for extractive style
        num_beams=4      # beam search for factual, safe summary
    )
    return summary[0]["summary_text"]

def token_chunks(text, tokenizer, max_tokens=150):
    sentences = re.split('(?<=[.!?])\\s+', text)
    chunks = []
    current = ""
    
    for s in sentences:
        s = s.strip()
        if not s:
            continue
        candidate = (current + " " + s).strip() if current else s
        token_count = len(tokenizer.encode(candidate, add_special_tokens=False))
        
        if token_count <= max_tokens:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = s
    if current:
        chunks.append(current)
    return chunks

col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    st.image("QuickTLogo.png", width=250)

st.title("Automatic Text Summarizer")

txt_inp = st.text_area(
    "Enter your text:",
    height=200,
    placeholder="Paste your text here..."
    )

chunks = token_chunks(txt_inp, tokenizer)

choice = st.radio(
    "Select summarization type:",
    ["Abstractive", "Extractive"]
    )

if st.button("Summarize", type="primary"):
    if not txt_inp.strip():
        st.warning("Please enter text to summarize.")
    else:
        with st.spinner("Summarizing..."):
            chunk_tmp = []            
            if choice == "Abstractive":
                for chunk in chunks:
                    summary = abstractive(chunk)
                    chunk_tmp.append(summary)
                        
            elif choice == "Extractive":
                for chunk in chunks:
                    summary = extractive(chunk)
                    chunk_tmp.append(summary)
            
            final_summary = "\n".join(chunk_tmp)
            st.subheader(choice + " Summary:")
            st.info(final_summary)