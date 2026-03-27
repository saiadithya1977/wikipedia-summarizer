# wikipedia_story_summarizer_streamlit.py
import streamlit as st
import requests
from bs4 import BeautifulSoup
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
import torch


st.set_page_config(page_title="Wikipedia Story Summarizer", layout="wide")


device = 0 if torch.cuda.is_available() else -1
st.write(f"Device set to: {'GPU' if device==0 else 'CPU'}")


def fetch_wikipedia_sections(title):
    url = "https://en.wikipedia.org/w/api.php"
    params = {
        "action": "parse",
        "page": title,
        "prop": "sections|text",
        "format": "json"
    }
    headers = {"User-Agent": "Mozilla/5.0 (compatible; StorySummarizer/1.0)"}
    response = requests.get(url, params=params, headers=headers)
    
    if response.status_code != 200:
        st.error("Error fetching Wikipedia data!")
        return None
    
    data = response.json()
    sections = data["parse"]["sections"]
    page_html = data["parse"]["text"]["*"]
    
    
    soup = BeautifulSoup(page_html, "html.parser")
    text = soup.get_text(separator="\n")
    
   
    section_texts = []
    for sec in sections:
        sec_anchor = sec.get("anchor")
        if sec_anchor:
            
            if sec_anchor in text:
                idx = text.find(sec_anchor)
                section_texts.append(text[idx:])
    
   
    if not section_texts:
        section_texts = [text]
    
    return section_texts

@st.cache_resource(show_spinner=False)
def load_model():
    model_name = "facebook/bart-large-cnn"  
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to("cuda" if device==0 else "cpu")
    summarizer = pipeline("summarization", model=model, tokenizer=tokenizer, device=device)
    return summarizer

summarizer = load_model()


st.title("Wikipedia Story Summarizer")
topic = st.text_input("Enter a topic to summarize from Wikipedia:")

if topic:
    st.write(f"Fetching structured data for **{topic}**...")
    section_texts = fetch_wikipedia_sections(topic)
    
    if section_texts:
        st.subheader("Structured Content Preview (first 1000 chars of each section)")
        for i, sec in enumerate(section_texts[:5]):  
            st.markdown(f"**Section {i+1}:** {sec[:1000]} ...")
        
       
        st.subheader("Story-style Summary")
        full_summary = ""
        for sec in section_texts:
           
            chunks = [sec[i:i+1000] for i in range(0, len(sec), 1000)]
            for chunk in chunks:
                summary_chunk = summarizer(chunk, max_length=150, min_length=50, do_sample=False)[0]["summary_text"]
                full_summary += summary_chunk + " "
        
        st.write(full_summary)
