# =============================
# Enhanced Wikipedia Chatbot
# =============================

import streamlit as st
import requests
import re
import torch
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
import unicodedata

# -----------------------------
# Page configuration
# -----------------------------
st.set_page_config(page_title="Wikipedia Chatbot", layout="wide")

# -----------------------------
# Helper Functions
# -----------------------------

@st.cache_resource
def load_summarizer():
    """
    Load summarization model on GPU with proper configuration
    """
    model_name = "facebook/bart-large-cnn"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    
    # Setup device
    device = 0 if torch.cuda.is_available() else -1
    if device == 0:
        model = model.to('cuda')
        st.success(f"✅ Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        st.warning("⚠️ GPU not detected. Using CPU (slower)")
    
    summarizer = pipeline(
        "summarization", 
        model=model, 
        tokenizer=tokenizer, 
        device=device
    )
    
    return summarizer, tokenizer


def search_wikipedia_titles(query, limit=5):
    """
    Search for Wikipedia page titles using prefix search
    """
    url = "https://en.wikipedia.org/w/api.php"
    params = {
        "action": "opensearch",
        "search": query,
        "limit": limit,
        "namespace": 0,
        "format": "json"
    }
    headers = {"User-Agent": "WikiChatBot/2.0"}
    
    try:
        response = requests.get(url, params=params, headers=headers, timeout=10)
        response.raise_for_status()
        data = response.json()
        return data[1] if len(data) > 1 else []
    except Exception as e:
        st.error(f"Search error: {e}")
        return []


def fetch_wikipedia_sections(title):
    """
    Fetch structured sections using parse API with wikitext
    """
    url = "https://en.wikipedia.org/w/api.php"
    
    # Get page sections list
    params = {
        "action": "parse",
        "page": title,
        "prop": "sections|wikitext",
        "format": "json"
    }
    headers = {"User-Agent": "WikiChatBot/2.0"}
    
    try:
        response = requests.get(url, params=params, headers=headers, timeout=15)
        response.raise_for_status()
        data = response.json()
        
        if "parse" not in data:
            return None
        
        parse_data = data["parse"]
        sections = parse_data.get("sections", [])
        wikitext = parse_data.get("wikitext", {}).get("*", "")
        
        return {
            "title": parse_data.get("title"),
            "sections": sections,
            "wikitext": wikitext
        }
    except Exception as e:
        st.error(f"Error fetching page: {e}")
        return None


def clean_wikitext(text):
    """
    Clean wikitext markup to plain text
    """
    if not text:
        return ""
    
    # Remove templates {{...}}
    text = re.sub(r'\{\{[^}]*\}\}', '', text)
    
    # Remove file/image links [[File:...]] or [[Image:...]]
    text = re.sub(r'\[\[(File|Image):[^\]]*\]\]', '', text, flags=re.IGNORECASE)
    
    # Convert wiki links [[Link|Text]] to Text, [[Link]] to Link
    text = re.sub(r'\[\[(?:[^|\]]*\|)?([^\]]+)\]\]', r'\1', text)
    
    # Remove external links [http://... text]
    text = re.sub(r'\[http[^\]]*\]', '', text)
    
    # Remove citations <ref>...</ref>
    text = re.sub(r'<ref[^>]*>.*?</ref>', '', text, flags=re.DOTALL)
    text = re.sub(r'<ref[^>]*\/>', '', text)
    
    # Remove HTML comments <!-- ... -->
    text = re.sub(r'<!--.*?-->', '', text, flags=re.DOTALL)
    
    # Remove bold and italic markup
    text = re.sub(r"'''([^']+)'''", r'\1', text)
    text = re.sub(r"''([^']+)''", r'\1', text)
    
    # Remove section markers
    text = re.sub(r'==+\s*[^=]+\s*==+', '', text)
    
    # Remove citations [1], [2]
    text = re.sub(r'\[[\d\s,]+\]', '', text)
    
    # Clean whitespace
    text = re.sub(r'\n\s*\n', '\n', text)
    text = re.sub(r'\s+', ' ', text)
    
    # Normalize unicode
    text = unicodedata.normalize('NFKD', text)
    
    return text.strip()


def extract_section_content(wikitext, section_index, next_section_index=None):
    """
    Extract content for a specific section from wikitext
    """
    lines = wikitext.split('\n')
    
    # Find section markers
    section_start = None
    section_end = len(lines)
    
    current_section = 0
    for i, line in enumerate(lines):
        if re.match(r'^==+[^=]', line):  # Section header
            current_section += 1
            if current_section == section_index:
                section_start = i + 1
            elif section_start is not None and (next_section_index is None or current_section == next_section_index):
                section_end = i
                break
    
    if section_start is None:
        return ""
    
    section_lines = lines[section_start:section_end]
    section_text = '\n'.join(section_lines)
    
    return clean_wikitext(section_text)


def parse_sections_structured(page_data):
    """
    Parse sections from structured data
    """
    sections = page_data.get("sections", [])
    wikitext = page_data.get("wikitext", "")
    
    # Skip sections
    skip_sections = {
        'see also', 'references', 'external links', 'bibliography',
        'further reading', 'notes', 'citations', 'sources', 'gallery',
        'footnotes', 'works cited', 'navigation', 'categories', 'notes and references'
    }
    
    structured_sections = []
    
    # Get lead/intro section (before first heading)
    lead_lines = []
    for line in wikitext.split('\n'):
        if re.match(r'^==+[^=]', line):
            break
        lead_lines.append(line)
    
    lead_text = clean_wikitext('\n'.join(lead_lines))
    if len(lead_text) > 150:
        structured_sections.append({
            'title': 'Introduction',
            'level': 1,
            'content': lead_text,
            'word_count': len(lead_text.split())
        })
    
    # Process each section
    for i, section in enumerate(sections):
        section_title = section.get('line', '').strip()
        section_level = int(section.get('toclevel', 1))
        section_index = int(section.get('index', 0))
        
        # Skip meta sections
        if section_title.lower() in skip_sections:
            continue
        
        # Get next section index for boundary
        next_index = sections[i + 1]['index'] if i + 1 < len(sections) else None
        
        # Extract content
        content = extract_section_content(wikitext, section_index, next_index)
        
        if len(content) > 150:  # Minimum content threshold
            structured_sections.append({
                'title': section_title,
                'level': section_level,
                'content': content,
                'word_count': len(content.split())
            })
    
    return structured_sections


def smart_chunk_text(text, tokenizer, max_tokens=900):
    """
    Smart chunking with proper token counting
    """
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks = []
    current_chunk = []
    current_tokens = 0
    
    for sentence in sentences:
        # Count tokens properly
        sentence_tokens = len(tokenizer.encode(sentence, add_special_tokens=False))
        
        if current_tokens + sentence_tokens > max_tokens:
            if current_chunk:
                chunks.append(' '.join(current_chunk))
                current_chunk = [sentence]
                current_tokens = sentence_tokens
        else:
            current_chunk.append(sentence)
            current_tokens += sentence_tokens
    
    if current_chunk:
        chunks.append(' '.join(current_chunk))
    
    return chunks


def summarize_with_safety(text, summarizer, tokenizer, max_length=130, min_length=30):
    """
    Safe summarization with token limit checking
    """
    try:
        # Check input length
        tokens = tokenizer.encode(text, truncation=True, max_length=1024)
        
        if len(tokens) < 50:  # Too short to summarize
            return text
        
        # Summarize with proper parameters
        summary = summarizer(
            text,
            max_length=max_length,
            min_length=min_length,
            do_sample=False,
            truncation=True,
            clean_up_tokenization_spaces=True
        )
        
        return summary[0]['summary_text']
    
    except Exception as e:
        st.warning(f"Summarization failed: {str(e)[:100]}")
        return None


def summarize_intelligently(sections, summarizer, tokenizer, max_summary_ratio=0.3):
    """
    Intelligent summarization with error handling
    """
    summaries = []
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for idx, section in enumerate(sections):
        status_text.text(f"Processing: {section['title']} ({idx+1}/{len(sections)})")
        
        content = section['content']
        word_count = section['word_count']
        
        # Skip very short sections
        if word_count < 50:
            continue
        
        # Calculate target length
        target_length = max(50, min(130, int(word_count * max_summary_ratio)))
        
        # Chunk text safely
        chunks = smart_chunk_text(content, tokenizer, max_tokens=900)
        
        section_summary = []
        for chunk in chunks:
            if len(chunk.split()) < 20:
                continue
            
            summary_text = summarize_with_safety(
                chunk, 
                summarizer, 
                tokenizer,
                max_length=target_length,
                min_length=max(30, target_length // 3)
            )
            
            if summary_text:
                section_summary.append(summary_text)
        
        if section_summary:
            summaries.append({
                'title': section['title'],
                'level': section['level'],
                'summary': ' '.join(section_summary),
                'original_words': word_count
            })
        
        progress_bar.progress((idx + 1) / len(sections))
    
    progress_bar.empty()
    status_text.empty()
    
    return summaries


def generate_qa_response(question, summaries, topic_name):
    """
    Generate contextual response based on summaries
    """
    question_lower = question.lower()
    question_words = set(re.findall(r'\w+', question_lower))
    
    scored_sections = []
    for summary in summaries:
        title_lower = summary['title'].lower()
        content_lower = summary['summary'].lower()
        
        title_words = set(re.findall(r'\w+', title_lower))
        content_words = set(re.findall(r'\w+', content_lower))
        
        title_overlap = len(question_words & title_words)
        content_overlap = len(question_words & content_words)
        
        score = title_overlap * 3 + content_overlap
        
        if score > 0:
            scored_sections.append((score, summary))
    
    scored_sections.sort(reverse=True, key=lambda x: x[0])
    
    if scored_sections:
        relevant_sections = [s[1] for s in scored_sections[:2]]
    else:
        relevant_sections = summaries[:2]
    
    return relevant_sections


# -----------------------------
# Streamlit UI
# -----------------------------
st.title("🤖 Wikipedia Knowledge Chatbot")
st.markdown("Ask me anything about Wikipedia topics!")

# Initialize session state
if 'summaries' not in st.session_state:
    st.session_state.summaries = None
if 'current_topic' not in st.session_state:
    st.session_state.current_topic = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

# Sidebar
with st.sidebar:
    st.header("📚 Topic Search")
    search_query = st.text_input("Search Wikipedia:", placeholder="e.g., Ramayana, Python")
    
    if search_query:
        with st.spinner("Searching..."):
            titles = search_wikipedia_titles(search_query, limit=5)
        
        if titles:
            st.write("**Found topics:**")
            selected_title = st.radio("Select a topic:", titles, key="title_radio")
            
            if st.button("Load Topic", key="load_btn"):
                with st.spinner(f"Fetching '{selected_title}'..."):
                    page_data = fetch_wikipedia_sections(selected_title)
                    
                    if page_data:
                        sections = parse_sections_structured(page_data)
                        
                        if sections:
                            st.info(f"📄 Found {len(sections)} sections ({sum(s['word_count'] for s in sections):,} words)")
                            
                            summarizer, tokenizer = load_summarizer()
                            
                            st.info("🔄 Summarizing with GPU...")
                            summaries = summarize_intelligently(sections, summarizer, tokenizer)
                            
                            if summaries:
                                st.session_state.summaries = summaries
                                st.session_state.current_topic = selected_title
                                st.session_state.chat_history = []
                                st.success(f"✅ Created {len(summaries)} summaries!")
                            else:
                                st.error("Failed to generate summaries")
                        else:
                            st.warning("No content sections found")
                    else:
                        st.error("Failed to fetch article")
        else:
            st.info("No results found")

# Main chat interface
if st.session_state.current_topic:
    st.info(f"📖 Current topic: **{st.session_state.current_topic}**")
    
    for chat in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(chat['question'])
        with st.chat_message("assistant"):
            st.write(chat['answer'])
    
    user_question = st.chat_input("Ask a question...")
    
    if user_question:
        st.session_state.chat_history.append({'question': user_question, 'answer': ''})
        
        with st.chat_message("user"):
            st.write(user_question)
        
        with st.chat_message("assistant"):
            relevant_sections = generate_qa_response(
                user_question, 
                st.session_state.summaries,
                st.session_state.current_topic
            )
            
            if relevant_sections:
                response = f"Based on **{st.session_state.current_topic}**:\n\n"
                for section in relevant_sections:
                    response += f"**{section['title']}**\n{section['summary']}\n\n"
                
                st.write(response)
                st.session_state.chat_history[-1]['answer'] = response
            else:
                response = "I couldn't find specific information about that."
                st.write(response)
                st.session_state.chat_history[-1]['answer'] = response
    
    with st.expander("📝 View All Summaries"):
        for summary in st.session_state.summaries:
            st.markdown(f"### {summary['title']}")
            st.write(summary['summary'])
            st.caption(f"📊 From {summary['original_words']} words")
            st.divider()

else:
    st.info("👈 Search for a topic in the sidebar to start!")
    
    st.markdown("""
    ### Features:
    - 🔍 Smart Wikipedia search
    - 🧠 GPU-accelerated summarization  
    - 💬 Interactive Q&A
    - 📊 Multi-section processing
    """)