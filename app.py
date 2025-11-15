import streamlit as st
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chains.summarize import load_summarize_chain
from langchain_ollama import OllamaLLM
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document
from langchain.prompts import PromptTemplate
import tempfile
import os

# Page configuration
st.set_page_config(
    page_title="Student PDF Summarizer",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Set Ollama to keep model in memory for faster subsequent runs
os.environ['OLLAMA_KEEP_ALIVE'] = '24h'

# Custom CSS for enhanced styling with orange theme
def local_css():
    st.markdown("""
    <style>
    /* Main container styling */
    .main {
        padding: 2rem;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #FFE5D9 0%, #FFF0E6 100%);
    }
    
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
        color: #2C2C2C;
    }
    
    /* Title styling */
    .title-text {
        color: #FF6B35;
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 1rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    
    /* Subtitle styling */
    .subtitle-text {
        color: #666;
        font-size: 1.2rem;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    /* Upload section styling */
    .upload-section {
        background: linear-gradient(135deg, #FFE5D9 0%, #FFF0E6 100%);
        padding: 2rem;
        border-radius: 15px;
        box-shadow: 0 4px 6px rgba(255, 107, 53, 0.1);
        margin-bottom: 2rem;
    }
    
    /* Summary box styling */
    .summary-box {
        background: white;
        padding: 2rem;
        border-radius: 15px;
        border-left: 5px solid #FF6B35;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        margin-top: 2rem;
    }
    
    /* File uploader styling */
    .stFileUploader {
        background-color: white;
        padding: 1.5rem;
        border-radius: 10px;
        border: 2px dashed #FF6B35;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #FF6B35 0%, #FF8C61 100%);
        color: white;
        font-size: 1.1rem;
        font-weight: bold;
        padding: 0.75rem 2rem;
        border-radius: 25px;
        border: none;
        box-shadow: 0 4px 6px rgba(255, 107, 53, 0.3);
        transition: all 0.3s ease;
        width: 100%;
    }
    
    .stButton > button:hover {
        background: linear-gradient(135deg, #FF8C61 0%, #FF6B35 100%);
        box-shadow: 0 6px 8px rgba(255, 107, 53, 0.4);
        transform: translateY(-2px);
    }
    
    /* Sidebar instructions box */
    .instruction-box {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #FF6B35;
        margin: 1rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    .instruction-step {
        background: #FFF8F5;
        padding: 0.8rem;
        border-radius: 8px;
        margin: 0.5rem 0;
        border-left: 3px solid #FF8C61;
    }
    
    /* Info box */
    .info-box {
        background-color: #FFF3E0;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #FF6B35;
        margin-bottom: 1rem;
    }
    
    /* Sidebar title styling */
    .sidebar-title {
        color: #FF6B35;
        font-size: 1.8rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 1rem;
    }
    </style>
    """, unsafe_allow_html=True)

# Initialize session state
if 'summary_generated' not in st.session_state:
    st.session_state.summary_generated = False
if 'summary_text' not in st.session_state:
    st.session_state.summary_text = ""

# Apply custom CSS
local_css()

# ===== SIDEBAR CONTENT =====
with st.sidebar:
    st.markdown('<p class="sidebar-title">⚙️ Settings & Guide</p>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Summary length selector
    st.markdown("### 📏 Summary Length")
    summary_length = st.radio(
        "Choose how detailed you want your summary:",
        ["Short", "Medium", "Detailed"],
        index=1,
        help="Short: Quick overview | Medium: Balanced | Detailed: Comprehensive"
    )
    
    st.markdown("---")
    
    # Instructions section
    st.markdown("### 📖 How to Use")
    
    st.markdown("""
    <div class="instruction-box">
        <div class="instruction-step">
            <strong>Step 1:</strong> Click "Browse files" to upload your PDF document
        </div>
        <div class="instruction-step">
            <strong>Step 2:</strong> Choose your preferred summary length from the options above
        </div>
        <div class="instruction-step">
            <strong>Step 3:</strong> Click "🚀 Generate Summary" button
        </div>
        <div class="instruction-step">
            <strong>Step 4:</strong> Wait a few seconds for your summary to be generated
        </div>
        <div class="instruction-step">
            <strong>Step 5:</strong> Download your summary using the "⬇️ Download Summary" button
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Tips section
    st.markdown("### 💡 Tips")
    st.info("""
    **For Best Results:**
    - Use PDFs with clear, readable text
    - Smaller PDFs (< 10 pages) process faster
    - Academic papers and textbooks work great
    - Avoid scanned/image-based PDFs
    """)
    
    st.markdown("---")
    
    # About section
    st.markdown("### ℹ️ About")
    st.markdown("""
    This tool uses AI to create student-friendly summaries from complex PDF documents.
    
    **Powered by:**
    - 🦙 Ollama (Local AI)
    - 🔗 LangChain
    - 🎨 Streamlit
    """)

# ===== MAIN CONTENT =====
# Header
st.markdown('<h1 class="title-text">📚 Student PDF Summarizer</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle-text">Transform complex PDFs into simple, easy-to-understand summaries</p>', unsafe_allow_html=True)

# Info box
st.markdown("""
<div class="info-box">
    <strong>✨ Quick Start:</strong> Upload your PDF document and get a clear, student-friendly summary in seconds. 
    Perfect for lecture notes, research papers, and textbooks!
</div>
""", unsafe_allow_html=True)

# Function to extract text from PDF
def process_pdf(uploaded_file):
    """Extract text from uploaded PDF file"""
    with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as temp_file:
        temp_file.write(uploaded_file.getvalue())
        temp_path = temp_file.name
    
    try:
        loader = PyMuPDFLoader(temp_path)
        docs = loader.load()
        extracted_text = "\n".join([doc.page_content for doc in docs])
        return extracted_text, len(docs)
    finally:
        os.unlink(temp_path)

# Optimized function to summarize text
def summarize_text(text, summary_length="Medium"):
    """Generate student-friendly summary using Ollama - Optimized for speed"""
    
    # Map display names to internal values
    length_mapping = {
        "Short": "short",
        "Medium": "medium",
        "Detailed": "detailed"
    }
    
    internal_length = length_mapping.get(summary_length, "medium")
    
    # Reduced chunk sizes for faster processing
    chunk_sizes = {
        "short": 1000,
        "medium": 800,
        "detailed": 600
    }
    
    # Limit text length for faster processing (adjust based on your needs)
    max_chars = 4000
    if len(text) > max_chars:
        text = text[:max_chars]
        st.info(f"📄 Processing first {max_chars} characters for faster results...")
    
    # Split text into chunks with reduced overlap
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_sizes.get(internal_length, 800),
        chunk_overlap=50
    )
    chunks = text_splitter.split_text(text)
    docs = [Document(page_content=chunk) for chunk in chunks]
    
    # Adjust prompt based on length
    prompt_templates = {
        "short": "Summarize this text in 2-3 simple sentences for students. Use clear, easy language.\n\nText: {text}\n\nSummary:",
        "medium": "Summarize this text in 4-5 simple sentences for students. Use clear, easy language and explain key points.\n\nText: {text}\n\nSummary:",
        "detailed": "Summarize this text in 6-8 sentences for students. Use clear, easy language, explain key concepts, and include important details.\n\nText: {text}\n\nSummary:"
    }
    
    prompt_template = prompt_templates.get(internal_length, prompt_templates["medium"])
    prompt = PromptTemplate(template=prompt_template, input_variables=["text"])
    
    # Initialize Ollama LLM with optimized settings
    llm = OllamaLLM(
        model="llama3.2:1b",
        temperature=0.1,
        num_predict=300 if internal_length != "detailed" else 500
    )
    
    # Use "stuff" chain for better speed
    chain = load_summarize_chain(
        llm,
        chain_type="stuff",
        prompt=prompt,
        verbose=False
    )
    
    # Generate summary
    result = chain.invoke(docs)
    return result['output_text']

# Main upload section
st.markdown('<div class="upload-section">', unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "📄 Upload your PDF document",
    type=['pdf'],
    help="Select a PDF file to summarize"
)

st.markdown('</div>', unsafe_allow_html=True)

# Process PDF when uploaded
if uploaded_file is not None:
    # Display file info
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("📄 File Name", uploaded_file.name[:20] + "..." if len(uploaded_file.name) > 20 else uploaded_file.name)
    with col2:
        st.metric("💾 File Size", f"{uploaded_file.size / 1024:.2f} KB")
    
    # Generate summary button
    if st.button("🚀 Generate Summary"):
        with st.spinner("🔍 Reading and analyzing your PDF..."):
            try:
                # Extract text
                extracted_text, num_pages = process_pdf(uploaded_file)
                
                with col3:
                    st.metric("📖 Pages", num_pages)
                
                # Check if text was extracted
                if not extracted_text.strip():
                    st.error("❌ Could not extract text from PDF. Please ensure the PDF contains readable text.")
                else:
                    # Generate summary
                    st.info(f"🤖 Creating your {summary_length.lower()} summary...")
                    summary = summarize_text(extracted_text, summary_length)
                    
                    # Store in session state
                    st.session_state.summary_generated = True
                    st.session_state.summary_text = summary
                    
                    st.success("✅ Summary generated successfully!")
                    
            except Exception as e:
                st.error(f"❌ An error occurred: {str(e)}")
                st.info("💡 Tip: Make sure Ollama is running and you've pulled the llama3.2:1b model")

# Display summary if generated
if st.session_state.summary_generated:
    st.markdown("---")
    st.markdown("## 📝 Your Summary")
    
    st.markdown('<div class="summary-box">', unsafe_allow_html=True)
    st.markdown(st.session_state.summary_text)
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Download and clear buttons
    col1, col2 = st.columns(2)
    
    with col1:
        st.download_button(
            label="⬇️ Download Summary",
            data=st.session_state.summary_text,
            file_name="summary.txt",
            mime="text/plain",
            use_container_width=True
        )
    
    with col2:
        if st.button("🔄 Summarize Another PDF", use_container_width=True):
            st.session_state.summary_generated = False
            st.session_state.summary_text = ""
            st.rerun()

# Footer
st.markdown("---")
st.markdown(
    "<p style='text-align: center; color: #999; font-size: 0.9rem;'>"
    "Powered by Ollama 🦙 | Made for Students 🎓"
    "</p>",
    unsafe_allow_html=True
)
