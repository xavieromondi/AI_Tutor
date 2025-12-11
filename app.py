import streamlit as st
import os
from file_upload import add_file_to_index, clear_index
from api_handler import send_query_get_response_groq

# Page config
st.set_page_config(page_title="EduMentor", page_icon="📚", layout="wide")

st.title("📚 EduMentor — AI Tutor (Local RAG)")
st.caption("Powered by local AI - completely free and private!")

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    
    # Clear database button
    if st.button("🗑️ Clear All Documents"):
        clear_index()
        st.success("✅ Database cleared!")
    
    st.divider()
    st.markdown("""
    ### How to use:
    1. Upload your study materials (PDF/TXT)
    2. Ask questions about the content
    3. Get AI-powered tutoring responses
    
    ### Privacy:
    - Runs 100% locally
    - No data sent to cloud
    - Completely free
    """)

# Main area - two columns
col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("📤 Upload Materials")
    
    uploaded_file = st.file_uploader(
        "Upload educational PDFs or text files", 
        type=["pdf", "txt"],
        help="Upload your course materials, textbooks, or study guides"
    )
    
    if uploaded_file:
        with st.spinner("Processing document..."):
            os.makedirs("uploads", exist_ok=True)
            path = os.path.join("uploads", uploaded_file.name)
            
            with open(path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            meta = add_file_to_index(path)
            st.success(f"✅ Processed **{meta['filename']}**\n\n{meta['num_chunks']} chunks indexed")

with col2:
    st.subheader("💬 Ask Your Tutor")
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if question := st.chat_input("Ask a question about your materials..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer = send_query_get_response_groq(question, top_k=5)
            st.markdown(answer)
        
        # Add assistant message
        st.session_state.messages.append({"role": "assistant", "content": answer})