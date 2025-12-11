import ollama
from file_upload import search_chunks

def send_query_get_response_groq(question: str, top_k=5):
    """
    Sends a question using local RAG with Ollama LLM
    """
    # Get relevant context from vector store
    context_chunks = search_chunks(question, top_k=top_k)
    
    if not context_chunks:
        return "❌ I could not find any relevant information in your uploaded materials. Please upload educational content first."
    
    # Build context
    context_text = "\n\n---\n\n".join(context_chunks)
    
    # Create prompt
    prompt = f"""You are EduMentor, an expert educational tutor. Your job is to teach and explain concepts clearly.

**IMPORTANT INSTRUCTIONS:**
1. Answer ONLY based on the context provided below
2. Explain concepts in a clear, educational way
3. Use examples when helpful
4. If the context doesn't contain the answer, say: "I couldn't find information about that in your materials."
5. Be friendly and encouraging

### CONTEXT FROM UPLOADED MATERIALS:
{context_text}

### STUDENT'S QUESTION:
{question}

### YOUR TUTORING RESPONSE:"""

    try:
        # Call Ollama
        response = ollama.chat(
            model='mistral:7b',  # Fixed: removed extra comma
            messages=[
                {
                    'role': 'system',
                    'content': 'You are EduMentor, a helpful and patient educational tutor.'
                },
                {
                    'role': 'user',
                    'content': prompt
                }
            ],
            options={
                'temperature': 0.7,  # Balance creativity and accuracy
                'top_p': 0.9,
            }
        )
        
        answer = response['message']['content']
        
        # Add source information
        answer += f"\n\n---\n📚 **Information retrieved from {len(context_chunks)} sections of your uploaded materials.**"
        
        return answer
        
    except Exception as e:
        return f"❌ Error generating response: {str(e)}\n\nMake sure Ollama is running: `ollama serve`"