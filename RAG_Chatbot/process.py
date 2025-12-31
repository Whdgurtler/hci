
from pypdf import PdfReader
import uuid

def extract_text_from_pdf(pdf_file):
    """
    Extract text from a PDF file.
    """
    try:
        reader = PdfReader(pdf_file)
        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        return text
    except Exception as e:
        return f"Error reading PDF: {str(e)}"

def chunk_text(text, chunk_size=500, overlap=50):
    """
    Split text into overlapping chunks for better context retrieval.
    """
    words = text.split()
    chunks = []
    
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    
    return chunks


def process_and_embed_pdf(pdf_files, collection, embedding_model):
    """
    Process PDF files, extract text, chunk it, and add to ChromaDB.
    """
    if not pdf_files:
        return "No PDF files uploaded."
    
    total_chunks = 0
    processed_files = []
    
    for pdf_file in pdf_files:
        # Extract text from PDF
        text = extract_text_from_pdf(pdf_file)
        
        if text.startswith("Error"):
            processed_files.append(f"❌ {pdf_file.name}: {text}")
            continue
        
        # Check if text is empty
        if not text.strip():
            processed_files.append(f"❌ {pdf_file.name}: No text could be extracted (may be an image-based PDF)")
            continue
        
        # Debug info
        word_count = len(text.split())
        processed_files.append(f"📄 {pdf_file.name}: Extracted {word_count} words")
        
        # Chunk the text
        chunks = chunk_text(text, chunk_size=500, overlap=50)
        
        if not chunks:
            processed_files.append(f"❌ {pdf_file.name}: No chunks created from text")
            continue
        
        # Add chunks to ChromaDB
        for chunk in chunks:
            chunk_id = str(uuid.uuid4())
            embedding = embedding_model.encode(chunk).tolist()
            collection.add(
                embeddings=[embedding],
                documents=[chunk],
                metadatas=[{"source": pdf_file.name}],
                ids=[chunk_id]
            )
        
        total_chunks += len(chunks)
        processed_files.append(f"✅ {pdf_file.name}: {len(chunks)} chunks added successfully")
    
    summary = "\n".join(processed_files)
    summary += f"\n\n📊 Total chunks added: {total_chunks}"
    summary += f"\n📚 Total documents in database: {collection.count()}"
    
    return summary



#######RAG functions######
def retrieve_context(query, collection, embedding_model, top_k=10):
    """
    Retrieve relevant documents from ChromaDB based on the query.
    """
    # Check if collection has any documents
    if collection.count() == 0:
        return []
    
    # Generate embedding for the query
    query_embedding = embedding_model.encode(query).tolist()
    
    # Query ChromaDB for similar documents
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count())
    )
    
    # Extract retrieved documents
    retrieved_docs = results['documents'][0] if results['documents'] else []
    return retrieved_docs

def generate_response(query, context_docs, models, current_model, device):
    """
    Generate a response using the selected model based on the query and retrieved context.
    """
    if not context_docs:
        return "I don't have any documents in my knowledge base yet. Please upload some PDFs first!"
    
    # Combine context documents
    context = " ".join(context_docs)
    
    # Get current model
    model_info = models[current_model]
    tokenizer = model_info["tokenizer"]
    model = model_info["model"]
    model_type = model_info["type"]
    
    #this was a challenge as the models are 2 different types and QWEN wants to show you it's thinking and 
    #so we need to parse out the thinking to get the actual response
    try:
        if model_type == "seq2seq":  # T5-Flan
            prompt = f"Context: {context}\n\nQuestion: {query}\n\nAnswer:"
            inputs = tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True).to(device)
            outputs = model.generate(
                inputs.input_ids,
                max_length=1024,
                num_beams=4,
                early_stopping=False,
                temperature=0.5
            )
            response = tokenizer.decode(outputs[0], skip_special_tokens=True)
            
        elif model_type == "causal":  # Qwen
            messages = [
                {"role": "system", "content": "You are a helpful assistant. Answer questions based on the provided context. Provide your answer directly without thinking process."},
                {"role": "user", "content": f"Context: {context}\n\nQuestion: {query}\n\nProvide a clear and concise answer based on the context above."}
            ]
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            inputs = tokenizer([text], return_tensors="pt").to(device)
            outputs = model.generate(
                **inputs,
                max_new_tokens=2500,  #need to accomodate thinking tokens
                temperature=0.2,
                top_p=0.9,
                do_sample=True
            )
            # Decode only the new tokens (skip the input)
            response = tokenizer.decode(outputs[0][len(inputs.input_ids[0]):], skip_special_tokens=True)
            
            # Handle thinking tags - simply remove them and keep the actual content
            # The model may include <think>...</think> or just start with <think>
            if "<think>" in response:
                if "</think>" in response:
                    # Extract content after </think>
                    response = response.split("</think>", 1)[-1].strip()
                else:
                    # Incomplete thinking section - likely means max_tokens was hit
                    # Remove everything from <think> onwards
                    response = response.split("<think>", 1)[0].strip()
                    # If nothing before <think>, indicate truncation
                    if not response:
                        response = "Based on the context, I can help answer your question, but my response was truncated. Please try asking again or rephrase your question."
        
        return response
    except Exception as e:
        return f"Error generating response: {str(e)}"
    
def rag_chatbot(message, history, collection, embedding_model, models, current_model, device):
    """
    Main RAG chatbot function for Gradio interface.
    """
    # Retrieve relevant context
    context_docs = retrieve_context(message, collection, embedding_model, top_k=3)
    
    # Generate response
    response = generate_response(message, context_docs, models, current_model, device)
    
    return response


