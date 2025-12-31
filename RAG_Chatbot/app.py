import gradio as gr
from huggingface_hub import InferenceClient
import chromadb, torch
from model import load_model
from process import extract_text_from_pdf, chunk_text, process_and_embed_pdf, generate_response, rag_chatbot
from sentence_transformers import SentenceTransformer   

# Device configuration
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Initialize models dictionary
models = {}
current_model = "T5-Flan"

# Initialize embedding model
print("Loading embedding model...")
embedding_model = SentenceTransformer('sentence-transformers/all-mpnet-base-v2')
print("Embedding model loaded!")

# Load initial model
status, current_model = load_model("T5-Flan", models, current_model, device)
print(status)



print("Initializing ChromaDB...")
chroma_client = chromadb.Client()
try:
    collection = chroma_client.get_or_create_collection(name="rag_documents")
except:
    collection = chroma_client.create_collection(name="rag_documents")
print(f"ChromaDB initialized with {collection.count()} documents")

with gr.Blocks() as demo:
    gr.Markdown("# RAG Chatbot with PDF Upload")
    gr.Markdown("Upload PDFs to build your knowledge base, then ask questions about their content!")
    with gr.Tab("Upload PDFs"):
        gr.Markdown("### Upload PDF documents to add to the knowledge base")
        pdf_upload = gr.File(
            label="Upload PDF files",
            file_types=[".pdf"],
            file_count="multiple"
        )
        upload_button = gr.Button("Process PDFs", variant="primary")
        upload_output = gr.Textbox(
            label="Processing Status",
            lines=10,
            placeholder="Upload PDFs and click 'Process PDFs' to add them to the knowledge base..."
        )
        
        def process_pdf_wrapper(pdf_files):
            return process_and_embed_pdf(pdf_files, collection, embedding_model)
        
        upload_button.click(
            fn=process_pdf_wrapper,
            inputs=[pdf_upload],
            outputs=[upload_output]
        )
    
    with gr.Tab("Chat"):
        gr.Markdown("### Model Selection")
        with gr.Row():
            model_selector = gr.Radio(
                choices=["T5-Flan", "Qwen3-0.6B"],
                value="T5-Flan",
                label="Select Language Model",
                info="Choose which model to use for generating responses"
            )
            with gr.Column():
                model_load_btn = gr.Button("Load/Switch Model", variant="secondary", size="sm")
                model_status = gr.Textbox(label="Model Status", value=f"Current: {current_model}", interactive=False, scale=1)
        
        def load_model_wrapper(model_choice):
            global current_model
            status, current_model = load_model(model_choice, models, current_model, device)
            return status
        
        model_load_btn.click(
            fn=load_model_wrapper,
            inputs=[model_selector],
            outputs=[model_status]
        )
        
        gr.Markdown("---")
        
        def rag_chatbot_wrapper(message, history):
            return rag_chatbot(message, history, collection, embedding_model, models, current_model, device)
        
        chatbot = gr.ChatInterface(
            fn=rag_chatbot_wrapper,
            examples=[
                "What are the main topics in the uploaded documents?",
                "Summarize the key points",
                "What does the document say about...?"
            ],
        )
    
    
    
    with gr.Tab("Info"):
        gr.Markdown("""
        ### How to use this RAG Chatbot:
        
        1. **Upload PDFs**: Go to the "Upload PDFs" tab and upload one or more PDF files
        2. **Process**: Click "Process PDFs" to extract text and add to the knowledge base
        3. **Select Model**: In the "Chat" tab, choose between T5-Flan or Qwen2.5-0.5B
        4. **Chat**: Ask questions about your documents
        
        ### Features:
        - Uses **all-mpnet-base-v2** for high-quality embeddings
        - **ChromaDB** for efficient vector storage and retrieval
        - **T5-Flan** or **Qwen2.5-0.5B** for generating natural language responses
        - Switch between models in the Chat tab
        - Automatic text chunking for better context retrieval
        - Support for multiple PDF uploads
        
        ### Model Comparison:
        - **T5-Flan**: Encoder-decoder model, good for question answering
        - **Qwen2.5-0.5B**: Small causal language model, fast and efficient
        
        ### Tips:
        - Upload PDFs with clear, readable text (scanned images may not work well)
        - Ask specific questions for better answers
        - The chatbot retrieves the most relevant chunks from your PDFs to answer questions
        - Try both models to see which gives better results for your use case
        """)
        
        db_stats = gr.Textbox(
            label="Database Statistics",
            value=f"Documents in database: {collection.count()}"
        )









#####Boilerplate code for Gradio Chat Interface with Hugging Face Inference API#####

# def respond(
#     message,
#     history: list[dict[str, str]],
#     system_message,
#     max_tokens,
#     temperature,
#     top_p,
#     hf_token: gr.OAuthToken,
# ):
#     """
#     For more information on `huggingface_hub` Inference API support, please check the docs: https://huggingface.co/docs/huggingface_hub/v0.22.2/en/guides/inference
#     """
#     client = InferenceClient(token=hf_token.token, model="openai/gpt-oss-20b")

#     messages = [{"role": "system", "content": system_message}]

#     messages.extend(history)

#     messages.append({"role": "user", "content": message})

#     response = ""

#     for message in client.chat_completion(
#         messages,
#         max_tokens=max_tokens,
#         stream=True,
#         temperature=temperature,
#         top_p=top_p,
#     ):
#         choices = message.choices
#         token = ""
#         if len(choices) and choices[0].delta.content:
#             token = choices[0].delta.content

#         response += token
#         yield response


# """
# For information on how to customize the ChatInterface, peruse the gradio docs: https://www.gradio.app/docs/chatinterface
# """
# chatbot = gr.ChatInterface(
#     respond,
#     type="messages",
#     additional_inputs=[
#         gr.Textbox(value="You are a friendly Chatbot.", label="System message"),
#         gr.Slider(minimum=1, maximum=2048, value=512, step=1, label="Max new tokens"),
#         gr.Slider(minimum=0.1, maximum=4.0, value=0.7, step=0.1, label="Temperature"),
#         gr.Slider(
#             minimum=0.1,
#             maximum=1.0,
#             value=0.95,
#             step=0.05,
#             label="Top-p (nucleus sampling)",
#         ),
#     ],
# )

# with gr.Blocks() as demo:
#     with gr.Sidebar():
#         gr.LoginButton()
#     chatbot.render()


if __name__ == "__main__":
    demo.launch()
