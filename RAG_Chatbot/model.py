import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model(model_choice, models, current_model, device):
    """
    Load the selected language model.
    """
    if model_choice in models:
        current_model = model_choice
        return f"✅ Switched to {model_choice}", current_model
    
    try:
        if model_choice == "T5-Flan":
            print("Loading T5-Flan model...")
            tokenizer = T5Tokenizer.from_pretrained("google/flan-t5-base")
            model = T5ForConditionalGeneration.from_pretrained("google/flan-t5-base")
            model = model.to(device)
            models["T5-Flan"] = {"tokenizer": tokenizer, "model": model, "type": "seq2seq"}
            current_model = "T5-Flan"
            return "✅ T5-Flan loaded successfully!", current_model
            
        elif model_choice == "Qwen3-0.6B":
            print("Loading Qwen3-0.6B model...")
            tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
            model = AutoModelForCausalLM.from_pretrained(
                "Qwen/Qwen3-0.6B",
                torch_dtype=torch.float16 if device == "cuda" else torch.float32
            )
            model = model.to(device)
            models["Qwen3-0.6B"] = {"tokenizer": tokenizer, "model": model, "type": "causal"}
            current_model = "Qwen3-0.6B"
            return "✅ Qwen3-0.6B loaded successfully!", current_model
    except Exception as e:
        return f"❌ Error loading {model_choice}: {str(e)}", current_model
