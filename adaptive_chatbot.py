import gradio as gr
from transformers import pipeline
import torch
import json
import os
from datetime import datetime
from collections import Counter, defaultdict
import re

# Initialize a conversational pipeline with a model
# Using a lighter text-generation model for better compatibility
try:
    chatbot_pipeline = pipeline(model="microsoft/DialoGPT-medium", task="text-generation", device=0 if torch.cuda.is_available() else -1)
except Exception as e:
    print(f"Loading model failed, falling back to a dummy function: {e}")
    chatbot_pipeline = None

# Adaptive Interface State Management
class AdaptiveUserProfile:
    def __init__(self, user_id="default"):import gradio as gr
from transformers import pipeline
import torch
import json
import os
from datetime import datetime
from collections import Counter

# Initialize the chatbot pipeline with a smaller, faster model
try:
    chatbot_pipeline = pipeline(
        model="microsoft/DialoGPT-medium",
        task="text-generation",
        device=0 if torch.cuda.is_available() else -1
    )
    print("Model loaded successfully!")
except Exception as e:
    print(f"Loading model failed, falling back to a dummy function: {e}")
    chatbot_pipeline = None

# User profile stat
user_profile = {
    "user_id": "default",
    "profile_file": "user_profile_default.json",
    "interaction_count": 0,
    "avg_message_length": 0,
    "preferred_response_style": "balanced",
    "last_interaction": None,
    "response_feedback": {"helpful": 0, "too_long": 0, "too_short": 0}
}

def load_profile():
    """Load user profile from disk if exists"""
    if os.path.exists(user_profile["profile_file"]):
        try:
            with open(user_profile["profile_file"], 'r') as f:
                data = json.load(f)
                user_profile.update(data)
        except Exception as e:
            print(f"Could not load profile: {e}")

def save_profile():
    """Save user profile to disk"""
    try:
        data = user_profile.copy()
        data.pop('profile_file', None)
        with open(user_profile["profile_file"], 'w') as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        print(f"Could not save profile: {e}")

def adapt_response_style():
    """Adapt response style based on user preferences"""
    if user_profile["avg_message_length"] < 10:
        user_profile["preferred_response_style"] = "concise"
    elif user_profile["avg_message_length"] > 25:
        user_profile["preferred_response_style"] = "detailed"
    else:
        user_profile["preferred_response_style"] = "balanced"

def update_from_interaction(message, response_length):
    """Update profile based on user interaction"""
    user_profile["interaction_count"] += 1
    user_profile["last_interaction"] = datetime.now().isoformat()
    
    # Update average message length
    msg_len = len(message.split())
    count = user_profile["interaction_count"]
    user_profile["avg_message_length"] = (user_profile["avg_message_length"] * (count - 1) + msg_len) / count
    
    # Adapt response style
    adapt_response_style()
    
    save_profile()

def get_personalized_examples():
    """Generate personalized examples based on interaction count"""
    if user_profile["interaction_count"] == 0:
        return ["Hello!", "What can you do?", "How does this work?"]
    else:
        return ["Tell me something interesting", "What else can we discuss?", "Can you help me with something?"]

def get_adaptive_system_prompt():
    """Generate adaptive system prompt based on user profile"""
    style_instructions = {
        "concise": "Keep responses brief and to the point.",
        "balanced": "Provide clear explanations with appropriate detail.",
        "detailed": "Provide comprehensive explanations with examples."
    }
    
    style = user_profile["preferred_response_style"]
    return style_instructions[style]

def llm_response(message, history):
    """Generate adaptive response based on user profile"""
    # Construct context from recent history 
    
    if history:
        # Take only last 3 exchanges for context (6 messages)
        recent_history = history[-6:] if len(history) > 6 else history
        for msg in recent_history:
            if isinstance(msg, dict):
                role = msg.get('role', 'user')
                content = msg.get('content', '')
                # Handle content that might be a list or string
                if isinstance(content, list):
                    content = ' '.join(str(item) for item in content)
                elif not isinstance(content, str):
                    content = str(content)
                if role == 'user':
                    prompt += content + chatbot_pipeline.tokenizer.eos_token
                elif role == 'assistant':
                    prompt += content + chatbot_pipeline.tokenizer.eos_token
    
    # Add current message
    prompt += message + chatbot_pipeline.tokenizer.eos_token
    
    if chatbot_pipeline:
        try:
            # Generate response using the pipeline
            response = chatbot_pipeline(
                prompt,
                max_new_tokens=1000,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                top_k=50,
                pad_token_id=chatbot_pipeline.tokenizer.eos_token_id
            )
            
            # Extract only the new generated text
            full_text = response[0]['generated_text']
            bot_response = full_text[len(prompt):].strip()
            
            # Clean up the response - remove eos tokens if present
            if chatbot_pipeline.tokenizer.eos_token in bot_response:
                bot_response = bot_response.split(chatbot_pipeline.tokenizer.eos_token)[0].strip()
            
            # If response is empty or too short, provide a default
            if not bot_response or len(bot_response) < 3:
                bot_response = "I understand. Could you tell me more?"
                
        except Exception as e:
            print(f"Generation error: {e}")
            bot_response = f"I'm having trouble generating a response. [Style: {user_profile['preferred_response_style']}]"
    else:
        bot_response = f"Model not loaded. [Adaptive Mode: {user_profile['preferred_response_style']}]"
    
    # Update user profile based on interaction
    update_from_interaction(message, len(bot_response.split()))
    
    return bot_response

def get_adaptive_stats():
    """Return adaptive interface statistics"""
    stats = f"""
    **Adaptive Profile Stats:**
    - Interactions: {user_profile["interaction_count"]}
    - Response Style: {user_profile["preferred_response_style"].title()}
    - Avg Message Length: {user_profile["avg_message_length"]:.1f} words
    """
    return stats

def reset_profile():
    """Reset user profile to defaults"""
    if os.path.exists(user_profile["profile_file"]):
        os.remove(user_profile["profile_file"])
    
    user_profile.update({
        "interaction_count": 0,
        "avg_message_length": 0,
        "preferred_response_style": "balanced",
        "last_interaction": None,
        "response_feedback": {"helpful": 0, "too_long": 0, "too_short": 0}
    })
    return "Profile reset successfully!", get_adaptive_stats()

def adjust_response_style(style):
    """Manually adjust response style"""
    user_profile["preferred_response_style"] = style.lower()
    save_profile()
    return f"Response style updated to: {style}", get_adaptive_stats()

def respond(message, chat_history):
    """Handle user message and generate response"""
    bot_response = llm_response(message, chat_history)
    # Append in the new Gradio format (dict with role and content)
    chat_history.append({"role": "user", "content": message})
    chat_history.append({"role": "assistant", "content": bot_response})
    # Update stats
    return "", chat_history, get_adaptive_stats()

# Load profile on startup
load_profile()

# Create adaptive interface with custom blocks
with gr.Blocks() as demo:
    gr.Markdown("# Adaptive LLM Chatbot")
    gr.Markdown("*This interface learns from your interactions and adapts to your preferences*")
    
    with gr.Row():
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(height=500, label="Conversation")
            
            with gr.Row():
                msg = gr.Textbox(
                    label="Message",
                    placeholder="Type your message here... (The interface adapts to your style!)",
                    scale=4
                )
                submit = gr.Button("Send", scale=1, variant="primary")
            
            
            
            clear = gr.Button("Clear Conversation")
        
        with gr.Column(scale=1):
            gr.Markdown("### Adaptive Controls")
            
            stats_display = gr.Markdown(get_adaptive_stats())
            
            refresh_stats = gr.Button("Refresh Stats", size="sm")
            
            gr.Markdown("### Manual Adjustments")
            style_dropdown = gr.Dropdown(
                choices=["Concise", "Balanced", "Detailed"],
                value="Balanced",
                label="Response Style"
            )
            apply_style = gr.Button("Apply Style", size="sm")
            
            reset_btn = gr.Button("Reset Profile", variant="stop", size="sm")
            
            status_msg = gr.Textbox(label="Status", interactive=False, lines=2)
    
    gr.Markdown("""
    ### How Adaptive Interface Works:
    - **Learns Your Style**: Adapts to your message length and complexity
    - **Adjusts Responses**: Tailors verbosity to your preferences
    - **Remembers Context**: Maintains profile across sessions
    """)
    
    # Event handlers
    submit.click(
        respond,
        inputs=[msg, chatbot],
        outputs=[msg, chatbot, stats_display]
    )
    
    msg.submit(
        respond,
        inputs=[msg, chatbot],
        outputs=[msg, chatbot, stats_display]
    )
    
    clear.click(lambda: ([], get_adaptive_stats()), outputs=[chatbot, stats_display])
    
    refresh_stats.click(get_adaptive_stats, outputs=[stats_display])
    
    apply_style.click(
        adjust_response_style,
        inputs=[style_dropdown],
        outputs=[status_msg, stats_display]
    )
    
    reset_btn.click(
        reset_profile,
        outputs=[status_msg, stats_display]
    )

if __name__ == "__main__":
    demo.launch()
