#!/usr/bin/env python3
"""
Interactive Chat Code for LLaMA-3.1-8B-Instruct
"""

# =============================================================================
# COMPLETE INTERACTIVE CHAT CODE
# =============================================================================

def interactive_chat_complete():
    """
    Complete interactive chat code for LLaMA
    """
    print("""
💬 COMPLETE INTERACTIVE CHAT CODE FOR LLaMA
============================================

# Install packages (if not already installed)
!pip install torch transformers accelerate bitsandbytes sentencepiece protobuf

# Import libraries
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from huggingface_hub import login
import warnings
warnings.filterwarnings("ignore")

# Authenticate (replace with your token)
login(token="YOUR_TOKEN_HERE")

# Check device
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🎮 Using device: {device}")

# Model configuration
model_name = "meta-llama/Llama-3.1-8B-Instruct"

# 4-bit quantization for memory efficiency
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4"
)

# Load model
print("📥 Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    model_name,
    trust_remote_code=True,
    use_auth_token=True
)

print("📥 Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=quantization_config,
    device_map="auto",
    trust_remote_code=True,
    torch_dtype=torch.float16,
    use_auth_token=True
)

print("✅ Model loaded successfully!")

# Generation function with device fix
def chat_with_llama(prompt, max_length=512, temperature=0.7):
    # Format prompt for LLaMA
    formatted_prompt = f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    
    # Tokenize
    inputs = tokenizer(formatted_prompt, return_tensors="pt")
    
    # Fix device mismatch
    if torch.cuda.is_available():
        inputs = {k: v.to("cuda:0") for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            temperature=temperature,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
    
    # Decode response
    full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Extract assistant's response
    assistant_start = "<|start_header_id|>assistant<|end_header_id|>\n\n"
    if assistant_start in full_response:
        response = full_response.split(assistant_start)[-1].strip()
    else:
        response = full_response.replace(formatted_prompt, "").strip()
    
    return response

# INTERACTIVE CHAT FUNCTION
def interactive_chat():
    print("🦙 Interactive Chat with LLaMA-3.1-8B-Instruct")
    print("=" * 50)
    print("Type 'quit', 'exit', or 'q' to end the chat")
    print("Type 'clear' to clear the conversation")
    print("Type 'help' for available commands")
    print("-" * 50)
    
    conversation_history = []
    
    while True:
        try:
            user_input = input("\n👤 You: ").strip()
            
            # Handle special commands
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye! Thanks for chatting with LLaMA!")
                break
            
            elif user_input.lower() == 'clear':
                conversation_history = []
                print("🧹 Conversation history cleared!")
                continue
            
            elif user_input.lower() == 'help':
                print("""
📋 Available Commands:
- 'quit', 'exit', 'q': End the chat
- 'clear': Clear conversation history
- 'help': Show this help message
- 'settings': Adjust model settings
                """)
                continue
            
            elif user_input.lower() == 'settings':
                adjust_settings()
                continue
            
            elif user_input == '':
                print("💭 Please enter a message...")
                continue
            
            # Generate response
            print("🤖 LLaMA is thinking...")
            response = chat_with_llama(user_input)
            
            # Display response
            print(f"🤖 LLaMA: {response}")
            
            # Store in conversation history
            conversation_history.append({"user": user_input, "assistant": response})
            
        except KeyboardInterrupt:
            print("\n\n👋 Chat interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")
            print("💡 Please try again or type 'quit' to exit")

# Settings adjustment function
def adjust_settings():
    print("⚙️ Model Settings")
    print("=" * 20)
    print("Current settings:")
    print("- Max length: 512 tokens")
    print("- Temperature: 0.7")
    print("\nTo adjust settings, modify the chat_with_llama function parameters")

# Start the chat
if __name__ == "__main__":
    interactive_chat()
""")

# =============================================================================
# SIMPLIFIED INTERACTIVE CHAT
# =============================================================================

def simplified_chat():
    """
    Simplified interactive chat code
    """
    print("""
💬 SIMPLIFIED INTERACTIVE CHAT
==============================

# Assuming you already have your model loaded...
# (Use your existing model loading code)

# Simple interactive chat function
def simple_chat():
    print("🦙 Chat with LLaMA (type 'quit' to exit)")
    print("-" * 40)
    
    while True:
        user_input = input("\n👤 You: ")
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("👋 Goodbye!")
            break
        
        print("🤖 LLaMA is thinking...")
        response = chat_with_llama(user_input)
        print(f"🤖 LLaMA: {response}")

# Start the chat
simple_chat()
""")

# =============================================================================
# ADVANCED INTERACTIVE CHAT WITH FEATURES
# =============================================================================

def advanced_chat():
    """
    Advanced interactive chat with more features
    """
    print("""
🚀 ADVANCED INTERACTIVE CHAT WITH FEATURES
==========================================

# Advanced chat with conversation history and features
def advanced_interactive_chat():
    print("🦙 Advanced Chat with LLaMA-3.1-8B-Instruct")
    print("=" * 50)
    print("Commands: 'quit', 'clear', 'history', 'save', 'load', 'help'")
    print("-" * 50)
    
    conversation_history = []
    session_count = 0
    
    while True:
        try:
            user_input = input(f"\n👤 You [{session_count + 1}]: ").strip()
            
            # Handle commands
            if user_input.lower() in ['quit', 'exit', 'q']:
                print(f"👋 Session ended. Total conversations: {session_count}")
                break
            
            elif user_input.lower() == 'clear':
                conversation_history = []
                session_count = 0
                print("🧹 Conversation cleared!")
                continue
            
            elif user_input.lower() == 'history':
                print(f"📜 Conversation History ({len(conversation_history)} exchanges):")
                for i, conv in enumerate(conversation_history[-5:], 1):  # Show last 5
                    print(f"  {i}. You: {conv['user'][:50]}...")
                    print(f"     LLaMA: {conv['assistant'][:50]}...")
                continue
            
            elif user_input.lower() == 'save':
                save_conversation(conversation_history)
                continue
            
            elif user_input.lower() == 'load':
                conversation_history = load_conversation()
                session_count = len(conversation_history)
                print(f"📁 Loaded {session_count} previous conversations")
                continue
            
            elif user_input.lower() == 'help':
                print("""
📋 Available Commands:
- 'quit': End the chat
- 'clear': Clear conversation history
- 'history': Show recent conversation history
- 'save': Save conversation to file
- 'load': Load previous conversation
- 'help': Show this help
                """)
                continue
            
            elif user_input == '':
                continue
            
            # Generate response
            print("🤖 LLaMA is thinking...")
            response = chat_with_llama(user_input)
            print(f"🤖 LLaMA: {response}")
            
            # Store conversation
            conversation_history.append({
                "user": user_input, 
                "assistant": response,
                "timestamp": str(datetime.now())
            })
            session_count += 1
            
        except KeyboardInterrupt:
            print("\n\n👋 Chat interrupted!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

# Helper functions for advanced chat
def save_conversation(history):
    import json
    from datetime import datetime
    
    filename = f"llama_chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(filename, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"💾 Conversation saved to {filename}")

def load_conversation():
    import json
    import os
    
    files = [f for f in os.listdir('.') if f.startswith('llama_chat_') and f.endswith('.json')]
    if not files:
        print("📁 No saved conversations found")
        return []
    
    latest_file = max(files)
    with open(latest_file, 'r') as f:
        history = json.load(f)
    print(f"📁 Loaded conversation from {latest_file}")
    return history

# Start advanced chat
advanced_interactive_chat()
""")

# =============================================================================
# QUICK START INTERACTIVE CHAT
# =============================================================================

def quick_start_chat():
    """
    Quick start interactive chat code
    """
    print("""
⚡ QUICK START INTERACTIVE CHAT
================================

# Copy and paste this into your Colab cell:

def quick_chat():
    print("🦙 Quick Chat with LLaMA")
    print("Type 'quit' to exit")
    print("-" * 30)
    
    while True:
        user_input = input("\n👤 You: ")
        
        if user_input.lower() in ['quit', 'exit']:
            break
        
        print("🤖 Thinking...")
        response = chat_with_llama(user_input)
        print(f"🤖 LLaMA: {response}")

# Start the chat
quick_chat()
""")

# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("💬 LLaMA Interactive Chat Code")
    print("=" * 35)
    
    # Show complete interactive chat
    interactive_chat_complete()
    
    # Show simplified version
    simplified_chat()
    
    # Show advanced version
    advanced_chat()
    
    # Show quick start
    quick_start_chat()
    
    print("\n💡 Choose the version that fits your needs:")
    print("1. Complete: Full features with error handling")
    print("2. Simplified: Basic chat functionality")
    print("3. Advanced: Conversation history and file saving")
    print("4. Quick Start: Minimal code for immediate use")
