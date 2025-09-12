#!/usr/bin/env python3
"""
Quick Fix for Llama Authentication in Colab
Copy these cells into your Colab notebook
"""

# =============================================================================
# CELL 1: Install Required Packages
# =============================================================================

"""
!pip install torch transformers accelerate bitsandbytes sentencepiece protobuf
!pip install --upgrade huggingface_hub
"""

# =============================================================================
# CELL 2: Authentication Setup
# =============================================================================

from huggingface_hub import login, notebook_login
import os

print("🔐 Setting up Hugging Face authentication...")

# Method 1: Interactive login (recommended for Colab)
try:
    notebook_login()
    print("✅ Authentication successful!")
except Exception as e:
    print(f"❌ Login failed: {e}")
    print("💡 Please go to https://huggingface.co/settings/tokens and create a token")
    print("💡 Then run: login(token='YOUR_TOKEN_HERE')")

# =============================================================================
# CELL 3: Alternative - Manual Token (if interactive login fails)
# =============================================================================

# Uncomment and replace YOUR_TOKEN_HERE with your actual token
"""
from huggingface_hub import login
login(token="YOUR_TOKEN_HERE")
print("✅ Authentication with manual token successful!")
"""

# =============================================================================
# CELL 4: Load Model with Authentication
# =============================================================================

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import warnings
warnings.filterwarnings("ignore")

def load_llama_model():
    """Load Llama model with proper authentication"""
    
    model_name = "meta-llama/Llama-3.1-8B-Instruct"
    
    # 4-bit quantization for memory efficiency
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4"
    )
    
    try:
        print("📥 Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            use_auth_token=True  # This is the key parameter
        )
        
        print("📥 Loading model...")
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quantization_config,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.float16,
            use_auth_token=True  # This is the key parameter
        )
        
        print("✅ Llama model loaded successfully!")
        return model, tokenizer
        
    except Exception as e:
        print(f"❌ Failed to load Llama: {e}")
        print("🔄 Loading alternative model...")
        return load_alternative_model()

def load_alternative_model():
    """Load an alternative model that doesn't require authentication"""
    
    model_name = "microsoft/DialoGPT-large"
    
    try:
        print("📥 Loading alternative model...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None
        )
        
        print("✅ Alternative model loaded successfully!")
        return model, tokenizer
        
    except Exception as e:
        print(f"❌ Failed to load alternative model: {e}")
        return None, None

# Load the model
model, tokenizer = load_llama_model()

# =============================================================================
# CELL 5: Generation Function
# =============================================================================

def generate_response(prompt, max_length=512, temperature=0.7):
    """Generate response from the model"""
    
    if model is None or tokenizer is None:
        return "❌ Model not loaded. Please check authentication."
    
    try:
        # Format prompt for Llama (if using Llama model)
        if "llama" in str(type(model)).lower():
            formatted_prompt = f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        else:
            formatted_prompt = prompt
        
        # Tokenize
        inputs = tokenizer(formatted_prompt, return_tensors="pt")
        
        # Generate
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
        
        # Extract response (handle different model formats)
        if "llama" in str(type(model)).lower():
            assistant_start = "<|start_header_id|>assistant<|end_header_id|>\n\n"
            if assistant_start in full_response:
                response = full_response.split(assistant_start)[-1].strip()
            else:
                response = full_response.replace(formatted_prompt, "").strip()
        else:
            response = full_response.replace(formatted_prompt, "").strip()
        
        return response
        
    except Exception as e:
        return f"❌ Generation failed: {e}"

# =============================================================================
# CELL 6: Test the Model
# =============================================================================

# Test the model
test_prompt = "What is machine learning?"
print(f"🤖 Testing with: '{test_prompt}'")
print("-" * 50)

response = generate_response(test_prompt)
print(f"📝 Response:\n{response}")

# =============================================================================
# CELL 7: Interactive Chat
# =============================================================================

def interactive_chat():
    """Interactive chat with the model"""
    print("💬 Interactive Chat")
    print("Type 'quit' to exit\n")
    
    while True:
        user_input = input("👤 You: ")
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("👋 Goodbye!")
            break
        
        print("🤖 Thinking...")
        response = generate_response(user_input)
        print(f"🤖 Response: {response}\n")

# Uncomment to start interactive chat
# interactive_chat()

# =============================================================================
# CELL 8: Troubleshooting
# =============================================================================

"""
TROUBLESHOOTING:

1. If you get authentication errors:
   - Go to https://huggingface.co/settings/tokens
   - Create a new token with 'Read' permissions
   - Run: login(token="YOUR_TOKEN_HERE")

2. If you get memory errors:
   - Use a GPU runtime (Runtime → Change runtime type → GPU)
   - The model uses 4-bit quantization to save memory

3. If Llama still doesn't work:
   - The alternative model (DialoGPT) will load automatically
   - It's a good conversational model, just not as powerful as Llama

4. Alternative models you can try:
   - microsoft/DialoGPT-large
   - google/flan-t5-large
   - EleutherAI/gpt-j-6B
"""
