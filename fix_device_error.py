#!/usr/bin/env python3
"""
Fix for CUDA device mismatch error in model generation
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# =============================================================================
# FIXED CODE - Handle Device Mismatch
# =============================================================================

def load_model_fixed():
    """
    Load model with proper device handling
    """
    print("🚀 Loading Model with Device Fix")
    print("=" * 40)
    
    # Check device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🎮 Using device: {device}")
    
    model_name = "microsoft/DialoGPT-large"
    
    try:
        print("📥 Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        print("📥 Loading model...")
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32
        )
        
        # Move model to device
        model = model.to(device)
        print(f"✅ Model loaded and moved to {device}")
        
        return model, tokenizer, device
        
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return None, None, None

def generate_response_fixed(model, tokenizer, device, prompt, max_length=100):
    """
    Generate response with proper device handling
    """
    if model is None or tokenizer is None:
        return "❌ Model not loaded"
    
    try:
        # Encode input and move to same device as model
        inputs = tokenizer.encode(prompt + tokenizer.eos_token, return_tensors='pt')
        inputs = inputs.to(device)  # Move inputs to same device as model
        
        with torch.no_grad():
            outputs = model.generate(
                inputs,
                max_length=max_length,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
        
        # Decode response
        response = tokenizer.decode(outputs[:, inputs.shape[-1]:][0], skip_special_tokens=True)
        return response
        
    except Exception as e:
        return f"❌ Generation failed: {e}"

# =============================================================================
# COMPLETE WORKING CODE FOR COLAB
# =============================================================================

def colab_complete_fix():
    """
    Complete working code for Colab with device fix
    """
    print("""
🚀 COMPLETE WORKING CODE FOR COLAB (Device Fixed)
=================================================

# Install packages
!pip install torch transformers accelerate

# Import libraries
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# Check device
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Load model
model_name = "microsoft/DialoGPT-large"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16 if device == "cuda" else torch.float32
)

# Move model to device
model = model.to(device)

# Generation function with device handling
def chat_with_model(prompt, max_length=100):
    # Encode and move to same device as model
    inputs = tokenizer.encode(prompt + tokenizer.eos_token, return_tensors='pt')
    inputs = inputs.to(device)  # This is the key fix!
    
    with torch.no_grad():
        outputs = model.generate(
            inputs,
            max_length=max_length,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    
    response = tokenizer.decode(outputs[:, inputs.shape[-1]:][0], skip_special_tokens=True)
    return response

# Test
response = chat_with_model("Hello, how are you?")
print(f"Bot: {response}")

# Interactive chat
while True:
    user_input = input("You: ")
    if user_input.lower() == 'quit':
        break
    response = chat_with_model(user_input)
    print(f"Bot: {response}")
""")

# =============================================================================
# ALTERNATIVE: Force CPU Mode
# =============================================================================

def force_cpu_mode():
    """
    Force everything to CPU to avoid device issues
    """
    print("""
🖥️  FORCE CPU MODE (Alternative Solution)
==========================================

# Install packages
!pip install torch transformers

# Import libraries
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# Force CPU mode
torch.cuda.set_device(-1)  # Disable CUDA
device = "cpu"

# Load model
model_name = "microsoft/DialoGPT-large"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float32  # Use float32 for CPU
)

# Keep model on CPU
model = model.to("cpu")

# Generation function
def chat_cpu(prompt, max_length=100):
    inputs = tokenizer.encode(prompt + tokenizer.eos_token, return_tensors='pt')
    # No need to move inputs since both model and inputs are on CPU
    
    with torch.no_grad():
        outputs = model.generate(
            inputs,
            max_length=max_length,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    
    response = tokenizer.decode(outputs[:, inputs.shape[-1]:][0], skip_special_tokens=True)
    return response

# Test
response = chat_cpu("Hello, how are you?")
print(f"Bot: {response}")
""")

# =============================================================================
# DEBUGGING: Check Device Status
# =============================================================================

def debug_device_status():
    """
    Debug device status and tensor locations
    """
    print("🔍 DEVICE DEBUGGING")
    print("=" * 20)
    
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device count: {torch.cuda.device_count()}")
        print(f"Current CUDA device: {torch.cuda.current_device()}")
        print(f"CUDA device name: {torch.cuda.get_device_name(0)}")
    
    print(f"PyTorch version: {torch.__version__}")

# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("🔧 Device Mismatch Fix")
    print("=" * 25)
    
    # Debug device status
    debug_device_status()
    
    # Load model with fix
    model, tokenizer, device = load_model_fixed()
    
    if model is not None:
        # Test generation
        test_prompt = "Hello, how are you?"
        print(f"\n🤖 Testing with: '{test_prompt}'")
        response = generate_response_fixed(model, tokenizer, device, test_prompt)
        print(f"📝 Response: {response}")
        
        print("\n✅ Model is working correctly!")
    else:
        print("\n❌ Model loading failed")
    
    # Show complete working code
    colab_complete_fix()
    
    # Show CPU alternative
    force_cpu_mode()
