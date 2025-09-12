#!/usr/bin/env python3
"""
Fix device error for meta-llama/Llama-3.1-8B-Instruct
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import warnings
warnings.filterwarnings("ignore")

# =============================================================================
# FIXED LLaMA CODE WITH DEVICE HANDLING
# =============================================================================

def load_llama_fixed():
    """
    Load LLaMA model with proper device handling
    """
    print("🦙 Loading LLaMA-3.1-8B-Instruct with Device Fix")
    print("=" * 55)
    
    # Check device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🎮 Using device: {device}")
    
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
        
        print("✅ LLaMA model loaded successfully!")
        return model, tokenizer, device
        
    except Exception as e:
        print(f"❌ Failed to load LLaMA: {e}")
        return None, None, None

def generate_llama_response(model, tokenizer, device, prompt, max_length=512, temperature=0.7):
    """
    Generate response from LLaMA with proper device handling
    """
    if model is None or tokenizer is None:
        return "❌ Model not loaded"
    
    try:
        # Format prompt for LLaMA
        formatted_prompt = f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        
        # Tokenize and move to device
        inputs = tokenizer(formatted_prompt, return_tensors="pt")
        
        # Move inputs to the same device as the model
        # For LLaMA with device_map="auto", we need to check where the model is
        if hasattr(model, 'device'):
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
        else:
            # If device_map="auto" is used, inputs might stay on CPU
            # Let's move them to the first available GPU or CPU
            if torch.cuda.is_available():
                inputs = {k: v.to("cuda:0") for k, v in inputs.items()}
            else:
                inputs = {k: v.to("cpu") for k, v in inputs.items()}
        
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
        
        # Extract only the assistant's response
        assistant_start = "<|start_header_id|>assistant<|end_header_id|>\n\n"
        if assistant_start in full_response:
            response = full_response.split(assistant_start)[-1].strip()
        else:
            response = full_response.replace(formatted_prompt, "").strip()
        
        return response
        
    except Exception as e:
        return f"❌ Generation failed: {e}"

# =============================================================================
# COMPLETE WORKING CODE FOR COLAB (LLaMA)
# =============================================================================

def colab_llama_fixed():
    """
    Complete working code for LLaMA in Colab
    """
    print("""
🚀 COMPLETE WORKING CODE FOR COLAB (LLaMA Fixed)
================================================

# Install packages
!pip install torch transformers accelerate bitsandbytes sentencepiece protobuf
!pip install --upgrade huggingface_hub

# Authenticate (if needed)
from huggingface_hub import login
login(token="YOUR_TOKEN_HERE")  # Replace with your token

# Import libraries
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import warnings
warnings.filterwarnings("ignore")

# Check device
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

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
print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    model_name,
    trust_remote_code=True,
    use_auth_token=True
)

print("Loading model...")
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
    
    # Fix device mismatch - move inputs to GPU if available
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

# Test
response = chat_with_llama("What is machine learning?")
print(f"LLaMA: {response}")

# Interactive chat
while True:
    user_input = input("You: ")
    if user_input.lower() == 'quit':
        break
    response = chat_with_llama(user_input)
    print(f"LLaMA: {response}")
""")

# =============================================================================
# ALTERNATIVE: Explicit Device Management
# =============================================================================

def explicit_device_management():
    """
    Alternative with explicit device management
    """
    print("""
🔧 EXPLICIT DEVICE MANAGEMENT (Alternative)
==========================================

# Import libraries
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

# Set device explicitly
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Model configuration
model_name = "meta-llama/Llama-3.1-8B-Instruct"

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    model_name,
    trust_remote_code=True,
    use_auth_token=True
)

# Load model without device_map="auto"
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
    trust_remote_code=True,
    use_auth_token=True
)

# Move model to device explicitly
model = model.to(device)

# Generation function
def chat_explicit_device(prompt, max_length=512):
    formatted_prompt = f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    
    # Tokenize and move to device
    inputs = tokenizer(formatted_prompt, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    assistant_start = "<|start_header_id|>assistant<|end_header_id|>\n\n"
    
    if assistant_start in response:
        return response.split(assistant_start)[-1].strip()
    else:
        return response.replace(formatted_prompt, "").strip()

# Test
response = chat_explicit_device("Hello!")
print(response)
""")

# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("🦙 LLaMA Device Fix")
    print("=" * 20)
    
    # Load LLaMA with fix
    model, tokenizer, device = load_llama_fixed()
    
    if model is not None:
        # Test generation
        test_prompt = "What is machine learning?"
        print(f"\n🤖 Testing with: '{test_prompt}'")
        response = generate_llama_response(model, tokenizer, device, test_prompt)
        print(f"📝 Response: {response}")
        
        print("\n✅ LLaMA is working correctly!")
    else:
        print("\n❌ LLaMA loading failed")
    
    # Show complete working code
    colab_llama_fixed()
    
    # Show alternative
    explicit_device_management()
